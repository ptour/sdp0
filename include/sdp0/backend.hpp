#pragma once

#include "sdp0/problem.hpp"

#include <memory>
#include <vector>

namespace sdp0 {

// Per-PSD-block Schur factorization S_j = L_j L_j^T (lower-triangular p_j x p_j),
// where (S_j)_{pq} = Tr(A_p X_j^{-1} A_q Y_j) in SDPB's degree-0 basis.
// For compressed blocks (B_j = E_j B~_j), also holds L_tilde (r_j x r_j lower-triangular
// Cholesky factor of W_j = E_j^T S_j^{-1} E_j) so U~_j = L_tilde^T B~_j.
struct PsdBlockFactor {
  BigMat L;        // p_j x p_j lower-triangular Cholesky factor of S_j
  BigMat L_tilde;  // r_j x r_j lower-triangular Cholesky factor of W_j = E_j^T S_j^{-1} E_j
  bool has_L_tilde = false;
};

// Row-range descriptor, for partitioning rows across devices or nodes.
// Every heavy operation over B~ (assemble_schur, apply_B, apply_BT) operates on a RowRange
// and returns a partial result, so no component assumes one process holds all of B~.
struct RowRange {
  size_t lp_begin = 0;
  size_t lp_end = 0;
  size_t psd_begin = 0;
  size_t psd_end = 0;

  static RowRange full(const SdpProblem& prob) {
    return RowRange{0, prob.lp_c.size(), 0, prob.psd_blocks.size()};
  }
};

// Cumulative sub-phase timing breakdown for apply_B / apply_BT calls (wall seconds).
// Only populated when direction profiling is enabled via set_dir_profiling(true).
struct BackendDirProfile {
  double host_blk_sec = 0.0;  // Host-side compressed-block E / E^T algebra inside apply_B / apply_BT
  double b_bt_sec = 0.0;      // Core B*y and B^T*x compute (GPU kernels or CPU B_packed matvecs)
  double xfer_sec = 0.0;      // Host<->device transfers + AoS packing/unpacking marshalling
  double sync_sec = 0.0;      // GPU stream synchronization / launch / host-device wait residual
};

// Abstract linear algebra backend interface.
// The IPM loop never calls BLAS/OpenMP/CUDA directly; it delegates all heavy
// O(P*N), O(P*N^2), and O(N^3) operations to a LinearAlgebraBackend.
class LinearAlgebraBackend {
 public:
  virtual ~LinearAlgebraBackend() = default;

  virtual const char* name() const = 0;

  virtual int num_threads() const { return 1; }

  // Optional opt-in profiling hooks for direction sub-phase attribution (apply_B / apply_BT).
  // Disabled by default so residual evaluations and non-profiled solves incur zero timing overhead.
  virtual void set_dir_profiling(bool /*enabled*/) {}
  virtual BackendDirProfile dir_profile() const { return {}; }
  virtual void reset_dir_profile() {}

  // Bind the immutable problem data (called once before iterations start).
  virtual void init(const SdpProblem& problem) = 0;

  // Return the full row range of the bound problem.
  virtual RowRange full_row_range() const = 0;

  // Assemble partial N x N symmetric Schur complement contribution over `range`:
  //   Q_partial = sum_{k in [lp_begin,lp_end)} lp_inv_s[k] b_k b_k^T
  //             + sum_{j in [psd_begin,psd_end)} B_j^T (L_j L_j^T)^{-1} B_j
  // Populates lower triangle (and mirrors upper triangle) of Q_partial_out (N x N).
  // `lp_inv_s` and `psd_factors` are indexed by global indices (or at least valid on `range`).
  virtual void assemble_schur_range(const RowRange& range, const BigVec& lp_inv_s,
                                    const std::vector<PsdBlockFactor>& psd_factors,
                                    BigMat& Q_partial_out, long work_prec) = 0;

  // Convenience wrapper assembling over the full problem range.
  void assemble_schur(const BigVec& lp_inv_s, const std::vector<PsdBlockFactor>& psd_factors,
                      BigMat& Q_out, long work_prec) {
    assemble_schur_range(full_row_range(), lp_inv_s, psd_factors, Q_out, work_prec);
  }

  // Factor N x N SPD matrix Q = L L^T into lower-triangular L_out.
  // Returns false if Q is not numerically positive definite.
  // Sets cond_est_out to (max_i Lhat_ii / min_i Lhat_ii)^2 (condition estimate).
  virtual bool cholesky_factor(const BigMat& Q, BigMat& L_out, double& cond_est_out,
                               long work_prec) = 0;

  // Solve L L^T x = rhs in place (rhs_in_out overwritten with x).
  virtual void cholesky_solve(const BigMat& L, BigVec& rhs_in_out, long work_prec) = 0;

  // Compute partial B * y on `range`:
  //   out_lp has length (lp_end - lp_begin): out_lp[k - lp_begin] = (B_lp * y)_k
  //   out_psd has length (psd_end - psd_begin): out_psd[j - psd_begin] = B_j * y
  virtual void apply_B_range(const RowRange& range, const BigVec& y, BigVec& out_lp,
                             std::vector<BigVec>& out_psd, long work_prec) = 0;

  void apply_B(const BigVec& y, BigVec& out_lp, std::vector<BigVec>& out_psd, long work_prec) {
    apply_B_range(full_row_range(), y, out_lp, out_psd, work_prec);
  }

  // Compute partial B^T * x on `range` (length N):
  //   x_lp_part has length (lp_end - lp_begin) corresponding to [lp_begin, lp_end)
  //   x_psd_part has length (psd_end - psd_begin) corresponding to [psd_begin, psd_end)
  virtual void apply_BT_range(const RowRange& range, const BigVec& x_lp_part,
                              const std::vector<BigVec>& x_psd_part, BigVec& out_partial,
                              long work_prec) = 0;

  void apply_BT(const BigVec& x_lp, const std::vector<BigVec>& x_psd, BigVec& out,
                long work_prec) {
    apply_BT_range(full_row_range(), x_lp, x_psd, out, work_prec);
  }
};

// Factory for the exact MPFR CPU reference backend.
std::unique_ptr<LinearAlgebraBackend> create_cpu_ref_backend(int num_threads = 1);

// Factory for the tiled CRT-BLAS + recursive equilibrated Cholesky CPU backend.
std::unique_ptr<LinearAlgebraBackend> create_cpu_crt_backend(int num_threads = 1);

// Factory for the full-device CUDA backend (available when built with -DSDP0_ENABLE_CUDA=ON).
std::unique_ptr<LinearAlgebraBackend> create_cuda_backend(int num_threads = 1, int device_id = 0);
bool has_cuda_backend();

}  // namespace sdp0
