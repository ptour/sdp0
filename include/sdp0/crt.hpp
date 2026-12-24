#pragma once

#include "sdp0/types.hpp"

#include <gmp.h>
#include <mpfr.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdp0 {

// Fixed CRT tile height T_r = 256.
// With 23-bit primes p < 2^23 and centered residues |r| <= (p-1)/2 < 2^22:
//   T_r * ((p-1)/2)^2 + (p-1)/2 <= 2^52 + 2^22 < 2^53,
// so every FP64 dsyrk/dgemm tile accumulation with beta = 1 is 100% integer-exact.
inline constexpr size_t kCrtTileRows = 256;

struct CrtPrime {
  uint32_t p = 0;           // 23-bit prime < 2^23
  uint32_t half_p = 0;      // (p - 1) / 2
  uint64_t mu = 0;          // floor((2^64 - 1) / p) for exact Barrett mod
  uint64_t base_mod_p = 0;  // 2^{GMP_NUMB_BITS} mod p
  uint32_t w = 0;           // (M / p)^{-1} mod p
  std::vector<mp_limb_t> M_ell;  // M / p stored in L_M limbs
};

// Reusable per-thread scratch workspace for zero-allocation CRT residue extraction
// and reconstruction.
struct CrtScratch {
  mpfr_t scaled;
  mpz_t z;
  std::vector<mp_limb_t> acc;
  std::vector<mp_limb_t> rem;
  mp_limb_t quot[4] = {0, 0, 0, 0};

  explicit CrtScratch(long mpfr_prec = 2048);
  CrtScratch(const CrtScratch&) = delete;
  CrtScratch& operator=(const CrtScratch&) = delete;
  ~CrtScratch();

  void ensure_prec(long mpfr_prec);
  void ensure_limbs(size_t L_M);
};

// Exact Barrett remainder x mod p for 23-bit prime p and mu = UINT64_MAX / p.
inline uint32_t barrett_mod_u64(uint64_t x, uint32_t p, uint64_t mu) noexcept {
  const uint64_t q = static_cast<uint64_t>((static_cast<__uint128_t>(x) * mu) >> 64);
  uint64_t r = x - q * static_cast<uint64_t>(p);
  if (r >= p) r -= p;
  if (r >= p) r -= p;
  return static_cast<uint32_t>(r);
}

// Reduce an exact FP64 integer (|val| < 2^53) into centered residue [-(p-1)/2, (p-1)/2].
inline double reduce_centered_double(double val, const CrtPrime& pr) noexcept {
  const int64_t iv = static_cast<int64_t>(std::llround(val));
  const bool neg = (iv < 0);
  const uint64_t av = neg ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
  uint32_t r = barrett_mod_u64(av, pr.p, pr.mu);
  if (neg && r != 0) r = pr.p - r;
  const int64_t c = (r > pr.half_p) ? (static_cast<int64_t>(r) - static_cast<int64_t>(pr.p))
                                    : static_cast<int64_t>(r);
  return static_cast<double>(c);
}

// Multi-prime 23-bit CRT engine with exact Barrett modular reduction and
// precomputed Lagrange (mpn_addmul_1) signed reconstruction in (-M/2, M/2].
class CrtContext {
 public:
  // Construct CRT basis with product M > 2^{required_bits} using 23-bit primes.
  // For Gram/GEMM sum over `num_rows` products of `int_bits`-bit integers:
  //   required_bits = 2 * int_bits + ceil_log2(max(1, num_rows)) + 2.
  explicit CrtContext(long required_bits);
  // Basis whose primes keep FP64 accumulation exact over up to `max_rows` centered products:
  //   max_rows * ((p - 1)/2)^2 + (p - 1)/2 <= 2^53.
  // Larger max_rows means slightly smaller primes (more of them) but fewer modular reductions.
  CrtContext(long required_bits, size_t max_rows);
  ~CrtContext();

  CrtContext(const CrtContext&) = delete;
  CrtContext& operator=(const CrtContext&) = delete;
  CrtContext(CrtContext&& o) noexcept;
  CrtContext& operator=(CrtContext&& o) noexcept;

  size_t num_primes() const noexcept { return primes_.size(); }
  size_t max_rows() const noexcept { return max_rows_; }
  size_t num_limbs() const noexcept { return L_M_; }
  long modulus_bits() const noexcept { return modulus_bits_; }
  const CrtPrime& prime(size_t ell) const noexcept { return primes_[ell]; }
  const std::vector<CrtPrime>& primes() const noexcept { return primes_; }

  mpz_srcptr modulus() const noexcept { return M_; }
  mpz_srcptr half_modulus() const noexcept { return half_M_; }

  // Compute required modulus bit budget for inner product of length `num_rows`
  // with scaled integer entries satisfying |m| < 2^{int_bits}.
  static long required_bits_for_dot(long int_bits, size_t num_rows);

  // Extract centered residues of exact integer `z` into out[ell * stride] for ell = 0..K-1.
  void extract_residues_mpz(mpz_srcptr z, double* out, size_t stride) const noexcept;

  // Quantize `x` as m = round(x * 2^{shift_bits}), check |m| < 2^{max_int_bits},
  // and write centered double residues into out[ell * stride] for ell = 0..K-1.
  // Returns false on overflow (|m| >= 2^{max_int_bits}); true otherwise.
  bool quantize_and_extract(mpfr_srcptr x, int64_t shift_bits, long max_int_bits, double* out,
                            size_t stride, CrtScratch& scratch) const noexcept;

  // Reconstruct signed integer in (-M/2, M/2] from centered/unreduced double residues
  // `res[ell * stride]` (ell = 0..K-1) into `scratch.z`.
  void reconstruct_mpz(const double* res, size_t stride, CrtScratch& scratch) const noexcept;

  // Reconstruct signed integer and convert to MPFR scaled by 2^{out_exp_shift}.
  void reconstruct_mpfr(const double* res, size_t stride, int64_t out_exp_shift, mpfr_ptr out,
                        CrtScratch& scratch) const noexcept;

 private:
  std::vector<CrtPrime> primes_;
  // pow32_[j * K + ell] = 2^{32 j} mod p_ell, for j < pow32_terms_ (half-limb table for
  // vectorizable residue extraction: sum_j h_j * pow32 < 2^61 for up to 64 half-limbs).
  std::vector<uint32_t> pow32_;
  size_t pow32_terms_ = 0;
  std::vector<mp_limb_t> M_limbs_;
  mpz_t M_;
  mpz_t half_M_;
  size_t L_M_ = 0;
  long modulus_bits_ = 0;
  size_t max_rows_ = kCrtTileRows;
  bool valid_ = false;
};

// Direct CRT-BLAS matrix primitives (exposed for unit tests & recursive Cholesky):
// Row-normalized CRT-BLAS C = A * B^T (A: m x k, B: n x k -> C: m x n).
void crt_gemm_ABT(const BigMat& A, const BigMat& B, BigMat& C_out, long work_prec,
                  int num_threads = 1);

// Row-normalized CRT-BLAS C = A * A^T (A: m x k -> symmetric C: m x m).
void crt_syrk_AAT(const BigMat& A, BigMat& C_out, long work_prec, int num_threads = 1);

// Recursive equilibrated CRT-BLAS Cholesky Q = L L^T with configurable base size b0.
// Equilibrates (exact power-of-2 diagonal scaling) at every recursion level.
// Sets cond_est_out to (max_i Lhat_ii / min_i Lhat_ii)^2 on the top-level equilibrated matrix.
bool crt_cholesky_recursive(const BigMat& Q, BigMat& L_out, double& cond_est_out, long work_prec,
                            int num_threads = 1, size_t base_size = 64);

// Diagnostic stats for CpuCrtBackend (overflow/precision redo monitoring).
struct CrtBackendStats {
  uint64_t assemble_calls = 0;
  uint64_t assemble_redos = 0;
  // Last Schur assembly: rows per FP64 accumulation group actually used (after any VRAM cap)
  // and number of CRT primes in the selected basis.
  uint64_t last_group_rows = 0;
  uint64_t last_num_primes = 0;
};

// Query stats from a LinearAlgebraBackend if it is CpuCrtBackend or CudaBackend.
class LinearAlgebraBackend;
bool get_crt_backend_stats(const LinearAlgebraBackend& backend, CrtBackendStats& stats_out);
// Test hook: override predicted column exponents on CpuCrtBackend or CudaBackend to force a redo.
bool set_crt_backend_pred_exps(LinearAlgebraBackend& backend, const std::vector<int64_t>& exps);

#ifdef SDP0_HAVE_CUDA
bool get_cuda_backend_stats(const LinearAlgebraBackend& backend, CrtBackendStats& stats_out);
bool set_cuda_backend_pred_exps(LinearAlgebraBackend& backend, const std::vector<int64_t>& exps);
bool cuda_cholesky_recursive(const BigMat& Q, BigMat& L_out, double& cond_est_out, long work_prec,
                             int device_id = 0, size_t base_size = 64);
#endif

}  // namespace sdp0
