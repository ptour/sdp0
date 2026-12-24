#pragma once

#include "sdp0/packed.hpp"
#include "sdp0/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace sdp0 {

// Raw degree-0 block from pmp.json before normalization elimination.
struct PmpBlockRaw {
  size_t dim = 0;  // matrix dimension m_j
  long inferred_digits = 0;  // max significant decimal digits of non-trivial entries (0 if exact)
  BigFloat prefactor_const;  // positive degree-0 prefactor constant chi_j (default 1)
  // Row-major m_j x m_j symmetric matrix; each entry is a vector of length (N+1)
  // giving the degree-0 coefficients for z_0..z_N (already multiplied by prefactor.constant).
  // We store only upper-triangular entries in SDPB order (s = 0..m-1, r = 0..s),
  // flattened as [p * (N+1) + a], where p = s*(s+1)/2 + r.
  std::vector<BigFloat> entries;
};

// Raw degree-0 PMP parsed from JSON.
struct PmpInput {
  long prec_bits = 512;
  size_t num_vars_raw = 0;  // N + 1
  long inferred_digits = 0;
  BigVec objective;         // length N + 1
  BigVec normalization;     // length N + 1
  std::vector<PmpBlockRaw> blocks;
};

// A single m x m (m >= 2) PSD block in exact SDPB degree-0 coordinates:
//   Tr(A_p Y_j) + (B_j y)_p = c_{j,p},  where p = 0..p_j-1 in SDPB upper-tri order
//   (s = 0..m-1, r = 0..s) and A_{(r,s)} = (e_r e_s^T + e_s e_r^T) / 2.
// With compression, B_j = E_j * B~_j where E_j is p_j x r_j and B~_j (r_j x N)
// is stored in contiguous MSB-first fixed-limb PackedMatrix B_packed.
struct PsdBlock {
  size_t orig_block_index = 0;
  size_t dim = 0;              // m_j >= 2
  size_t num_rows = 0;         // p_j = m_j * (m_j + 1) / 2
  size_t compressed_rows = 0;  // r_j <= p_j (equals num_rows when !is_compressed)
  bool is_compressed = false;
  long inferred_digits = 0;
  BigFloat prefactor_const;    // positive prefactor constant chi_j from pmp.json (default 1)
  BigVec c;                    // length p_j
  // Sparse 1-nnz-per-row expansion E_j (p_j x r_j), populated only when is_compressed == true:
  // row q is either all-zero (E_rep[q] < 0) or E_lambda[q] * row(E_rep[q]) of B_packed.
  std::vector<int32_t> E_rep;  // length p_j (or empty when !is_compressed); -1 or [0, r_j)
  BigVec E_lambda;             // length p_j (or empty when !is_compressed)
  PackedMatrix B_packed;       // r_j x N contiguous MSB-first packed matrix B~_j
  BigMat B;                    // optional unpacked buffer (empty after packing)
};

// Compression diagnostics logged after tolerance-based proportional-row compression.
struct CompressionStats {
  size_t blocks_total = 0;
  size_t blocks_compressed = 0;
  size_t blocks_fallback = 0;
  size_t rows_before = 0;       // P
  size_t rows_after = 0;        // P~
  double max_rel_residual = 0.0;
};

// Degree-0 SDP in exact SDPB coordinates after normalization elimination,
// partitioned into native batched 1x1 LP rows and general m>=2 PSD blocks.
struct SdpProblem {
  long prec_bits = 512;
  size_t num_vars = 0;         // N (free dual variables y_0..y_{N-1})
  size_t pivot_index = 0;      // eliminated coordinate index in z (N for n = e_N)
  size_t total_blocks = 0;     // total original blocks (LP + PSD)
  size_t primal_dim = 0;       // P = lp_c.size() + sum_j psd_blocks[j].num_rows
  size_t compressed_dim = 0;   // P~ = lp_c.size() + sum_j psd_blocks[j].compressed_rows
  size_t total_mat_dim = 0;    // sum_j m_j = lp_c.size() + sum_j psd_blocks[j].dim
  long inferred_digits = 0;

  BigFloat obj_constant;       // b_0
  BigVec b;                    // dual objective vector (length N)

  // Native batched 1x1 LP rows: Y_k + (B_lp y)_k = c_lp[k], X_k, Y_k > 0.
  std::vector<size_t> lp_orig_block_indices;
  BigVec lp_prefactor_const;   // length P_lp (positive prefactor constant chi_k, default 1)
  BigVec lp_c;                 // length P_lp
  PackedMatrix lp_B_packed;    // P_lp x N contiguous MSB-first packed limbs
  BigMat lp_B;                 // optional unpacked buffer (empty after packing)

  // General m_j >= 2 PSD blocks.
  std::vector<PsdBlock> psd_blocks;

  // Returns true if all non-empty LP and PSD matrices are already packed into PackedMatrix form.
  bool is_packed() const noexcept;

  // Ensure lp_B_packed and all psd_blocks[j].B_packed are populated from legacy BigMat if needed.
  void ensure_packed();
};

// Eliminate `normalization . z = 1` using largest-magnitude pivot k (strict `>` tie-break
// matching SDPB 3.1.0), and partition blocks into native batched 1x1 LP rows and m >= 2 PSD blocks
// stored in contiguous MSB-first PackedMatrix form.
SdpProblem build_sdp_from_pmp(const PmpInput& pmp);

// Block-row compression mode:
//   Tol    - block-local inferred decimal tolerance 10^{-(digits-3)} + 10^{-digits} floor
//            (falls back to 2^{-(prec-16)} with zero floor for <=6 inferred digits).
//   Strict - finite working-precision tolerance 2^{-(prec-16)} with zero floor on all blocks.
//            ("exact" is reserved for proved proportionality.)
//   None   - compression disabled.
enum class CompressionMode {
  Tol,
  Strict,
  None,
};

const char* compression_mode_name(CompressionMode mode) noexcept;
CompressionMode parse_compression_mode(const std::string& s);

// Compress a single PSD block in place (B_j = E_j B~_j) using a strictly block-local
// deterministic tolerance policy (independent of block order or streaming batch boundaries).
// Returns: 1 = compressed, 0 = unchanged (already full rank / trivial), -1 = fallback (res > tol).
int compress_psd_block(PsdBlock& blk, size_t N, long prec, double& rel_res_out,
                       CompressionMode mode = CompressionMode::Tol);

// Tolerance-based general-ratio block compression B_j = E_j B~_j.
// Picks largest-norm row as representative, estimates lambda by least squares, verifies residual
// ||B_j - E_j B~_j||_F / ||B_j||_F <= tol, and falls back to E_j = I if exceeded.
// Tolerance-based compression can change the SDP. Certify bounds against the original input.
CompressionStats compress_sdp_problem(SdpProblem& sdp, int num_threads = 1,
                                      CompressionMode mode = CompressionMode::Tol);

// Expand any compressed blocks B_j = E_j B~_j back to uncompressed form (honoring --noCompress
// when loading an already-compressed .sdp0 binary file). Note: this reconstructs
// the compressed E_j B~_j approximation and cannot recover discarded raw pmp.json residuals.
void uncompress_sdp_problem(SdpProblem& sdp);

}  // namespace sdp0
