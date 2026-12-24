#include "sdp0/parallel.hpp"
#include "sdp0/problem.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdp0 {

const char* compression_mode_name(CompressionMode mode) noexcept {
  switch (mode) {
    case CompressionMode::Tol:
      return "tol";
    case CompressionMode::Strict:
      return "strict";
    case CompressionMode::None:
      return "none";
  }
  return "tol";
}

CompressionMode parse_compression_mode(const std::string& s) {
  if (s == "tol") return CompressionMode::Tol;
  if (s == "strict") return CompressionMode::Strict;
  if (s == "none") return CompressionMode::None;
  if (s == "exact") {
    throw std::runtime_error(
        "invalid --compressMode 'exact' (reserved for proved proportionality; use 'strict' for "
        "finite 2^{-(prec-16)} tolerance, 'tol', or 'none')");
  }
  throw std::runtime_error("invalid --compressMode '" + s +
                           "' (expected 'tol', 'strict', or 'none')");
}

int compress_psd_block(PsdBlock& blk, size_t N, long prec, double& rel_res_out,
                       CompressionMode mode) {
  rel_res_out = 0.0;
  if (mode == CompressionMode::None || blk.is_compressed || blk.num_rows <= 1 || N == 0) return 0;

  const size_t p_size = blk.num_rows;
  BigFloat tol_bf(prec), min_tol(prec), floor_factor(prec), dot(prec), lam(prec), diff(prec),
      abs_diff(prec), abs_q(prec), bound(prec), res2(prec), rel(prec), total_res2(prec),
      frob2(prec), prod(prec);
  mpfr_set_ui_2exp(min_tol.raw(), 1, -(prec - 16), MPFR_RNDN);

  // Determine compression tolerance independently for each block:
  // never depends on global file metadata, block ordering, or streaming batch boundaries.
  // - CompressionMode::Tol: blocks with > 6 inferred decimal digits use 1e-(digits - 3) tolerance
  //   + 1e-digits floor; blocks with <= 6 digits use strict 2^{-(prec - 16)} with zero floor.
  // - CompressionMode::Strict: always uses strict 2^{-(prec - 16)} with zero floor.
  const long digits =
      (mode == CompressionMode::Tol && blk.inferred_digits > 6) ? blk.inferred_digits : 0;
  if (digits > 6) {
    std::string tol_str = "1e-" + std::to_string(digits - 3);
    tol_bf.set_str(tol_str);
    if (mpfr_cmp(tol_bf.raw(), min_tol.raw()) < 0) mpfr_set(tol_bf.raw(), min_tol.raw(), MPFR_RNDN);
    std::string floor_str = "1e-" + std::to_string(digits);
    floor_factor.set_str(floor_str);
  } else {
    mpfr_set(tol_bf.raw(), min_tol.raw(), MPFR_RNDN);
    floor_factor.set_zero();
  }
  BigFloat tol2(prec);
  mpfr_mul(tol2.raw(), tol_bf.raw(), tol_bf.raw(), MPFR_RNDN);

  // Unpack block rows into local workspace and compute squared L2 norms + row floors.
  BigMat B_raw(p_size, N, prec);
  std::vector<BigFloat> row_norm2(p_size, BigFloat(prec));
  std::vector<BigFloat> row_floor(p_size, BigFloat(prec));
  frob2.set_zero();
  std::vector<size_t> nz_rows;
  nz_rows.reserve(p_size);
  for (size_t p = 0; p < p_size; ++p) {
    row_norm2[p].set_zero();
    BigFloat row_max(prec);
    row_max.set_zero();
    for (size_t a = 0; a < N; ++a) {
      blk.B_packed.get_mpfr(p, a, B_raw(p, a).raw(), prec);
      mpfr_fma(row_norm2[p].raw(), B_raw(p, a).raw(), B_raw(p, a).raw(), row_norm2[p].raw(),
               MPFR_RNDN);
      mpfr_abs(abs_q.raw(), B_raw(p, a).raw(), MPFR_RNDN);
      if (mpfr_cmp(abs_q.raw(), row_max.raw()) > 0) mpfr_set(row_max.raw(), abs_q.raw(), MPFR_RNDN);
    }
    mpfr_mul(row_floor[p].raw(), floor_factor.raw(), row_max.raw(), MPFR_RNDN);
    mpfr_add(frob2.raw(), frob2.raw(), row_norm2[p].raw(), MPFR_RNDN);
    if (!row_norm2[p].is_zero()) nz_rows.push_back(p);
  }
  if (frob2.is_zero()) return 0;

  // Sort non-zero rows by descending norm so the largest-norm row is always the representative.
  std::sort(nz_rows.begin(), nz_rows.end(), [&](size_t a, size_t b) {
    return mpfr_cmp(row_norm2[a].raw(), row_norm2[b].raw()) > 0;
  });

  std::vector<size_t> reps;
  std::vector<int> row_rep(p_size, -1);
  std::vector<BigFloat> row_lam(p_size, BigFloat(prec));
  total_res2.set_zero();

  for (size_t q : nz_rows) {
    int matched = -1;
    BigFloat best_lam(prec), best_res2(prec);
    for (size_t ridx = 0; ridx < reps.size(); ++ridx) {
      const size_t rp = reps[ridx];
      dot.set_zero();
      for (size_t a = 0; a < N; ++a) {
        mpfr_fma(dot.raw(), B_raw(q, a).raw(), B_raw(rp, a).raw(), dot.raw(), MPFR_RNDN);
      }
      mpfr_div(lam.raw(), dot.raw(), row_norm2[rp].raw(), MPFR_RNDN);

      bool entry_ok = true;
      res2.set_zero();
      for (size_t a = 0; a < N; ++a) {
        const bool q_zero = B_raw(q, a).is_zero();
        const bool rp_zero = B_raw(rp, a).is_zero();
        if (q_zero && rp_zero) continue;

        if (q_zero) {
          mpfr_mul(prod.raw(), lam.raw(), B_raw(rp, a).raw(), MPFR_RNDN);
          mpfr_abs(abs_diff.raw(), prod.raw(), MPFR_RNDN);
          if (mpfr_cmp(abs_diff.raw(), row_floor[q].raw()) > 0) {
            entry_ok = false;
            break;
          }
          mpfr_fma(res2.raw(), prod.raw(), prod.raw(), res2.raw(), MPFR_RNDN);
        } else if (rp_zero) {
          mpfr_abs(abs_q.raw(), B_raw(q, a).raw(), MPFR_RNDN);
          if (mpfr_cmp(abs_q.raw(), row_floor[q].raw()) > 0) {
            entry_ok = false;
            break;
          }
          mpfr_fma(res2.raw(), B_raw(q, a).raw(), B_raw(q, a).raw(), res2.raw(), MPFR_RNDN);
        } else {
          mpfr_mul(prod.raw(), lam.raw(), B_raw(rp, a).raw(), MPFR_RNDN);
          mpfr_sub(diff.raw(), B_raw(q, a).raw(), prod.raw(), MPFR_RNDN);
          mpfr_abs(abs_diff.raw(), diff.raw(), MPFR_RNDN);
          mpfr_abs(abs_q.raw(), B_raw(q, a).raw(), MPFR_RNDN);
          mpfr_mul(bound.raw(), tol_bf.raw(), abs_q.raw(), MPFR_RNDN);
          if (mpfr_cmp(abs_diff.raw(), bound.raw()) > 0) {
            entry_ok = false;
            break;
          }
          mpfr_fma(res2.raw(), diff.raw(), diff.raw(), res2.raw(), MPFR_RNDN);
        }
      }
      if (!entry_ok) continue;

      mpfr_mul(prod.raw(), tol2.raw(), row_norm2[q].raw(), MPFR_RNDN);
      if (mpfr_cmp(res2.raw(), prod.raw()) <= 0) {
        matched = static_cast<int>(ridx);
        mpfr_set(best_lam.raw(), lam.raw(), MPFR_RNDN);
        mpfr_set(best_res2.raw(), res2.raw(), MPFR_RNDN);
        break;
      }
    }
    if (matched >= 0) {
      row_rep[q] = matched;
      mpfr_set(row_lam[q].raw(), best_lam.raw(), MPFR_RNDN);
      mpfr_add(total_res2.raw(), total_res2.raw(), best_res2.raw(), MPFR_RNDN);
    } else {
      row_rep[q] = static_cast<int>(reps.size());
      row_lam[q].set_si(1);
      reps.push_back(q);
    }
  }

  const size_t r_size = reps.size();
  if (r_size == 0 || r_size >= p_size) return 0;

  mpfr_div(rel.raw(), total_res2.raw(), frob2.raw(), MPFR_RNDN);
  mpfr_sqrt(rel.raw(), rel.raw(), MPFR_RNDN);
  rel_res_out = rel.to_double();
  if (mpfr_cmp(rel.raw(), tol_bf.raw()) > 0) {
    return -1;
  }

  blk.E_rep.resize(p_size);
  blk.E_lambda.resize(p_size, prec);
  for (size_t q = 0; q < p_size; ++q) {
    blk.E_rep[q] = static_cast<int32_t>(row_rep[q]);
    if (row_rep[q] >= 0) {
      mpfr_set(blk.E_lambda[q].raw(), row_lam[q].raw(), MPFR_RNDN);
    } else {
      blk.E_lambda[q].set_zero();
    }
  }

  PackedMatrix B_tilde(r_size, N, prec);
  const size_t row_words = N * blk.B_packed.stride_words();
  for (size_t ridx = 0; ridx < r_size; ++ridx) {
    const uint64_t* src_row = blk.B_packed.entry_ptr(reps[ridx], 0);
    uint64_t* dst_row = B_tilde.entry_ptr(ridx, 0);
    std::memcpy(dst_row, src_row, row_words * sizeof(uint64_t));
  }

  blk.B_packed = std::move(B_tilde);
  blk.compressed_rows = r_size;
  blk.is_compressed = true;
  return 1;
}

CompressionStats compress_sdp_problem(SdpProblem& sdp, int num_threads, CompressionMode mode) {
  sdp.ensure_packed();
  CompressionStats stats;
  stats.blocks_total = sdp.psd_blocks.size();
  stats.rows_before = sdp.primal_dim;

  const size_t N = sdp.num_vars;
  const long prec = sdp.prec_bits;
  const size_t num_psd = sdp.psd_blocks.size();
  if (mode == CompressionMode::None || num_psd == 0 || N == 0) {
    stats.rows_after = sdp.primal_dim;
    sdp.compressed_dim = sdp.primal_dim;
    return stats;
  }

  std::vector<int> blk_status(num_psd, 0);
  std::vector<double> blk_res(num_psd, 0.0);

  parallel_for_dynamic(num_psd, num_threads, [&](int, size_t j) {
    blk_status[j] = compress_psd_block(sdp.psd_blocks[j], N, prec, blk_res[j], mode);
  });

  size_t cdim = sdp.lp_c.size();
  for (size_t j = 0; j < num_psd; ++j) {
    cdim += sdp.psd_blocks[j].compressed_rows;
    if (blk_status[j] == 1) {
      ++stats.blocks_compressed;
      if (blk_res[j] > stats.max_rel_residual) stats.max_rel_residual = blk_res[j];
    } else if (blk_status[j] == -1) {
      ++stats.blocks_fallback;
    }
  }
  sdp.compressed_dim = cdim;
  stats.rows_after = cdim;
  return stats;
}

void uncompress_sdp_problem(SdpProblem& sdp) {
  sdp.ensure_packed();
  const size_t N = sdp.num_vars;
  const long prec = sdp.prec_bits;
  BigFloat acc(prec), val(prec);

  for (auto& blk : sdp.psd_blocks) {
    if (!blk.is_compressed) continue;
    const size_t p_size = blk.num_rows;
    PackedMatrix B_full(p_size, N, prec);
    for (size_t q = 0; q < p_size; ++q) {
      const int32_t rep = blk.E_rep[q];
      if (rep < 0 || blk.E_lambda[q].is_zero()) continue;
      const size_t r = static_cast<size_t>(rep);
      for (size_t a = 0; a < N; ++a) {
        blk.B_packed.get_mpfr(r, a, val.raw(), prec);
        mpfr_mul(acc.raw(), blk.E_lambda[q].raw(), val.raw(), MPFR_RNDN);
        B_full.set_from_mpfr(q, a, acc.raw());
      }
    }
    blk.B_packed = std::move(B_full);
    std::vector<int32_t>().swap(blk.E_rep);
    std::vector<BigFloat>().swap(blk.E_lambda.data);
    blk.compressed_rows = p_size;
    blk.is_compressed = false;
  }
  sdp.compressed_dim = sdp.primal_dim;
}

}  // namespace sdp0
