#include "sdp0/problem.hpp"

#include <stdexcept>

namespace sdp0 {

bool SdpProblem::is_packed() const noexcept {
  if (!lp_B.data.empty() && lp_B_packed.empty()) return false;
  for (const auto& blk : psd_blocks) {
    if (!blk.B.data.empty() && blk.B_packed.empty()) return false;
    if (blk.num_rows > 0 && blk.compressed_rows == 0) return false;
  }
  return true;
}

void SdpProblem::ensure_packed() {
  if (lp_B_packed.empty() && !lp_B.data.empty()) {
    lp_B_packed = PackedMatrix::from_bigmat(lp_B, prec_bits);
    std::vector<BigFloat>().swap(lp_B.data);
    lp_B.rows = lp_B.cols = 0;
  }
  size_t cdim = lp_c.size();
  for (auto& blk : psd_blocks) {
    if (blk.compressed_rows == 0) blk.compressed_rows = blk.num_rows;
    if (blk.B_packed.empty() && !blk.B.data.empty()) {
      blk.B_packed = PackedMatrix::from_bigmat(blk.B, prec_bits);
      std::vector<BigFloat>().swap(blk.B.data);
      blk.B.rows = blk.B.cols = 0;
    }
    cdim += blk.compressed_rows;
  }
  compressed_dim = cdim;
}

SdpProblem build_sdp_from_pmp(const PmpInput& pmp) {
  const long prec = pmp.prec_bits;
  const size_t nv = pmp.num_vars_raw;
  if (nv < 2) throw std::runtime_error("PMP must have at least 2 raw variables");
  const size_t N = nv - 1;

  // Largest-magnitude pivot in normalization vector n.
  // Ties break toward the FIRST index (matching SDPB 3.1.0 pmp2sdp).
  size_t pivot = 0;
  BigFloat max_abs(prec), cur_abs(prec);
  max_abs.set_zero();
  for (size_t a = 0; a < nv; ++a) {
    mpfr_abs(cur_abs.raw(), pmp.normalization[a].raw(), MPFR_RNDN);
    if (mpfr_cmp(cur_abs.raw(), max_abs.raw()) > 0) {
      mpfr_set(max_abs.raw(), cur_abs.raw(), MPFR_RNDN);
      pivot = a;
    }
  }
  if (max_abs.is_zero()) {
    throw std::runtime_error("PMP normalization vector is identically zero");
  }

  // Free variable indices in exact ascending positional order (for n = e_N: 0, 1, ..., N-1).
  std::vector<size_t> free_idx;
  free_idx.reserve(N);
  for (size_t a = 0; a < nv; ++a) {
    if (a != pivot) free_idx.push_back(a);
  }

  // Precompute inv_nk = 1 / n[pivot] and ratio[i] = n[free_idx[i]] / n[pivot].
  BigFloat inv_nk(prec);
  mpfr_ui_div(inv_nk.raw(), 1, pmp.normalization[pivot].raw(), MPFR_RNDN);

  BigVec ratio(N, prec);
  bool is_unit_pivot = true;
  for (size_t i = 0; i < N; ++i) {
    mpfr_mul(ratio[i].raw(), pmp.normalization[free_idx[i]].raw(), inv_nk.raw(), MPFR_RNDN);
    if (!ratio[i].is_zero()) is_unit_pivot = false;
  }
  const bool trivial_norm = is_unit_pivot && (mpfr_cmp_si(inv_nk.raw(), 1) == 0);

  SdpProblem sdp;
  sdp.prec_bits = prec;
  sdp.num_vars = N;
  sdp.pivot_index = pivot;
  sdp.total_blocks = pmp.blocks.size();
  sdp.inferred_digits = pmp.inferred_digits;
  sdp.obj_constant.set_prec_zero(prec);
  sdp.b.resize(N, prec);

  // Objective: b_0 = obj[pivot] / n[pivot], b[i] = obj[free_idx[i]] - obj[pivot] * ratio[i].
  BigFloat tmp(prec);
  mpfr_mul(sdp.obj_constant.raw(), pmp.objective[pivot].raw(), inv_nk.raw(), MPFR_RNDN);
  for (size_t i = 0; i < N; ++i) {
    if (trivial_norm) {
      mpfr_set(sdp.b[i].raw(), pmp.objective[free_idx[i]].raw(), MPFR_RNDN);
    } else {
      mpfr_mul(tmp.raw(), pmp.objective[pivot].raw(), ratio[i].raw(), MPFR_RNDN);
      mpfr_sub(sdp.b[i].raw(), pmp.objective[free_idx[i]].raw(), tmp.raw(), MPFR_RNDN);
    }
  }

  // Count LP rows vs PSD blocks.
  size_t num_lp = 0;
  size_t num_psd = 0;
  for (const auto& blk : pmp.blocks) {
    if (blk.dim == 1) {
      ++num_lp;
    } else {
      ++num_psd;
    }
  }

  sdp.lp_orig_block_indices.reserve(num_lp);
  sdp.lp_prefactor_const.resize(num_lp, prec);
  sdp.lp_c.resize(num_lp, prec);
  sdp.lp_B_packed.resize(num_lp, N, prec);
  sdp.psd_blocks.reserve(num_psd);

  BigFloat val_buf(prec);
  size_t lp_row = 0;
  for (size_t j = 0; j < pmp.blocks.size(); ++j) {
    const auto& blk = pmp.blocks[j];
    const size_t p_size = sdpb_tri_size(blk.dim);
    sdp.primal_dim += p_size;
    sdp.compressed_dim += p_size;
    sdp.total_mat_dim += blk.dim;

    if (blk.dim == 1) {
      sdp.lp_orig_block_indices.push_back(j);
      if (!blk.prefactor_const.is_zero()) {
        mpfr_set(sdp.lp_prefactor_const[lp_row].raw(), blk.prefactor_const.raw(), MPFR_RNDN);
      } else {
        sdp.lp_prefactor_const[lp_row].set_si(1);
      }
      const BigFloat& m_k = blk.entries[pivot];
      if (trivial_norm) {
        mpfr_set(sdp.lp_c[lp_row].raw(), m_k.raw(), MPFR_RNDN);
        for (size_t i = 0; i < N; ++i) {
          mpfr_neg(val_buf.raw(), blk.entries[free_idx[i]].raw(), MPFR_RNDN);
          sdp.lp_B_packed.set_from_mpfr(lp_row, i, val_buf.raw());
        }
      } else {
        mpfr_mul(sdp.lp_c[lp_row].raw(), m_k.raw(), inv_nk.raw(), MPFR_RNDN);
        for (size_t i = 0; i < N; ++i) {
          mpfr_mul(tmp.raw(), m_k.raw(), ratio[i].raw(), MPFR_RNDN);
          mpfr_sub(val_buf.raw(), tmp.raw(), blk.entries[free_idx[i]].raw(), MPFR_RNDN);
          sdp.lp_B_packed.set_from_mpfr(lp_row, i, val_buf.raw());
        }
      }
      ++lp_row;
    } else {
      PsdBlock pb;
      pb.orig_block_index = j;
      pb.dim = blk.dim;
      pb.num_rows = p_size;
      pb.compressed_rows = p_size;
      pb.is_compressed = false;
      pb.inferred_digits = blk.inferred_digits;
      pb.prefactor_const.set_prec_zero(prec);
      if (!blk.prefactor_const.is_zero()) {
        mpfr_set(pb.prefactor_const.raw(), blk.prefactor_const.raw(), MPFR_RNDN);
      } else {
        pb.prefactor_const.set_si(1);
      }
      pb.c.resize(p_size, prec);
      pb.B_packed.resize(p_size, N, prec);
      for (size_t p = 0; p < p_size; ++p) {
        const size_t base = p * nv;
        const BigFloat& m_k = blk.entries[base + pivot];
        if (trivial_norm) {
          mpfr_set(pb.c[p].raw(), m_k.raw(), MPFR_RNDN);
          for (size_t i = 0; i < N; ++i) {
            mpfr_neg(val_buf.raw(), blk.entries[base + free_idx[i]].raw(), MPFR_RNDN);
            pb.B_packed.set_from_mpfr(p, i, val_buf.raw());
          }
        } else {
          mpfr_mul(pb.c[p].raw(), m_k.raw(), inv_nk.raw(), MPFR_RNDN);
          for (size_t i = 0; i < N; ++i) {
            mpfr_mul(tmp.raw(), m_k.raw(), ratio[i].raw(), MPFR_RNDN);
            mpfr_sub(val_buf.raw(), tmp.raw(), blk.entries[base + free_idx[i]].raw(), MPFR_RNDN);
            pb.B_packed.set_from_mpfr(p, i, val_buf.raw());
          }
        }
      }
      sdp.psd_blocks.push_back(std::move(pb));
    }
  }

  return sdp;
}

}  // namespace sdp0
