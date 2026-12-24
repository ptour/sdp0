#include "sdp0/packed.hpp"

#include <gmp.h>

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace sdp0 {

static_assert(GMP_NUMB_BITS == 64, "PackedMatrix assumes 64-bit GMP limbs");

void PackedMatrix::set_from_mpfr(size_t r, size_t c, mpfr_srcptr x) {
  uint64_t* ep = entry_ptr(r, c);
  if (mpfr_zero_p(x)) {
    std::memset(ep, 0, stride_words_ * sizeof(uint64_t));
    return;
  }
  if (mpfr_nan_p(x) || mpfr_inf_p(x)) {
    throw std::runtime_error("PackedMatrix::set_from_mpfr: cannot pack NaN or Inf");
  }

  const int32_t sgn = (mpfr_sgn(x) < 0) ? -1 : 1;
  const mpfr_exp_t ex_raw = mpfr_get_exp(x);
  if (ex_raw < std::numeric_limits<int32_t>::min() ||
      ex_raw > std::numeric_limits<int32_t>::max()) {
    throw std::runtime_error("PackedMatrix::set_from_mpfr: exponent out of int32 range");
  }
  const int32_t ex = static_cast<int32_t>(ex_raw);
  set_entry_meta(ep, ex, sgn);

  // If x has exact precision prec_bits_ (common case), read MPFR's internal mantissa directly;
  // otherwise round into a temporary mpfr_t of precision prec_bits_.
  mpfr_srcptr src = x;
  mpfr_t tmp;
  bool used_tmp = false;
  if (mpfr_get_prec(x) != static_cast<mpfr_prec_t>(prec_bits_)) {
    mpfr_init2(tmp, prec_bits_);
    mpfr_set(tmp, x, MPFR_RNDN);
    src = tmp;
    used_tmp = true;
    // Update exponent in case rounding carried to next power of 2!
    set_entry_meta(ep, static_cast<int32_t>(mpfr_get_exp(tmp)), sgn);
  }

  // MPFR stores limbs LSB-first in src->_mpfr_d[0..L-1] where src->_mpfr_d[L-1] is MSB
  // (and has bit 63 set). Store MSB-first into ep[1..L].
  const mp_limb_t* src_limbs = src->_mpfr_d;
  for (size_t i = 0; i < num_limbs_; ++i) {
    ep[1 + i] = static_cast<uint64_t>(src_limbs[num_limbs_ - 1 - i]);
  }

  if (used_tmp) mpfr_clear(tmp);
}

void PackedMatrix::get_mpfr(size_t r, size_t c, mpfr_ptr dst, long work_prec) const noexcept {
  const uint64_t* ep = entry_ptr(r, c);
  const int32_t sgn = entry_sign(ep);
  if (sgn == 0) {
    mpfr_set_zero(dst, 0);
    return;
  }

  const long dst_prec = (work_prec > 0) ? work_prec : static_cast<long>(mpfr_get_prec(dst));
  const size_t use_limbs =
      std::min(num_limbs_, static_cast<size_t>((dst_prec + 63) / 64));

  // Reverse top `use_limbs` MSB-first words into stack LSB-first buffer (zero heap allocs!).
  mp_limb_t stack_buf[64];  // supports up to 4096 bits on stack
  std::vector<mp_limb_t> heap_buf;
  mp_limb_t* limbs = stack_buf;
  if (use_limbs > 64) {
    heap_buf.resize(use_limbs);
    limbs = heap_buf.data();
  }
  for (size_t i = 0; i < use_limbs; ++i) {
    limbs[use_limbs - 1 - i] = static_cast<mp_limb_t>(ep[1 + i]);
  }

  // Build stack MPFR view of exact precision (use_limbs * 64) and assign to dst.
  mpfr_t view;
  const mpfr_prec_t view_prec = static_cast<mpfr_prec_t>(use_limbs * 64);
  mpfr_custom_init_set(view, (sgn > 0) ? MPFR_REGULAR_KIND : -MPFR_REGULAR_KIND,
                       static_cast<mpfr_exp_t>(entry_exp(ep)), view_prec, limbs);
  mpfr_set(dst, view, MPFR_RNDN);
}

PackedMatrix PackedMatrix::from_bigmat(const BigMat& mat, long prec_bits) {
  const long p = (prec_bits > 0) ? prec_bits : mat.prec;
  PackedMatrix pm(mat.rows, mat.cols, p);
  for (size_t r = 0; r < mat.rows; ++r) {
    for (size_t c = 0; c < mat.cols; ++c) {
      pm.set_from_mpfr(r, c, mat(r, c).raw());
    }
  }
  return pm;
}

void PackedMatrix::row_dot(size_t r, const BigVec& x, mpfr_ptr out, long work_prec) const noexcept {
  mpfr_set_zero(out, 0);
  const size_t use_limbs =
      std::min(num_limbs_, static_cast<size_t>((work_prec + 63) / 64));
  const mpfr_prec_t view_prec = static_cast<mpfr_prec_t>(use_limbs * 64);

  mp_limb_t stack_buf[64];
  std::vector<mp_limb_t> heap_buf;
  mp_limb_t* limbs = stack_buf;
  if (use_limbs > 64) {
    heap_buf.resize(use_limbs);
    limbs = heap_buf.data();
  }

  const uint64_t* ep = words_.data() + r * cols_ * stride_words_;
  mpfr_t view;
  for (size_t c = 0; c < cols_; ++c, ep += stride_words_) {
    const int32_t sgn = entry_sign(ep);
    if (sgn == 0 || x[c].is_zero()) continue;
    for (size_t i = 0; i < use_limbs; ++i) {
      limbs[use_limbs - 1 - i] = static_cast<mp_limb_t>(ep[1 + i]);
    }
    mpfr_custom_init_set(view, (sgn > 0) ? MPFR_REGULAR_KIND : -MPFR_REGULAR_KIND,
                         static_cast<mpfr_exp_t>(entry_exp(ep)), view_prec, limbs);
    mpfr_fma(out, view, x[c].raw(), out, MPFR_RNDN);
  }
}

void PackedMatrix::row_axpy(size_t r, mpfr_srcptr alpha, BigVec& out,
                            long work_prec) const noexcept {
  if (mpfr_zero_p(alpha)) return;
  const size_t use_limbs =
      std::min(num_limbs_, static_cast<size_t>((work_prec + 63) / 64));
  const mpfr_prec_t view_prec = static_cast<mpfr_prec_t>(use_limbs * 64);

  mp_limb_t stack_buf[64];
  std::vector<mp_limb_t> heap_buf;
  mp_limb_t* limbs = stack_buf;
  if (use_limbs > 64) {
    heap_buf.resize(use_limbs);
    limbs = heap_buf.data();
  }

  const uint64_t* ep = words_.data() + r * cols_ * stride_words_;
  mpfr_t view;
  for (size_t c = 0; c < cols_; ++c, ep += stride_words_) {
    const int32_t sgn = entry_sign(ep);
    if (sgn == 0) continue;
    for (size_t i = 0; i < use_limbs; ++i) {
      limbs[use_limbs - 1 - i] = static_cast<mp_limb_t>(ep[1 + i]);
    }
    mpfr_custom_init_set(view, (sgn > 0) ? MPFR_REGULAR_KIND : -MPFR_REGULAR_KIND,
                         static_cast<mpfr_exp_t>(entry_exp(ep)), view_prec, limbs);
    mpfr_fma(out[c].raw(), view, alpha, out[c].raw(), MPFR_RNDN);
  }
}

ExponentSpreadStats measure_row_exponent_spread(const PackedMatrix& mat) {
  ExponentSpreadStats st;
  st.global_min_exp = std::numeric_limits<int64_t>::max();
  st.global_max_exp = std::numeric_limits<int64_t>::min();
  std::vector<int64_t> spreads;
  spreads.reserve(mat.rows());

  for (size_t r = 0; r < mat.rows(); ++r) {
    int64_t rmin = std::numeric_limits<int64_t>::max();
    int64_t rmax = std::numeric_limits<int64_t>::min();
    for (size_t c = 0; c < mat.cols(); ++c) {
      if (mat.is_zero(r, c)) continue;
      const int64_t ex = static_cast<int64_t>(mat.get_exp(r, c));
      if (ex < rmin) rmin = ex;
      if (ex > rmax) rmax = ex;
      if (ex < st.global_min_exp) st.global_min_exp = ex;
      if (ex > st.global_max_exp) st.global_max_exp = ex;
    }
    if (rmin <= rmax) {
      const int64_t sp = rmax - rmin;
      spreads.push_back(sp);
      if (sp > st.max_row_spread_bits) st.max_row_spread_bits = sp;
    }
  }
  st.nonzero_rows = spreads.size();
  if (!spreads.empty()) {
    std::sort(spreads.begin(), spreads.end());
    st.median_row_spread_bits = static_cast<double>(spreads[spreads.size() / 2]);
  } else {
    st.global_min_exp = 0;
    st.global_max_exp = 0;
  }
  return st;
}

}  // namespace sdp0
