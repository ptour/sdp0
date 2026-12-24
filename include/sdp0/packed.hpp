#pragma once

#include "sdp0/types.hpp"

#include <mpfr.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace sdp0 {

// Contiguous per-entry-exponent MSB-first fixed-limb matrix.
// Eliminates per-entry mpfr_t heap pointers while preserving full relative precision
// across arbitrary within-row dynamic ranges (1e16 .. 1e300+).
//
// Entry layout (uniform stride = (1 + L) uint64_t words = 8 + 8*L bytes):
//   word 0: low 32 bits  = int32_t exp (MPFR binary exponent; |x| in [2^{exp-1}, 2^exp))
//           high 32 bits = int32_t sign (0 = zero, +1 = positive, -1 = negative)
//   word 1..L: uint64_t limbs[0..L-1] stored MOST-SIGNIFICANT-LIMB FIRST
//              (limbs[0] has bit 63 set for all non-zero entries).
//
// Memory per entry: 72 B at 512b (L=8), 104 B at 768b (L=12), 136 B at 1024b (L=16).
// Storing limbs MSB-first allows any lower-precision pass (e.g. opt-in --adaptivePrecision)
// to read a contiguous prefix of L_work <= L limbs without unpacking the full entry.
class PackedMatrix {
 public:
  PackedMatrix() = default;
  PackedMatrix(size_t rows, size_t cols, long prec_bits) { resize(rows, cols, prec_bits); }

  void resize(size_t rows, size_t cols, long prec_bits) {
    rows_ = rows;
    cols_ = cols;
    prec_bits_ = std::max<long>(64, prec_bits);
    num_limbs_ = static_cast<size_t>((prec_bits_ + 63) / 64);
    stride_words_ = 1 + num_limbs_;
    words_.assign(rows_ * cols_ * stride_words_, 0ULL);
  }

  void clear() {
    rows_ = cols_ = 0;
    words_.clear();
  }

  size_t rows() const noexcept { return rows_; }
  size_t cols() const noexcept { return cols_; }
  long prec_bits() const noexcept { return prec_bits_; }
  size_t num_limbs() const noexcept { return num_limbs_; }
  size_t stride_words() const noexcept { return stride_words_; }
  size_t entry_bytes() const noexcept { return stride_words_ * sizeof(uint64_t); }
  size_t total_bytes() const noexcept { return words_.size() * sizeof(uint64_t); }
  bool empty() const noexcept { return rows_ == 0 || cols_ == 0; }

  uint64_t* raw_words() noexcept { return words_.data(); }
  const uint64_t* raw_words() const noexcept { return words_.data(); }
  size_t num_words() const noexcept { return words_.size(); }

  const uint64_t* entry_ptr(size_t r, size_t c) const noexcept {
    return words_.data() + (r * cols_ + c) * stride_words_;
  }
  uint64_t* entry_ptr(size_t r, size_t c) noexcept {
    return words_.data() + (r * cols_ + c) * stride_words_;
  }

  static inline int32_t entry_exp(const uint64_t* ep) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(ep[0] & 0xFFFFFFFFULL));
  }
  static inline int32_t entry_sign(const uint64_t* ep) noexcept {
    return static_cast<int32_t>(static_cast<uint32_t>(ep[0] >> 32));
  }
  static inline void set_entry_meta(uint64_t* ep, int32_t exp, int32_t sign) noexcept {
    ep[0] = static_cast<uint64_t>(static_cast<uint32_t>(exp)) |
            (static_cast<uint64_t>(static_cast<uint32_t>(sign)) << 32);
  }

  bool is_zero(size_t r, size_t c) const noexcept { return entry_sign(entry_ptr(r, c)) == 0; }
  int32_t get_exp(size_t r, size_t c) const noexcept { return entry_exp(entry_ptr(r, c)); }

  // Pack a single MPFR value into entry (r, c) (exact MSB-first normalized limbs).
  void set_from_mpfr(size_t r, size_t c, mpfr_srcptr x);

  // Unpack entry (r, c) into `dst` (using only the top ceil(work_prec/64) MSB limbs).
  // Thread-safe, zero heap allocations.
  void get_mpfr(size_t r, size_t c, mpfr_ptr dst, long work_prec = -1) const noexcept;

  // Pack an entire BigMat into a PackedMatrix.
  static PackedMatrix from_bigmat(const BigMat& mat, long prec_bits = -1);

  // Compute dot product of row `r` with vector `x` (length cols) at `work_prec` bits,
  // streaming directly over contiguous packed limbs with zero per-entry heap allocations.
  void row_dot(size_t r, const BigVec& x, mpfr_ptr out, long work_prec) const noexcept;

  // Accumulate out[0..cols-1] += alpha * row[r] at `work_prec` bits.
  void row_axpy(size_t r, mpfr_srcptr alpha, BigVec& out, long work_prec) const noexcept;

 private:
  size_t rows_ = 0;
  size_t cols_ = 0;
  long prec_bits_ = 512;
  size_t num_limbs_ = 8;
  size_t stride_words_ = 9;
  std::vector<uint64_t> words_;
};

// Diagnostics for within-row exponent spread of packed matrices.
struct ExponentSpreadStats {
  int64_t max_row_spread_bits = 0;
  double median_row_spread_bits = 0.0;
  int64_t global_min_exp = 0;
  int64_t global_max_exp = 0;
  size_t nonzero_rows = 0;
};

ExponentSpreadStats measure_row_exponent_spread(const PackedMatrix& mat);

}  // namespace sdp0
