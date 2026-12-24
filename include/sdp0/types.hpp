#pragma once

#include <mpfr.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdp0 {

// Lightweight wall-clock timer (seconds).
inline double wall_seconds() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Default precision helper: returns digits needed to print `prec_bits` losslessly
// (at least ceil(prec * log10(2)) + 5).
inline long decimal_digits_for_bits(long prec_bits) {
  return static_cast<long>(std::ceil(static_cast<double>(prec_bits) * 0.3010299956639812)) + 5;
}

// RAII wrapper around mpfr_t with explicit precision.
class BigFloat {
 public:
  explicit BigFloat(long prec = 512) {
    mpfr_init2(v_, prec);
    mpfr_set_zero(v_, 0);
  }
  BigFloat(const BigFloat& o) {
    mpfr_init2(v_, mpfr_get_prec(o.v_));
    mpfr_set(v_, o.v_, MPFR_RNDN);
  }
  BigFloat(BigFloat&& o) noexcept {
    v_[0] = o.v_[0];
    o.v_[0]._mpfr_d = nullptr;
  }
  BigFloat& operator=(const BigFloat& o) {
    if (this != &o) {
      if (!v_[0]._mpfr_d) {
        mpfr_init2(v_, mpfr_get_prec(o.v_));
      } else if (mpfr_get_prec(v_) != mpfr_get_prec(o.v_)) {
        mpfr_set_prec(v_, mpfr_get_prec(o.v_));
      }
      mpfr_set(v_, o.v_, MPFR_RNDN);
    }
    return *this;
  }
  BigFloat& operator=(BigFloat&& o) noexcept {
    if (this != &o) {
      if (v_[0]._mpfr_d) mpfr_clear(v_);
      v_[0] = o.v_[0];
      o.v_[0]._mpfr_d = nullptr;
    }
    return *this;
  }
  ~BigFloat() {
    if (v_[0]._mpfr_d) mpfr_clear(v_);
  }

  mpfr_ptr raw() { return v_; }
  mpfr_srcptr raw() const { return v_; }
  long prec() const { return static_cast<long>(mpfr_get_prec(v_)); }

  void set_prec_zero(long prec) {
    if (mpfr_get_prec(v_) != static_cast<mpfr_prec_t>(prec)) mpfr_set_prec(v_, prec);
    mpfr_set_zero(v_, 0);
  }
  void set_d(double x) { mpfr_set_d(v_, x, MPFR_RNDN); }
  void set_si(long x) { mpfr_set_si(v_, x, MPFR_RNDN); }
  void set_zero() { mpfr_set_zero(v_, 0); }

  void set_str(const char* s) {
    if (mpfr_set_str(v_, s, 10, MPFR_RNDN) != 0) {
      throw std::runtime_error(std::string("BigFloat: invalid decimal string: ") + s);
    }
  }
  void set_str(const std::string& s) { set_str(s.c_str()); }

  double to_double() const { return mpfr_get_d(v_, MPFR_RNDN); }
  bool is_zero() const { return mpfr_zero_p(v_) != 0; }
  bool is_nan() const { return mpfr_nan_p(v_) != 0; }
  bool is_inf() const { return mpfr_inf_p(v_) != 0; }
  int sgn() const { return mpfr_sgn(v_); }

  // Print in scientific/general decimal format with `digits` significant figures.
  std::string to_string(long digits = -1) const {
    if (digits <= 0) digits = decimal_digits_for_bits(prec());
    char* buf = nullptr;
    mpfr_asprintf(&buf, "%.*Rg", static_cast<int>(digits), v_);
    std::string out(buf ? buf : "0");
    if (buf) mpfr_free_str(buf);
    return out;
  }

 private:
  mpfr_t v_;
};

// Contiguous vector of BigFloat at uniform precision.
struct BigVec {
  long prec = 512;
  std::vector<BigFloat> data;

  BigVec() = default;
  BigVec(size_t n, long prec_bits) : prec(prec_bits), data(n, BigFloat(prec_bits)) {}

  size_t size() const { return data.size(); }
  bool empty() const { return data.empty(); }
  void resize(size_t n, long prec_bits) {
    prec = prec_bits;
    data.assign(n, BigFloat(prec_bits));
  }
  void set_zero() {
    for (auto& x : data) x.set_zero();
  }
  BigFloat& operator[](size_t i) { return data[i]; }
  const BigFloat& operator[](size_t i) const { return data[i]; }
};

// Row-major dense matrix of BigFloat at uniform precision.
struct BigMat {
  size_t rows = 0;
  size_t cols = 0;
  long prec = 512;
  std::vector<BigFloat> data;

  BigMat() = default;
  BigMat(size_t r, size_t c, long prec_bits)
      : rows(r), cols(c), prec(prec_bits), data(r * c, BigFloat(prec_bits)) {}

  void resize(size_t r, size_t c, long prec_bits) {
    rows = r;
    cols = c;
    prec = prec_bits;
    data.assign(r * c, BigFloat(prec_bits));
  }
  void set_zero() {
    for (auto& x : data) x.set_zero();
  }
  BigFloat& operator()(size_t r, size_t c) { return data[r * cols + c]; }
  const BigFloat& operator()(size_t r, size_t c) const { return data[r * cols + c]; }
};

// Column-major upper-triangular index matching SDPB 3.1.0 pmp2sdp:
//   for s = 0..m-1, for r = 0..s: idx = s*(s+1)/2 + r.
inline size_t sdpb_tri_index(size_t r, size_t s) {
  if (r > s) std::swap(r, s);
  return s * (s + 1) / 2 + r;
}

inline size_t sdpb_tri_size(size_t m) { return m * (m + 1) / 2; }

}  // namespace sdp0
