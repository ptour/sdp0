#include "sdp0/crt.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace sdp0 {
namespace {

bool is_prime_u32(uint32_t n) {
  if (n < 2) return false;
  if ((n & 1U) == 0) return n == 2;
  for (uint32_t d = 3; d * d <= n; d += 2) {
    if (n % d == 0) return false;
  }
  return true;
}

// Generate `count` largest primes (< 2^23) satisfying the exactness bound:
//   max_rows * ((p - 1)/2)^2 + (p - 1)/2 <= 2^53.
// For max_rows = kCrtTileRows this is the original 23-bit prime list.
std::vector<uint32_t> generate_23bit_primes(size_t count, size_t max_rows) {
  std::vector<uint32_t> ps;
  ps.reserve(count);
  constexpr uint64_t kExactLimit = (1ULL << 53);
  // Largest odd candidate that can satisfy the bound (skip the hopeless range above it).
  uint64_t half_max = static_cast<uint64_t>(std::sqrt(static_cast<double>(kExactLimit) /
                                                      static_cast<double>(max_rows))) + 2;
  uint64_t start = std::min<uint64_t>((1ULL << 23) - 1, 2 * half_max + 1);
  if ((start & 1ULL) == 0) --start;
  for (uint32_t cand = static_cast<uint32_t>(start); cand > 3 && ps.size() < count; cand -= 2) {
    if (!is_prime_u32(cand)) continue;
    const uint64_t half = (cand - 1) / 2;
    const unsigned __int128 worst =
        static_cast<unsigned __int128>(max_rows) * half * half + half;
    if (worst > kExactLimit) continue;
    ps.push_back(cand);
  }
  if (ps.size() < count) {
    throw std::runtime_error("CrtContext: exhausted 23-bit primes");
  }
  return ps;
}

uint32_t mod_inverse_u32(uint32_t a, uint32_t p) {
  int64_t t = 0, newt = 1;
  int64_t r = static_cast<int64_t>(p), newr = static_cast<int64_t>(a % p);
  while (newr != 0) {
    const int64_t q = r / newr;
    const int64_t tmp_t = t - q * newt;
    t = newt;
    newt = tmp_t;
    const int64_t tmp_r = r - q * newr;
    r = newr;
    newr = tmp_r;
  }
  if (r != 1) throw std::runtime_error("CrtContext: modular inverse does not exist");
  if (t < 0) t += static_cast<int64_t>(p);
  return static_cast<uint32_t>(t);
}

}  // namespace

CrtScratch::CrtScratch(long mpfr_prec) {
  mpfr_init2(scaled, std::max<long>(64, mpfr_prec));
  mpz_init(z);
}

CrtScratch::~CrtScratch() {
  mpfr_clear(scaled);
  mpz_clear(z);
}

void CrtScratch::ensure_prec(long mpfr_prec) {
  if (mpfr_get_prec(scaled) < static_cast<mpfr_prec_t>(mpfr_prec)) {
    mpfr_set_prec(scaled, mpfr_prec);
  }
}

void CrtScratch::ensure_limbs(size_t L_M) {
  if (acc.size() < L_M + 2) acc.resize(L_M + 2, 0);
  if (rem.size() < L_M + 1) rem.resize(L_M + 1, 0);
}

long CrtContext::required_bits_for_dot(long int_bits, size_t num_rows) {
  long log2_rows = 0;
  size_t r = (num_rows > 1) ? (num_rows - 1) : 0;
  while (r > 0) {
    ++log2_rows;
    r >>= 1;
  }
  // Need M/2 > num_rows * 2^{2 * int_bits} => log2(M) >= 2*int_bits + ceil(log2(num_rows)) + 2.
  return 2 * int_bits + log2_rows + 2;
}

CrtContext::CrtContext(long required_bits) : CrtContext(required_bits, kCrtTileRows) {}

CrtContext::CrtContext(long required_bits, size_t max_rows) : max_rows_(max_rows) {
  mpz_init_set_ui(M_, 1);
  mpz_init(half_M_);
  valid_ = true;

  mpz_t m_ell;
  mpz_init(m_ell);
  try {
    if (required_bits < 20) required_bits = 20;
    // Estimate prime count (each 23-bit prime contributes ~22.999 bits).
    if (max_rows_ == 0) max_rows_ = 1;
    // Primes below 2^23 satisfying the exactness bound for max_rows_ (fewer bits for larger
    // max_rows_; estimate with the worst case 20 bits per prime).
    std::vector<uint32_t> pool =
        generate_23bit_primes(static_cast<size_t>((required_bits + 19) / 20) + 8, max_rows_);

    std::vector<uint32_t> chosen;
    for (uint32_t p : pool) {
      mpz_mul_ui(M_, M_, p);
      chosen.push_back(p);
      if (static_cast<long>(mpz_sizeinbase(M_, 2)) >= required_bits + 1) break;
    }
    if (static_cast<long>(mpz_sizeinbase(M_, 2)) < required_bits + 1) {
      throw std::runtime_error("CrtContext: failed to reach required modulus bits");
    }

    mpz_tdiv_q_2exp(half_M_, M_, 1);
    modulus_bits_ = static_cast<long>(mpz_sizeinbase(M_, 2));
    L_M_ = mpz_size(M_);
    M_limbs_.assign(L_M_, 0);
    std::memcpy(M_limbs_.data(), mpz_limbs_read(M_), L_M_ * sizeof(mp_limb_t));

    primes_.resize(chosen.size());
    for (size_t ell = 0; ell < chosen.size(); ++ell) {
      const uint32_t p = chosen[ell];
      CrtPrime& pr = primes_[ell];
      pr.p = p;
      pr.half_p = (p - 1) / 2;
      pr.mu = (~0ULL) / static_cast<uint64_t>(p);
      // Compute 2^{GMP_NUMB_BITS} mod p (supports 64-bit GMP limbs).
      static_assert(GMP_NUMB_BITS == 64, "SDP0 CRT assumes 64-bit GMP limbs");
      pr.base_mod_p = static_cast<uint64_t>((static_cast<__uint128_t>(1) << 64) % p);

      mpz_divexact_ui(m_ell, M_, p);
      const uint32_t m_ell_mod_p = static_cast<uint32_t>(mpz_fdiv_ui(m_ell, p));
      pr.w = mod_inverse_u32(m_ell_mod_p, p);

      pr.M_ell.assign(L_M_, 0);
      const size_t sz = mpz_size(m_ell);
      std::memcpy(pr.M_ell.data(), mpz_limbs_read(m_ell), sz * sizeof(mp_limb_t));
    }
    // Half-limb power table for fast residue extraction (exact integer arithmetic).
    const size_t K = primes_.size();
    pow32_terms_ = 2 * (L_M_ + 4);
    pow32_.assign(pow32_terms_ * K, 0);
    for (size_t ell = 0; ell < K; ++ell) {
      const uint64_t p = primes_[ell].p;
      uint64_t v = 1 % p;
      const uint64_t two32 = (1ULL << 32) % p;
      for (size_t j = 0; j < pow32_terms_; ++j) {
        pow32_[j * K + ell] = static_cast<uint32_t>(v);
        v = (v * two32) % p;
      }
    }
  } catch (...) {
    mpz_clear(m_ell);
    mpz_clear(M_);
    mpz_clear(half_M_);
    valid_ = false;
    throw;
  }
  mpz_clear(m_ell);
}

CrtContext::~CrtContext() {
  if (valid_) {
    mpz_clear(M_);
    mpz_clear(half_M_);
  }
}

CrtContext::CrtContext(CrtContext&& o) noexcept
    : primes_(std::move(o.primes_)),
      pow32_(std::move(o.pow32_)),
      pow32_terms_(o.pow32_terms_),
      M_limbs_(std::move(o.M_limbs_)),
      L_M_(o.L_M_),
      modulus_bits_(o.modulus_bits_),
      max_rows_(o.max_rows_),
      valid_(o.valid_) {
  if (o.valid_) {
    M_[0] = o.M_[0];
    half_M_[0] = o.half_M_[0];
    o.valid_ = false;
  }
}

CrtContext& CrtContext::operator=(CrtContext&& o) noexcept {
  if (this != &o) {
    if (valid_) {
      mpz_clear(M_);
      mpz_clear(half_M_);
    }
    primes_ = std::move(o.primes_);
    pow32_ = std::move(o.pow32_);
    pow32_terms_ = o.pow32_terms_;
    M_limbs_ = std::move(o.M_limbs_);
    L_M_ = o.L_M_;
    modulus_bits_ = o.modulus_bits_;
    max_rows_ = o.max_rows_;
    valid_ = o.valid_;
    if (o.valid_) {
      M_[0] = o.M_[0];
      half_M_[0] = o.half_M_[0];
      o.valid_ = false;
    }
  }
  return *this;
}

void CrtContext::extract_residues_mpz(mpz_srcptr z, double* out, size_t stride) const noexcept {
  const size_t K = primes_.size();
  const int sgn = mpz_sgn(z);
  if (sgn == 0) {
    for (size_t ell = 0; ell < K; ++ell) out[ell * stride] = 0.0;
    return;
  }
  const bool neg = (sgn < 0);
  const mp_limb_t* limbs = mpz_limbs_read(z);
  const size_t nlimbs = mpz_size(z);
  const size_t nh = 2 * nlimbs;

  // Each term h_j * (2^{32 j} mod p) < 2^32 * 2^23 = 2^55, so up to 256 terms fit in uint64
  // without overflow; flush (reduce) every kFlush terms for arbitrary lengths.
  constexpr size_t kFlush = 256;
  constexpr size_t kMaxK = 512;
  if (nh <= pow32_terms_ && K <= kMaxK) {
    uint64_t acc[kMaxK];
    for (size_t ell = 0; ell < K; ++ell) acc[ell] = 0;
    for (size_t j = 0; j < nh; ++j) {
      const uint64_t limb = static_cast<uint64_t>(limbs[j >> 1]);
      const uint64_t h = (j & 1) ? (limb >> 32) : (limb & 0xFFFFFFFFULL);
      if (h == 0) continue;
      const uint32_t* tab = pow32_.data() + j * K;
      for (size_t ell = 0; ell < K; ++ell) acc[ell] += h * static_cast<uint64_t>(tab[ell]);
      if (((j + 1) % kFlush) == 0) {
        for (size_t ell = 0; ell < K; ++ell)
          acc[ell] = barrett_mod_u64(acc[ell], primes_[ell].p, primes_[ell].mu);
      }
    }
    for (size_t ell = 0; ell < K; ++ell) {
      const CrtPrime& pr = primes_[ell];
      uint64_t rem = barrett_mod_u64(acc[ell], pr.p, pr.mu);
      if (neg && rem != 0) rem = pr.p - rem;
      const int64_t c = (rem > pr.half_p) ? (static_cast<int64_t>(rem) - static_cast<int64_t>(pr.p))
                                          : static_cast<int64_t>(rem);
      out[ell * stride] = static_cast<double>(c);
    }
    return;
  }

  for (size_t ell = 0; ell < K; ++ell) {
    const CrtPrime& pr = primes_[ell];
    uint64_t rem = 0;
    for (size_t i = nlimbs; i-- > 0;) {
      const uint32_t lr = barrett_mod_u64(static_cast<uint64_t>(limbs[i]), pr.p, pr.mu);
      rem = barrett_mod_u64(rem * pr.base_mod_p + static_cast<uint64_t>(lr), pr.p, pr.mu);
    }
    if (neg && rem != 0) rem = pr.p - rem;
    const int64_t c = (rem > pr.half_p) ? (static_cast<int64_t>(rem) - static_cast<int64_t>(pr.p))
                                        : static_cast<int64_t>(rem);
    out[ell * stride] = static_cast<double>(c);
  }
}

bool CrtContext::quantize_and_extract(mpfr_srcptr x, int64_t shift_bits, long max_int_bits,
                                      double* out, size_t stride,
                                      CrtScratch& scratch) const noexcept {
  const size_t K = primes_.size();
  if (mpfr_zero_p(x)) {
    for (size_t ell = 0; ell < K; ++ell) out[ell * stride] = 0.0;
    return true;
  }
  if (mpfr_nan_p(x) || mpfr_inf_p(x)) return false;

  const int64_t ex = static_cast<int64_t>(mpfr_get_exp(x));
  // |x| in [2^{ex-1}, 2^ex) => |x * 2^{shift_bits}| in [2^{ex+shift-1}, 2^{ex+shift}).
  const int64_t top_bit = ex + shift_bits;
  if (top_bit <= -1) {
    // Strictly < 0.5 -> rounds to 0.
    for (size_t ell = 0; ell < K; ++ell) out[ell * stride] = 0.0;
    return true;
  }
  if (top_bit > max_int_bits + 1) {
    // Definitely overflows 2^{max_int_bits}.
    return false;
  }

  scratch.ensure_prec(static_cast<long>(mpfr_get_prec(x)));
  mpfr_mul_2si(scratch.scaled, x, static_cast<long>(shift_bits), MPFR_RNDN);
  mpfr_get_z(scratch.z, scratch.scaled, MPFR_RNDN);

  if (mpz_sgn(scratch.z) != 0 &&
      static_cast<long>(mpz_sizeinbase(scratch.z, 2)) > max_int_bits) {
    return false;
  }

  extract_residues_mpz(scratch.z, out, stride);
  return true;
}

void CrtContext::reconstruct_mpz(const double* res, size_t stride,
                                 CrtScratch& scratch) const noexcept {
  const size_t K = primes_.size();
  const size_t L = L_M_;
  scratch.ensure_limbs(L);

  mp_limb_t* acc = scratch.acc.data();
  std::memset(acc, 0, (L + 2) * sizeof(mp_limb_t));

  for (size_t ell = 0; ell < K; ++ell) {
    const CrtPrime& pr = primes_[ell];
    const int64_t iv = static_cast<int64_t>(std::llround(res[ell * stride]));
    const bool neg = (iv < 0);
    const uint64_t av = neg ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
    uint32_t r = barrett_mod_u64(av, pr.p, pr.mu);
    if (neg && r != 0) r = pr.p - r;
    const uint32_t u = barrett_mod_u64(static_cast<uint64_t>(r) * pr.w, pr.p, pr.mu);
    if (u != 0) {
      const mp_limb_t carry = mpn_addmul_1(acc, pr.M_ell.data(), L, static_cast<mp_limb_t>(u));
      // Propagate carry into acc[L] (and acc[L+1] if ever needed, though acc[L] < K < 2^16).
      const mp_limb_t old = acc[L];
      acc[L] = old + carry;
      if (acc[L] < old) acc[L + 1] += 1;
    }
  }

  size_t n_acc = L + 2;
  while (n_acc > 0 && acc[n_acc - 1] == 0) --n_acc;

  if (n_acc == 0) {
    mpz_set_ui(scratch.z, 0);
    return;
  }

  mp_limb_t* dst = mpz_limbs_write(scratch.z, L);
  if (n_acc >= L) {
    mpn_tdiv_qr(scratch.quot, scratch.rem.data(), 0, acc, n_acc, M_limbs_.data(), L);
    std::memcpy(dst, scratch.rem.data(), L * sizeof(mp_limb_t));
    mpz_limbs_finish(scratch.z, static_cast<mp_size_t>(L));
  } else {
    std::memcpy(dst, acc, n_acc * sizeof(mp_limb_t));
    mpz_limbs_finish(scratch.z, static_cast<mp_size_t>(n_acc));
  }

  if (mpz_cmp(scratch.z, half_M_) > 0) {
    mpz_sub(scratch.z, scratch.z, M_);
  }
}

void CrtContext::reconstruct_mpfr(const double* res, size_t stride, int64_t out_exp_shift,
                                  mpfr_ptr out, CrtScratch& scratch) const noexcept {
  reconstruct_mpz(res, stride, scratch);
  mpfr_set_z(out, scratch.z, MPFR_RNDN);
  if (!mpfr_zero_p(out) && out_exp_shift != 0) {
    mpfr_mul_2si(out, out, static_cast<long>(out_exp_shift), MPFR_RNDN);
  }
}

}  // namespace sdp0
