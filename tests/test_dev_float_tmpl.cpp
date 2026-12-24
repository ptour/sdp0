// Bit-exactness guard for the compile-time-capacity DevFloatT<CAP> arithmetic in
// src/backend_cuda/dev_float.cuh: every operation with CAP == L must match the frozen
// pre-templating implementation (tests/dev_float_ref.inc, fixed 34-limb DevFloat) bit for bit.
#include "../src/backend_cuda/dev_float.cuh"
#include "dev_float_ref.inc"

#include <cstdio>
#include <cstring>
#include <random>

using namespace sdp0;
namespace T = sdp0::cuda_detail;
namespace R = sdp0::cuda_detail_ref;

namespace {

std::mt19937_64 rng(77);

template <int CAP>
void make_pair(T::DevFloatT<CAP>& a, R::DevFloat& r, int L, int base_exp) {
  const int kind = static_cast<int>(rng() % 10);
  if (kind == 0) {
    a.sign = 0; a.exp = 0; r.sign = 0; r.exp = 0;
    for (int i = 0; i < CAP; ++i) a.d[i] = 0;
    for (int i = 0; i < R::kDevMaxLimbs; ++i) r.d[i] = 0;
    return;
  }
  a.sign = (rng() & 1) ? 1 : -1;
  a.exp = base_exp + static_cast<int>(rng() % 5) - 2;
  for (int i = 0; i < L; ++i) {
    uint64_t w = rng();
    if (kind == 1) w = ~0ULL;
    if (kind == 2) w = (i == 0) ? (1ULL << 63) : 0ULL;
    if (kind == 3 && (rng() % 2)) w = 0;
    a.d[i] = w;
  }
  a.d[0] |= (1ULL << 63);
  r.sign = a.sign; r.exp = a.exp;
  for (int i = 0; i < R::kDevMaxLimbs; ++i) r.d[i] = (i < L) ? a.d[i] : 0ULL;
}

template <int CAP>
bool same(const T::DevFloatT<CAP>& a, const R::DevFloat& r, int L) {
  if (a.sign != r.sign) return false;
  if (a.sign == 0) return true;
  if (a.exp != r.exp) return false;
  for (int i = 0; i < L; ++i)
    if (a.d[i] != r.d[i]) return false;
  return true;
}

template <int CAP>
long run(int iters) {
  constexpr int L = CAP;
  long fails = 0;
  for (int it = 0; it < iters; ++it) {
    T::DevFloatT<CAP> a, b;
    R::DevFloat ra, rb;
    const int e0 = static_cast<int>(rng() % 200) - 100;
    make_pair(a, ra, L, e0);
    // Near-equal magnitudes and opposite signs exercise cancellation.
    if (rng() % 3 == 0) {
      b = a; rb = ra;
      b.d[L - 1] ^= (rng() & 0xFF);
      rb.d[L - 1] = b.d[L - 1];
      if (rng() & 1) { b.sign = -b.sign; rb.sign = -rb.sign; }
      if (b.sign == 0) { b.sign = 1; rb.sign = 1; }
    } else {
      const int e1 = (rng() % 4 == 0) ? e0 + static_cast<int>(rng() % 300) - 150 : e0;
      make_pair(b, rb, L, e1);
    }
    const bool neg = rng() & 1;
    if (!same(T::df_add_sub(a, b, neg, L), R::df_add_sub(ra, rb, neg, L), L)) ++fails;
    if (!same(T::df_mul(a, b, L, L), R::df_mul(ra, rb, L, L), L)) ++fails;
    // load/store round trips (AoS and SoA) with a shorter stored limb count
    uint64_t buf[1 + CAP];
    T::df_store_aos(a, buf, L);
    T::DevFloatT<CAP> la;
    R::DevFloat lr;
    const int stored = 1 + static_cast<int>(rng() % L);
    T::df_load_aos(buf, stored, la, L);
    R::df_load_aos(buf, stored, lr, L);
    if (!same(la, lr, L)) ++fails;
    // CRT quantization
    uint32_t p[3] = {8388593u, 8388587u, 8388581u}, hp[3];
    uint64_t mu[3];
    uint32_t pow[3 * T::kDevPow32Terms];
    for (int e = 0; e < 3; ++e) {
      hp[e] = (p[e] - 1) / 2;
      mu[e] = (~0ULL) / p[e];
      uint64_t v = 1, t = (1ULL << 32) % p[e];
      for (int j = 0; j < T::kDevPow32Terms; ++j) { pow[j * 3 + e] = static_cast<uint32_t>(v); v = v * t % p[e]; }
    }
    double o1[3], o2[3];
    const int mib = 64 * L + 36;
    const int64_t shift = static_cast<int64_t>(rng() % (mib + 4)) - 2 - a.exp;
    const bool k1 = T::df_quantize_and_extract_crt(a, L, shift, mib, p, hp, mu, pow, 3, o1, 1);
    const bool k2 = R::df_quantize_and_extract_crt(ra, L, shift, mib, p, hp, mu, pow, 3, o2, 1);
    if (k1 != k2 || (k1 && std::memcmp(o1, o2, sizeof o1) != 0)) ++fails;
  }
  std::printf("CAP=%d iters=%d fails=%ld\n", CAP, iters, fails);
  return fails;
}

}  // namespace

int main() {
  long f = run<9>(20000) + run<13>(20000) + run<17>(20000) + run<21>(10000) + run<34>(5000);
  std::printf("%s\n", f ? "FAIL" : "PASS");
  return f ? 1 : 0;
}
