// Host-side exactness test for the device CRT residue extraction in dev_float.cuh
// (compiled for the host; the same SDP0_HD code runs on the GPU).
// Reference: exact integer m = round_RNE(v * 2^shift) via MPFR/GMP, then mpz_fdiv_ui per prime.
#include "../src/backend_cuda/dev_float.cuh"
#include "sdp0/crt.hpp"

#include <gmp.h>
#include <mpfr.h>

#include <algorithm>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using namespace sdp0;
using namespace sdp0::cuda_detail;

int main() {
  std::mt19937_64 rng(2026);
  long fails = 0, checked = 0, overflows = 0;
  for (long prec : {512L, 768L, 1024L, 2048L}) {
    const int L = static_cast<int>((prec + 63) / 64);
    const long max_int_bits = prec + 32 + 4;
    const long req = CrtContext::required_bits_for_dot(max_int_bits, 200000);
    CrtContext crt(req);
    const int K = static_cast<int>(crt.num_primes());
    std::vector<uint32_t> p(K), hp(K), pow(static_cast<size_t>(kDevPow32Terms) * K);
    std::vector<uint64_t> mu(K);
    for (int e = 0; e < K; ++e) {
      p[e] = crt.prime(e).p;
      hp[e] = crt.prime(e).half_p;
      mu[e] = crt.prime(e).mu;
      uint64_t v = 1, t32 = (1ULL << 32) % p[e];
      for (int j = 0; j < kDevPow32Terms; ++j) {
        pow[static_cast<size_t>(j) * K + e] = static_cast<uint32_t>(v);
        v = (v * t32) % p[e];
      }
    }
    mpfr_t x;
    mpfr_init2(x, 64 * L);
    mpz_t z;
    mpz_init(z);
    std::vector<double> out(K), ref(K);
    for (int it = 0; it < 4000; ++it) {
      DevFloat v;
      v.sign = (rng() & 1) ? 1 : -1;
      // Mix of dense and sparse limb patterns, including all-ones (carry) cases.
      const int pattern = static_cast<int>(rng() % 4);
      for (int i = 0; i < L; ++i) {
        uint64_t w = rng();
        if (pattern == 1) w = ~0ULL;
        if (pattern == 2 && (rng() % 3 == 0)) w = 0;
        v.d[i] = w;
      }
      v.d[0] |= (1ULL << 63);
      v.exp = static_cast<int32_t>(static_cast<int64_t>(rng() % 400) - 200);
      // shift so that E = exp + shift lands in [-3, max_int_bits + 2]
      const int64_t E = static_cast<int64_t>(rng() % (max_int_bits + 6)) - 3;
      const int64_t shift = E - v.exp;
      std::fill(out.begin(), out.end(), std::numeric_limits<double>::quiet_NaN());
      const bool ok = df_quantize_and_extract_crt(v, L, shift, static_cast<int>(max_int_bits), p.data(),
                                                  hp.data(), mu.data(), pow.data(), K, out.data(), 1);
      // Reference
      mpz_set_ui(z, 0);
      for (int i = 0; i < L; ++i) {
        mpz_mul_2exp(z, z, 64);
        mpz_add_ui(z, z, 0);  // keep form
        mpz_t limb;
        mpz_init(limb);
        mpz_import(limb, 1, 1, sizeof(uint64_t), 0, 0, &v.d[i]);
        mpz_add(z, z, limb);
        mpz_clear(limb);
      }
      mpfr_set_z(x, z, MPFR_RNDN);  // exact: 64L bits
      mpfr_mul_2si(x, x, static_cast<long>(v.exp) - 64L * L + static_cast<long>(shift), MPFR_RNDN);
      if (v.sign < 0) mpfr_neg(x, x, MPFR_RNDN);
      mpfr_get_z(z, x, MPFR_RNDN);
      const bool ref_ok = (mpz_sgn(z) == 0) || (static_cast<long>(mpz_sizeinbase(z, 2)) <= max_int_bits);
      ++checked;
      if (ok != ref_ok) {
        ++fails;
        if (fails < 10) std::printf("overflow mismatch prec=%ld E=%lld\n", prec, (long long)E);
        continue;
      }
      if (!ok) {
        ++overflows;
        // Overflow must still write every plane (zeros): grouped GEMM consumes the buffer before
        // the host sees the overflow flag.
        for (int e = 0; e < K; ++e) {
          if (out[e] != 0.0) {
            ++fails;
            if (fails < 10) std::printf("overflow left plane %d unwritten/nonzero prec=%ld\n", e, prec);
            break;
          }
        }
        continue;
      }
      for (int e = 0; e < K; ++e) {
        long r = static_cast<long>(mpz_fdiv_ui(z, p[e]));
        if (r > static_cast<long>(hp[e])) r -= p[e];
        if (out[e] != static_cast<double>(r)) {
          ++fails;
          if (fails < 10) std::printf("residue mismatch prec=%ld E=%lld ell=%d got=%.0f ref=%ld\n", prec,
                                      (long long)E, e, out[e], r);
          break;
        }
      }
    }
    mpfr_clear(x);
    mpz_clear(z);
  }
  std::printf("dev extract: checked=%ld overflow=%ld fails=%ld\n", checked, overflows, fails);
  if (fails) {
    std::printf("FAIL\n");
    return 1;
  }
  std::printf("PASS\n");
  return 0;
}
