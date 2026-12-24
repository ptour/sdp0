#include "sdp0/version.hpp"

#include <flint/arb.h>
#include <mpfr.h>

#include <cstdio>

int main() {
  // Verify MPFR 1024-bit arithmetic and FLINT/Arb linkage.
  mpfr_t a, b, c;
  mpfr_inits2(1024, a, b, c, static_cast<mpfr_ptr>(nullptr));
  mpfr_set_ui(a, 2, MPFR_RNDN);
  mpfr_sqrt(b, a, MPFR_RNDN);
  mpfr_mul(c, b, b, MPFR_RNDN);
  mpfr_sub(c, c, a, MPFR_RNDN);
  mpfr_abs(c, c, MPFR_RNDN);
  const int mpfr_ok = mpfr_cmp_d(c, 1e-300) < 0;
  mpfr_clears(a, b, c, static_cast<mpfr_ptr>(nullptr));

  arb_t x;
  arb_init(x);
  arb_const_pi(x, 1024);
  const int arb_ok = arb_rel_accuracy_bits(x) >= 1000;
  arb_clear(x);

  if (!mpfr_ok || !arb_ok) {
    std::fprintf(stderr, "smoke test failed: mpfr_ok=%d arb_ok=%d\n", mpfr_ok, arb_ok);
    return 1;
  }
  std::printf("SDP0 %s smoke test passed (1024-bit MPFR + FLINT/Arb OK)\n", sdp0::kVersion);
  return 0;
}
