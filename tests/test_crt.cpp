#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#ifndef SDP0_SOURCE_DIR
#define SDP0_SOURCE_DIR "."
#endif

extern "C" {
void dsyrk_(const char* uplo, const char* trans, const int* n, const int* k, const double* alpha,
            const double* a, const int* lda, const double* beta, double* c, const int* ldc);
}

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

// Compute log2(max_{ab} |A_ab - B_ab| / sqrt(D_aa * D_bb)).
double max_componentwise_err_log2(const sdp0::BigMat& A, const sdp0::BigMat& B,
                                  const sdp0::BigMat& scale_mat, long prec) {
  const size_t n = A.rows;
  sdp0::BigFloat diff(prec), denom(prec), ratio(prec), max_ratio(prec);
  max_ratio.set_zero();
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      mpfr_sub(diff.raw(), A(i, j).raw(), B(i, j).raw(), MPFR_RNDN);
      mpfr_abs(diff.raw(), diff.raw(), MPFR_RNDN);
      if (diff.is_zero()) continue;
      mpfr_mul(denom.raw(), scale_mat(i, i).raw(), scale_mat(j, j).raw(), MPFR_RNDN);
      mpfr_sqrt(denom.raw(), denom.raw(), MPFR_RNDN);
      if (denom.is_zero()) continue;
      mpfr_div(ratio.raw(), diff.raw(), denom.raw(), MPFR_RNDN);
      if (mpfr_cmp(ratio.raw(), max_ratio.raw()) > 0) mpfr_set(max_ratio.raw(), ratio.raw(), MPFR_RNDN);
    }
  }
  if (max_ratio.is_zero()) return -1e9;
  mpfr_exp_t e = 0;
  double m = mpfr_get_d_2exp(&e, max_ratio.raw(), MPFR_RNDN);
  return std::log2(std::abs(m)) + static_cast<double>(e);
}

// Compute exact MPFR L * L^T.
sdp0::BigMat lower_gram(const sdp0::BigMat& L, long prec) {
  const size_t n = L.rows;
  sdp0::BigMat G(n, n, prec);
  G.set_zero();
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      sdp0::BigFloat& dst = G(i, j);
      for (size_t k = 0; k <= j; ++k) {
        mpfr_fma(dst.raw(), L(i, k).raw(), L(j, k).raw(), dst.raw(), MPFR_RNDN);
      }
      if (i != j) mpfr_set(G(j, i).raw(), dst.raw(), MPFR_RNDN);
    }
  }
  return G;
}

// Generate deterministic random BigFloat in [-1, 1] with full `prec` random bits.
sdp0::BigFloat rand_bigfloat(std::mt19937_64& rng, long prec) {
  sdp0::BigFloat x(prec);
  mpz_t z;
  mpz_init(z);
  const size_t words = static_cast<size_t>((prec + 63) / 64);
  for (size_t w = 0; w < words; ++w) {
    mpz_mul_2exp(z, z, 64);
    mpz_add_ui(z, z, rng());
  }
  mpfr_set_z(x.raw(), z, MPFR_RNDN);
  mpfr_mul_2si(x.raw(), x.raw(), -static_cast<long>(words * 64), MPFR_RNDN);
  if (rng() & 1ULL) mpfr_neg(x.raw(), x.raw(), MPFR_RNDN);
  mpz_clear(z);
  return x;
}

// 1. CRT prime exactness, boundary values, and adversarial worst-case residues.
void test_crt_core_exactness() {
  for (long prec : {256L, 512L, 768L, 1024L}) {
    const long req = sdp0::CrtContext::required_bits_for_dot(prec + 64, 4096);
    sdp0::CrtContext crt(req);
    const size_t K = crt.num_primes();

    // Verify exactness bound including beta = 1 accumulator for every prime.
    for (size_t ell = 0; ell < K; ++ell) {
      const auto& pr = crt.prime(ell);
      check(pr.p < (1U << 23), "prime < 2^23");
      const uint64_t h = pr.half_p;
      const uint64_t bound = static_cast<uint64_t>(sdp0::kCrtTileRows) * h * h + h;
      check(bound <= (1ULL << 53), "FP64 dsyrk beta=1 exactness bound violated");
    }

    sdp0::CrtScratch scratch(prec + 128);
    std::vector<double> res(K);

    auto roundtrip = [&](mpz_srcptr val, const char* label) {
      crt.extract_residues_mpz(val, res.data(), 1);
      crt.reconstruct_mpz(res.data(), 1, scratch);
      check(mpz_cmp(val, scratch.z) == 0, std::string("CRT roundtrip failed: ") + label);
    };

    // Exact boundary values: 0, +1, -1, +half_M, -half_M
    mpz_t v;
    mpz_init_set_ui(v, 0);
    roundtrip(v, "0");
    mpz_set_si(v, 1);
    roundtrip(v, "+1");
    mpz_set_si(v, -1);
    roundtrip(v, "-1");
    mpz_set(v, crt.half_modulus());
    roundtrip(v, "+half_M");
    mpz_neg(v, crt.half_modulus());
    roundtrip(v, "-half_M");

    // Random signed integers across the full range (-M/2, M/2]
    gmp_randstate_t rstate;
    gmp_randinit_default(rstate);
    gmp_randseed_ui(rstate, static_cast<unsigned long>(12345 + prec));
    for (int t = 0; t < 200; ++t) {
      mpz_urandomm(v, rstate, crt.modulus());
      if (mpz_cmp(v, crt.half_modulus()) > 0) mpz_sub(v, v, crt.modulus());
      roundtrip(v, "random");
    }
    gmp_randclear(rstate);
    mpz_clear(v);

    // Adversarial worst-case FP64 dsyrk accumulation:
    // Every entry of A (2 x 256) equals +(p-1)/2 or -(p-1)/2 AND initial C equals +(p-1)/2.
    for (size_t ell = 0; ell < std::min<size_t>(K, 16); ++ell) {
      const auto& pr = crt.prime(ell);
      const double h = static_cast<double>(pr.half_p);
      const int n = 2;
      const int k = static_cast<int>(sdp0::kCrtTileRows);
      std::vector<double> A(n * k);
      for (int s = 0; s < k; ++s) {
        A[0 + s * n] = h;
        A[1 + s * n] = (s % 2 == 0) ? h : -h;
      }
      std::vector<double> C = {h, -h, 0.0, h};
      const double one = 1.0;
      dsyrk_("L", "N", &n, &k, &one, A.data(), &n, &one, C.data(), &n);
      // Expected exact values:
      // C(0,0) = h + 256 * h^2
      // C(1,0) = -h + 0 = -h
      // C(1,1) = h + 256 * h^2
      const int64_t exact00 =
          static_cast<int64_t>(pr.half_p) +
          static_cast<int64_t>(sdp0::kCrtTileRows) * static_cast<int64_t>(pr.half_p) *
              static_cast<int64_t>(pr.half_p);
      check(static_cast<int64_t>(std::llround(C[0])) == exact00,
            "adversarial worst-case dsyrk C(0,0) not exact");
      check(static_cast<int64_t>(std::llround(C[1])) == -static_cast<int64_t>(pr.half_p),
            "adversarial worst-case dsyrk C(1,0) not exact");
      check(static_cast<int64_t>(std::llround(C[3])) == exact00,
            "adversarial worst-case dsyrk C(1,1) not exact");
      // Check modulo reduction matches exact int64 mod p.
      const double r00 = sdp0::reduce_centered_double(C[0], pr);
      int64_t expected_mod = exact00 % static_cast<int64_t>(pr.p);
      if (expected_mod > static_cast<int64_t>(pr.half_p)) expected_mod -= static_cast<int64_t>(pr.p);
      check(static_cast<int64_t>(std::llround(r00)) == expected_mod,
            "adversarial worst-case reduce_centered_double mismatch");
    }

    std::printf("[PASS] CRT core exactness @ %ld bits (K=%zu primes, M=%ld bits)\n", prec, K,
                crt.modulus_bits());
  }
}

// 2. CRT SYRK accuracy vs the MPFR reference on random multi-tile SDPs, extreme scales,
//    redo-on-overflow / redo-on-precision-loss, and row partitioning.
// Random LP+PSD Schur instance with extreme column scaling (shared by the CRT tests).
void build_crt_problem(long prec, size_t N, size_t num_lp, size_t num_psd, std::mt19937_64& rng,
                       sdp0::SdpProblem& prob, sdp0::BigVec& lp_inv_s,
                       std::vector<sdp0::PsdBlockFactor>& facs) {
  prob = sdp0::SdpProblem();
  prob.prec_bits = prec;
  prob.num_vars = N;
  prob.lp_c.resize(num_lp, prec);
  prob.lp_B.resize(num_lp, N, prec);

  // Extreme per-column scaling spanning 1e-100 to 1e+100!
  std::vector<long> col_scale_exp(N);
  for (size_t a = 0; a < N; ++a) {
    col_scale_exp[a] = -330 + static_cast<long>(a) * 28;  // [-330, +314] bits (~1e-100..1e+95)
  }

  lp_inv_s = sdp0::BigVec(num_lp, prec);
  for (size_t k = 0; k < num_lp; ++k) {
    // Wide LP weight spread (1e-30 .. 1e+30).
    sdp0::BigFloat w = rand_bigfloat(rng, prec);
    mpfr_abs(w.raw(), w.raw(), MPFR_RNDN);
    mpfr_add_d(w.raw(), w.raw(), 0.25, MPFR_RNDN);
    mpfr_mul_2si(lp_inv_s[k].raw(), w.raw(), -100 + static_cast<long>((k * 200) / num_lp),
                 MPFR_RNDN);
    for (size_t a = 0; a < N; ++a) {
      sdp0::BigFloat v = rand_bigfloat(rng, prec);
      mpfr_mul_2si(prob.lp_B(k, a).raw(), v.raw(), col_scale_exp[a], MPFR_RNDN);
    }
  }

  facs.assign(num_psd, sdp0::PsdBlockFactor{});
  for (size_t j = 0; j < num_psd; ++j) {
    sdp0::PsdBlock blk;
    blk.dim = (j % 3 == 0) ? 4 : 2;
    blk.num_rows = sdp0::sdpb_tri_size(blk.dim);
    blk.c.resize(blk.num_rows, prec);
    blk.B.resize(blk.num_rows, N, prec);
    for (size_t p = 0; p < blk.num_rows; ++p) {
      for (size_t a = 0; a < N; ++a) {
        sdp0::BigFloat v = rand_bigfloat(rng, prec);
        mpfr_mul_2si(blk.B(p, a).raw(), v.raw(), col_scale_exp[a], MPFR_RNDN);
      }
    }
    prob.psd_blocks.push_back(std::move(blk));

    const size_t p = prob.psd_blocks.back().num_rows;
    facs[j].L.resize(p, p, prec);
    for (size_t r = 0; r < p; ++r) {
      facs[j].L(r, r).set_d(2.0 + 0.5 * static_cast<double>(r));
      for (size_t c = 0; c < r; ++c) facs[j].L(r, c).set_d(0.15 * static_cast<double>(r - c));
    }
  }

  prob.ensure_packed();
}

void test_crt_syrk_and_r3_d1() {
  std::mt19937_64 rng(20261202ULL);
  for (long prec : {256L, 512L, 768L, 1024L}) {
    const size_t N = 24;
    const size_t num_lp = 310;  // > 256 => exercises multi-tile streaming!
    const size_t num_psd = 12;  // mix of 2x2 (p=3) and 4x4 (p=10)

    sdp0::SdpProblem prob;
    sdp0::BigVec lp_inv_s;
    std::vector<sdp0::PsdBlockFactor> facs;
    build_crt_problem(prec, N, num_lp, num_psd, rng, prob, lp_inv_s, facs);
    auto ref = sdp0::create_cpu_ref_backend(2);
    auto crt = sdp0::create_cpu_crt_backend(2);
    ref->init(prob);
    crt->init(prob);

    sdp0::BigMat Q_ref, Q_crt;
    ref->assemble_schur(lp_inv_s, facs, Q_ref, prec);
    crt->assemble_schur(lp_inv_s, facs, Q_crt, prec);

    const double err_log2 = max_componentwise_err_log2(Q_crt, Q_ref, Q_ref, prec);
    const double limit_log2 = -static_cast<double>(prec) + 12.0;
    check(err_log2 <= limit_log2,
          "CRT SYRK error too large at prec=" + std::to_string(prec) + ": 2^" +
              std::to_string(err_log2));

    // Verify redo-on-overflow AND redo-on-precision-loss at 512 bits.
    if (prec == 512) {
      sdp0::CrtBackendStats st0, st1, st2;
      check(sdp0::get_crt_backend_stats(*crt, st0), "get_crt_backend_stats");

      // Inject predicted exponents 100 bits TOO SMALL -> forces overflow redo!
      std::vector<int64_t> too_small(N, -500);
      sdp0::set_crt_backend_pred_exps(*crt, too_small);
      sdp0::BigMat Q_ov;
      crt->assemble_schur(lp_inv_s, facs, Q_ov, prec);
      sdp0::get_crt_backend_stats(*crt, st1);
      check(st1.assemble_redos == st0.assemble_redos + 1, "overflow redo did not trigger");
      check(max_componentwise_err_log2(Q_ov, Q_ref, Q_ref, prec) <= limit_log2,
            "overflow redo accuracy failed");

      // Inject predicted exponents 100 bits TOO LARGE -> forces precision-loss redo!
      std::vector<int64_t> too_large(N, 600);
      sdp0::set_crt_backend_pred_exps(*crt, too_large);
      sdp0::BigMat Q_lo;
      crt->assemble_schur(lp_inv_s, facs, Q_lo, prec);
      sdp0::get_crt_backend_stats(*crt, st2);
      check(st2.assemble_redos == st1.assemble_redos + 1, "precision-loss redo did not trigger");
      check(max_componentwise_err_log2(Q_lo, Q_ref, Q_ref, prec) <= limit_log2,
            "precision-loss redo accuracy failed");

      // Verify row partitioning on CpuCrtBackend (3-way split).
      sdp0::RowRange r0{0, 100, 0, 4};
      sdp0::RowRange r1{100, 260, 4, 8};
      sdp0::RowRange r2{260, num_lp, 8, num_psd};
      sdp0::BigMat Q0, Q1, Q2, Qsum(N, N, prec);
      crt->assemble_schur_range(r0, lp_inv_s, facs, Q0, prec);
      crt->assemble_schur_range(r1, lp_inv_s, facs, Q1, prec);
      crt->assemble_schur_range(r2, lp_inv_s, facs, Q2, prec);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
          mpfr_add(Qsum(i, j).raw(), Q0(i, j).raw(), Q1(i, j).raw(), MPFR_RNDN);
          mpfr_add(Qsum(i, j).raw(), Qsum(i, j).raw(), Q2(i, j).raw(), MPFR_RNDN);
        }
      }
      const double part_err = max_componentwise_err_log2(Qsum, Q_ref, Q_ref, prec);
      check(part_err <= limit_log2, "3-way partitioned CRT SYRK mismatch");
      std::printf("[PASS] Overflow/precision redo + 3-way CRT partition (err=2^%.1f)\n",
                  part_err);
    }

    std::printf("[PASS] CRT SYRK vs MPFR @ %ld bits (N=%zu, multi-tile, 1e200 spread): err=2^%.1f\n",
                prec, N, err_log2);
  }
}

// Build a synthetic SPD matrix Q = U * diag(sigma) * U^T in full MPFR precision,
// with geometric spectrum from 1 down to 10^{-log10_kappa}, optionally graded by D * Q * D.
sdp0::BigMat make_synthetic_spd(size_t n, double log10_kappa, bool graded, long prec,
                                std::mt19937_64& rng) {
  // Build random orthogonal matrix U via modified Gram-Schmidt in full MPFR precision.
  sdp0::BigMat U(n, n, prec);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) U(i, j) = rand_bigfloat(rng, prec);

  sdp0::BigFloat dot(prec), norm(prec);
  for (size_t j = 0; j < n; ++j) {
    // Two passes of MGS for full prec-bit orthogonality.
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t k = 0; k < j; ++k) {
        dot.set_zero();
        for (size_t i = 0; i < n; ++i) mpfr_fma(dot.raw(), U(i, k).raw(), U(i, j).raw(), dot.raw(), MPFR_RNDN);
        sdp0::BigFloat ptmp(prec);
        for (size_t i = 0; i < n; ++i) {
          mpfr_mul(ptmp.raw(), dot.raw(), U(i, k).raw(), MPFR_RNDN);
          mpfr_sub(U(i, j).raw(), U(i, j).raw(), ptmp.raw(), MPFR_RNDN);
        }
      }
    }
    norm.set_zero();
    for (size_t i = 0; i < n; ++i) mpfr_fma(norm.raw(), U(i, j).raw(), U(i, j).raw(), norm.raw(), MPFR_RNDN);
    mpfr_sqrt(norm.raw(), norm.raw(), MPFR_RNDN);
    for (size_t i = 0; i < n; ++i) mpfr_div(U(i, j).raw(), U(i, j).raw(), norm.raw(), MPFR_RNDN);
  }

  // Geometric spectrum sigma_k = 10^{-log10_kappa * k / (n - 1)}.
  sdp0::BigVec sigma(n, prec);
  sdp0::BigFloat ten(prec), ex(prec);
  ten.set_si(10);
  for (size_t k = 0; k < n; ++k) {
    double e = -log10_kappa * static_cast<double>(k) / static_cast<double>(n - 1);
    ex.set_d(e);
    mpfr_pow(sigma[k].raw(), ten.raw(), ex.raw(), MPFR_RNDN);
  }

  // Q = U * diag(sigma) * U^T
  sdp0::BigMat Q(n, n, prec);
  sdp0::BigFloat prod(prec);
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      sdp0::BigFloat& dst = Q(i, j);
      dst.set_zero();
      for (size_t k = 0; k < n; ++k) {
        mpfr_mul(prod.raw(), U(i, k).raw(), sigma[k].raw(), MPFR_RNDN);
        mpfr_fma(dst.raw(), prod.raw(), U(j, k).raw(), dst.raw(), MPFR_RNDN);
      }
      if (i != j) mpfr_set(Q(j, i).raw(), dst.raw(), MPFR_RNDN);
    }
  }

  if (graded) {
    // Multiply by diagonal D with entries 2^{-130..+130} (~10^{-40..+40} => 10^80 grading).
    std::vector<long> dexp(n);
    for (size_t i = 0; i < n; ++i) {
      dexp[i] = -130 + static_cast<long>((260 * i) / (n - 1));
    }
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) {
        mpfr_mul_2si(Q(i, j).raw(), Q(i, j).raw(), dexp[i] + dexp[j], MPFR_RNDN);
      }
    }
  }
  return Q;
}

// 3. Accuracy requirement: Recursive Equilibrated CRT Cholesky at kappa = 1e60, 1e100, 1e150.
void test_recursive_equilibrated_cholesky_r5() {
  std::mt19937_64 rng(987654321ULL);
  const size_t N = 72;  // > 64 so both base_size=64 and base_size=16 recurse!

  struct Case {
    long prec;
    double log10_kappa;
    bool graded;
    size_t base_size;
  };
  const std::vector<Case> cases = {
      {512, 60.0, false, 16},
      {512, 60.0, true, 64},
      {512, 100.0, false, 16},
      {512, 100.0, true, 64},
      {768, 60.0, false, 16},
      {768, 100.0, true, 16},
      {768, 150.0, false, 16},
      {768, 150.0, true, 64},
  };

  auto ref = sdp0::create_cpu_ref_backend(2);
  auto crt = sdp0::create_cpu_crt_backend(2);

  for (const auto& tc : cases) {
    sdp0::BigMat Q = make_synthetic_spd(N, tc.log10_kappa, tc.graded, tc.prec, rng);
    sdp0::BigMat L_ref, L_crt;
    double cond_ref = 0.0, cond_crt = 0.0;

    check(ref->cholesky_factor(Q, L_ref, cond_ref, tc.prec), "MPFR ref Cholesky failed");
    check(sdp0::crt_cholesky_recursive(Q, L_crt, cond_crt, tc.prec, 2, tc.base_size),
          "CRT recursive Cholesky failed");

    // Criterion 1: max_{ab} |Q - L L^T|_{ab} / sqrt(Q_{aa} Q_{bb}) <= 2^{-b + log2(N) + 8}.
    sdp0::BigMat LLt = lower_gram(L_crt, tc.prec);
    const double bw_log2 = max_componentwise_err_log2(Q, LLt, Q, tc.prec);
    const double bw_bar = -static_cast<double>(tc.prec) + std::log2(static_cast<double>(N)) + 8.0;
    check(bw_log2 <= bw_bar,
          "Cholesky backward error exceeded bound: 2^" + std::to_string(bw_log2) + " > 2^" +
              std::to_string(bw_bar));

    // Criterion 2: solve Q dy = r matches MPFR ref to >= b - log2(kappa) - 16 bits.
    sdp0::BigVec rhs_ref(N, tc.prec), rhs_crt(N, tc.prec);
    for (size_t i = 0; i < N; ++i) {
      rhs_ref[i] = rand_bigfloat(rng, tc.prec);
      mpfr_set(rhs_crt[i].raw(), rhs_ref[i].raw(), MPFR_RNDN);
    }
    ref->cholesky_solve(L_ref, rhs_ref, tc.prec);
    crt->cholesky_solve(L_crt, rhs_crt, tc.prec);

    sdp0::BigFloat max_diff(tc.prec), max_norm(tc.prec), d(tc.prec), a(tc.prec);
    max_diff.set_zero();
    max_norm.set_zero();
    for (size_t i = 0; i < N; ++i) {
      mpfr_sub(d.raw(), rhs_crt[i].raw(), rhs_ref[i].raw(), MPFR_RNDN);
      mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
      mpfr_abs(a.raw(), rhs_ref[i].raw(), MPFR_RNDN);
      if (mpfr_cmp(d.raw(), max_diff.raw()) > 0) mpfr_set(max_diff.raw(), d.raw(), MPFR_RNDN);
      if (mpfr_cmp(a.raw(), max_norm.raw()) > 0) mpfr_set(max_norm.raw(), a.raw(), MPFR_RNDN);
    }
    mpfr_div(d.raw(), max_diff.raw(), max_norm.raw(), MPFR_RNDN);
    double solve_err_log2 = -1e9;
    if (!d.is_zero()) {
      mpfr_exp_t e = 0;
      double m = mpfr_get_d_2exp(&e, d.raw(), MPFR_RNDN);
      solve_err_log2 = std::log2(std::abs(m)) + static_cast<double>(e);
    }
    const double log2_kappa = tc.log10_kappa * 3.321928094887362;
    const double solve_bar = -(static_cast<double>(tc.prec) - log2_kappa - 16.0);
    check(solve_err_log2 <= solve_bar,
          "Cholesky solve error exceeded bound: 2^" + std::to_string(solve_err_log2) + " > 2^" +
              std::to_string(solve_bar));

    std::printf(
        "[PASS] Cholesky @ %ldb kappa=1e%.0f %-7s (b0=%2zu): bw=2^%.1f (<=2^%.1f), "
        "dy=2^%.1f (<=2^%.1f)\n",
        tc.prec, tc.log10_kappa, tc.graded ? "graded" : "ungr.", tc.base_size, bw_log2, bw_bar,
        solve_err_log2, solve_bar);
  }

  // Non-SPD detection must return false cleanly.
  sdp0::BigMat bad(16, 16, 512);
  bad.set_zero();
  for (size_t i = 0; i < 16; ++i) bad(i, i).set_si(1);
  bad(10, 10).set_si(-1);
  sdp0::BigMat Lbad;
  double cond_bad = 0.0;
  check(!sdp0::crt_cholesky_recursive(bad, Lbad, cond_bad, 512, 2, 4),
        "non-SPD matrix must return false");
  std::printf("[PASS] Non-SPD matrix rejected cleanly by recursive CRT Cholesky\n");
}

// Compare Schur assembly and factorization on the bundled PMP fixtures.
void test_fixture_schur_assembly() {
  const std::string root = SDP0_SOURCE_DIR;
  const std::vector<std::pair<std::string, std::string>> files = {
      {"mixed constraints", root + "/tests/data/T0_tiny.pmp.json"},
      {"three blocks", root + "/examples/three_blocks.pmp.json"},
  };

  for (const auto& [name, path] : files) {
    const long prec = 512;
    sdp0::SdpProblem prob = sdp0::build_sdp_from_pmp(sdp0::read_pmp_json(path, prec));

    // Construct non-trivial SPD weights mimicking an interior iterate.
    sdp0::BigVec lp_inv_s(prob.lp_c.size(), prec);
    for (size_t k = 0; k < lp_inv_s.size(); ++k) {
      lp_inv_s[k].set_d(1.0 + static_cast<double>(k % 17));
      mpfr_mul_2si(lp_inv_s[k].raw(), lp_inv_s[k].raw(), -20 + static_cast<long>(k % 40),
                   MPFR_RNDN);
    }
    std::vector<sdp0::PsdBlockFactor> facs(prob.psd_blocks.size());
    for (size_t j = 0; j < prob.psd_blocks.size(); ++j) {
      const size_t p = prob.psd_blocks[j].num_rows;
      facs[j].L.resize(p, p, prec);
      for (size_t r = 0; r < p; ++r) {
        facs[j].L(r, r).set_d(1.5 + 0.1 * static_cast<double>(r));
        for (size_t c = 0; c < r; ++c) facs[j].L(r, c).set_d(0.02 * static_cast<double>((r + c) % 5));
      }
    }

    auto ref = sdp0::create_cpu_ref_backend(4);
    auto crt = sdp0::create_cpu_crt_backend(4);
    ref->init(prob);
    crt->init(prob);

    sdp0::BigMat Q_ref, Q_crt;
    ref->assemble_schur(lp_inv_s, facs, Q_ref, prec);
    crt->assemble_schur(lp_inv_s, facs, Q_crt, prec);
    const double q_err = max_componentwise_err_log2(Q_crt, Q_ref, Q_ref, prec);
    check(q_err <= -static_cast<double>(prec) + 16.0, name + ": Q_crt vs Q_ref error too large");

    sdp0::BigMat L_ref, L_crt;
    double cond_ref = 0.0, cond_crt = 0.0;
    check(ref->cholesky_factor(Q_ref, L_ref, cond_ref, prec), name + ": ref Chol failed");
    check(crt->cholesky_factor(Q_crt, L_crt, cond_crt, prec), name + ": crt Chol failed");
    sdp0::BigMat LLt = lower_gram(L_crt, prec);
    const double bw_err = max_componentwise_err_log2(Q_crt, LLt, Q_crt, prec);
    const double bw_bar =
        -static_cast<double>(prec) + std::log2(static_cast<double>(prob.num_vars)) + 8.0;
    check(bw_err <= bw_bar, name + ": CRT Cholesky backward error exceeded tolerance");

    std::printf("[PASS] %-17s (N=%zu, P=%zu): Q_err=2^%.1f, Chol_bw=2^%.1f (cond_hat=%.2e)\n",
                name.c_str(), prob.num_vars, prob.primal_dim, q_err, bw_err, cond_crt);
  }
}

}  // namespace

// Schur row grouping (SDP0_SCHUR_GROUP) must not change Q: > 1024 rows so group 4 forms one full
// 1024-row group plus a short tail; group 3 gives an uneven split. Also a cold backend whose very
// first assembly overflows (redo) under grouping must reproduce the same Q bit-for-bit.
void test_schur_group_equivalence() {
  std::mt19937_64 rng(20261205ULL);
  for (long prec : {512L, 1024L}) {
    const size_t N = 12, num_lp = 1100, num_psd = 6;
    sdp0::SdpProblem prob;
    sdp0::BigVec lp_inv_s;
    std::vector<sdp0::PsdBlockFactor> facs;
    build_crt_problem(prec, N, num_lp, num_psd, rng, prob, lp_inv_s, facs);

    auto assemble = [&](const char* group, bool cold_overflow, uint64_t* rows_used) {
      setenv("SDP0_SCHUR_GROUP", group, 1);
      auto crt = sdp0::create_cpu_crt_backend(2);
      crt->init(prob);
      if (cold_overflow) {
        sdp0::set_crt_backend_pred_exps(*crt, std::vector<int64_t>(N, -500));
      }
      sdp0::BigMat Q;
      crt->assemble_schur(lp_inv_s, facs, Q, prec);
      sdp0::CrtBackendStats st;
      sdp0::get_crt_backend_stats(*crt, st);
      if (cold_overflow) check(st.assemble_redos == 1, "group test: cold overflow redo did not trigger");
      if (rows_used) *rows_used = st.last_group_rows;
      unsetenv("SDP0_SCHUR_GROUP");
      return Q;
    };
    uint64_t rows1 = 0, rows4 = 0;
    const sdp0::BigMat Q1 = assemble("1", false, &rows1);
    const sdp0::BigMat Q3 = assemble("3", false, nullptr);
    const sdp0::BigMat Q4 = assemble("4", false, &rows4);
    const sdp0::BigMat Q4ov = assemble("4", true, nullptr);
    check(rows1 == 256 && rows4 == 1024, "group test: effective group rows not as requested");
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j < N; ++j) {
        check(mpfr_cmp(Q1(i, j).raw(), Q3(i, j).raw()) == 0, "group 3 vs 1 Q not bit-for-bit");
        check(mpfr_cmp(Q1(i, j).raw(), Q4(i, j).raw()) == 0, "group 4 vs 1 Q not bit-for-bit");
        check(mpfr_cmp(Q1(i, j).raw(), Q4ov(i, j).raw()) == 0,
              "cold-overflow group 4 vs 1 Q not bit-for-bit");
      }
    }
    std::printf("[PASS] Schur grouping 1/3/4 + cold overflow bit-for-bit @ %ld bits (%zu rows)\n", prec,
                num_lp);
  }
}

int main() {
  test_crt_core_exactness();
  test_crt_syrk_and_r3_d1();
  test_schur_group_equivalence();
  test_recursive_equilibrated_cholesky_r5();
  test_fixture_schur_assembly();
  std::printf("All CRT-BLAS and recursive Cholesky tests passed!\n");
  return 0;
}
