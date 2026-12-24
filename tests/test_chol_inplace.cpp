// Bit-exactness guard for the in-place recursive Cholesky (src/core/chol_inplace.hpp):
// compares crt_cholesky_recursive against the original copy-based recursion (kept here as
// the reference) on ill-conditioned, graded and partially sparse SPD matrices.
#include "sdp0/crt.hpp"
#include "sdp0/types.hpp"
#include "../src/core/chol_inplace.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace sdp0;

namespace {

int64_t fdiv2(int64_t x) { return (x >= 0) ? (x / 2) : ((x - 1) / 2); }

bool ref_scalar(const BigMat& A, BigMat& L, long prec) {
  const size_t n = A.rows;
  L.resize(n, n, prec);
  L.set_zero();
  BigFloat sum(prec), prod(prec);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      mpfr_set(sum.raw(), A(i, j).raw(), MPFR_RNDN);
      for (size_t k = 0; k < j; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), L(j, k).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      if (i == j) {
        if (sum.sgn() <= 0) return false;
        mpfr_sqrt(L(i, i).raw(), sum.raw(), MPFR_RNDN);
      } else {
        mpfr_div(L(i, j).raw(), sum.raw(), L(j, j).raw(), MPFR_RNDN);
      }
    }
  return true;
}

BigMat sub(const BigMat& A, size_t r0, size_t c0, size_t r, size_t c, long prec) {
  BigMat S(r, c, prec);
  for (size_t i = 0; i < r; ++i)
    for (size_t j = 0; j < c; ++j) mpfr_set(S(i, j).raw(), A(r0 + i, c0 + j).raw(), MPFR_RNDN);
  return S;
}

void ref_trsm(const BigMat& B, const BigMat& L, BigMat& X, long prec, size_t base) {
  const size_t m = B.rows, k = B.cols;
  X.resize(m, k, prec);
  if (m == 0 || k == 0) return;
  if (k <= base) {
    BigFloat sum(prec), prod(prec);
    for (size_t r = 0; r < m; ++r)
      for (size_t c = 0; c < k; ++c) {
        mpfr_set(sum.raw(), B(r, c).raw(), MPFR_RNDN);
        for (size_t s = 0; s < c; ++s) {
          mpfr_mul(prod.raw(), X(r, s).raw(), L(c, s).raw(), MPFR_RNDN);
          mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
        }
        mpfr_div(X(r, c).raw(), sum.raw(), L(c, c).raw(), MPFR_RNDN);
      }
    return;
  }
  const size_t k1 = k / 2, k2 = k - k1;
  BigMat B1 = sub(B, 0, 0, m, k1, prec), B2 = sub(B, 0, k1, m, k2, prec);
  BigMat L11 = sub(L, 0, 0, k1, k1, prec), L21 = sub(L, k1, 0, k2, k1, prec),
         L22 = sub(L, k1, k1, k2, k2, prec);
  BigMat X1, X2, prod;
  ref_trsm(B1, L11, X1, prec, base);
  crt_gemm_ABT(X1, L21, prod, prec, 2);
  for (size_t r = 0; r < m; ++r)
    for (size_t c = 0; c < k2; ++c) mpfr_sub(B2(r, c).raw(), B2(r, c).raw(), prod(r, c).raw(), MPFR_RNDN);
  ref_trsm(B2, L22, X2, prec, base);
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c < k1; ++c) mpfr_set(X(r, c).raw(), X1(r, c).raw(), MPFR_RNDN);
    for (size_t c = 0; c < k2; ++c) mpfr_set(X(r, k1 + c).raw(), X2(r, c).raw(), MPFR_RNDN);
  }
}

bool ref_chol(const BigMat& A, BigMat& L_out, long prec, size_t base) {
  const size_t n = A.rows;
  L_out.resize(n, n, prec);
  L_out.set_zero();
  if (n == 0) return true;
  std::vector<int64_t> e(n);
  for (size_t i = 0; i < n; ++i) {
    if (A(i, i).sgn() <= 0) return false;
    e[i] = fdiv2(static_cast<int64_t>(mpfr_get_exp(A(i, i).raw())));
  }
  BigMat Ah(n, n, prec);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j) {
      if (A(i, j).is_zero()) Ah(i, j).set_zero();
      else mpfr_mul_2si(Ah(i, j).raw(), A(i, j).raw(), -(e[i] + e[j]), MPFR_RNDN);
      if (i != j) mpfr_set(Ah(j, i).raw(), Ah(i, j).raw(), MPFR_RNDN);
    }
  BigMat Lh;
  if (n <= base) {
    if (!ref_scalar(Ah, Lh, prec)) return false;
  } else {
    const size_t n1 = n / 2, n2 = n - n1;
    BigMat A11 = sub(Ah, 0, 0, n1, n1, prec), A21 = sub(Ah, n1, 0, n2, n1, prec),
           A22 = sub(Ah, n1, n1, n2, n2, prec);
    BigMat L11, L21, G, L22;
    if (!ref_chol(A11, L11, prec, base)) return false;
    ref_trsm(A21, L11, L21, prec, base);
    crt_syrk_AAT(L21, G, prec, 2);
    BigMat S22(n2, n2, prec);
    for (size_t i = 0; i < n2; ++i)
      for (size_t j = 0; j <= i; ++j) {
        mpfr_sub(S22(i, j).raw(), A22(i, j).raw(), G(i, j).raw(), MPFR_RNDN);
        if (i != j) mpfr_set(S22(j, i).raw(), S22(i, j).raw(), MPFR_RNDN);
      }
    if (!ref_chol(S22, L22, prec, base)) return false;
    Lh.resize(n, n, prec);
    Lh.set_zero();
    for (size_t i = 0; i < n1; ++i)
      for (size_t j = 0; j <= i; ++j) mpfr_set(Lh(i, j).raw(), L11(i, j).raw(), MPFR_RNDN);
    for (size_t i = 0; i < n2; ++i) {
      for (size_t j = 0; j < n1; ++j) mpfr_set(Lh(n1 + i, j).raw(), L21(i, j).raw(), MPFR_RNDN);
      for (size_t j = 0; j <= i; ++j) mpfr_set(Lh(n1 + i, n1 + j).raw(), L22(i, j).raw(), MPFR_RNDN);
    }
  }
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j <= i; ++j)
      if (!Lh(i, j).is_zero()) mpfr_mul_2si(L_out(i, j).raw(), Lh(i, j).raw(), e[i], MPFR_RNDN);
  return true;
}

// Q = D * G G^T * D with geometric column scaling of G (spectrum spread ~2^spread) and graded D.
BigMat make_spd(size_t n, long prec, int spread, uint64_t seed, bool sparse) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> nd;
  BigMat G(n, n + 3, prec);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n + 3; ++j) {
      if (sparse && i != j && (rng() % 3 == 0)) continue;
      G(i, j).set_d(nd(rng));
      mpfr_mul_2si(G(i, j).raw(), G(i, j).raw(), -static_cast<long>((spread * j) / (n + 3)), MPFR_RNDN);
    }
  BigMat Q;
  crt_syrk_AAT(G, Q, prec, 2);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j)
      mpfr_mul_2si(Q(i, j).raw(), Q(i, j).raw(), static_cast<long>(37 * (i % 11) + 37 * (j % 11)) - 150, MPFR_RNDN);
  return Q;
}

}  // namespace

int main() {
  int fails = 0, cases = 0;
  struct C { size_t n; long prec; int spread; size_t base; bool sparse; };
  const C cs[] = {{1, 512, 0, 64, false},   {5, 512, 50, 1, false},    {67, 512, 200, 7, true},
                  {130, 768, 300, 64, false}, {131, 1024, 450, 16, true}, {200, 512, 250, 64, true}};
  for (const C& c : cs) {
    BigMat Q = make_spd(c.n, c.prec, c.spread, 1000 + c.n, c.sparse);
    BigMat L_ref, L_new;
    double cond = 0;
    const bool ok_ref = ref_chol(Q, L_ref, c.prec, c.base);
    const bool ok_new = crt_cholesky_recursive(Q, L_new, cond, c.prec, 3, c.base);
    ++cases;
    bool same = (ok_ref == ok_new);
    for (size_t i = 0; same && ok_ref && i < c.n; ++i)
      for (size_t j = 0; j < c.n; ++j)
        if (mpfr_cmp(L_ref(i, j).raw(), L_new(i, j).raw()) != 0 ||
            mpfr_signbit(L_ref(i, j).raw()) != mpfr_signbit(L_new(i, j).raw())) {
          same = false;
          break;
        }
    std::printf("n=%zu prec=%ld spread=%d base=%zu sparse=%d ok=%d cond=%.2e %s\n", c.n, c.prec,
                c.spread, c.base, c.sparse, ok_new, cond, same ? "IDENTICAL" : "MISMATCH");
    if (!same) ++fails;
  }
  // Blocked parallel triangular solve vs the scalar reference.
  for (size_t n : {1, 50, 97, 300}) {
    for (size_t blk : {1, 7, 96}) {
      BigMat Q = make_spd(n, 768, 300, 7 * n, false), L;
      double cond = 0;
      crt_cholesky_recursive(Q, L, cond, 768, 2, 64);
      BigVec r1(n, 768), r2(n, 768);
      std::mt19937_64 rng(n + blk);
      std::normal_distribution<double> nd;
      for (size_t i = 0; i < n; ++i) {
        r1[i].set_d(nd(rng));
        mpfr_mul_2si(r1[i].raw(), r1[i].raw(), static_cast<long>(rng() % 200) - 100, MPFR_RNDN);
        mpfr_set(r2[i].raw(), r1[i].raw(), MPFR_RNDN);
      }
      {
        BigFloat sum(768), prod(768);
        for (size_t i = 0; i < n; ++i) {
          mpfr_set(sum.raw(), r1[i].raw(), MPFR_RNDN);
          for (size_t k = 0; k < i; ++k) {
            mpfr_mul(prod.raw(), L(i, k).raw(), r1[k].raw(), MPFR_RNDN);
            mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
          }
          mpfr_div(r1[i].raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
        }
        for (size_t ii = n; ii-- > 0;) {
          mpfr_set(sum.raw(), r1[ii].raw(), MPFR_RNDN);
          for (size_t k = ii + 1; k < n; ++k) {
            mpfr_mul(prod.raw(), L(k, ii).raw(), r1[k].raw(), MPFR_RNDN);
            mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
          }
          mpfr_div(r1[ii].raw(), sum.raw(), L(ii, ii).raw(), MPFR_RNDN);
        }
      }
      chol_solve_blocked(L, r2, 768, 3, blk);
      bool same = true;
      for (size_t i = 0; i < n; ++i)
        if (mpfr_cmp(r1[i].raw(), r2[i].raw()) != 0) same = false;
      ++cases;
      if (!same) ++fails;
      std::printf("solve n=%zu block=%zu %s\n", n, blk, same ? "IDENTICAL" : "MISMATCH");
    }
  }
  std::printf("%s (%d/%d)\n", fails ? "FAIL" : "PASS", cases - fails, cases);
  return fails ? 1 : 0;
}
