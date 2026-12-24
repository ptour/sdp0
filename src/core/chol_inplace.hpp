#pragma once
// In-place recursive equilibrated Cholesky driver shared by the CPU CRT and CUDA backends.
//
// Performs exactly the same sequence of rounded MPFR operations as the original copy-based
// recursion (chol_recursive_impl / trsm_right_T_recursive): every power-of-two equilibration is
// exact, the scalar base cases read each input entry before overwriting it, and the CRT product
// callbacks round each product entry to work_prec before the single mpfr_sub. Only the lower
// triangle of the working matrix is referenced.
//
// GemmSub(W, xr0, xc0, m, k1, lr0, k2, br0, bc0): B -= X * Lsub^T where
//   X    = W[xr0 : xr0+m,  xc0 : xc0+k1]
//   Lsub = W[lr0 : lr0+k2, xc0 : xc0+k1]
//   B    = W[br0 : br0+m,  bc0 : bc0+k2]   (each product entry rounded to work_prec first)
// SyrkSub(W, ar0, ac0, m, k, s0): lower(S) -= A * A^T where
//   A = W[ar0 : ar0+m, ac0 : ac0+k], S = W[s0 : s0+m, s0 : s0+m] (lower triangle only)

#include "sdp0/parallel.hpp"
#include "sdp0/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace sdp0 {
namespace chol_detail {

inline int64_t floor_div2_i64(int64_t x) noexcept { return (x >= 0) ? (x / 2) : ((x - 1) / 2); }

// X = B * L^{-T} in place on W[r0 : r0+m, c0 : c0+k] with L = W[c0 : c0+k, c0 : c0+k].
template <class GemmSub>
void trsm_inplace(BigMat& W, size_t r0, size_t m, size_t c0, size_t k, long prec,
                  int num_threads, size_t base, GemmSub& gemm_sub) {
  if (m == 0 || k == 0) return;
  if (k <= base) {
    parallel_for_chunks(m, num_threads, [&](int, size_t a, size_t b) {
      BigFloat sum(prec), prod(prec);
      for (size_t r = r0 + a; r < r0 + b; ++r) {
        for (size_t c = 0; c < k; ++c) {
          mpfr_set(sum.raw(), W(r, c0 + c).raw(), MPFR_RNDN);
          for (size_t s = 0; s < c; ++s) {
            mpfr_mul(prod.raw(), W(r, c0 + s).raw(), W(c0 + c, c0 + s).raw(), MPFR_RNDN);
            mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
          }
          mpfr_div(W(r, c0 + c).raw(), sum.raw(), W(c0 + c, c0 + c).raw(), MPFR_RNDN);
        }
      }
    });
    return;
  }
  const size_t k1 = k / 2;
  const size_t k2 = k - k1;
  trsm_inplace(W, r0, m, c0, k1, prec, num_threads, base, gemm_sub);
  gemm_sub(W, r0, c0, m, k1, c0 + k1, k2, r0, c0 + k1);
  trsm_inplace(W, r0, m, c0 + k1, k2, prec, num_threads, base, gemm_sub);
}

// Factor W[o : o+n, o : o+n] (lower triangle) in place. Returns false if not numerically SPD.
template <class GemmSub, class SyrkSub>
bool chol_inplace_rec(BigMat& W, size_t o, size_t n, double* cond_est_out, long prec,
                      int num_threads, size_t base, GemmSub& gemm_sub, SyrkSub& syrk_sub) {
  if (n == 0) {
    if (cond_est_out) *cond_est_out = 1.0;
    return true;
  }
  // Exact power-of-two equilibration: W_hat = D^{-1} W D^{-1}.
  std::vector<int64_t> exp_d(n);
  for (size_t i = 0; i < n; ++i) {
    const BigFloat& d = W(o + i, o + i);
    if (d.sgn() <= 0 || d.is_nan() || d.is_inf()) return false;
    exp_d[i] = floor_div2_i64(static_cast<int64_t>(mpfr_get_exp(d.raw())));
  }
  for (size_t i = 0; i < n; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      BigFloat& v = W(o + i, o + j);
      if (v.is_nan() || v.is_inf()) return false;
      if (!v.is_zero()) {
        mpfr_mul_2si(v.raw(), v.raw(), static_cast<long>(-(exp_d[i] + exp_d[j])), MPFR_RNDN);
      }
    }
  }

  if (n <= base) {
    BigFloat sum(prec), prod(prec);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j <= i; ++j) {
        mpfr_set(sum.raw(), W(o + i, o + j).raw(), MPFR_RNDN);
        for (size_t k = 0; k < j; ++k) {
          mpfr_mul(prod.raw(), W(o + i, o + k).raw(), W(o + j, o + k).raw(), MPFR_RNDN);
          mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
        }
        if (i == j) {
          if (sum.sgn() <= 0 || sum.is_nan() || sum.is_inf()) return false;
          mpfr_sqrt(W(o + i, o + i).raw(), sum.raw(), MPFR_RNDN);
        } else {
          mpfr_div(W(o + i, o + j).raw(), sum.raw(), W(o + j, o + j).raw(), MPFR_RNDN);
        }
      }
    }
  } else {
    const size_t n1 = n / 2;
    const size_t n2 = n - n1;
    if (!chol_inplace_rec(W, o, n1, nullptr, prec, num_threads, base, gemm_sub, syrk_sub)) {
      return false;
    }
    trsm_inplace(W, o + n1, n2, o, n1, prec, num_threads, base, gemm_sub);
    syrk_sub(W, o + n1, o, n2, n1, o + n1);
    if (!chol_inplace_rec(W, o + n1, n2, nullptr, prec, num_threads, base, gemm_sub,
                          syrk_sub)) {
      return false;
    }
  }

  if (cond_est_out) {
    double max_log2 = -INFINITY;
    double min_log2 = INFINITY;
    for (size_t i = 0; i < n; ++i) {
      mpfr_exp_t e = 0;
      const double mm = mpfr_get_d_2exp(&e, W(o + i, o + i).raw(), MPFR_RNDN);
      const double lg2 = std::log2(std::abs(mm)) + static_cast<double>(e);
      if (lg2 > max_log2) max_log2 = lg2;
      if (lg2 < min_log2) min_log2 = lg2;
    }
    const double cond_log2 = 2.0 * (max_log2 - min_log2);
    *cond_est_out = (cond_log2 > 1020.0) ? INFINITY : std::pow(2.0, cond_log2);
  }

  // Undo equilibration: L = D * L_hat (exact).
  for (size_t i = 0; i < n; ++i) {
    const long sh = static_cast<long>(exp_d[i]);
    for (size_t j = 0; j <= i; ++j) {
      BigFloat& v = W(o + i, o + j);
      if (!v.is_zero()) mpfr_mul_2si(v.raw(), v.raw(), sh, MPFR_RNDN);
    }
  }
  return true;
}

// Q (n x n SPD) -> L_out (lower triangular, upper zeroed). Same results as the copy-based code.
template <class GemmSub, class SyrkSub>
bool chol_inplace(const BigMat& Q, BigMat& L_out, double* cond_est_out, long prec,
                  int num_threads, size_t base, GemmSub& gemm_sub, SyrkSub& syrk_sub) {
  const size_t n = Q.rows;
  L_out.resize(n, n, prec);
  parallel_for_chunks(n, num_threads, [&](int, size_t a, size_t b) {
    for (size_t i = a; i < b; ++i)
      for (size_t j = 0; j <= i; ++j) mpfr_set(L_out(i, j).raw(), Q(i, j).raw(), MPFR_RNDN);
  });
  const bool ok =
      chol_inplace_rec(L_out, 0, n, cond_est_out, prec, num_threads, base, gemm_sub, syrk_sub);
  if (!ok) {
    if (cond_est_out) *cond_est_out = INFINITY;
    return false;
  }
  return true;
}

}  // namespace chol_detail
}  // namespace sdp0

namespace sdp0 {

// Solve L L^T x = rhs in place, bit-identical to the scalar reference
//   forward:  x_i  = (rhs_i  - sum_{k<i}  L(i,k) x_k) / L(i,i),  k ascending
//   backward: x_ii = (rhs_ii - sum_{k>ii} L(k,ii) x_k) / L(ii,ii), k ascending
// with each product rounded to work_prec before the subtraction. The forward sweep is
// parallelized over rows by k-blocks: every row still accumulates its terms in ascending k, so
// the rounding sequence is unchanged. The backward sweep consumes x_k in ascending k while the
// unknowns become available in descending order, so it stays sequential.
inline void chol_solve_blocked(const BigMat& L, BigVec& rhs, long prec, int num_threads,
                               size_t block = 96) {
  const size_t N = L.rows;
  if (N == 0) return;
  std::vector<BigFloat> sums(N, BigFloat(prec));
  for (size_t i = 0; i < N; ++i) mpfr_set(sums[i].raw(), rhs[i].raw(), MPFR_RNDN);
  for (size_t j0 = 0; j0 < N; j0 += block) {
    const size_t j1 = std::min(N, j0 + block);
    {
      BigFloat prod(prec);
      for (size_t i = j0; i < j1; ++i) {
        for (size_t k = j0; k < i; ++k) {
          mpfr_mul(prod.raw(), L(i, k).raw(), rhs[k].raw(), MPFR_RNDN);
          mpfr_sub(sums[i].raw(), sums[i].raw(), prod.raw(), MPFR_RNDN);
        }
        mpfr_div(rhs[i].raw(), sums[i].raw(), L(i, i).raw(), MPFR_RNDN);
      }
    }
    if (j1 < N) {
      parallel_for_chunks(N - j1, num_threads, [&](int, size_t a, size_t b) {
        BigFloat prod(prec);
        for (size_t i = j1 + a; i < j1 + b; ++i) {
          for (size_t k = j0; k < j1; ++k) {
            mpfr_mul(prod.raw(), L(i, k).raw(), rhs[k].raw(), MPFR_RNDN);
            mpfr_sub(sums[i].raw(), sums[i].raw(), prod.raw(), MPFR_RNDN);
          }
        }
      });
    }
  }
  BigFloat sum(prec), prod(prec);
  for (size_t ii = N; ii-- > 0;) {
    mpfr_set(sum.raw(), rhs[ii].raw(), MPFR_RNDN);
    for (size_t k = ii + 1; k < N; ++k) {
      mpfr_mul(prod.raw(), L(k, ii).raw(), rhs[k].raw(), MPFR_RNDN);
      mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
    }
    mpfr_div(rhs[ii].raw(), sum.raw(), L(ii, ii).raw(), MPFR_RNDN);
  }
}

}  // namespace sdp0
