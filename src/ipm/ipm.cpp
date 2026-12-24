#include "sdp0/ipm.hpp"
#include "sdp0/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace sdp0 {
namespace {

template <class Fn>
void ipm_parallel_dynamic(size_t count, int num_threads, Fn&& fn) {
  parallel_for_dynamic(count, num_threads, [&](int, size_t idx) { fn(idx); });
}

// Exact MPFR Cholesky for small m x m SPD matrix A = L L^T.
bool small_cholesky(const BigMat& A, BigMat& L, long prec) {
  const size_t m = A.rows;
  L.resize(m, m, prec);
  L.set_zero();
  BigFloat sum(prec), prod(prec);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      mpfr_set(sum.raw(), A(i, j).raw(), MPFR_RNDN);
      for (size_t k = 0; k < j; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), L(j, k).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      if (i == j) {
        if (sum.sgn() <= 0 || sum.is_nan() || sum.is_inf()) return false;
        mpfr_sqrt(L(i, i).raw(), sum.raw(), MPFR_RNDN);
      } else {
        mpfr_div(L(i, j).raw(), sum.raw(), L(j, j).raw(), MPFR_RNDN);
      }
    }
  }
  return true;
}

// Compute A^{-1} = L^{-T} L^{-1} from lower-triangular Cholesky factor L (m x m).
void small_inv_from_chol(const BigMat& L, BigMat& A_inv, long prec) {
  const size_t m = L.rows;
  BigMat Linv(m, m, prec);
  Linv.set_zero();
  BigFloat sum(prec), prod(prec);

  // Invert lower triangular L: Linv * L = I
  for (size_t i = 0; i < m; ++i) {
    mpfr_ui_div(Linv(i, i).raw(), 1, L(i, i).raw(), MPFR_RNDN);
    for (size_t j = 0; j < i; ++j) {
      sum.set_zero();
      for (size_t k = j; k < i; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), Linv(k, j).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(Linv(i, j).raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
    }
  }

  // A_inv = Linv^T * Linv (symmetric)
  A_inv.resize(m, m, prec);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      sum.set_zero();
      for (size_t k = i; k < m; ++k) {
        mpfr_fma(sum.raw(), Linv(k, i).raw(), Linv(k, j).raw(), sum.raw(), MPFR_RNDN);
      }
      mpfr_set(A_inv(i, j).raw(), sum.raw(), MPFR_RNDN);
      if (i != j) mpfr_set(A_inv(j, i).raw(), sum.raw(), MPFR_RNDN);
    }
  }
}

// Solve L L^T x = rhs in place for small p x p lower-triangular L.
void small_chol_solve(const BigMat& L, BigVec& rhs, long prec) {
  const size_t p = L.rows;
  BigFloat sum(prec), prod(prec);
  for (size_t i = 0; i < p; ++i) {
    mpfr_set(sum.raw(), rhs[i].raw(), MPFR_RNDN);
    for (size_t k = 0; k < i; ++k) {
      mpfr_mul(prod.raw(), L(i, k).raw(), rhs[k].raw(), MPFR_RNDN);
      mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
    }
    mpfr_div(rhs[i].raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
  }
  for (size_t ii = p; ii-- > 0;) {
    mpfr_set(sum.raw(), rhs[ii].raw(), MPFR_RNDN);
    for (size_t k = ii + 1; k < p; ++k) {
      mpfr_mul(prod.raw(), L(k, ii).raw(), rhs[k].raw(), MPFR_RNDN);
      mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
    }
    mpfr_div(rhs[ii].raw(), sum.raw(), L(ii, ii).raw(), MPFR_RNDN);
  }
}

// Dense m x m product C = A * B.
void small_matmul(const BigMat& A, const BigMat& B, BigMat& C, long prec) {
  const size_t m = A.rows;
  C.resize(m, m, prec);
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < m; ++j) {
      BigFloat& dst = C(i, j);
      dst.set_zero();
      for (size_t k = 0; k < m; ++k) {
        mpfr_fma(dst.raw(), A(i, k).raw(), B(k, j).raw(), dst.raw(), MPFR_RNDN);
      }
    }
  }
}

// Form W = L^{-1} dM L^{-T} in full working precision (symmetric m x m),
// scale by exact power-of-2 to avoid FP64 overflow/underflow, and compute
// minimum eigenvalue via cyclic Jacobi with relative stopping criterion.
// Returns false if W contains non-finite values (caller falls back to MPFR Cholesky bisection).
bool min_eig_scaled_jacobi(const BigMat& L, const BigMat& dM, BigFloat& lam_out, long prec) {
  const size_t m = L.rows;
  BigMat T(m, m, prec);
  BigFloat sum(prec), prod(prec);

  // Solve L * T = dM
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < m; ++j) {
      mpfr_set(sum.raw(), dM(i, j).raw(), MPFR_RNDN);
      for (size_t k = 0; k < i; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), T(k, j).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(T(i, j).raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
    }
  }

  // Solve W * L^T = T  <=>  L * W^T = T^T
  BigMat W(m, m, prec);
  for (size_t j = 0; j < m; ++j) {
    for (size_t i = 0; i < m; ++i) {
      mpfr_set(sum.raw(), T(i, j).raw(), MPFR_RNDN);
      for (size_t k = 0; k < j; ++k) {
        mpfr_mul(prod.raw(), W(i, k).raw(), L(j, k).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(W(i, j).raw(), sum.raw(), L(j, j).raw(), MPFR_RNDN);
    }
  }

  // Find maximum binary exponent of W to scale exactly into [0.5, 1) before FP64 conversion.
  bool any_nonzero = false;
  mpfr_exp_t max_exp = std::numeric_limits<mpfr_exp_t>::min();
  for (size_t i = 0; i < m; ++i) {
    for (size_t j = 0; j < m; ++j) {
      const BigFloat& w = W(i, j);
      if (w.is_nan() || w.is_inf()) return false;
      if (!w.is_zero()) {
        mpfr_exp_t e = mpfr_get_exp(w.raw());
        if (!any_nonzero || e > max_exp) max_exp = e;
        any_nonzero = true;
      }
    }
  }
  if (!any_nonzero) {
    lam_out.set_zero();
    return true;
  }

  // Convert 2^{-max_exp} * sym(W) into FP64 matrix A (no overflow/underflow possible).
  std::vector<double> A(m * m, 0.0);
  BigFloat scaled(prec);
  double norm_f2 = 0.0;
  for (size_t i = 0; i < m; ++i) {
    mpfr_mul_2si(scaled.raw(), W(i, i).raw(), -max_exp, MPFR_RNDN);
    double d = scaled.to_double();
    if (!std::isfinite(d)) return false;
    A[i * m + i] = d;
    norm_f2 += d * d;
    for (size_t j = i + 1; j < m; ++j) {
      mpfr_add(sum.raw(), W(i, j).raw(), W(j, i).raw(), MPFR_RNDN);
      mpfr_mul_2si(scaled.raw(), sum.raw(), -max_exp - 1, MPFR_RNDN);
      double v = scaled.to_double();
      if (!std::isfinite(v)) return false;
      A[i * m + j] = v;
      A[j * m + i] = v;
      norm_f2 += 2.0 * v * v;
    }
  }

  double lam_scaled = 0.0;
  if (m == 1) {
    lam_scaled = A[0];
  } else if (m == 2) {
    const double tr = A[0] + A[3];
    const double diff = A[0] - A[3];
    const double disc = std::hypot(diff, 2.0 * A[1]);
    lam_scaled = 0.5 * (tr - disc);
  } else {
    // Cyclic Jacobi with relative stopping criterion off <= 1e-32 * ||A||_F^2.
    const double stop_tol = 1e-32 * norm_f2;
    for (int sweep = 0; sweep < 50; ++sweep) {
      double off = 0.0;
      for (size_t p = 0; p < m; ++p)
        for (size_t q = p + 1; q < m; ++q) off += A[p * m + q] * A[p * m + q];
      if (off <= stop_tol) break;

      for (size_t p = 0; p < m; ++p) {
        for (size_t q = p + 1; q < m; ++q) {
          const double apq = A[p * m + q];
          if (std::abs(apq) <= 1e-18 * (std::abs(A[p * m + p]) + std::abs(A[q * m + q]))) continue;
          const double tau = (A[q * m + q] - A[p * m + p]) / (2.0 * apq);
          const double t = (tau >= 0.0) ? (1.0 / (tau + std::hypot(1.0, tau)))
                                        : (-1.0 / (-tau + std::hypot(1.0, tau)));
          const double c = 1.0 / std::hypot(1.0, t);
          const double s = t * c;

          const double app = A[p * m + p];
          const double aqq = A[q * m + q];
          A[p * m + p] = app - t * apq;
          A[q * m + q] = aqq + t * apq;
          A[p * m + q] = 0.0;
          A[q * m + p] = 0.0;

          for (size_t r = 0; r < m; ++r) {
            if (r == p || r == q) continue;
            const double arp = A[r * m + p];
            const double arq = A[r * m + q];
            const double nrp = c * arp - s * arq;
            const double nrq = s * arp + c * arq;
            A[r * m + p] = A[p * m + r] = nrp;
            A[r * m + q] = A[q * m + r] = nrq;
          }
        }
      }
    }

    lam_scaled = A[0];
    for (size_t i = 1; i < m; ++i) lam_scaled = std::min(lam_scaled, A[i * m + i]);
  }

  if (!std::isfinite(lam_scaled)) return false;
  lam_out.set_d(lam_scaled);
  mpfr_mul_2si(lam_out.raw(), lam_out.raw(), max_exp, MPFR_RNDN);
  return true;
}

// Fallback bisection on alpha in [0, upper] for a single PSD block using exact MPFR Cholesky.
BigFloat bisect_block_step(const BigMat& M, const BigMat& dM, const BigFloat& upper,
                           const BigFloat& gamma, long prec) {
  const size_t m = M.rows;
  auto is_pd = [&](const BigFloat& a) -> bool {
    BigMat Mnew(m, m, prec), Ltmp;
    for (size_t r = 0; r < m; ++r) {
      for (size_t c = 0; c <= r; ++c) {
        mpfr_fma(Mnew(r, c).raw(), a.raw(), dM(r, c).raw(), M(r, c).raw(), MPFR_RNDN);
        if (r != c) mpfr_set(Mnew(c, r).raw(), Mnew(r, c).raw(), MPFR_RNDN);
      }
    }
    return small_cholesky(Mnew, Ltmp, prec);
  };

  if (is_pd(upper)) return upper;

  BigFloat lo(prec), hi(prec), mid(prec);
  lo.set_zero();
  mpfr_set(hi.raw(), upper.raw(), MPFR_RNDN);
  for (int it = 0; it < 64; ++it) {
    mpfr_add(mid.raw(), lo.raw(), hi.raw(), MPFR_RNDN);
    mpfr_mul_2si(mid.raw(), mid.raw(), -1, MPFR_RNDN);
    if (is_pd(mid)) {
      mpfr_set(lo.raw(), mid.raw(), MPFR_RNDN);
    } else {
      mpfr_set(hi.raw(), mid.raw(), MPFR_RNDN);
    }
  }
  mpfr_mul(lo.raw(), lo.raw(), gamma.raw(), MPFR_RNDN);
  return lo;
}

// Build exact SDPB degree-0 Schur block S_j:
//   (S_j)_{(r,s),(u,v)} = (1/4) * (Xinv_su Y_vr + Xinv_sv Y_ur + Xinv_ru Y_vs + Xinv_rv Y_us)
// in SDPB column-major upper-triangular order.
void build_sdpb_S_block(const BigMat& Xinv, const BigMat& Y, BigMat& S, long prec) {
  const size_t m = Xinv.rows;
  const size_t p_size = sdpb_tri_size(m);
  S.resize(p_size, p_size, prec);

  std::vector<std::pair<size_t, size_t>> idx;
  idx.reserve(p_size);
  for (size_t s = 0; s < m; ++s) {
    for (size_t r = 0; r <= s; ++r) idx.emplace_back(r, s);
  }

  BigFloat acc(prec), prod(prec);
  for (size_t p = 0; p < p_size; ++p) {
    const size_t r = idx[p].first;
    const size_t s = idx[p].second;
    for (size_t q = 0; q <= p; ++q) {
      const size_t u = idx[q].first;
      const size_t v = idx[q].second;
      mpfr_mul(acc.raw(), Xinv(s, u).raw(), Y(v, r).raw(), MPFR_RNDN);
      mpfr_fma(acc.raw(), Xinv(s, v).raw(), Y(u, r).raw(), acc.raw(), MPFR_RNDN);
      mpfr_fma(acc.raw(), Xinv(r, u).raw(), Y(v, s).raw(), acc.raw(), MPFR_RNDN);
      mpfr_fma(acc.raw(), Xinv(r, v).raw(), Y(u, s).raw(), acc.raw(), MPFR_RNDN);
      mpfr_mul_2si(acc.raw(), acc.raw(), -2, MPFR_RNDN);  // divide by 4
      mpfr_set(S(p, q).raw(), acc.raw(), MPFR_RNDN);
      if (p != q) mpfr_set(S(q, p).raw(), acc.raw(), MPFR_RNDN);
    }
  }
}

struct SearchDir {
  BigVec dx_lp;
  BigVec dX_lp;
  BigVec dY_lp;
  std::vector<BigVec> dx_psd;
  std::vector<BigMat> dX_psd;
  std::vector<BigMat> dY_psd;
  BigVec dy;
};

// Compute smallest eigenvalue of symmetric m x m matrix M in FP64 (power-of-2 scaled).
double small_min_eig_sym(const BigMat& M, long prec) {
  const size_t m = M.rows;
  if (m == 0) return 0.0;
  if (m == 1) return M(0, 0).to_double();
  BigMat eye(m, m, prec);
  for (size_t i = 0; i < m; ++i) eye(i, i).set_si(1);
  BigFloat lam(prec);
  if (min_eig_scaled_jacobi(eye, M, lam, prec)) return lam.to_double();
  return 0.0;
}

// Compute compressed block factor L_tilde (r x r lower tri) of W = E^T (L L^T)^{-1} E
// using sparse 1-nnz-per-row representation (E_rep, E_lambda).
// Returns false if W is not numerically SPD.
bool build_compressed_L_tilde(const BigMat& L, const PsdBlock& blk, BigMat& L_tilde, long prec) {
  const size_t p = blk.num_rows;
  const size_t r = blk.compressed_rows;
  if (r == 0) {
    L_tilde.resize(0, 0, prec);
    return true;
  }
  // Solve L * G = E (G is p x r); column c of E is non-zero only at rows i with E_rep[i] == c,
  // so G(i, c) == 0 identically for all i < first_row[c].
  std::vector<size_t> first_row(r, p);
  for (size_t i = 0; i < p; ++i) {
    const int32_t rep = blk.E_rep[i];
    if (rep >= 0 && first_row[static_cast<size_t>(rep)] == p) {
      first_row[static_cast<size_t>(rep)] = i;
    }
  }
  BigMat G(p, r, prec);
  G.set_zero();
  BigFloat sum(prec), prod(prec);
  for (size_t c = 0; c < r; ++c) {
    const size_t i0 = first_row[c];
    for (size_t i = i0; i < p; ++i) {
      if (blk.E_rep[i] == static_cast<int32_t>(c)) {
        mpfr_set(sum.raw(), blk.E_lambda[i].raw(), MPFR_RNDN);
      } else {
        sum.set_zero();
      }
      for (size_t k = i0; k < i; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), G(k, c).raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(G(i, c).raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
    }
  }
  // W = G^T * G (r x r symmetric SPD)
  BigMat W(r, r, prec);
  for (size_t i = 0; i < r; ++i) {
    for (size_t j = 0; j <= i; ++j) {
      sum.set_zero();
      const size_t k0 = std::max(first_row[i], first_row[j]);
      for (size_t k = k0; k < p; ++k) {
        mpfr_fma(sum.raw(), G(k, i).raw(), G(k, j).raw(), sum.raw(), MPFR_RNDN);
      }
      mpfr_set(W(i, j).raw(), sum.raw(), MPFR_RNDN);
      if (i != j) mpfr_set(W(j, i).raw(), sum.raw(), MPFR_RNDN);
    }
  }
  return small_cholesky(W, L_tilde, prec);
}

// Solve one Newton step (predictor or corrector) reusing factored L_j and L_Q.
// Takes `target = beta * mu` and optional `dX_aff, dY_aff` (nullptr for predictor),
// forming X^{-1}(target*I - X*Y - P*Y - dX_aff*dY_aff) = target*X^{-1} - Y - X^{-1}(P*Y + dX_aff*dY_aff)
// analytically to avoid O(1/mu) amplification of X*Y rounding errors!
void compute_search_direction(const SdpProblem& prob, LinearAlgebraBackend& backend,
                              const std::vector<size_t>& psd_order,
                              const BigVec& X_lp, const BigVec& Y_lp, const BigVec& P_lp,
                              const BigVec& d_lp,
                              const std::vector<BigMat>& Xinv_psd,
                              const std::vector<BigMat>& Y_psd,
                              const std::vector<BigMat>& P_psd,
                              const std::vector<BigVec>& d_psd,
                              const std::vector<PsdBlockFactor>& psd_factors,
                              const BigVec& p_res, const BigMat& L_Q,
                              const BigFloat& target_mu,
                              const SearchDir* aff_dir,
                              SearchDir& dir, long prec,
                              DirTimings* dir_timings = nullptr) {
  struct CleanupTimer {
    DirTimings* dt = nullptr;
    double t_mark = 0.0;
    ~CleanupTimer() {
      if (dt && t_mark > 0.0) dt->alloc_free_sec += wall_seconds() - t_mark;
    }
  };
  CleanupTimer cleanup_timer{dir_timings, 0.0};

  const double t_rhs0 = dir_timings ? wall_seconds() : 0.0;
  const size_t N = prob.num_vars;
  const size_t num_lp = prob.lp_c.size();
  const size_t num_psd = prob.psd_blocks.size();
  const int nt = backend.num_threads();

  auto add_backend_delta = [&](const BackendDirProfile& p0, const BackendDirProfile& p1,
                               double wall_fallback) {
    if (!dir_timings) return;
    const double dh = p1.host_blk_sec - p0.host_blk_sec;
    const double db = p1.b_bt_sec - p0.b_bt_sec;
    const double dx = p1.xfer_sec - p0.xfer_sec;
    const double ds = p1.sync_sec - p0.sync_sec;
    const double sub = dh + db + dx + ds;
    if (sub > 0.0) {
      dir_timings->host_blk_sec += dh;
      dir_timings->b_bt_sec += db;
      dir_timings->xfer_sec += dx;
      dir_timings->sync_sec += ds;
      if (wall_fallback > sub) {
        dir_timings->backend_ovh_sec += (wall_fallback - sub);
      }
    } else {
      dir_timings->b_bt_sec += wall_fallback;
    }
  };

  BigVec Z_lp(num_lp, prec), r_dual_lp(num_lp, prec), w_lp(num_lp, prec);
  {
    BigFloat tmp(prec), term(prec);
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_mul(term.raw(), P_lp[k].raw(), Y_lp[k].raw(), MPFR_RNDN);
      if (aff_dir != nullptr) {
        mpfr_fma(term.raw(), aff_dir->dX_lp[k].raw(), aff_dir->dY_lp[k].raw(), term.raw(), MPFR_RNDN);
      }
      mpfr_sub(tmp.raw(), target_mu.raw(), term.raw(), MPFR_RNDN);
      mpfr_div(tmp.raw(), tmp.raw(), X_lp[k].raw(), MPFR_RNDN);
      mpfr_sub(Z_lp[k].raw(), tmp.raw(), Y_lp[k].raw(), MPFR_RNDN);

      mpfr_sub(r_dual_lp[k].raw(), Z_lp[k].raw(), d_lp[k].raw(), MPFR_RNDN);
      mpfr_mul(tmp.raw(), X_lp[k].raw(), r_dual_lp[k].raw(), MPFR_RNDN);
      mpfr_div(w_lp[k].raw(), tmp.raw(), Y_lp[k].raw(), MPFR_RNDN);
    }
  }

  std::vector<BigMat> Z_psd(num_psd);
  std::vector<BigVec> r_dual_psd(num_psd), w_psd(num_psd);
  ipm_parallel_dynamic(num_psd, nt, [&](size_t pos) {
    const size_t j = psd_order[pos];
    const size_t m = prob.psd_blocks[j].dim;
    const size_t p_size = prob.psd_blocks[j].num_rows;
    BigFloat tmp(prec), term(prec);

    BigMat PY(m, m, prec);
    small_matmul(P_psd[j], Y_psd[j], PY, prec);
    if (aff_dir != nullptr) {
      BigMat dXdY(m, m, prec);
      small_matmul(aff_dir->dX_psd[j], aff_dir->dY_psd[j], dXdY, prec);
      for (size_t r = 0; r < m; ++r)
        for (size_t c = 0; c < m; ++c)
          mpfr_add(PY(r, c).raw(), PY(r, c).raw(), dXdY(r, c).raw(), MPFR_RNDN);
    }
    BigMat Xinv_PY(m, m, prec);
    small_matmul(Xinv_psd[j], PY, Xinv_PY, prec);

    Z_psd[j].resize(m, m, prec);
    r_dual_psd[j].resize(p_size, prec);
    w_psd[j].resize(p_size, prec);
    for (size_t r = 0; r < m; ++r) {
      for (size_t c = 0; c <= r; ++c) {
        if (r == c) {
          mpfr_mul(tmp.raw(), target_mu.raw(), Xinv_psd[j](r, r).raw(), MPFR_RNDN);
          mpfr_sub(tmp.raw(), tmp.raw(), Y_psd[j](r, r).raw(), MPFR_RNDN);
          mpfr_sub(Z_psd[j](r, r).raw(), tmp.raw(), Xinv_PY(r, r).raw(), MPFR_RNDN);
        } else {
          mpfr_mul(tmp.raw(), target_mu.raw(), Xinv_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_sub(tmp.raw(), tmp.raw(), Y_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_add(term.raw(), Xinv_PY(r, c).raw(), Xinv_PY(c, r).raw(), MPFR_RNDN);
          mpfr_mul_2si(term.raw(), term.raw(), -1, MPFR_RNDN);
          mpfr_sub(tmp.raw(), tmp.raw(), term.raw(), MPFR_RNDN);
          mpfr_set(Z_psd[j](r, c).raw(), tmp.raw(), MPFR_RNDN);
          mpfr_set(Z_psd[j](c, r).raw(), tmp.raw(), MPFR_RNDN);
        }
      }
    }

    size_t idx = 0;
    for (size_t s = 0; s < m; ++s) {
      for (size_t r = 0; r <= s; ++r, ++idx) {
        mpfr_sub(r_dual_psd[j][idx].raw(), Z_psd[j](r, s).raw(), d_psd[j][idx].raw(), MPFR_RNDN);
        mpfr_set(w_psd[j][idx].raw(), r_dual_psd[j][idx].raw(), MPFR_RNDN);
      }
    }
    small_chol_solve(psd_factors[j].L, w_psd[j], prec);
  });
  if (dir_timings) dir_timings->host_blk_sec += wall_seconds() - t_rhs0;

  // Schur RHS: dy = Q^{-1} (p - B^T w)
  struct ScopedDirProfiling {
    LinearAlgebraBackend& b;
    bool active;
    ScopedDirProfiling(LinearAlgebraBackend& backend_ref, bool enable)
        : b(backend_ref), active(enable) {
      if (active) b.set_dir_profiling(true);
    }
    ~ScopedDirProfiling() {
      if (active) b.set_dir_profiling(false);
    }
  };

  BigVec Bt_w;
  {
    const BackendDirProfile p0 = dir_timings ? backend.dir_profile() : BackendDirProfile{};
    const double t_bt0 = dir_timings ? wall_seconds() : 0.0;
    {
      ScopedDirProfiling prof_guard(backend, dir_timings != nullptr);
      backend.apply_BT(w_lp, w_psd, Bt_w, prec);
    }
    if (dir_timings) {
      const double t_bt1 = wall_seconds();
      add_backend_delta(p0, backend.dir_profile(), t_bt1 - t_bt0);
    }
  }
  const double t_sol0 = dir_timings ? wall_seconds() : 0.0;
  dir.dy.resize(N, prec);
  for (size_t i = 0; i < N; ++i) {
    mpfr_sub(dir.dy[i].raw(), p_res[i].raw(), Bt_w[i].raw(), MPFR_RNDN);
  }
  backend.cholesky_solve(L_Q, dir.dy, prec);
  if (dir_timings) dir_timings->host_blk_sec += wall_seconds() - t_sol0;

  // Back-substitution: B * dy
  BigVec B_dy_lp;
  std::vector<BigVec> B_dy_psd;
  {
    const BackendDirProfile p0 = dir_timings ? backend.dir_profile() : BackendDirProfile{};
    const double t_b0 = dir_timings ? wall_seconds() : 0.0;
    {
      ScopedDirProfiling prof_guard(backend, dir_timings != nullptr);
      backend.apply_B(dir.dy, B_dy_lp, B_dy_psd, prec);
    }
    if (dir_timings) {
      const double t_b1 = wall_seconds();
      add_backend_delta(p0, backend.dir_profile(), t_b1 - t_b0);
    }
  }

  // LP back-sub
  const double t_rec0 = dir_timings ? wall_seconds() : 0.0;
  dir.dx_lp.resize(num_lp, prec);
  dir.dX_lp.resize(num_lp, prec);
  dir.dY_lp.resize(num_lp, prec);
  {
    BigFloat tmp(prec);
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_add(tmp.raw(), r_dual_lp[k].raw(), B_dy_lp[k].raw(), MPFR_RNDN);
      mpfr_mul(tmp.raw(), tmp.raw(), X_lp[k].raw(), MPFR_RNDN);
      mpfr_div(dir.dx_lp[k].raw(), tmp.raw(), Y_lp[k].raw(), MPFR_RNDN);
      mpfr_add(dir.dX_lp[k].raw(), P_lp[k].raw(), dir.dx_lp[k].raw(), MPFR_RNDN);
      mpfr_sub(dir.dY_lp[k].raw(), d_lp[k].raw(), B_dy_lp[k].raw(), MPFR_RNDN);
    }
  }

  // PSD back-sub (parallelized with LPT dynamic dispatch).
  dir.dx_psd.resize(num_psd);
  dir.dX_psd.resize(num_psd);
  dir.dY_psd.resize(num_psd);
  ipm_parallel_dynamic(num_psd, nt, [&](size_t pos) {
    const size_t j = psd_order[pos];
    const size_t m = prob.psd_blocks[j].dim;
    const size_t p_size = prob.psd_blocks[j].num_rows;
    BigFloat tmp(prec);
    dir.dx_psd[j].resize(p_size, prec);
    for (size_t p = 0; p < p_size; ++p) {
      mpfr_add(dir.dx_psd[j][p].raw(), r_dual_psd[j][p].raw(), B_dy_psd[j][p].raw(), MPFR_RNDN);
    }
    small_chol_solve(psd_factors[j].L, dir.dx_psd[j], prec);

    BigMat A_dx(m, m, prec);
    dir.dX_psd[j].resize(m, m, prec);
    size_t idx = 0;
    for (size_t s = 0; s < m; ++s) {
      for (size_t r = 0; r <= s; ++r, ++idx) {
        if (r == s) {
          mpfr_set(A_dx(r, r).raw(), dir.dx_psd[j][idx].raw(), MPFR_RNDN);
          mpfr_add(dir.dX_psd[j](r, r).raw(), P_psd[j](r, r).raw(), A_dx(r, r).raw(), MPFR_RNDN);
        } else {
          mpfr_mul_2si(A_dx(r, s).raw(), dir.dx_psd[j][idx].raw(), -1, MPFR_RNDN);
          mpfr_set(A_dx(s, r).raw(), A_dx(r, s).raw(), MPFR_RNDN);
          mpfr_add(dir.dX_psd[j](r, s).raw(), P_psd[j](r, s).raw(), A_dx(r, s).raw(), MPFR_RNDN);
          mpfr_set(dir.dX_psd[j](s, r).raw(), dir.dX_psd[j](r, s).raw(), MPFR_RNDN);
        }
      }
    }

    BigMat Adx_Y(m, m, prec), Xinv_Adx_Y(m, m, prec);
    small_matmul(A_dx, Y_psd[j], Adx_Y, prec);
    small_matmul(Xinv_psd[j], Adx_Y, Xinv_Adx_Y, prec);

    dir.dY_psd[j].resize(m, m, prec);
    for (size_t r = 0; r < m; ++r) {
      mpfr_sub(dir.dY_psd[j](r, r).raw(), Z_psd[j](r, r).raw(), Xinv_Adx_Y(r, r).raw(), MPFR_RNDN);
      for (size_t c = r + 1; c < m; ++c) {
        mpfr_add(tmp.raw(), Xinv_Adx_Y(r, c).raw(), Xinv_Adx_Y(c, r).raw(), MPFR_RNDN);
        mpfr_mul_2si(tmp.raw(), tmp.raw(), -1, MPFR_RNDN);
        mpfr_sub(tmp.raw(), Z_psd[j](r, c).raw(), tmp.raw(), MPFR_RNDN);
        mpfr_set(dir.dY_psd[j](r, c).raw(), tmp.raw(), MPFR_RNDN);
        mpfr_set(dir.dY_psd[j](c, r).raw(), tmp.raw(), MPFR_RNDN);
      }
    }
  });
  if (dir_timings) {
    const double t_end = wall_seconds();
    dir_timings->host_blk_sec += t_end - t_rec0;
    cleanup_timer.t_mark = t_end;
  }
}

// Compute maximum feasible damped step length alpha in (0, 1] such that M + alpha * dM > 0
// across all LP scalars and PSD blocks, with full-precision Cholesky verification.
BigFloat compute_step_length(const BigVec& M_lp, const BigVec& dM_lp,
                             const std::vector<BigMat>& M_psd,
                             const std::vector<BigMat>& L_psd,
                             const std::vector<BigMat>& dM_psd,
                             const std::vector<size_t>& psd_order,
                             const BigFloat& gamma, long prec, int num_threads,
                             bool verify_pd = true) {
  BigFloat alpha(prec);
  alpha.set_si(1);
  BigFloat cand(prec), neg_d(prec);

  // 1. Exact full-precision step bound over all 1x1 LP rows.
  for (size_t k = 0; k < M_lp.size(); ++k) {
    if (dM_lp[k].sgn() < 0) {
      mpfr_neg(neg_d.raw(), dM_lp[k].raw(), MPFR_RNDN);
      mpfr_mul(cand.raw(), gamma.raw(), M_lp[k].raw(), MPFR_RNDN);
      mpfr_div(cand.raw(), cand.raw(), neg_d.raw(), MPFR_RNDN);
      if (mpfr_cmp(cand.raw(), alpha.raw()) < 0) {
        mpfr_set(alpha.raw(), cand.raw(), MPFR_RNDN);
      }
    }
  }

  // 2. PSD blocks (parallelized with LPT dynamic dispatch): full-precision L^{-1} dM L^{-T} +
  //    power-of-2-scaled Jacobi min eigenvalue, with MPFR Cholesky bisection fallback.
  const size_t num_psd = M_psd.size();
  if (num_psd > 0) {
    std::vector<BigFloat> blk_alphas(num_psd, BigFloat(prec));
    for (size_t j = 0; j < num_psd; ++j) blk_alphas[j].set_si(1);
    ipm_parallel_dynamic(num_psd, num_threads, [&](size_t pos) {
      const size_t j = psd_order[pos];
      BigFloat lam(prec), neg_lam(prec), c(prec);
      if (min_eig_scaled_jacobi(L_psd[j], dM_psd[j], lam, prec)) {
        if (lam.sgn() < 0) {
          mpfr_neg(neg_lam.raw(), lam.raw(), MPFR_RNDN);
          mpfr_div(c.raw(), gamma.raw(), neg_lam.raw(), MPFR_RNDN);
          if (mpfr_cmp(c.raw(), blk_alphas[j].raw()) < 0) {
            mpfr_set(blk_alphas[j].raw(), c.raw(), MPFR_RNDN);
          }
        }
      } else {
        BigFloat one_hi(prec);
        one_hi.set_si(1);
        c = bisect_block_step(M_psd[j], dM_psd[j], one_hi, gamma, prec);
        if (mpfr_cmp(c.raw(), blk_alphas[j].raw()) < 0) {
          mpfr_set(blk_alphas[j].raw(), c.raw(), MPFR_RNDN);
        }
      }
    });
    for (size_t j = 0; j < num_psd; ++j) {
      if (mpfr_cmp(blk_alphas[j].raw(), alpha.raw()) < 0) {
        mpfr_set(alpha.raw(), blk_alphas[j].raw(), MPFR_RNDN);
      }
    }
  }

  if (alpha.sgn() <= 0) {
    alpha.set_zero();
    return alpha;
  }
  if (!verify_pd) return alpha;

  // 3. Full-precision positivity verification (LP + PSD Cholesky); backtrack if needed.
  for (int attempt = 0; attempt < 64; ++attempt) {
    bool ok = true;
    BigFloat v(prec);
    for (size_t k = 0; k < M_lp.size() && ok; ++k) {
      mpfr_fma(v.raw(), alpha.raw(), dM_lp[k].raw(), M_lp[k].raw(), MPFR_RNDN);
      if (v.sgn() <= 0) ok = false;
    }
    if (ok && num_psd > 0) {
      std::atomic<bool> psd_ok{true};
      ipm_parallel_dynamic(num_psd, num_threads, [&](size_t pos) {
        if (!psd_ok.load(std::memory_order_relaxed)) return;
        const size_t j = psd_order[pos];
        const size_t m = M_psd[j].rows;
        BigMat Mnew(m, m, prec), Ltmp;
        for (size_t r = 0; r < m; ++r) {
          for (size_t c = 0; c <= r; ++c) {
            mpfr_fma(Mnew(r, c).raw(), alpha.raw(), dM_psd[j](r, c).raw(), M_psd[j](r, c).raw(),
                     MPFR_RNDN);
            if (r != c) mpfr_set(Mnew(c, r).raw(), Mnew(r, c).raw(), MPFR_RNDN);
          }
        }
        if (!small_cholesky(Mnew, Ltmp, prec)) psd_ok.store(false, std::memory_order_relaxed);
      });
      ok = psd_ok.load();
    }
    if (ok) return alpha;
    BigFloat shrink(prec);
    shrink.set_d(0.8);
    mpfr_mul(alpha.raw(), alpha.raw(), shrink.raw(), MPFR_RNDN);
  }
  alpha.set_zero();
  return alpha;
}

}  // namespace

SolveResult solve_sdp(const SdpProblem& problem, LinearAlgebraBackend& backend,
                      const SolverOptions& opts) {
  const double t_start = wall_seconds();
  const long prec = opts.precision_bits;
  const size_t N = problem.num_vars;
  const size_t num_lp = problem.lp_c.size();
  const size_t num_psd = problem.psd_blocks.size();
  const int nt = backend.num_threads();

  backend.init(problem);
  backend.set_dir_profiling(false);
  backend.reset_dir_profile();
  const bool enable_dir_prof = opts.profile_dir || (opts.verbosity >= 2);

  // Pre-sort PSD blocks by descending dimension for LPT dynamic load balancing.
  std::vector<size_t> psd_order(num_psd);
  for (size_t j = 0; j < num_psd; ++j) psd_order[j] = j;
  std::stable_sort(psd_order.begin(), psd_order.end(), [&](size_t a, size_t b) {
    return problem.psd_blocks[a].dim > problem.psd_blocks[b].dim;
  });

  // Strictly opt-in adaptive precision schedule.
  // NEVER active unless opts.adaptive_precision == true.
  long work_prec = prec;
  if (opts.adaptive_precision && prec > 256) {
    work_prec = std::max<long>(256, ((prec / 2 + 63) / 64) * 64);
    if (work_prec > prec) work_prec = prec;
  }
  auto promote_work_prec = [&](long min_target, const char* why) {
    if (work_prec >= prec) return;
    long next = std::min(prec, std::max(min_target, ((work_prec + work_prec / 2 + 63) / 64) * 64));
    if (next <= work_prec) next = prec;
    if (opts.verbosity >= 1) {
      std::printf("  [adaptivePrecision] promoting work_prec %ld -> %ld bits (%s)\n", work_prec,
                  next, why);
      std::fflush(stdout);
    }
    work_prec = next;
  };

  // Parse threshold & heuristic parameters at full working precision.
  BigFloat gap_thresh(prec), p_err_thresh(prec), d_err_thresh(prec);
  BigFloat omega_p(prec), omega_d(prec);
  BigFloat beta_feas(prec), beta_infeas(prec), gamma_step(prec), max_comp(prec);
  BigFloat min_p_step(prec), min_d_step(prec);
  gap_thresh.set_str(opts.duality_gap_threshold);
  p_err_thresh.set_str(opts.primal_error_threshold);
  d_err_thresh.set_str(opts.dual_error_threshold);
  omega_p.set_str(opts.initial_matrix_scale_primal);
  omega_d.set_str(opts.initial_matrix_scale_dual);
  beta_feas.set_str(opts.feasible_centering_parameter);
  beta_infeas.set_str(opts.infeasible_centering_parameter);
  gamma_step.set_str(opts.step_length_reduction);
  max_comp.set_str(opts.max_complementarity);
  min_p_step.set_str(opts.min_primal_step);
  min_d_step.set_str(opts.min_dual_step);

  // Initial point: hot-start checkpoint if provided, else exact SDPB initial point
  // (x = 0, X = Omega_P * I, y = 0, Y = Omega_D * I).
  BigVec x_lp(num_lp, prec), X_lp(num_lp, prec), Y_lp(num_lp, prec);
  std::vector<BigVec> x_psd(num_psd);
  std::vector<BigMat> X_psd(num_psd), Y_psd(num_psd);
  BigVec y(N, prec);

  if (opts.initial_state != nullptr && opts.initial_state->valid) {
    const SolverState& init = *opts.initial_state;
    if (init.y.size() != N || init.x_lp.size() != num_lp || init.X_lp.size() != num_lp ||
        init.Y_lp.size() != num_lp || init.x_psd.size() != num_psd ||
        init.X_psd.size() != num_psd || init.Y_psd.size() != num_psd) {
      throw std::runtime_error("solve_sdp: initial_state dimensions do not match problem");
    }
    for (size_t i = 0; i < N; ++i) mpfr_set(y[i].raw(), init.y[i].raw(), MPFR_RNDN);
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_set(x_lp[k].raw(), init.x_lp[k].raw(), MPFR_RNDN);
      mpfr_set(X_lp[k].raw(), init.X_lp[k].raw(), MPFR_RNDN);
      mpfr_set(Y_lp[k].raw(), init.Y_lp[k].raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      const size_t p_size = problem.psd_blocks[j].num_rows;
      x_psd[j].resize(p_size, prec);
      X_psd[j].resize(m, m, prec);
      Y_psd[j].resize(m, m, prec);
      for (size_t p = 0; p < p_size; ++p)
        mpfr_set(x_psd[j][p].raw(), init.x_psd[j][p].raw(), MPFR_RNDN);
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < m; ++c) {
          mpfr_set(X_psd[j](r, c).raw(), init.X_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_set(Y_psd[j](r, c).raw(), init.Y_psd[j](r, c).raw(), MPFR_RNDN);
        }
      }
    }
  } else {
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_set(X_lp[k].raw(), omega_p.raw(), MPFR_RNDN);
      mpfr_set(Y_lp[k].raw(), omega_d.raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      x_psd[j].resize(problem.psd_blocks[j].num_rows, prec);
      X_psd[j].resize(m, m, prec);
      Y_psd[j].resize(m, m, prec);
      for (size_t r = 0; r < m; ++r) {
        mpfr_set(X_psd[j](r, r).raw(), omega_p.raw(), MPFR_RNDN);
        mpfr_set(Y_psd[j](r, r).raw(), omega_d.raw(), MPFR_RNDN);
      }
    }
  }

  double last_ckpt_time = t_start;
  auto snapshot_state = [&]() -> SolverState {
    SolverState st;
    st.x_lp = x_lp;
    st.X_lp = X_lp;
    st.Y_lp = Y_lp;
    st.x_psd = x_psd;
    st.X_psd = X_psd;
    st.Y_psd = Y_psd;
    st.y = y;
    st.valid = true;
    return st;
  };

  SolveResult result;
  DirTimings* dir_prof_ptr = enable_dir_prof ? &result.timings.dir : nullptr;
  result.primal_objective.set_prec_zero(prec);
  result.dual_objective.set_prec_zero(prec);
  result.duality_gap.set_prec_zero(prec);
  result.primal_error.set_prec_zero(prec);
  result.dual_error.set_prec_zero(prec);

  if (opts.verbosity >= 1) {
    std::printf(
        "\n          time    mu     P-obj       D-obj      gap         P-err       p-err       "
        "D-err      P-step   D-step   beta\n");
    std::printf(
        "----------------------------------------------------------------------------------------"
        "-----------------------------\n");
    std::fflush(stdout);
  }

  // Reusable per-iteration buffers.
  BigVec P_lp(num_lp, prec), d_lp(num_lp, prec), p_res(N, prec);
  std::vector<BigMat> P_psd(num_psd);
  std::vector<BigVec> d_psd(num_psd);
  for (size_t j = 0; j < num_psd; ++j) {
    P_psd[j].resize(problem.psd_blocks[j].dim, problem.psd_blocks[j].dim, prec);
    d_psd[j].resize(problem.psd_blocks[j].num_rows, prec);
  }

  BigVec lp_inv_s(num_lp, prec);
  std::vector<BigMat> L_X_psd(num_psd), L_Y_psd(num_psd), Xinv_psd(num_psd);
  std::vector<PsdBlockFactor> psd_factors(num_psd);
  BigMat Q(N, N, prec), L_Q(N, N, prec);

  BigFloat tmp(prec), abs_v(prec), one_bf(prec);
  one_bf.set_si(1);

  bool prev_primal_step_one = false;
  bool prev_dual_step_one = false;

  for (long iter = 1;; ++iter) {
    const double t_res0 = wall_seconds();

    // 1. Compute residuals: P = A(x) - X, p = b - B^T x, d = c - A*(Y) - B y.
    BigVec Bt_x;
    backend.apply_BT(x_lp, x_psd, Bt_x, prec);
    BigFloat p_err_max(prec);
    p_err_max.set_zero();
    for (size_t i = 0; i < N; ++i) {
      mpfr_sub(p_res[i].raw(), problem.b[i].raw(), Bt_x[i].raw(), MPFR_RNDN);
      mpfr_abs(abs_v.raw(), p_res[i].raw(), MPFR_RNDN);
      if (mpfr_cmp(abs_v.raw(), p_err_max.raw()) > 0) mpfr_set(p_err_max.raw(), abs_v.raw(), MPFR_RNDN);
    }

    BigVec B_y_lp;
    std::vector<BigVec> B_y_psd;
    backend.apply_B(y, B_y_lp, B_y_psd, prec);

    BigFloat P_err_max(prec), D_err_max(prec);
    P_err_max.set_zero();
    D_err_max.set_zero();

    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_sub(P_lp[k].raw(), x_lp[k].raw(), X_lp[k].raw(), MPFR_RNDN);
      mpfr_abs(abs_v.raw(), P_lp[k].raw(), MPFR_RNDN);
      if (mpfr_cmp(abs_v.raw(), P_err_max.raw()) > 0) mpfr_set(P_err_max.raw(), abs_v.raw(), MPFR_RNDN);

      mpfr_sub(d_lp[k].raw(), problem.lp_c[k].raw(), Y_lp[k].raw(), MPFR_RNDN);
      mpfr_sub(d_lp[k].raw(), d_lp[k].raw(), B_y_lp[k].raw(), MPFR_RNDN);
      mpfr_abs(abs_v.raw(), d_lp[k].raw(), MPFR_RNDN);
      if (mpfr_cmp(abs_v.raw(), D_err_max.raw()) > 0) mpfr_set(D_err_max.raw(), abs_v.raw(), MPFR_RNDN);
    }

    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      size_t idx = 0;
      for (size_t s = 0; s < m; ++s) {
        for (size_t r = 0; r <= s; ++r, ++idx) {
          // P_j = A(x_j) - X_j
          if (r == s) {
            mpfr_sub(P_psd[j](r, r).raw(), x_psd[j][idx].raw(), X_psd[j](r, r).raw(), MPFR_RNDN);
          } else {
            mpfr_mul_2si(tmp.raw(), x_psd[j][idx].raw(), -1, MPFR_RNDN);
            mpfr_sub(P_psd[j](r, s).raw(), tmp.raw(), X_psd[j](r, s).raw(), MPFR_RNDN);
            mpfr_set(P_psd[j](s, r).raw(), P_psd[j](r, s).raw(), MPFR_RNDN);
          }
          mpfr_abs(abs_v.raw(), P_psd[j](r, s).raw(), MPFR_RNDN);
          if (mpfr_cmp(abs_v.raw(), P_err_max.raw()) > 0) {
            mpfr_set(P_err_max.raw(), abs_v.raw(), MPFR_RNDN);
          }

          // d_j[idx] = c_j[idx] - Y_j(r,s) - (B_j y)[idx]
          mpfr_sub(d_psd[j][idx].raw(), problem.psd_blocks[j].c[idx].raw(), Y_psd[j](r, s).raw(),
                   MPFR_RNDN);
          mpfr_sub(d_psd[j][idx].raw(), d_psd[j][idx].raw(), B_y_psd[j][idx].raw(), MPFR_RNDN);
          mpfr_abs(abs_v.raw(), d_psd[j][idx].raw(), MPFR_RNDN);
          if (mpfr_cmp(abs_v.raw(), D_err_max.raw()) > 0) {
            mpfr_set(D_err_max.raw(), abs_v.raw(), MPFR_RNDN);
          }
        }
      }
    }

    BigFloat primal_err(prec);
    if (mpfr_cmp(P_err_max.raw(), p_err_max.raw()) >= 0) {
      mpfr_set(primal_err.raw(), P_err_max.raw(), MPFR_RNDN);
    } else {
      mpfr_set(primal_err.raw(), p_err_max.raw(), MPFR_RNDN);
    }

    // 2. Objectives, duality gap, and mu = Tr(X Y) / total_mat_dim.
    BigFloat p_obj(prec), d_obj(prec);
    mpfr_set(p_obj.raw(), problem.obj_constant.raw(), MPFR_RNDN);
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_fma(p_obj.raw(), problem.lp_c[k].raw(), x_lp[k].raw(), p_obj.raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      for (size_t p = 0; p < problem.psd_blocks[j].num_rows; ++p) {
        mpfr_fma(p_obj.raw(), problem.psd_blocks[j].c[p].raw(), x_psd[j][p].raw(), p_obj.raw(),
                 MPFR_RNDN);
      }
    }

    mpfr_set(d_obj.raw(), problem.obj_constant.raw(), MPFR_RNDN);
    for (size_t i = 0; i < N; ++i) {
      mpfr_fma(d_obj.raw(), problem.b[i].raw(), y[i].raw(), d_obj.raw(), MPFR_RNDN);
    }

    BigFloat gap(prec), denom(prec), abs_p(prec), abs_d(prec);
    mpfr_sub(gap.raw(), p_obj.raw(), d_obj.raw(), MPFR_RNDN);
    mpfr_abs(gap.raw(), gap.raw(), MPFR_RNDN);
    mpfr_abs(abs_p.raw(), p_obj.raw(), MPFR_RNDN);
    mpfr_abs(abs_d.raw(), d_obj.raw(), MPFR_RNDN);
    mpfr_add(denom.raw(), abs_p.raw(), abs_d.raw(), MPFR_RNDN);
    if (mpfr_cmp(denom.raw(), one_bf.raw()) < 0) mpfr_set(denom.raw(), one_bf.raw(), MPFR_RNDN);
    mpfr_div(gap.raw(), gap.raw(), denom.raw(), MPFR_RNDN);

    BigFloat tr_XY(prec), mu(prec);
    tr_XY.set_zero();
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_fma(tr_XY.raw(), X_lp[k].raw(), Y_lp[k].raw(), tr_XY.raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < m; ++c) {
          mpfr_fma(tr_XY.raw(), X_psd[j](r, c).raw(), Y_psd[j](r, c).raw(), tr_XY.raw(), MPFR_RNDN);
        }
      }
    }
    mpfr_div_ui(mu.raw(), tr_XY.raw(), static_cast<unsigned long>(problem.total_mat_dim), MPFR_RNDN);

    result.timings.residuals_sec += wall_seconds() - t_res0;

    // Save current metrics on result.
    result.primal_objective = p_obj;
    result.dual_objective = d_obj;
    result.duality_gap = gap;
    result.primal_error = primal_err;
    result.dual_error = D_err_max;
    result.y = y;

    const bool is_primal_feasible = (mpfr_cmp(primal_err.raw(), p_err_thresh.raw()) < 0);
    const bool is_dual_feasible = (mpfr_cmp(D_err_max.raw(), d_err_thresh.raw()) < 0);
    const bool is_optimal = (mpfr_cmp(gap.raw(), gap_thresh.raw()) < 0);
    const double elapsed = wall_seconds() - t_start;

    auto finish = [&](const std::string& reason, bool num_fail) {
      result.terminate_reason = reason;
      result.numerical_failure = num_fail;
      result.runtime_seconds = wall_seconds() - t_start;
      result.timings.total_sec = result.runtime_seconds;
      result.final_work_prec = work_prec;
      if (opts.return_final_state && !num_fail) {
        result.final_state = snapshot_state();
      }
      if (opts.collect_block_diagnostics) {
        result.block_diagnostics.clear();
        result.block_diagnostics.reserve(num_lp + num_psd);
        for (size_t k = 0; k < num_lp; ++k) {
          BlockDiagnostic bd;
          bd.orig_block_index =
              (k < problem.lp_orig_block_indices.size()) ? problem.lp_orig_block_indices[k] : k;
          bd.dim = 1;
          bd.is_lp = true;
          BigFloat xy(prec);
          mpfr_mul(xy.raw(), X_lp[k].raw(), Y_lp[k].raw(), MPFR_RNDN);
          bd.tr_XY = xy.to_double();
          bd.lam_min_X = X_lp[k].to_double();
          bd.lam_min_Y = Y_lp[k].to_double();
          bd.max_P_err = std::abs(P_lp[k].to_double());
          bd.max_D_err = std::abs(d_lp[k].to_double());
          if (bd.lam_min_Y <= 1e-6 * std::max(1.0, bd.lam_min_X)) {
            bd.status = "active";
          } else if (bd.lam_min_X <= 1e-6 * std::max(1.0, bd.lam_min_Y)) {
            bd.status = "inactive";
          } else {
            bd.status = "interior";
          }
          result.block_diagnostics.push_back(std::move(bd));
        }
        for (size_t j = 0; j < num_psd; ++j) {
          BlockDiagnostic bd;
          bd.orig_block_index = problem.psd_blocks[j].orig_block_index;
          bd.dim = problem.psd_blocks[j].dim;
          bd.is_lp = false;
          BigFloat tr(prec);
          tr.set_zero();
          double pmax = 0.0, dmax = 0.0;
          for (size_t r = 0; r < bd.dim; ++r) {
            for (size_t c = 0; c < bd.dim; ++c) {
              mpfr_fma(tr.raw(), X_psd[j](r, c).raw(), Y_psd[j](r, c).raw(), tr.raw(), MPFR_RNDN);
              pmax = std::max(pmax, std::abs(P_psd[j](r, c).to_double()));
            }
          }
          for (size_t p = 0; p < problem.psd_blocks[j].num_rows; ++p) {
            dmax = std::max(dmax, std::abs(d_psd[j][p].to_double()));
          }
          bd.tr_XY = tr.to_double();
          bd.lam_min_X = small_min_eig_sym(X_psd[j], prec);
          bd.lam_min_Y = small_min_eig_sym(Y_psd[j], prec);
          bd.max_P_err = pmax;
          bd.max_D_err = dmax;
          if (bd.lam_min_Y <= 1e-6 * std::max(1.0, std::abs(bd.lam_min_X))) {
            bd.status = "active";
          } else if (bd.lam_min_X <= 1e-6 * std::max(1.0, std::abs(bd.lam_min_Y))) {
            bd.status = "inactive";
          } else {
            bd.status = "interior";
          }
          result.block_diagnostics.push_back(std::move(bd));
        }
        std::sort(result.block_diagnostics.begin(), result.block_diagnostics.end(),
                  [](const BlockDiagnostic& a, const BlockDiagnostic& b) {
                    return a.orig_block_index < b.orig_block_index;
                  });
      }
      if (opts.verbosity >= 1) {
        std::printf("-----%s-----\n", reason.c_str());
        std::fflush(stdout);
      }
      return result;
    };

    // Opt-in adaptivePrecision guardrail: final convergence iterations and termination checks
    // MUST run at full P_max (`prec`), never terminating optimal/feasible at reduced work_prec.
    if (opts.adaptive_precision && work_prec < prec) {
      const double g_d = gap.to_double();
      const double pe_d = primal_err.to_double();
      const double de_d = D_err_max.to_double();
      const double gt_d = gap_thresh.to_double();
      const double pt_d = p_err_thresh.to_double();
      const double dt_d = d_err_thresh.to_double();
      const double prec_floor = std::pow(10.0, -0.15 * static_cast<double>(work_prec));
      if ((is_primal_feasible && is_dual_feasible && is_optimal) ||
          (g_d < 1e6 * gt_d && pe_d < 1e6 * pt_d && de_d < 1e6 * dt_d)) {
        promote_work_prec(prec, "approaching convergence");
      } else if (g_d < prec_floor || (pe_d > 0.0 && pe_d < prec_floor && de_d < prec_floor)) {
        promote_work_prec(work_prec + 128, "residual/gap headroom");
      }
    }

    if (is_primal_feasible && is_dual_feasible && is_optimal && work_prec == prec) {
      return finish("found primal-dual optimal solution", false);
    }
    if (opts.find_dual_feasible && is_dual_feasible && work_prec == prec) {
      return finish("found dual feasible solution", false);
    }
    if (opts.find_primal_feasible && is_primal_feasible && work_prec == prec) {
      return finish("found primal feasible solution", false);
    }
    if (opts.detect_dual_feasible_jump && prev_dual_step_one) {
      return finish("dual feasible jump detected", false);
    }
    if (opts.detect_primal_feasible_jump && prev_primal_step_one) {
      return finish("primal feasible jump detected", false);
    }
    if (mpfr_cmp(mu.raw(), max_comp.raw()) > 0) {
      return finish("maxComplementarity exceeded", false);
    }
    if (iter > opts.max_iterations) {
      return finish("maxIterations exceeded", false);
    }
    if (opts.max_runtime_seconds > 0.0 && elapsed > opts.max_runtime_seconds) {
      return finish("maxRuntime exceeded", false);
    }

    // 3. Per-block Cholesky of X_j, Y_j and build/factor S_j (plus W_j = E_j^T S_j^{-1} E_j
    //    when compressed). Parallelized with LPT dynamic dispatch.
    const double t_blk0 = wall_seconds();
    for (size_t k = 0; k < num_lp; ++k) {
      if (X_lp[k].sgn() <= 0 || Y_lp[k].sgn() <= 0) {
        return finish("numerical failure: non-positive LP iterate", true);
      }
      mpfr_div(lp_inv_s[k].raw(), X_lp[k].raw(), Y_lp[k].raw(), MPFR_RNDN);
    }
    std::atomic<int> blk_fail{0};  // 1 = non-SPD X/Y, 2 = non-SPD S_j, 3 = non-SPD W_j
    ipm_parallel_dynamic(num_psd, nt, [&](size_t pos) {
      if (blk_fail.load(std::memory_order_relaxed) != 0) return;
      const size_t j = psd_order[pos];
      if (!small_cholesky(X_psd[j], L_X_psd[j], prec) ||
          !small_cholesky(Y_psd[j], L_Y_psd[j], prec)) {
        blk_fail.store(1, std::memory_order_relaxed);
        return;
      }
      small_inv_from_chol(L_X_psd[j], Xinv_psd[j], prec);
      BigMat S_j;
      build_sdpb_S_block(Xinv_psd[j], Y_psd[j], S_j, prec);
      if (!small_cholesky(S_j, psd_factors[j].L, prec)) {
        blk_fail.store(2, std::memory_order_relaxed);
        return;
      }
      if (problem.psd_blocks[j].is_compressed) {
        if (!build_compressed_L_tilde(psd_factors[j].L, problem.psd_blocks[j],
                                      psd_factors[j].L_tilde, prec)) {
          blk_fail.store(3, std::memory_order_relaxed);
          return;
        }
        psd_factors[j].has_L_tilde = true;
      } else {
        psd_factors[j].has_L_tilde = false;
      }
    });
    const int bf_code = blk_fail.load();
    if (bf_code == 1) return finish("numerical failure: non-SPD block iterate", true);
    if (bf_code == 2) return finish("numerical failure: Schur block S_j not SPD", true);
    if (bf_code == 3) return finish("numerical failure: compressed Schur block W_j not SPD", true);
    result.timings.schur_block_sec += wall_seconds() - t_blk0;

    // 4. Assemble N x N Schur complement Q and factor Q = L_Q L_Q^T (at work_prec).
    //    If opt-in adaptivePrecision hits Cholesky failure at work_prec < prec, promote to prec
    //    and immediately retry the assembly/factorization.
    double cond_est = 1.0;
    while (true) {
      const double t_sch0 = wall_seconds();
      backend.assemble_schur(lp_inv_s, psd_factors, Q, work_prec);
      result.timings.schur_assemble_sec += wall_seconds() - t_sch0;

      const double t_chol0 = wall_seconds();
      const bool chol_ok = backend.cholesky_factor(Q, L_Q, cond_est, work_prec);
      result.timings.cholesky_Q_sec += wall_seconds() - t_chol0;
      if (chol_ok) break;
      if (opts.adaptive_precision && work_prec < prec) {
        promote_work_prec(prec, "Cholesky non-SPD at reduced precision");
        continue;
      }
      // Distinguish identically zero
      // free-coordinate columns in B (structurally singular Q) from numerical ill-conditioning.
      std::vector<uint8_t> col_nz(N, 0);
      if (!problem.lp_B_packed.empty()) {
        for (size_t r = 0; r < problem.lp_B_packed.rows(); ++r) {
          for (size_t a = 0; a < N; ++a) {
            if (!col_nz[a] && !problem.lp_B_packed.is_zero(r, a)) col_nz[a] = 1;
          }
        }
      } else {
        for (size_t r = 0; r < problem.lp_B.rows; ++r) {
          for (size_t a = 0; a < N; ++a) {
            if (!col_nz[a] && !problem.lp_B(r, a).is_zero()) col_nz[a] = 1;
          }
        }
      }
      for (const auto& blk : problem.psd_blocks) {
        if (!blk.B_packed.empty()) {
          for (size_t r = 0; r < blk.B_packed.rows(); ++r) {
            for (size_t a = 0; a < N; ++a) {
              if (!col_nz[a] && !blk.B_packed.is_zero(r, a)) col_nz[a] = 1;
            }
          }
        } else {
          for (size_t r = 0; r < blk.B.rows; ++r) {
            for (size_t a = 0; a < N; ++a) {
              if (!col_nz[a] && !blk.B(r, a).is_zero()) col_nz[a] = 1;
            }
          }
        }
      }
      std::vector<size_t> zero_cols;
      for (size_t a = 0; a < N; ++a) {
        if (!col_nz[a]) zero_cols.push_back(a);
      }
      if (!zero_cols.empty()) {
        std::string msg =
            "numerical failure: Schur complement Q not SPD (structurally redundant zero column(s) "
            "in B: count=" +
            std::to_string(zero_cols.size()) + ", first=[";
        const size_t show = std::min<size_t>(zero_cols.size(), 8);
        for (size_t k = 0; k < show; ++k) {
          if (k > 0) msg += ",";
          msg += std::to_string(zero_cols[k]);
        }
        if (zero_cols.size() > show) msg += ",...";
        msg += "])";
        return finish(msg, true);
      }
      return finish("numerical failure: Schur complement Q not SPD", true);
    }

    if (opts.adaptive_precision && work_prec < prec) {
      const double log2_k = std::isfinite(cond_est) ? std::log2(std::max(1.0, cond_est)) : 1e9;
      if (log2_k + 96.0 > static_cast<double>(work_prec)) {
        promote_work_prec(static_cast<long>(std::ceil(log2_k)) + 128, "kappa(Q_hat) headroom");
      }
    }

    // 5. Predictor step (SDPB exact heuristic: beta_p = 0 if primal-dual feasible else beta_infeas).
    const double t_dir0 = wall_seconds();
    const bool pd_feasible = is_primal_feasible && is_dual_feasible;
    BigFloat beta_p(prec);
    if (pd_feasible) {
      beta_p.set_zero();
    } else {
      mpfr_set(beta_p.raw(), beta_infeas.raw(), MPFR_RNDN);
    }
    BigFloat target_p(prec);
    mpfr_mul(target_p.raw(), beta_p.raw(), mu.raw(), MPFR_RNDN);
    if (dir_prof_ptr) dir_prof_ptr->host_blk_sec += wall_seconds() - t_dir0;

    SearchDir pred;
    compute_search_direction(problem, backend, psd_order, X_lp, Y_lp, P_lp, d_lp, Xinv_psd, Y_psd,
                             P_psd, d_psd, psd_factors, p_res, L_Q, target_p, nullptr, pred, prec,
                             dir_prof_ptr);

    // 6. SDPB corrector centering parameter beta_c.
    const double t_mid0 = dir_prof_ptr ? wall_seconds() : 0.0;
    BigFloat tr_aff(prec);
    tr_aff.set_zero();
    BigFloat xp(prec), yp(prec);
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_add(xp.raw(), X_lp[k].raw(), pred.dX_lp[k].raw(), MPFR_RNDN);
      mpfr_add(yp.raw(), Y_lp[k].raw(), pred.dY_lp[k].raw(), MPFR_RNDN);
      mpfr_fma(tr_aff.raw(), xp.raw(), yp.raw(), tr_aff.raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < m; ++c) {
          mpfr_add(xp.raw(), X_psd[j](r, c).raw(), pred.dX_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_add(yp.raw(), Y_psd[j](r, c).raw(), pred.dY_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_fma(tr_aff.raw(), xp.raw(), yp.raw(), tr_aff.raw(), MPFR_RNDN);
        }
      }
    }

    BigFloat ratio_r(prec), beta_c(prec);
    mpfr_div(ratio_r.raw(), tr_aff.raw(), tr_XY.raw(), MPFR_RNDN);
    if (mpfr_cmp(ratio_r.raw(), one_bf.raw()) < 0) {
      mpfr_mul(beta_c.raw(), ratio_r.raw(), ratio_r.raw(), MPFR_RNDN);
    } else {
      mpfr_set(beta_c.raw(), ratio_r.raw(), MPFR_RNDN);
    }

    if (pd_feasible) {
      if (mpfr_cmp(beta_c.raw(), beta_feas.raw()) < 0) mpfr_set(beta_c.raw(), beta_feas.raw(), MPFR_RNDN);
      if (mpfr_cmp(beta_c.raw(), one_bf.raw()) > 0) mpfr_set(beta_c.raw(), one_bf.raw(), MPFR_RNDN);
    } else {
      if (mpfr_cmp(beta_c.raw(), beta_infeas.raw()) < 0) {
        mpfr_set(beta_c.raw(), beta_infeas.raw(), MPFR_RNDN);
      }
    }

    // 7. Corrector step: R = beta_c * mu * I - X Y - dX_p dY_p.
    BigFloat target_c(prec);
    mpfr_mul(target_c.raw(), beta_c.raw(), mu.raw(), MPFR_RNDN);
    if (dir_prof_ptr) dir_prof_ptr->host_blk_sec += wall_seconds() - t_mid0;

    SearchDir corr;
    compute_search_direction(problem, backend, psd_order, X_lp, Y_lp, P_lp, d_lp, Xinv_psd, Y_psd,
                             P_psd, d_psd, psd_factors, p_res, L_Q, target_c, &pred, corr, prec,
                             dir_prof_ptr);
    result.timings.solve_dir_sec += wall_seconds() - t_dir0;

    // 8. Step lengths alpha_P, alpha_D (shared min when primal-dual feasible).
    const double t_step0 = wall_seconds();
    BigFloat alpha_p = compute_step_length(X_lp, corr.dX_lp, X_psd, L_X_psd, corr.dX_psd,
                                           psd_order, gamma_step, prec, nt);
    BigFloat alpha_d = compute_step_length(Y_lp, corr.dY_lp, Y_psd, L_Y_psd, corr.dY_psd,
                                           psd_order, gamma_step, prec, nt);

    if (pd_feasible) {
      if (mpfr_cmp(alpha_p.raw(), alpha_d.raw()) < 0) {
        mpfr_set(alpha_d.raw(), alpha_p.raw(), MPFR_RNDN);
      } else {
        mpfr_set(alpha_p.raw(), alpha_d.raw(), MPFR_RNDN);
      }
    }
    result.timings.step_length_sec += wall_seconds() - t_step0;

    if (opts.adaptive_precision && work_prec < prec &&
        alpha_p.to_double() < 1e-3 && alpha_d.to_double() < 1e-3) {
      promote_work_prec(prec, "step contraction");
    }

    // Record & print iteration line matching SDPB regex `^\s*(\d+)\s+\d+(:\d+)*\s`.
    IterRecord rec;
    rec.iter = iter;
    rec.elapsed_sec = wall_seconds() - t_start;
    rec.mu = mu.to_double();
    rec.primal_obj = p_obj.to_double();
    rec.dual_obj = d_obj.to_double();
    rec.duality_gap = gap.to_double();
    rec.P_err = P_err_max.to_double();
    rec.p_err = p_err_max.to_double();
    rec.D_err = D_err_max.to_double();
    rec.alpha_p = alpha_p.to_double();
    rec.alpha_d = alpha_d.to_double();
    rec.beta = beta_c.to_double();
    rec.cond_est = cond_est;
    result.history.push_back(rec);
    result.iterations = iter;

    if (opts.verbosity >= 1) {
      if (opts.verbosity >= 2) {
        std::printf(
            "%4ld %8.0f %8.1e %+10.3g %+10.3g %10.2e %+11.2e %+11.2e %+11.2e %8.3g %8.3g %8.3f "
            "kQ=%.2e\n",
            rec.iter, rec.elapsed_sec, rec.mu, rec.primal_obj, rec.dual_obj, rec.duality_gap,
            rec.P_err, rec.p_err, rec.D_err, rec.alpha_p, rec.alpha_d, rec.beta, rec.cond_est);
      } else {
        std::printf(
            "%4ld %8.0f %8.1e %+10.3g %+10.3g %10.2e %+11.2e %+11.2e %+11.2e %8.3g %8.3g %8.3f\n",
            rec.iter, rec.elapsed_sec, rec.mu, rec.primal_obj, rec.dual_obj, rec.duality_gap,
            rec.P_err, rec.p_err, rec.D_err, rec.alpha_p, rec.alpha_d, rec.beta);
      }
      std::fflush(stdout);
    }

    if (alpha_p.is_zero() || mpfr_cmp(alpha_p.raw(), min_p_step.raw()) <= 0) {
      return finish("primal step too small", false);
    }
    if (alpha_d.is_zero() || mpfr_cmp(alpha_d.raw(), min_d_step.raw()) <= 0) {
      return finish("dual step too small", false);
    }

    prev_primal_step_one = (mpfr_cmp_ui(alpha_p.raw(), 1) == 0);
    prev_dual_step_one = (mpfr_cmp_ui(alpha_d.raw(), 1) == 0);

    // 9. Update iterates: (x, X) += alpha_p (dx, dX); (y, Y) += alpha_d (dy, dY).
    for (size_t k = 0; k < num_lp; ++k) {
      mpfr_fma(x_lp[k].raw(), alpha_p.raw(), corr.dx_lp[k].raw(), x_lp[k].raw(), MPFR_RNDN);
      mpfr_fma(X_lp[k].raw(), alpha_p.raw(), corr.dX_lp[k].raw(), X_lp[k].raw(), MPFR_RNDN);
      mpfr_fma(Y_lp[k].raw(), alpha_d.raw(), corr.dY_lp[k].raw(), Y_lp[k].raw(), MPFR_RNDN);
    }
    for (size_t j = 0; j < num_psd; ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      const size_t p_size = problem.psd_blocks[j].num_rows;
      for (size_t p = 0; p < p_size; ++p) {
        mpfr_fma(x_psd[j][p].raw(), alpha_p.raw(), corr.dx_psd[j][p].raw(), x_psd[j][p].raw(),
                 MPFR_RNDN);
      }
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c <= r; ++c) {
          mpfr_fma(X_psd[j](r, c).raw(), alpha_p.raw(), corr.dX_psd[j](r, c).raw(),
                   X_psd[j](r, c).raw(), MPFR_RNDN);
          mpfr_fma(Y_psd[j](r, c).raw(), alpha_d.raw(), corr.dY_psd[j](r, c).raw(),
                   Y_psd[j](r, c).raw(), MPFR_RNDN);
          if (r != c) {
            mpfr_set(X_psd[j](c, r).raw(), X_psd[j](r, c).raw(), MPFR_RNDN);
            mpfr_set(Y_psd[j](c, r).raw(), Y_psd[j](r, c).raw(), MPFR_RNDN);
          }
        }
      }
    }
    for (size_t i = 0; i < N; ++i) {
      mpfr_fma(y[i].raw(), alpha_d.raw(), corr.dy[i].raw(), y[i].raw(), MPFR_RNDN);
    }

    if (opts.checkpoint_interval_seconds > 0.0 && opts.checkpoint_callback) {
      const double now = wall_seconds();
      if (now - last_ckpt_time >= opts.checkpoint_interval_seconds) {
        opts.checkpoint_callback(snapshot_state());
        last_ckpt_time = now;
      }
    }
  }
}

}  // namespace sdp0
