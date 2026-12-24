#include "sdp0/backend.hpp"
#include "sdp0/parallel.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace sdp0 {
namespace {

class CpuRefBackend final : public LinearAlgebraBackend {
 public:
  explicit CpuRefBackend(int num_threads) : num_threads_(std::max(1, num_threads)) {}

  const char* name() const override { return "cpu_ref_mpfr"; }
  int num_threads() const override { return num_threads_; }
  void set_dir_profiling(bool enabled) override { dir_profiling_ = enabled; }
  BackendDirProfile dir_profile() const override { return dir_prof_; }
  void reset_dir_profile() override { dir_prof_ = BackendDirProfile{}; }

  void init(const SdpProblem& problem) override {
    if (!problem.is_packed()) {
      throw std::logic_error("CpuRefBackend::init: SdpProblem must be packed (call ensure_packed())");
    }
    prob_ = &problem;
    dir_prof_ = BackendDirProfile{};
    // Pre-sort PSD block indices by descending work (compressed_rows) for LPT load balancing.
    psd_order_.resize(problem.psd_blocks.size());
    for (size_t j = 0; j < psd_order_.size(); ++j) psd_order_[j] = j;
    std::stable_sort(psd_order_.begin(), psd_order_.end(), [&](size_t a, size_t b) {
      return problem.psd_blocks[a].compressed_rows > problem.psd_blocks[b].compressed_rows;
    });
  }

  RowRange full_row_range() const override { return RowRange::full(*prob_); }

  void assemble_schur_range(const RowRange& range, const BigVec& lp_inv_s,
                            const std::vector<PsdBlockFactor>& psd_factors, BigMat& Q_out,
                            long work_prec) override {
    const size_t N = prob_->num_vars;
    Q_out.resize(N, N, work_prec);
    Q_out.set_zero();

    const size_t lp_begin = std::min(range.lp_begin, prob_->lp_c.size());
    const size_t lp_end = std::min(range.lp_end, prob_->lp_c.size());
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;
    const size_t num_psd = (psd_end > psd_begin) ? (psd_end - psd_begin) : 0;
    const size_t total_work = num_lp + num_psd;
    if (total_work == 0) return;

    const int nt = std::max(1, std::min<int>(num_threads_, static_cast<int>(total_work)));
    const size_t tri_n = N * (N + 1) / 2;
    std::vector<std::vector<BigFloat>> Q_locals(static_cast<size_t>(nt));
    for (int t = 0; t < nt; ++t) {
      Q_locals[static_cast<size_t>(t)].resize(tri_n, BigFloat(work_prec));
    }

    // 1. Native batched 1x1 LP rows: Q += sum_k lp_inv_s[k] * b_k * b_k^T
    if (num_lp > 0) {
      parallel_for_chunks(num_lp, nt, [&](int tid, size_t off0, size_t off1) {
        auto& Qloc = Q_locals[static_cast<size_t>(tid)];
        BigVec brow(N, work_prec), wb(N, work_prec);
        for (size_t off = off0; off < off1; ++off) {
          const size_t k = lp_begin + off;
          const BigFloat& w = lp_inv_s[k];
          if (w.is_zero()) continue;
          for (size_t a = 0; a < N; ++a) {
            prob_->lp_B_packed.get_mpfr(k, a, brow[a].raw(), work_prec);
            mpfr_mul(wb[a].raw(), w.raw(), brow[a].raw(), MPFR_RNDN);
          }
          for (size_t r = 0; r < N; ++r) {
            const BigFloat& wbr = wb[r];
            if (wbr.is_zero()) continue;
            const size_t row_off = r * (r + 1) / 2;
            for (size_t c = 0; c <= r; ++c) {
              mpfr_fma(Qloc[row_off + c].raw(), wbr.raw(), brow[c].raw(),
                       Qloc[row_off + c].raw(), MPFR_RNDN);
            }
          }
        }
      });
    }

    // 2. General m_j >= 2 PSD blocks in [psd_begin, psd_end):
    //    Uncompressed: solve L_j U_j = B_j, accumulate U_j^T U_j.
    //    Compressed:   compute U~_j = L~_j^T B~_j, accumulate U~_j^T U~_j.
    if (num_psd > 0) {
      std::vector<size_t> range_order;
      const std::vector<size_t>* order_ptr = &psd_order_;
      if (psd_begin != 0 || psd_end != prob_->psd_blocks.size()) {
        range_order.reserve(num_psd);
        for (size_t j : psd_order_) {
          if (j >= psd_begin && j < psd_end) range_order.push_back(j);
        }
        order_ptr = &range_order;
      }

      std::atomic<size_t> next_pos{0};
      const int nt_psd = std::max(1, std::min<int>(nt, static_cast<int>(num_psd)));
      auto worker = [&](int tid) {
        auto& Qloc = Q_locals[static_cast<size_t>(tid)];
        BigFloat tmp(work_prec), prod(work_prec), bval(work_prec);
        while (true) {
          const size_t pos = next_pos.fetch_add(1, std::memory_order_relaxed);
          if (pos >= num_psd) break;
          const size_t j = (*order_ptr)[pos];
          const PsdBlock& blk = prob_->psd_blocks[j];
          const size_t r_cnt = blk.compressed_rows;
          if (r_cnt == 0) continue;

          BigMat U(r_cnt, N, work_prec);
          if (blk.is_compressed && psd_factors[j].has_L_tilde) {
            const BigMat& Lt = psd_factors[j].L_tilde;
            // U~ = L~^T * B~  (streamed per column without materializing full Btmp)
            BigVec bcol(r_cnt, work_prec);
            for (size_t col = 0; col < N; ++col) {
              for (size_t s = 0; s < r_cnt; ++s) {
                blk.B_packed.get_mpfr(s, col, bcol[s].raw(), work_prec);
              }
              for (size_t i = 0; i < r_cnt; ++i) {
                tmp.set_zero();
                for (size_t s = i; s < r_cnt; ++s) {
                  mpfr_fma(tmp.raw(), Lt(s, i).raw(), bcol[s].raw(), tmp.raw(), MPFR_RNDN);
                }
                mpfr_set(U(i, col).raw(), tmp.raw(), MPFR_RNDN);
              }
            }
          } else {
            const BigMat& L = psd_factors[j].L;
            const size_t p = blk.num_rows;
            // Forward solve L * U = B (L is p x p lower triangular).
            for (size_t i = 0; i < p; ++i) {
              const BigFloat& Lii = L(i, i);
              for (size_t col = 0; col < N; ++col) {
                blk.B_packed.get_mpfr(i, col, tmp.raw(), work_prec);
                for (size_t k = 0; k < i; ++k) {
                  mpfr_mul(prod.raw(), L(i, k).raw(), U(k, col).raw(), MPFR_RNDN);
                  mpfr_sub(tmp.raw(), tmp.raw(), prod.raw(), MPFR_RNDN);
                }
                mpfr_div(U(i, col).raw(), tmp.raw(), Lii.raw(), MPFR_RNDN);
              }
            }
          }

          // Accumulate U^T * U into lower-triangular Qloc.
          for (size_t i = 0; i < r_cnt; ++i) {
            for (size_t r = 0; r < N; ++r) {
              const BigFloat& ur = U(i, r);
              if (ur.is_zero()) continue;
              const size_t row_off = r * (r + 1) / 2;
              for (size_t c = 0; c <= r; ++c) {
                mpfr_fma(Qloc[row_off + c].raw(), ur.raw(), U(i, c).raw(),
                         Qloc[row_off + c].raw(), MPFR_RNDN);
              }
            }
          }
        }
      };
      if (nt_psd == 1) {
        worker(0);
      } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(nt_psd));
        for (int t = 0; t < nt_psd; ++t) threads.emplace_back([&, t] { worker(t); });
        for (auto& th : threads) th.join();
      }
    }

    // Reduce thread-local accumulators into symmetric Q_out.
    for (size_t r = 0; r < N; ++r) {
      const size_t row_off = r * (r + 1) / 2;
      for (size_t c = 0; c <= r; ++c) {
        BigFloat& dst = Q_out(r, c);
        dst.set_zero();
        for (int t = 0; t < nt; ++t) {
          mpfr_add(dst.raw(), dst.raw(), Q_locals[static_cast<size_t>(t)][row_off + c].raw(),
                   MPFR_RNDN);
        }
        if (r != c) mpfr_set(Q_out(c, r).raw(), dst.raw(), MPFR_RNDN);
      }
    }
  }

  bool cholesky_factor(const BigMat& Q, BigMat& L_out, double& cond_est_out,
                       long work_prec) override {
    const size_t N = Q.rows;
    L_out.resize(N, N, work_prec);
    L_out.set_zero();

    BigFloat sum(work_prec), prod(work_prec);
    for (size_t i = 0; i < N; ++i) {
      for (size_t j = 0; j <= i; ++j) {
        mpfr_set(sum.raw(), Q(i, j).raw(), MPFR_RNDN);
        for (size_t k = 0; k < j; ++k) {
          mpfr_mul(prod.raw(), L_out(i, k).raw(), L_out(j, k).raw(), MPFR_RNDN);
          mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
        }
        if (i == j) {
          if (sum.sgn() <= 0 || sum.is_nan() || sum.is_inf()) {
            cond_est_out = INFINITY;
            return false;
          }
          mpfr_sqrt(L_out(i, i).raw(), sum.raw(), MPFR_RNDN);
        } else {
          mpfr_div(L_out(i, j).raw(), sum.raw(), L_out(j, j).raw(), MPFR_RNDN);
        }
      }
    }

    double max_log2 = -INFINITY;
    double min_log2 = INFINITY;
    for (size_t i = 0; i < N; ++i) {
      mpfr_exp_t e = 0;
      double m = mpfr_get_d_2exp(&e, L_out(i, i).raw(), MPFR_RNDN);
      double lg2 = std::log2(std::abs(m)) + static_cast<double>(e);
      if (lg2 > max_log2) max_log2 = lg2;
      if (lg2 < min_log2) min_log2 = lg2;
    }
    const double cond_log2 = 2.0 * (max_log2 - min_log2);
    cond_est_out = (cond_log2 > 1020.0) ? INFINITY : std::pow(2.0, cond_log2);
    return true;
  }

  void cholesky_solve(const BigMat& L, BigVec& rhs_in_out, long work_prec) override {
    const size_t N = L.rows;
    BigFloat sum(work_prec), prod(work_prec);
    for (size_t i = 0; i < N; ++i) {
      mpfr_set(sum.raw(), rhs_in_out[i].raw(), MPFR_RNDN);
      for (size_t k = 0; k < i; ++k) {
        mpfr_mul(prod.raw(), L(i, k).raw(), rhs_in_out[k].raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(rhs_in_out[i].raw(), sum.raw(), L(i, i).raw(), MPFR_RNDN);
    }
    for (size_t ii = N; ii-- > 0;) {
      mpfr_set(sum.raw(), rhs_in_out[ii].raw(), MPFR_RNDN);
      for (size_t k = ii + 1; k < N; ++k) {
        mpfr_mul(prod.raw(), L(k, ii).raw(), rhs_in_out[k].raw(), MPFR_RNDN);
        mpfr_sub(sum.raw(), sum.raw(), prod.raw(), MPFR_RNDN);
      }
      mpfr_div(rhs_in_out[ii].raw(), sum.raw(), L(ii, ii).raw(), MPFR_RNDN);
    }
  }

  void apply_B_range(const RowRange& range, const BigVec& y, BigVec& out_lp,
                     std::vector<BigVec>& out_psd, long work_prec) override {
    const bool prof = dir_profiling_;
    const double t_lp0 = prof ? wall_seconds() : 0.0;
    const size_t lp_begin = std::min(range.lp_begin, prob_->lp_c.size());
    const size_t lp_end = std::min(range.lp_end, prob_->lp_c.size());
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;
    const size_t num_psd = (psd_end > psd_begin) ? (psd_end - psd_begin) : 0;

    out_lp.resize(num_lp, work_prec);
    if (num_lp > 0) {
      parallel_for_chunks(num_lp, num_threads_, [&](int, size_t off0, size_t off1) {
        for (size_t off = off0; off < off1; ++off) {
          prob_->lp_B_packed.row_dot(lp_begin + off, y, out_lp[off].raw(), work_prec);
        }
      });
    }
    if (prof) dir_prof_.b_bt_sec += wall_seconds() - t_lp0;

    const double t_psd0 = prof ? wall_seconds() : 0.0;
    out_psd.resize(num_psd);
    for (size_t off = 0; off < num_psd; ++off) {
      out_psd[off].resize(prob_->psd_blocks[psd_begin + off].num_rows, work_prec);
    }
    if (num_psd > 0) {
      std::vector<size_t> range_order;
      const std::vector<size_t>* order_ptr = &psd_order_;
      if (psd_begin != 0 || psd_end != prob_->psd_blocks.size()) {
        range_order.reserve(num_psd);
        for (size_t j : psd_order_) {
          if (j >= psd_begin && j < psd_end) range_order.push_back(j);
        }
        order_ptr = &range_order;
      }
      const int nt = std::max(1, std::min<int>(num_threads_, static_cast<int>(num_psd)));
      std::vector<double> thr_bbt(prof ? static_cast<size_t>(nt) : 0, 0.0);
      std::vector<double> thr_emul(prof ? static_cast<size_t>(nt) : 0, 0.0);
      parallel_for_dynamic(num_psd, nt, [&](int tid, size_t pos) {
        const size_t j = (*order_ptr)[pos];
        const size_t off = j - psd_begin;
        const PsdBlock& blk = prob_->psd_blocks[j];
        if (blk.is_compressed) {
          const double t0 = prof ? wall_seconds() : 0.0;
          BigVec tmp(blk.compressed_rows, work_prec);
          for (size_t r = 0; r < blk.compressed_rows; ++r) {
            blk.B_packed.row_dot(r, y, tmp[r].raw(), work_prec);
          }
          const double t1 = prof ? wall_seconds() : 0.0;
          for (size_t p = 0; p < blk.num_rows; ++p) {
            const int32_t rep = blk.E_rep[p];
            if (rep >= 0) {
              mpfr_mul(out_psd[off][p].raw(), blk.E_lambda[p].raw(),
                       tmp[static_cast<size_t>(rep)].raw(), MPFR_RNDN);
            } else {
              out_psd[off][p].set_zero();
            }
          }
          if (prof) {
            const double t2 = wall_seconds();
            thr_bbt[static_cast<size_t>(tid)] += (t1 - t0);
            thr_emul[static_cast<size_t>(tid)] += (t2 - t1);
          }
        } else {
          const double t0 = prof ? wall_seconds() : 0.0;
          for (size_t p = 0; p < blk.num_rows; ++p) {
            blk.B_packed.row_dot(p, y, out_psd[off][p].raw(), work_prec);
          }
          if (prof) thr_bbt[static_cast<size_t>(tid)] += wall_seconds() - t0;
        }
      });
      if (prof) {
        const double wall_psd = wall_seconds() - t_psd0;
        double sum_bbt = 0.0, sum_emul = 0.0;
        for (int t = 0; t < nt; ++t) {
          sum_bbt += thr_bbt[static_cast<size_t>(t)];
          sum_emul += thr_emul[static_cast<size_t>(t)];
        }
        const double sum_tot = sum_bbt + sum_emul;
        if (sum_tot > 0.0 && sum_emul > 0.0) {
          const double emul_wall = wall_psd * (sum_emul / sum_tot);
          dir_prof_.host_blk_sec += emul_wall;
          dir_prof_.b_bt_sec += wall_psd - emul_wall;
        } else {
          dir_prof_.b_bt_sec += wall_psd;
        }
      }
    } else if (prof) {
      dir_prof_.b_bt_sec += wall_seconds() - t_psd0;
    }
  }

  void apply_BT_range(const RowRange& range, const BigVec& x_lp_part,
                      const std::vector<BigVec>& x_psd_part, BigVec& out,
                      long work_prec) override {
    const bool prof = dir_profiling_;
    const double t_lp0 = prof ? wall_seconds() : 0.0;
    const size_t N = prob_->num_vars;
    const size_t lp_begin = std::min(range.lp_begin, prob_->lp_c.size());
    const size_t lp_end = std::min(range.lp_end, prob_->lp_c.size());
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;
    const size_t num_psd = (psd_end > psd_begin) ? (psd_end - psd_begin) : 0;

    out.resize(N, work_prec);
    out.set_zero();

    const size_t total = num_lp + num_psd;
    if (total == 0) return;

    const int nt = std::max(1, std::min<int>(num_threads_, static_cast<int>(total)));
    std::vector<BigVec> locals(static_cast<size_t>(nt), BigVec(N, work_prec));

    if (num_lp > 0) {
      parallel_for_chunks(num_lp, nt, [&](int tid, size_t off0, size_t off1) {
        BigVec& loc = locals[static_cast<size_t>(tid)];
        for (size_t off = off0; off < off1; ++off) {
          prob_->lp_B_packed.row_axpy(lp_begin + off, x_lp_part[off].raw(), loc, work_prec);
        }
      });
    }
    if (prof) dir_prof_.b_bt_sec += wall_seconds() - t_lp0;

    if (num_psd > 0) {
      const double t_psd0 = prof ? wall_seconds() : 0.0;
      std::vector<size_t> range_order;
      const std::vector<size_t>* order_ptr = &psd_order_;
      if (psd_begin != 0 || psd_end != prob_->psd_blocks.size()) {
        range_order.reserve(num_psd);
        for (size_t j : psd_order_) {
          if (j >= psd_begin && j < psd_end) range_order.push_back(j);
        }
        order_ptr = &range_order;
      }
      std::vector<double> thr_bbt(prof ? static_cast<size_t>(nt) : 0, 0.0);
      std::vector<double> thr_emul(prof ? static_cast<size_t>(nt) : 0, 0.0);
      parallel_for_dynamic(num_psd, nt, [&](int tid, size_t pos) {
        const size_t j = (*order_ptr)[pos];
        const size_t off = j - psd_begin;
        BigVec& loc = locals[static_cast<size_t>(tid)];
        const PsdBlock& blk = prob_->psd_blocks[j];
        const BigVec& xj = x_psd_part[off];
        if (blk.is_compressed) {
          const double t0 = prof ? wall_seconds() : 0.0;
          BigVec z(blk.compressed_rows, work_prec);
          z.set_zero();
          for (size_t p = 0; p < blk.num_rows; ++p) {
            const int32_t rep = blk.E_rep[p];
            if (rep >= 0 && !xj[p].is_zero()) {
              mpfr_fma(z[static_cast<size_t>(rep)].raw(), blk.E_lambda[p].raw(), xj[p].raw(),
                       z[static_cast<size_t>(rep)].raw(), MPFR_RNDN);
            }
          }
          const double t1 = prof ? wall_seconds() : 0.0;
          for (size_t r = 0; r < blk.compressed_rows; ++r) {
            blk.B_packed.row_axpy(r, z[r].raw(), loc, work_prec);
          }
          if (prof) {
            const double t2 = wall_seconds();
            thr_emul[static_cast<size_t>(tid)] += (t1 - t0);
            thr_bbt[static_cast<size_t>(tid)] += (t2 - t1);
          }
        } else {
          const double t0 = prof ? wall_seconds() : 0.0;
          for (size_t p = 0; p < blk.num_rows; ++p) {
            blk.B_packed.row_axpy(p, xj[p].raw(), loc, work_prec);
          }
          if (prof) thr_bbt[static_cast<size_t>(tid)] += wall_seconds() - t0;
        }
      });
      if (prof) {
        const double wall_psd = wall_seconds() - t_psd0;
        double sum_bbt = 0.0, sum_emul = 0.0;
        for (int t = 0; t < nt; ++t) {
          sum_bbt += thr_bbt[static_cast<size_t>(t)];
          sum_emul += thr_emul[static_cast<size_t>(t)];
        }
        const double sum_tot = sum_bbt + sum_emul;
        if (sum_tot > 0.0 && sum_emul > 0.0) {
          const double emul_wall = wall_psd * (sum_emul / sum_tot);
          dir_prof_.host_blk_sec += emul_wall;
          dir_prof_.b_bt_sec += wall_psd - emul_wall;
        } else {
          dir_prof_.b_bt_sec += wall_psd;
        }
      }
    }

    const double t_red0 = prof ? wall_seconds() : 0.0;
    for (size_t i = 0; i < N; ++i) {
      for (int t = 0; t < nt; ++t) {
        mpfr_add(out[i].raw(), out[i].raw(), locals[static_cast<size_t>(t)][i].raw(), MPFR_RNDN);
      }
    }
    if (prof) dir_prof_.b_bt_sec += wall_seconds() - t_red0;
  }

 private:
  int num_threads_ = 1;
  const SdpProblem* prob_ = nullptr;
  std::vector<size_t> psd_order_;
  bool dir_profiling_ = false;
  BackendDirProfile dir_prof_{};
};

}  // namespace

std::unique_ptr<LinearAlgebraBackend> create_cpu_ref_backend(int num_threads) {
  return std::make_unique<CpuRefBackend>(num_threads);
}

}  // namespace sdp0
