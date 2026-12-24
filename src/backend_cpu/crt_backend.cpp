#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "../core/chol_inplace.hpp"
#include "sdp0/parallel.hpp"

#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

extern "C" {
void dsyrk_(const char* uplo, const char* trans, const int* n, const int* k, const double* alpha,
            const double* a, const int* lda, const double* beta, double* c, const int* ldc);
void dgemm_(const char* transa, const char* transb, const int* m, const int* n, const int* k,
            const double* alpha, const double* a, const int* lda, const double* b, const int* ldb,
            const double* beta, double* c, const int* ldc);
}

namespace sdp0 {
namespace {

// Prevent BLAS / FlexiBLAS / OpenMP nested oversubscription when SDP0 parallelizes via std::thread.
// Note: OpenMP's omp_set_num_threads(1) modifies only the *calling* thread's nthreads-var ICV;
// freshly spawned std::threads inherit OMP_NUM_THREADS from libgomp's global init unless
// omp_set_num_threads(1) is ALSO called on each worker thread!
void ensure_thread_single_blas() {
  using SetThreadsFn = void (*)(int);
  struct CachedSyms {
    SetThreadsFn openblas = nullptr;
    SetThreadsFn flexiblas = nullptr;
    SetThreadsFn mkl = nullptr;
    SetThreadsFn blis = nullptr;
    SetThreadsFn omp = nullptr;
    CachedSyms() {
      openblas = reinterpret_cast<SetThreadsFn>(dlsym(RTLD_DEFAULT, "openblas_set_num_threads"));
      flexiblas = reinterpret_cast<SetThreadsFn>(dlsym(RTLD_DEFAULT, "flexiblas_set_num_threads"));
      mkl = reinterpret_cast<SetThreadsFn>(dlsym(RTLD_DEFAULT, "mkl_set_num_threads"));
      blis = reinterpret_cast<SetThreadsFn>(dlsym(RTLD_DEFAULT, "blis_set_num_threads"));
      omp = reinterpret_cast<SetThreadsFn>(dlsym(RTLD_DEFAULT, "omp_set_num_threads"));
    }
  };
  static const CachedSyms syms;
  thread_local bool thread_init = false;
  if (!thread_init) {
    thread_init = true;
    if (syms.openblas) syms.openblas(1);
    if (syms.flexiblas) syms.flexiblas(1);
    if (syms.mkl) syms.mkl(1);
    if (syms.blis) syms.blis(1);
    if (syms.omp) syms.omp(1);
  }
}

void ensure_single_thread_blas() { ensure_thread_single_blas(); }

// Multi-threaded BLAS start-up self-check.
// Runs a tiny concurrent dsyrk + dgemm check across `num_threads` threads and verifies
// exact integer-valued FP64 accumulation before any real solve runs (< 2 ms).
void verify_concurrent_blas_once(int num_threads) {
  if (num_threads <= 1) return;
  static std::once_flag checked;
  std::call_once(checked, [num_threads] {
    ensure_single_thread_blas();
    const int nt = std::min(num_threads, 8);
    constexpr int n = 16;
    constexpr int k = 32;
    std::vector<double> A(n * k);
    for (int col = 0; col < k; ++col) {
      for (int row = 0; row < n; ++row) {
        A[row + col * n] = static_cast<double>(((row * 7 + col * 13) % 19) - 9);
      }
    }
    // Scalar exact reference C_ref = A * A^T (lower triangle).
    std::vector<double> C_ref(n * n, 0.0);
    for (int c = 0; c < n; ++c) {
      for (int r = c; r < n; ++r) {
        double s = 0.0;
        for (int p = 0; p < k; ++p) s += A[r + p * n] * A[c + p * n];
        C_ref[r + c * n] = s;
      }
    }

    std::atomic<bool> ok{true};
    parallel_for_chunks(static_cast<size_t>(nt), nt, [&](int, size_t, size_t) {
      ensure_thread_single_blas();
      std::vector<double> C(n * n, 0.0);
      std::vector<double> G(n * n, 0.0);
      const double one = 1.0;
      const double zero = 0.0;
      for (int rep = 0; rep < 4; ++rep) {
        dsyrk_("L", "N", &n, &k, &one, A.data(), &n, &zero, C.data(), &n);
        for (int c = 0; c < n; ++c) {
          for (int r = c; r < n; ++r) {
            if (C[r + c * n] != C_ref[r + c * n]) {
              ok.store(false, std::memory_order_relaxed);
            }
          }
        }
        dgemm_("N", "T", &n, &n, &k, &one, A.data(), &n, A.data(), &n, &zero, G.data(), &n);
        for (int c = 0; c < n; ++c) {
          for (int r = c; r < n; ++r) {
            if (G[r + c * n] != C_ref[r + c * n]) {
              ok.store(false, std::memory_order_relaxed);
            }
          }
        }
      }
    });
    if (!ok.load()) {
      throw std::runtime_error(
          "BLAS concurrent-call self-check FAILED: linked BLAS library is not thread-safe under "
          "parallel dsyrk/dgemm calls (use OpenBLAS with USE_LOCKING, MKL, or Accelerate)");
    }
  });
}

// Thread-safe cache of CrtContext keyed by (required_bits rounded up to 64-bit buckets,
// max exact accumulation rows).
const CrtContext& get_cached_crt(long required_bits, size_t max_rows = kCrtTileRows) {
  const long bucket = ((required_bits + 63) / 64) * 64;
  static std::mutex mu;
  static std::map<std::pair<long, size_t>, std::unique_ptr<CrtContext>> cache;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_pair(bucket, max_rows);
  auto it = cache.find(key);
  if (it == cache.end()) {
    it = cache.emplace(key, std::make_unique<CrtContext>(bucket, max_rows)).first;
  }
  return *it->second;
}

// Rows accumulated in FP64 between modular reductions in Schur assembly (multiple of
// kCrtTileRows). Larger groups use slightly smaller primes but reduce/pack the packed Gram
// accumulator far less often; the reconstructed Q is identical for any value.
// Read per assembly (one getenv per call) so tests can compare group sizes in one process.
size_t schur_group_rows() {
  size_t g = 4;
  if (const char* e = std::getenv("SDP0_SCHUR_GROUP")) {
    const long x = std::atol(e);
    if (x >= 1 && x <= 64) g = static_cast<size_t>(x);
  }
  return g * kCrtTileRows;
}

inline int64_t ceil_div2(int64_t x) noexcept { return (x >= 0) ? ((x + 1) / 2) : (x / 2); }

// Column-major packed lower-triangular index for 0 <= c <= r < N:
//   col c starts at c*N - c*(c-1)/2, entry r >= c is at offset (r - c).
inline size_t packed_lower_idx(size_t r, size_t c, size_t N) noexcept {
  return c * N - (c * (c - 1)) / 2 + (r - c);
}

// Column-blocked SYRK update into packed lower triangle C_tri (size N*(N+1)/2) for one prime:
//   C_tri += A * A^T (mod p), where A is N x t col-major (lda = N).
// Uses B_n = 256 L2-resident block scratch (512 KB per thread) and cuts C_acc RAM by 2x.
void accumulate_tile_syrk_packed(const double* A_ell, size_t N, size_t t, const CrtPrime& pr,
                                 double* C_tri_ell, std::vector<double>& blk_buf) {
  ensure_thread_single_blas();
  constexpr size_t kBn = 256;
  const size_t bn_max = std::min(N, kBn);
  if (blk_buf.size() < bn_max * bn_max) blk_buf.resize(bn_max * bn_max, 0.0);

  const int lda = static_cast<int>(N);
  const int t_i = static_cast<int>(t);
  const double one = 1.0;

  for (size_t c0 = 0; c0 < N; c0 += kBn) {
    const size_t nc = std::min(kBn, N - c0);
    // 1. Diagonal block [c0:c0+nc, c0:c0+nc] via dsyrk
    {
      const int nc_i = static_cast<int>(nc);
      // Unpack current lower triangle of diagonal block into blk_buf (col-major nc x nc).
      for (size_t j = 0; j < nc; ++j) {
        const size_t c = c0 + j;
        const size_t base = packed_lower_idx(c, c, N);
        double* dst = blk_buf.data() + j * nc;
        const double* src = C_tri_ell + base;
        for (size_t i = j; i < nc; ++i) dst[i] = src[i - j];
      }
      dsyrk_("L", "N", &nc_i, &t_i, &one, A_ell + c0, &lda, &one, blk_buf.data(), &nc_i);
      for (size_t j = 0; j < nc; ++j) {
        const size_t c = c0 + j;
        const size_t base = packed_lower_idx(c, c, N);
        const double* src = blk_buf.data() + j * nc;
        double* dst = C_tri_ell + base;
        for (size_t i = j; i < nc; ++i) {
          dst[i - j] = reduce_centered_double(src[i], pr);
        }
      }
    }

    // 2. Strictly lower off-diagonal blocks [r0:r0+nr, c0:c0+nc] via dgemm
    for (size_t r0 = c0 + kBn; r0 < N; r0 += kBn) {
      const size_t nr = std::min(kBn, N - r0);
      const int nr_i = static_cast<int>(nr);
      const int nc_i = static_cast<int>(nc);
      for (size_t j = 0; j < nc; ++j) {
        const size_t c = c0 + j;
        const size_t base = packed_lower_idx(r0, c, N);
        double* dst = blk_buf.data() + j * nr;
        const double* src = C_tri_ell + base;
        for (size_t i = 0; i < nr; ++i) dst[i] = src[i];
      }
      dgemm_("N", "T", &nr_i, &nc_i, &t_i, &one, A_ell + r0, &lda, A_ell + c0, &lda, &one,
             blk_buf.data(), &nr_i);
      for (size_t j = 0; j < nc; ++j) {
        const size_t c = c0 + j;
        const size_t base = packed_lower_idx(r0, c, N);
        const double* src = blk_buf.data() + j * nr;
        double* dst = C_tri_ell + base;
        for (size_t i = 0; i < nr; ++i) {
          dst[i] = reduce_centered_double(src[i], pr);
        }
      }
    }
  }
}

class CpuCrtBackend final : public LinearAlgebraBackend {
 public:
  explicit CpuCrtBackend(int num_threads) : num_threads_(std::max(1, num_threads)) {
    ensure_single_thread_blas();
    verify_concurrent_blas_once(num_threads_);
  }

  const char* name() const override { return "cpu_crt_blas"; }
  int num_threads() const override { return num_threads_; }
  void set_dir_profiling(bool enabled) override { dir_profiling_ = enabled; }
  BackendDirProfile dir_profile() const override { return dir_prof_; }
  void reset_dir_profile() override { dir_prof_ = BackendDirProfile{}; }

  void init(const SdpProblem& problem) override {
    if (!problem.is_packed()) {
      throw std::logic_error("CpuCrtBackend::init: SdpProblem must be packed (call ensure_packed())");
    }
    prob_ = &problem;
    has_pred_exp_ = false;
    pred_col_exp_.assign(problem.num_vars, 0);
    stats_ = CrtBackendStats{};
    dir_prof_ = BackendDirProfile{};

    psd_order_.resize(problem.psd_blocks.size());
    for (size_t j = 0; j < psd_order_.size(); ++j) psd_order_[j] = j;
    std::stable_sort(psd_order_.begin(), psd_order_.end(), [&](size_t a, size_t b) {
      return problem.psd_blocks[a].compressed_rows > problem.psd_blocks[b].compressed_rows;
    });

    const size_t N = problem.num_vars;
    const size_t tri_n = N * (N + 1) / 2;
    tri_pairs_.clear();
    tri_pairs_.reserve(tri_n);
    for (size_t c = 0; c < N; ++c) {
      for (size_t r = c; r < N; ++r) tri_pairs_.emplace_back(r, c);
    }
  }

  RowRange full_row_range() const override { return RowRange::full(*prob_); }

  void assemble_schur_range(const RowRange& range, const BigVec& lp_inv_s,
                            const std::vector<PsdBlockFactor>& psd_factors, BigMat& Q_out,
                            long work_prec) override {
    ++stats_.assemble_calls;
    const size_t N = prob_->num_vars;
    Q_out.resize(N, N, work_prec);
    Q_out.set_zero();
    if (N == 0) return;

    const size_t lp_begin = std::min(range.lp_begin, prob_->lp_c.size());
    const size_t lp_end = std::min(range.lp_end, prob_->lp_c.size());
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;

    // Count total compressed rows in this range.
    size_t total_rows = num_lp;
    for (size_t j = psd_begin; j < psd_end; ++j) {
      total_rows += prob_->psd_blocks[j].compressed_rows;
    }
    if (total_rows == 0) return;

    // Build tile schedule (each tile has <= kCrtTileRows = 256 compressed rows).
    struct TileWork {
      bool is_lp = true;
      size_t lp_start = 0;
      size_t lp_count = 0;
      std::vector<size_t> psd_blocks;
      size_t giant_psd_idx = 0;
      size_t giant_row_begin = 0;
      size_t giant_row_count = 0;
      size_t num_rows = 0;
    };
    std::vector<TileWork> tiles;
    for (size_t k = lp_begin; k < lp_end; k += kCrtTileRows) {
      TileWork tw;
      tw.is_lp = true;
      tw.lp_start = k;
      tw.lp_count = std::min(kCrtTileRows, lp_end - k);
      tw.num_rows = tw.lp_count;
      tiles.push_back(std::move(tw));
    }
    {
      TileWork cur;
      cur.is_lp = false;
      for (size_t j = psd_begin; j < psd_end; ++j) {
        const size_t r_cnt = prob_->psd_blocks[j].compressed_rows;
        if (r_cnt == 0) continue;
        if (r_cnt > kCrtTileRows) {
          if (cur.num_rows > 0) {
            tiles.push_back(std::move(cur));
            cur = TileWork{};
            cur.is_lp = false;
          }
          for (size_t r0 = 0; r0 < r_cnt; r0 += kCrtTileRows) {
            TileWork gw;
            gw.is_lp = false;
            gw.giant_psd_idx = j;
            gw.giant_row_begin = r0;
            gw.giant_row_count = std::min(kCrtTileRows, r_cnt - r0);
            gw.num_rows = gw.giant_row_count;
            tiles.push_back(std::move(gw));
          }
          continue;
        }
        if (cur.num_rows + r_cnt > kCrtTileRows && cur.num_rows > 0) {
          tiles.push_back(std::move(cur));
          cur = TileWork{};
          cur.is_lp = false;
        }
        cur.psd_blocks.push_back(j);
        cur.num_rows += r_cnt;
      }
      if (cur.num_rows > 0) tiles.push_back(std::move(cur));
    }

    constexpr long kGuardLo = 32;
    constexpr long kGuardHi = 32;
    const long max_int_bits = work_prec + kGuardLo + kGuardHi;
    const long req_bits = CrtContext::required_bits_for_dot(max_int_bits, total_rows);
    const size_t group_rows = schur_group_rows();
    const CrtContext& crt = get_cached_crt(req_bits, group_rows);
    const size_t K = crt.num_primes();
    stats_.last_group_rows = group_rows;
    stats_.last_num_primes = K;

    // Predict column max exponents e[0..N-1].
    const bool is_full_range =
        (lp_begin == 0 && lp_end == prob_->lp_c.size() && psd_begin == 0 &&
         psd_end == prob_->psd_blocks.size());
    std::vector<int64_t> col_exp(N, 0);
    if (has_pred_exp_ && pred_col_exp_.size() == N) {
      col_exp = pred_col_exp_;
    } else {
      // Cheap a-priori bound over packed exponents avoids iter-1 redo!
      std::vector<int64_t> est(N, std::numeric_limits<int64_t>::min());
      for (size_t k = lp_begin; k < lp_end; ++k) {
        if (lp_inv_s[k].is_zero()) continue;
        const int64_t wexp = ceil_div2(static_cast<int64_t>(mpfr_get_exp(lp_inv_s[k].raw())));
        for (size_t a = 0; a < N; ++a) {
          if (prob_->lp_B_packed.is_zero(k, a)) continue;
          const int64_t e = wexp + static_cast<int64_t>(prob_->lp_B_packed.get_exp(k, a));
          if (e > est[a]) est[a] = e;
        }
      }
      for (size_t j = psd_begin; j < psd_end; ++j) {
        const PsdBlock& blk = prob_->psd_blocks[j];
        const size_t r_cnt = blk.compressed_rows;
        if (r_cnt == 0) continue;
        int64_t fac_exp = 0;
        if (blk.is_compressed && psd_factors[j].has_L_tilde) {
          const BigMat& Lt = psd_factors[j].L_tilde;
          int64_t mx = std::numeric_limits<int64_t>::min();
          for (size_t r = 0; r < r_cnt; ++r) {
            for (size_t c = 0; c <= r; ++c) {
              if (!Lt(r, c).is_zero()) {
                int64_t ex = static_cast<int64_t>(mpfr_get_exp(Lt(r, c).raw()));
                if (ex > mx) mx = ex;
              }
            }
          }
          fac_exp = (mx == std::numeric_limits<int64_t>::min()) ? 0 : (mx + 4);
        } else {
          const BigMat& L = psd_factors[j].L;
          int64_t mn = std::numeric_limits<int64_t>::max();
          for (size_t r = 0; r < blk.num_rows; ++r) {
            if (!L(r, r).is_zero()) {
              int64_t ex = static_cast<int64_t>(mpfr_get_exp(L(r, r).raw()));
              if (ex < mn) mn = ex;
            }
          }
          fac_exp = (mn == std::numeric_limits<int64_t>::max()) ? 0 : (-mn + 4);
        }
        for (size_t r = 0; r < r_cnt; ++r) {
          for (size_t a = 0; a < N; ++a) {
            if (blk.B_packed.is_zero(r, a)) continue;
            const int64_t e = fac_exp + static_cast<int64_t>(blk.B_packed.get_exp(r, a));
            if (e > est[a]) est[a] = e;
          }
        }
      }
      for (size_t a = 0; a < N; ++a) {
        col_exp[a] = (est[a] == std::numeric_limits<int64_t>::min()) ? 0 : est[a];
      }
    }

    // Reusable persistent scratch buffers on CpuCrtBackend (eliminates per-iter page-fault churn).
    const size_t tri_n = N * (N + 1) / 2;
    if (U_tile_.rows != kCrtTileRows || U_tile_.cols != N || U_tile_.prec != work_prec) {
      U_tile_.resize(kCrtTileRows, N, work_prec);
    }
    const size_t need_A_res = K * group_rows * N;
    if (A_res_.size() < need_A_res) A_res_.resize(need_A_res, 0.0);
    const size_t need_C_tri = K * tri_n;
    if (C_tri_.size() < need_C_tri) C_tri_.resize(need_C_tri, 0.0);

    // Cache one giant PSD block's U matrix across its 256-row slices to avoid O(r^2) recomputation.
    BigMat giant_U_buf;
    size_t cached_giant_j = std::numeric_limits<size_t>::max();

    auto compute_tile_U = [&](const TileWork& tw, const BigMat*& mat_out, size_t& row_off_out) {
      if (tw.is_lp) {
        parallel_for_chunks(tw.lp_count, num_threads_, [&](int, size_t off0, size_t off1) {
          BigFloat sqw(work_prec), bval(work_prec);
          for (size_t off = off0; off < off1; ++off) {
            const size_t k = tw.lp_start + off;
            const BigFloat& w = lp_inv_s[k];
            if (w.is_zero()) {
              for (size_t a = 0; a < N; ++a) U_tile_(off, a).set_zero();
              continue;
            }
            mpfr_sqrt(sqw.raw(), w.raw(), MPFR_RNDN);
            for (size_t a = 0; a < N; ++a) {
              prob_->lp_B_packed.get_mpfr(k, a, bval.raw(), work_prec);
              mpfr_mul(U_tile_(off, a).raw(), sqw.raw(), bval.raw(), MPFR_RNDN);
            }
          }
        });
        mat_out = &U_tile_;
        row_off_out = 0;
      } else if (!tw.psd_blocks.empty()) {
        std::vector<size_t> row_offs(tw.psd_blocks.size(), 0);
        size_t off = 0;
        for (size_t bi = 0; bi < tw.psd_blocks.size(); ++bi) {
          row_offs[bi] = off;
          off += prob_->psd_blocks[tw.psd_blocks[bi]].compressed_rows;
        }
        parallel_for_dynamic(tw.psd_blocks.size(), num_threads_, [&](int, size_t bi) {
          const size_t j = tw.psd_blocks[bi];
          const size_t rbase = row_offs[bi];
          const PsdBlock& blk = prob_->psd_blocks[j];
          const size_t r_cnt = blk.compressed_rows;
          BigFloat tmp(work_prec), prod(work_prec);
          if (blk.is_compressed && psd_factors[j].has_L_tilde) {
            const BigMat& Lt = psd_factors[j].L_tilde;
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
                mpfr_set(U_tile_(rbase + i, col).raw(), tmp.raw(), MPFR_RNDN);
              }
            }
          } else {
            const BigMat& L = psd_factors[j].L;
            const size_t p = blk.num_rows;
            for (size_t i = 0; i < p; ++i) {
              const BigFloat& Lii = L(i, i);
              for (size_t col = 0; col < N; ++col) {
                blk.B_packed.get_mpfr(i, col, tmp.raw(), work_prec);
                for (size_t s = 0; s < i; ++s) {
                  mpfr_mul(prod.raw(), L(i, s).raw(), U_tile_(rbase + s, col).raw(), MPFR_RNDN);
                  mpfr_sub(tmp.raw(), tmp.raw(), prod.raw(), MPFR_RNDN);
                }
                mpfr_div(U_tile_(rbase + i, col).raw(), tmp.raw(), Lii.raw(), MPFR_RNDN);
              }
            }
          }
        });
        mat_out = &U_tile_;
        row_off_out = 0;
      } else {
        const size_t j = tw.giant_psd_idx;
        if (cached_giant_j != j) {
          const PsdBlock& blk = prob_->psd_blocks[j];
          const size_t r_cnt = blk.compressed_rows;
          if (giant_U_buf.rows != r_cnt || giant_U_buf.cols != N ||
              giant_U_buf.prec != work_prec) {
            giant_U_buf.resize(r_cnt, N, work_prec);
          }
          if (blk.is_compressed && psd_factors[j].has_L_tilde) {
            const BigMat& Lt = psd_factors[j].L_tilde;
            parallel_for_chunks(N, num_threads_, [&](int, size_t c0, size_t c1) {
              BigFloat tmp(work_prec);
              std::vector<BigFloat> bcol(r_cnt, BigFloat(work_prec));
              for (size_t col = c0; col < c1; ++col) {
                for (size_t s = 0; s < r_cnt; ++s) {
                  blk.B_packed.get_mpfr(s, col, bcol[s].raw(), work_prec);
                }
                for (size_t i = 0; i < r_cnt; ++i) {
                  tmp.set_zero();
                  for (size_t s = i; s < r_cnt; ++s) {
                    mpfr_fma(tmp.raw(), Lt(s, i).raw(), bcol[s].raw(), tmp.raw(), MPFR_RNDN);
                  }
                  mpfr_set(giant_U_buf(i, col).raw(), tmp.raw(), MPFR_RNDN);
                }
              }
            });
          } else {
            const BigMat& L = psd_factors[j].L;
            const size_t p = blk.num_rows;
            parallel_for_chunks(N, num_threads_, [&](int, size_t c0, size_t c1) {
              BigFloat tmp(work_prec), prod(work_prec);
              for (size_t col = c0; col < c1; ++col) {
                for (size_t i = 0; i < p; ++i) {
                  blk.B_packed.get_mpfr(i, col, tmp.raw(), work_prec);
                  for (size_t s = 0; s < i; ++s) {
                    mpfr_mul(prod.raw(), L(i, s).raw(), giant_U_buf(s, col).raw(), MPFR_RNDN);
                    mpfr_sub(tmp.raw(), tmp.raw(), prod.raw(), MPFR_RNDN);
                  }
                  mpfr_div(giant_U_buf(i, col).raw(), tmp.raw(), L(i, i).raw(), MPFR_RNDN);
                }
              }
            });
          }
          cached_giant_j = j;
        }
        mat_out = &giant_U_buf;
        row_off_out = tw.giant_row_begin;
      }
    };

    std::vector<int64_t> col_shift(N, 0);
    std::vector<int64_t> actual_max_exp(N, std::numeric_limits<int64_t>::min());

    for (int attempt = 0; attempt < 2; ++attempt) {
      std::fill(C_tri_.begin(), C_tri_.begin() + static_cast<std::ptrdiff_t>(need_C_tri), 0.0);
      std::fill(actual_max_exp.begin(), actual_max_exp.end(), std::numeric_limits<int64_t>::min());
      std::atomic<bool> overflow_detected{false};

      for (size_t a = 0; a < N; ++a) col_shift[a] = (work_prec + kGuardLo) - col_exp[a];

      // Residues of up to group_rows consecutive rows are accumulated by one SYRK per prime.
      size_t g_rows = 0;
      auto flush_group = [&]() {
        if (g_rows == 0 || overflow_detected.load(std::memory_order_relaxed)) {
          g_rows = 0;
          return;
        }
        parallel_for_chunks(K, num_threads_, [&](int, size_t e0, size_t e1) {
          std::vector<double> blk_buf;
          for (size_t ell = e0; ell < e1; ++ell) {
            const CrtPrime& pr = crt.prime(ell);
            double* C_tri_ell = C_tri_.data() + ell * tri_n;
            const double* A_ell = A_res_.data() + ell * (group_rows * N);
            accumulate_tile_syrk_packed(A_ell, N, g_rows, pr, C_tri_ell, blk_buf);
          }
        });
        g_rows = 0;
      };

      for (size_t ti = 0; ti < tiles.size(); ++ti) {
        const TileWork& tw = tiles[ti];
        const size_t t = tw.num_rows;
        if (g_rows + t > group_rows) flush_group();
        const size_t g_off = g_rows;
        const BigMat* tile_mat = nullptr;
        size_t tile_row_off = 0;
        compute_tile_U(tw, tile_mat, tile_row_off);

        const int nt_rows = std::max(1, std::min<int>(num_threads_, static_cast<int>(t)));
        std::vector<std::vector<int64_t>> local_max(
            static_cast<size_t>(nt_rows),
            std::vector<int64_t>(N, std::numeric_limits<int64_t>::min()));

        parallel_for_chunks(t, nt_rows, [&](int tid, size_t r0, size_t r1) {
          auto& lmax = local_max[static_cast<size_t>(tid)];
          CrtScratch scratch(work_prec + 64);
          std::vector<double> row_res(N * K, 0.0);
          for (size_t r = r0; r < r1; ++r) {
            bool ov = overflow_detected.load(std::memory_order_relaxed);
            for (size_t a = 0; a < N; ++a) {
              const BigFloat& v = (*tile_mat)(tile_row_off + r, a);
              if (!v.is_zero() && !v.is_nan() && !v.is_inf()) {
                const int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
                if (ex > lmax[a]) lmax[a] = ex;
              }
              if (!ov) {
                if (!crt.quantize_and_extract(v.raw(), col_shift[a], max_int_bits,
                                              row_res.data() + a * K, 1, scratch)) {
                  overflow_detected.store(true, std::memory_order_relaxed);
                  ov = true;
                }
              }
            }
            if (!ov) {
              for (size_t ell = 0; ell < K; ++ell) {
                double* dst = A_res_.data() + ell * (group_rows * N) + (g_off + r) * N;
                for (size_t a = 0; a < N; ++a) dst[a] = row_res[a * K + ell];
              }
            }
          }
        });

        for (int tid = 0; tid < nt_rows; ++tid) {
          for (size_t a = 0; a < N; ++a) {
            if (local_max[static_cast<size_t>(tid)][a] > actual_max_exp[a]) {
              actual_max_exp[a] = local_max[static_cast<size_t>(tid)][a];
            }
          }
        }

        if (overflow_detected.load(std::memory_order_relaxed)) continue;
        g_rows += t;
      }
      // Column-blocked packed-lower-triangle exact FP64 dsyrk/dgemm per prime.
      flush_group();

      bool need_redo = overflow_detected.load(std::memory_order_relaxed);
      if (!need_redo) {
        for (size_t a = 0; a < N; ++a) {
          if (actual_max_exp[a] != std::numeric_limits<int64_t>::min() &&
              actual_max_exp[a] < col_exp[a] - kGuardLo) {
            need_redo = true;
            break;
          }
        }
      }

      if (!need_redo) break;
      if (attempt == 1) {
        throw std::runtime_error("CpuCrtBackend::assemble_schur_range: CRT overflow on retry");
      }

      ++stats_.assemble_redos;
      for (size_t a = 0; a < N; ++a) {
        col_exp[a] =
            (actual_max_exp[a] == std::numeric_limits<int64_t>::min()) ? 0 : actual_max_exp[a];
      }
    }

    // Reconstruct lower triangle of Q_out via exact CRT in parallel and mirror upper triangle.
    parallel_for_chunks(tri_n, num_threads_, [&](int, size_t p0, size_t p1) {
      CrtScratch scratch(work_prec + 64);
      for (size_t idx = p0; idx < p1; ++idx) {
        const size_t r = tri_pairs_[idx].first;
        const size_t c = tri_pairs_[idx].second;
        if (actual_max_exp[r] == std::numeric_limits<int64_t>::min() ||
            actual_max_exp[c] == std::numeric_limits<int64_t>::min()) {
          Q_out(r, c).set_zero();
        } else {
          const int64_t out_shift = -(col_shift[r] + col_shift[c]);
          crt.reconstruct_mpfr(C_tri_.data() + idx, tri_n, out_shift, Q_out(r, c).raw(), scratch);
        }
        if (r != c) mpfr_set(Q_out(c, r).raw(), Q_out(r, c).raw(), MPFR_RNDN);
      }
    });

    if (is_full_range) {
      pred_col_exp_.resize(N);
      for (size_t a = 0; a < N; ++a) {
        if (!Q_out(a, a).is_zero() && !Q_out(a, a).is_nan() && !Q_out(a, a).is_inf()) {
          const int64_t qex = static_cast<int64_t>(mpfr_get_exp(Q_out(a, a).raw()));
          pred_col_exp_[a] = ceil_div2(qex);
        } else {
          pred_col_exp_[a] = 0;
        }
      }
      has_pred_exp_ = true;
    }
  }

  bool cholesky_factor(const BigMat& Q, BigMat& L_out, double& cond_est_out,
                       long work_prec) override {
    return crt_cholesky_recursive(Q, L_out, cond_est_out, work_prec, num_threads_, 64);
  }

  void cholesky_solve(const BigMat& L, BigVec& rhs_in_out, long work_prec) override {
    // Bit-identical to the scalar forward/backward sweeps; forward sweep parallel over rows.
    chol_solve_blocked(L, rhs_in_out, work_prec, num_threads_);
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

  CrtBackendStats stats() const { return stats_; }

  void set_pred_exps_for_test(const std::vector<int64_t>& exps) {
    pred_col_exp_ = exps;
    has_pred_exp_ = true;
  }

 private:
  int num_threads_ = 1;
  const SdpProblem* prob_ = nullptr;
  std::vector<size_t> psd_order_;
  bool has_pred_exp_ = false;
  std::vector<int64_t> pred_col_exp_;
  CrtBackendStats stats_;
  bool dir_profiling_ = false;
  BackendDirProfile dir_prof_{};

  // Persistent scratch reused across iterations (avoiding repeated large allocations).
  BigMat U_tile_;
  std::vector<double> A_res_;
  std::vector<double> C_tri_;
  std::vector<std::pair<size_t, size_t>> tri_pairs_;
};

}  // namespace

namespace {
// Generic CRT-BLAS product core: emit(i, j, value) receives each entry of A * B^T rounded to
// work_prec (exact +0 when a row is zero). getA(i, s) / getB(j, s) return const BigFloat&.
template <class GetA, class GetB, class Emit>
void crt_gemm_core(size_t m, size_t n, size_t k, GetA getA, GetB getB, Emit emit,
                   long work_prec, int num_threads) {
  ensure_single_thread_blas();
  if (m == 0 || n == 0 || k == 0) return;

  constexpr long kGuard = 32;
  const long int_bits = work_prec + kGuard;
  const long req_bits = CrtContext::required_bits_for_dot(int_bits, k);
  const CrtContext& crt = get_cached_crt(req_bits);
  const size_t K = crt.num_primes();

  std::vector<int64_t> shiftA(m, 0), shiftB(n, 0);
  std::vector<bool> zeroA(m, true), zeroB(n, true);
  for (size_t i = 0; i < m; ++i) {
    int64_t mx = std::numeric_limits<int64_t>::min();
    for (size_t s = 0; s < k; ++s) {
      const BigFloat& v = getA(i, s);
      if (!v.is_zero()) {
        int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
        if (ex > mx) mx = ex;
      }
    }
    if (mx != std::numeric_limits<int64_t>::min()) {
      zeroA[i] = false;
      shiftA[i] = (int_bits - 1) - mx;
    }
  }
  for (size_t j = 0; j < n; ++j) {
    int64_t mx = std::numeric_limits<int64_t>::min();
    for (size_t s = 0; s < k; ++s) {
      const BigFloat& v = getB(j, s);
      if (!v.is_zero()) {
        int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
        if (ex > mx) mx = ex;
      }
    }
    if (mx != std::numeric_limits<int64_t>::min()) {
      zeroB[j] = false;
      shiftB[j] = (int_bits - 1) - mx;
    }
  }

  std::vector<double> C_acc(K * m * n, 0.0);
  std::vector<double> A_res(K * m * std::min(k, kCrtTileRows), 0.0);
  std::vector<double> B_res(K * n * std::min(k, kCrtTileRows), 0.0);

  for (size_t k0 = 0; k0 < k; k0 += kCrtTileRows) {
    const size_t t = std::min(kCrtTileRows, k - k0);

    parallel_for_chunks(m, num_threads, [&](int, size_t i0, size_t i1) {
      CrtScratch scratch(work_prec + 64);
      std::vector<double> tmp_res(K, 0.0);
      for (size_t i = i0; i < i1; ++i) {
        if (zeroA[i]) {
          for (size_t ell = 0; ell < K; ++ell)
            for (size_t s = 0; s < t; ++s) A_res[ell * (m * t) + i + s * m] = 0.0;
          continue;
        }
        for (size_t s = 0; s < t; ++s) {
          crt.quantize_and_extract(getA(i, k0 + s).raw(), shiftA[i], int_bits, tmp_res.data(), 1,
                                   scratch);
          for (size_t ell = 0; ell < K; ++ell) {
            A_res[ell * (m * t) + i + s * m] = tmp_res[ell];
          }
        }
      }
    });

    parallel_for_chunks(n, num_threads, [&](int, size_t j0, size_t j1) {
      CrtScratch scratch(work_prec + 64);
      std::vector<double> tmp_res(K, 0.0);
      for (size_t j = j0; j < j1; ++j) {
        if (zeroB[j]) {
          for (size_t ell = 0; ell < K; ++ell)
            for (size_t s = 0; s < t; ++s) B_res[ell * (n * t) + j + s * n] = 0.0;
          continue;
        }
        for (size_t s = 0; s < t; ++s) {
          crt.quantize_and_extract(getB(j, k0 + s).raw(), shiftB[j], int_bits, tmp_res.data(), 1,
                                   scratch);
          for (size_t ell = 0; ell < K; ++ell) {
            B_res[ell * (n * t) + j + s * n] = tmp_res[ell];
          }
        }
      }
    });

    const int m_i = static_cast<int>(m);
    const int n_i = static_cast<int>(n);
    const int t_i = static_cast<int>(t);
    const double one = 1.0;
    parallel_for_chunks(K, num_threads, [&](int, size_t e0, size_t e1) {
      ensure_thread_single_blas();
      for (size_t ell = e0; ell < e1; ++ell) {
        const CrtPrime& pr = crt.prime(ell);
        double* C_ell = C_acc.data() + ell * (m * n);
        const double* A_ell = A_res.data() + ell * (m * t);
        const double* B_ell = B_res.data() + ell * (n * t);
        dgemm_("N", "T", &m_i, &n_i, &t_i, &one, A_ell, &m_i, B_ell, &n_i, &one, C_ell, &m_i);
        for (size_t idx = 0; idx < m * n; ++idx) {
          C_ell[idx] = reduce_centered_double(C_ell[idx], pr);
        }
      }
    });
  }

  parallel_for_chunks(m * n, num_threads, [&](int, size_t idx0, size_t idx1) {
    CrtScratch scratch(work_prec + 64);
    BigFloat val(work_prec);
    for (size_t idx = idx0; idx < idx1; ++idx) {
      const size_t i = idx % m;
      const size_t j = idx / m;
      if (zeroA[i] || zeroB[j]) {
        val.set_zero();
      } else {
        crt.reconstruct_mpfr(C_acc.data() + idx, m * n, -(shiftA[i] + shiftB[j]), val.raw(),
                             scratch);
      }
      emit(i, j, val);
    }
  });
}

// Generic CRT-BLAS SYRK core: emit(r, c, value) for r >= c receives (A * A^T)(r, c) rounded to
// work_prec (exact +0 when a row is zero).
template <class GetA, class Emit>
void crt_syrk_core(size_t m, size_t k, GetA getA, Emit emit, long work_prec, int num_threads) {
  ensure_single_thread_blas();
  if (m == 0 || k == 0) return;

  constexpr long kGuard = 32;
  const long int_bits = work_prec + kGuard;
  const long req_bits = CrtContext::required_bits_for_dot(int_bits, k);
  const CrtContext& crt = get_cached_crt(req_bits);
  const size_t K = crt.num_primes();

  std::vector<int64_t> shiftA(m, 0);
  std::vector<bool> zeroA(m, true);
  for (size_t i = 0; i < m; ++i) {
    int64_t mx = std::numeric_limits<int64_t>::min();
    for (size_t s = 0; s < k; ++s) {
      const BigFloat& v = getA(i, s);
      if (!v.is_zero()) {
        int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
        if (ex > mx) mx = ex;
      }
    }
    if (mx != std::numeric_limits<int64_t>::min()) {
      zeroA[i] = false;
      shiftA[i] = (int_bits - 1) - mx;
    }
  }

  const size_t tri_m = m * (m + 1) / 2;
  std::vector<double> C_tri(K * tri_m, 0.0);
  std::vector<double> A_res(K * m * std::min(k, kCrtTileRows), 0.0);

  for (size_t k0 = 0; k0 < k; k0 += kCrtTileRows) {
    const size_t t = std::min(kCrtTileRows, k - k0);
    parallel_for_chunks(m, num_threads, [&](int, size_t i0, size_t i1) {
      CrtScratch scratch(work_prec + 64);
      std::vector<double> tmp_res(K, 0.0);
      for (size_t i = i0; i < i1; ++i) {
        if (zeroA[i]) {
          for (size_t ell = 0; ell < K; ++ell)
            for (size_t s = 0; s < t; ++s) A_res[ell * (m * t) + i + s * m] = 0.0;
          continue;
        }
        for (size_t s = 0; s < t; ++s) {
          crt.quantize_and_extract(getA(i, k0 + s).raw(), shiftA[i], int_bits, tmp_res.data(), 1,
                                   scratch);
          for (size_t ell = 0; ell < K; ++ell) {
            A_res[ell * (m * t) + i + s * m] = tmp_res[ell];
          }
        }
      }
    });

    parallel_for_chunks(K, num_threads, [&](int, size_t e0, size_t e1) {
      std::vector<double> blk_buf;
      for (size_t ell = e0; ell < e1; ++ell) {
        const CrtPrime& pr = crt.prime(ell);
        double* C_tri_ell = C_tri.data() + ell * tri_m;
        const double* A_ell = A_res.data() + ell * (m * t);
        accumulate_tile_syrk_packed(A_ell, m, t, pr, C_tri_ell, blk_buf);
      }
    });
  }

  std::vector<std::pair<size_t, size_t>> pairs;
  pairs.reserve(tri_m);
  for (size_t c = 0; c < m; ++c)
    for (size_t r = c; r < m; ++r) pairs.emplace_back(r, c);

  parallel_for_chunks(tri_m, num_threads, [&](int, size_t p0, size_t p1) {
    CrtScratch scratch(work_prec + 64);
    BigFloat val(work_prec);
    for (size_t idx = p0; idx < p1; ++idx) {
      const size_t r = pairs[idx].first;
      const size_t c = pairs[idx].second;
      if (zeroA[r] || zeroA[c]) {
        val.set_zero();
      } else {
        crt.reconstruct_mpfr(C_tri.data() + idx, tri_m, -(shiftA[r] + shiftA[c]), val.raw(),
                             scratch);
      }
      emit(r, c, val);
    }
  });
}

}  // namespace

void crt_gemm_ABT(const BigMat& A, const BigMat& B, BigMat& C_out, long work_prec,
                  int num_threads) {
  const size_t m = A.rows;
  const size_t k = A.cols;
  const size_t n = B.rows;
  if (B.cols != k) throw std::runtime_error("crt_gemm_ABT: inner dimension mismatch");
  C_out.resize(m, n, work_prec);
  C_out.set_zero();
  crt_gemm_core(
      m, n, k, [&](size_t i, size_t s) -> const BigFloat& { return A(i, s); },
      [&](size_t j, size_t s) -> const BigFloat& { return B(j, s); },
      [&](size_t i, size_t j, const BigFloat& v) { mpfr_set(C_out(i, j).raw(), v.raw(), MPFR_RNDN); },
      work_prec, num_threads);
}

void crt_syrk_AAT(const BigMat& A, BigMat& C_out, long work_prec, int num_threads) {
  const size_t m = A.rows;
  const size_t k = A.cols;
  C_out.resize(m, m, work_prec);
  C_out.set_zero();
  crt_syrk_core(
      m, k, [&](size_t i, size_t s) -> const BigFloat& { return A(i, s); },
      [&](size_t r, size_t c, const BigFloat& v) {
        mpfr_set(C_out(r, c).raw(), v.raw(), MPFR_RNDN);
        if (r != c) mpfr_set(C_out(c, r).raw(), v.raw(), MPFR_RNDN);
      },
      work_prec, num_threads);
}

bool crt_cholesky_recursive(const BigMat& Q, BigMat& L_out, double& cond_est_out, long work_prec,
                            int num_threads, size_t base_size) {
  ensure_single_thread_blas();
  // In-place recursion (no submatrix copies); bit-identical to chol_recursive_impl.
  auto gemm_sub = [&](BigMat& W, size_t xr0, size_t xc0, size_t m, size_t k1, size_t lr0,
                      size_t k2, size_t br0, size_t bc0) {
    crt_gemm_core(
        m, k2, k1, [&](size_t i, size_t s) -> const BigFloat& { return W(xr0 + i, xc0 + s); },
        [&](size_t j, size_t s) -> const BigFloat& { return W(lr0 + j, xc0 + s); },
        [&](size_t i, size_t j, const BigFloat& v) {
          BigFloat& dst = W(br0 + i, bc0 + j);
          mpfr_sub(dst.raw(), dst.raw(), v.raw(), MPFR_RNDN);
        },
        work_prec, num_threads);
  };
  auto syrk_sub = [&](BigMat& W, size_t ar0, size_t ac0, size_t m, size_t k, size_t s0) {
    crt_syrk_core(
        m, k, [&](size_t i, size_t s) -> const BigFloat& { return W(ar0 + i, ac0 + s); },
        [&](size_t r, size_t c, const BigFloat& v) {
          BigFloat& dst = W(s0 + r, s0 + c);
          mpfr_sub(dst.raw(), dst.raw(), v.raw(), MPFR_RNDN);
        },
        work_prec, num_threads);
  };
  return chol_detail::chol_inplace(Q, L_out, &cond_est_out, work_prec, num_threads,
                                   std::max<size_t>(1, base_size), gemm_sub, syrk_sub);
}

bool get_crt_backend_stats(const LinearAlgebraBackend& backend, CrtBackendStats& stats_out) {
  if (const auto* p = dynamic_cast<const CpuCrtBackend*>(&backend)) {
    stats_out = p->stats();
    return true;
  }
#ifdef SDP0_HAVE_CUDA
  if (get_cuda_backend_stats(backend, stats_out)) return true;
#endif
  return false;
}

bool set_crt_backend_pred_exps(LinearAlgebraBackend& backend, const std::vector<int64_t>& exps) {
  if (auto* p = dynamic_cast<CpuCrtBackend*>(&backend)) {
    p->set_pred_exps_for_test(exps);
    return true;
  }
#ifdef SDP0_HAVE_CUDA
  if (set_cuda_backend_pred_exps(backend, exps)) return true;
#endif
  return false;
}

#ifndef SDP0_HAVE_CUDA
std::unique_ptr<LinearAlgebraBackend> create_cuda_backend(int, int) {
  throw std::runtime_error(
      "SDP0 was built without CUDA support; rebuild with -DSDP0_ENABLE_CUDA=ON");
}

bool has_cuda_backend() { return false; }
#endif

std::unique_ptr<LinearAlgebraBackend> create_cpu_crt_backend(int num_threads) {
  return std::make_unique<CpuCrtBackend>(num_threads);
}

}  // namespace sdp0
