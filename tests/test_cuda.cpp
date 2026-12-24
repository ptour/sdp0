#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"

#include "run_verifier.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#ifndef SDP0_SOURCE_DIR
#define SDP0_SOURCE_DIR "."
#endif

namespace {

void check(bool cond, const std::string& msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    std::exit(1);
  }
}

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

double vec_rel_err_log2(const sdp0::BigVec& a, const sdp0::BigVec& b, long prec) {
  sdp0::BigFloat num(prec), den(prec), d(prec), t(prec);
  num.set_zero();
  den.set_zero();
  for (size_t i = 0; i < a.size(); ++i) {
    mpfr_sub(d.raw(), a[i].raw(), b[i].raw(), MPFR_RNDN);
    mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
    if (mpfr_cmp(d.raw(), num.raw()) > 0) mpfr_set(num.raw(), d.raw(), MPFR_RNDN);
    mpfr_abs(t.raw(), b[i].raw(), MPFR_RNDN);
    if (mpfr_cmp(t.raw(), den.raw()) > 0) mpfr_set(den.raw(), t.raw(), MPFR_RNDN);
  }
  if (num.is_zero()) return -1e9;
  if (den.is_zero()) return 1e9;
  mpfr_div(t.raw(), num.raw(), den.raw(), MPFR_RNDN);
  mpfr_exp_t e = 0;
  double m = mpfr_get_d_2exp(&e, t.raw(), MPFR_RNDN);
  return std::log2(std::abs(m)) + static_cast<double>(e);
}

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

// Build synthetic random multi-tile SDP with 1e200 dynamic range spread, LP + uncompressed + compressed PSD blocks.
void make_random_sdp(size_t N, size_t num_lp, size_t num_psd, long prec, std::mt19937_64& rng,
                     sdp0::SdpProblem& prob, sdp0::BigVec& lp_inv_s,
                     std::vector<sdp0::PsdBlockFactor>& facs) {
  prob = sdp0::SdpProblem();
  prob.prec_bits = prec;
  prob.num_vars = N;
  prob.lp_c.resize(num_lp, prec);
  prob.lp_B.resize(num_lp, N, prec);

  std::vector<long> col_scale_exp(N);
  for (size_t a = 0; a < N; ++a) {
    col_scale_exp[a] = -330 + static_cast<long>(a) * 28;
  }

  lp_inv_s.resize(num_lp, prec);
  for (size_t k = 0; k < num_lp; ++k) {
    sdp0::BigFloat w = rand_bigfloat(rng, prec);
    mpfr_abs(w.raw(), w.raw(), MPFR_RNDN);
    mpfr_add_d(w.raw(), w.raw(), 0.25, MPFR_RNDN);
    mpfr_mul_2si(lp_inv_s[k].raw(), w.raw(), -100 + static_cast<long>((k * 200) / std::max<size_t>(1, num_lp)),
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
      // Make odd blocks compressible (row p proportional to row 0 or 1) to exercise E_j & L_tilde!
      if ((j % 2 == 1) && p >= 2) {
        const size_t rep = p % 2;
        sdp0::BigFloat lam(prec);
        lam.set_d(1.25 * static_cast<double>(p));
        for (size_t a = 0; a < N; ++a) {
          mpfr_mul(blk.B(p, a).raw(), blk.B(rep, a).raw(), lam.raw(), MPFR_RNDN);
        }
      } else {
        for (size_t a = 0; a < N; ++a) {
          sdp0::BigFloat v = rand_bigfloat(rng, prec);
          mpfr_mul_2si(blk.B(p, a).raw(), v.raw(), col_scale_exp[a], MPFR_RNDN);
        }
      }
    }
    prob.psd_blocks.push_back(std::move(blk));
  }

  sdp0::compress_sdp_problem(prob, 2);

  for (size_t j = 0; j < num_psd; ++j) {
    const auto& blk = prob.psd_blocks[j];
    const size_t p = blk.num_rows;
    facs[j].L.resize(p, p, prec);
    for (size_t r = 0; r < p; ++r) {
      facs[j].L(r, r).set_d(2.0 + 0.5 * static_cast<double>(r));
      for (size_t c = 0; c < r; ++c) facs[j].L(r, c).set_d(0.15 * static_cast<double>(r - c));
    }
    if (blk.is_compressed) {
      // Compute exact W = E^T (L L^T)^{-1} E = (L^{-1} E)^T (L^{-1} E) and Cholesky factor L_tilde.
      const size_t r_cnt = blk.compressed_rows;
      sdp0::BigMat invLE(p, r_cnt, prec);
      sdp0::BigFloat tmp(prec), prod(prec);
      for (size_t col = 0; col < r_cnt; ++col) {
        for (size_t i = 0; i < p; ++i) {
          if (blk.E_rep[i] == static_cast<int32_t>(col)) {
            mpfr_set(tmp.raw(), blk.E_lambda[i].raw(), MPFR_RNDN);
          } else {
            tmp.set_zero();
          }
          for (size_t s = 0; s < i; ++s) {
            mpfr_mul(prod.raw(), facs[j].L(i, s).raw(), invLE(s, col).raw(), MPFR_RNDN);
            mpfr_sub(tmp.raw(), tmp.raw(), prod.raw(), MPFR_RNDN);
          }
          mpfr_div(invLE(i, col).raw(), tmp.raw(), facs[j].L(i, i).raw(), MPFR_RNDN);
        }
      }
      sdp0::BigMat W(r_cnt, r_cnt, prec);
      W.set_zero();
      for (size_t r = 0; r < r_cnt; ++r) {
        for (size_t c = 0; c <= r; ++c) {
          for (size_t i = 0; i < p; ++i) {
            mpfr_fma(W(r, c).raw(), invLE(i, r).raw(), invLE(i, c).raw(), W(r, c).raw(), MPFR_RNDN);
          }
          if (r != c) mpfr_set(W(c, r).raw(), W(r, c).raw(), MPFR_RNDN);
        }
      }
      double c_est = 0.0;
      auto ref_tmp = sdp0::create_cpu_ref_backend(1);
      check(ref_tmp->cholesky_factor(W, facs[j].L_tilde, c_est, prec), "L_tilde Cholesky failed");
      facs[j].has_L_tilde = true;
    }
  }
}

sdp0::BigMat make_synthetic_spd(size_t n, double log10_kappa, bool graded, long prec,
                                std::mt19937_64& rng) {
  sdp0::BigMat U(n, n, prec);
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) U(i, j) = rand_bigfloat(rng, prec);

  sdp0::BigFloat dot(prec), norm(prec);
  for (size_t j = 0; j < n; ++j) {
    for (int pass = 0; pass < 2; ++pass) {
      for (size_t k = 0; k < j; ++k) {
        dot.set_zero();
        for (size_t i = 0; i < n; ++i)
          mpfr_fma(dot.raw(), U(i, k).raw(), U(i, j).raw(), dot.raw(), MPFR_RNDN);
        sdp0::BigFloat ptmp(prec);
        for (size_t i = 0; i < n; ++i) {
          mpfr_mul(ptmp.raw(), dot.raw(), U(i, k).raw(), MPFR_RNDN);
          mpfr_sub(U(i, j).raw(), U(i, j).raw(), ptmp.raw(), MPFR_RNDN);
        }
      }
    }
    norm.set_zero();
    for (size_t i = 0; i < n; ++i)
      mpfr_fma(norm.raw(), U(i, j).raw(), U(i, j).raw(), norm.raw(), MPFR_RNDN);
    mpfr_sqrt(norm.raw(), norm.raw(), MPFR_RNDN);
    for (size_t i = 0; i < n; ++i) mpfr_div(U(i, j).raw(), U(i, j).raw(), norm.raw(), MPFR_RNDN);
  }

  sdp0::BigVec sigma(n, prec);
  sdp0::BigFloat ten(prec), ex(prec);
  ten.set_si(10);
  for (size_t k = 0; k < n; ++k) {
    double e = -log10_kappa * static_cast<double>(k) / static_cast<double>(n - 1);
    ex.set_d(e);
    mpfr_pow(sigma[k].raw(), ten.raw(), ex.raw(), MPFR_RNDN);
  }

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
    std::vector<long> dexp(n);
    for (size_t i = 0; i < n; ++i) dexp[i] = -130 + static_cast<long>((260 * i) / (n - 1));
    for (size_t i = 0; i < n; ++i)
      for (size_t j = 0; j < n; ++j)
        mpfr_mul_2si(Q(i, j).raw(), Q(i, j).raw(), dexp[i] + dexp[j], MPFR_RNDN);
  }
  return Q;
}

// GPU Schur exactness, redo-on-overflow/precision, row-range & streaming bit-for-bit,
// and apply_B / apply_BT parity vs the MPFR reference at 512, 768, 1024 bits.
void test_g1_g2_g4() {
  std::mt19937_64 rng(20261202ULL);
  for (long prec : {512L, 768L, 1024L}) {
    const size_t N = 24;
    const size_t num_lp = 310;  // > 256 => multi-tile!
    const size_t num_psd = 12;

    sdp0::SdpProblem prob;
    sdp0::BigVec lp_inv_s;
    std::vector<sdp0::PsdBlockFactor> facs;
    make_random_sdp(N, num_lp, num_psd, prec, rng, prob, lp_inv_s, facs);

    auto ref = sdp0::create_cpu_ref_backend(2);
    auto gpu = sdp0::create_cuda_backend(2);
    ref->init(prob);
    gpu->init(prob);

    sdp0::BigMat Q_ref, Q_gpu;
    ref->assemble_schur(lp_inv_s, facs, Q_ref, prec);
    gpu->assemble_schur(lp_inv_s, facs, Q_gpu, prec);

    const double err_log2 = max_componentwise_err_log2(Q_gpu, Q_ref, Q_ref, prec);
    const double limit_log2 = -static_cast<double>(prec) + 16.0;
    check(err_log2 <= limit_log2,
          "GPU assemble_schur error too large at prec=" + std::to_string(prec) + ": 2^" +
              std::to_string(err_log2));
    std::printf("[PASS] GPU assemble_schur vs ref @ %ld bits (multi-tile, compressed, 1e200): err=2^%.1f\n",
                prec, err_log2);

    // Redo-on-overflow AND redo-on-precision-loss at 512 and 1024 bits.
    if (prec == 512 || prec == 1024) {
      sdp0::CrtBackendStats st0, st1, st2;
      check(sdp0::get_crt_backend_stats(*gpu, st0), "get_crt_backend_stats");

      std::vector<int64_t> too_small(N, -500);
      check(sdp0::set_crt_backend_pred_exps(*gpu, too_small), "set_crt_backend_pred_exps");
      sdp0::BigMat Q_ov;
      gpu->assemble_schur(lp_inv_s, facs, Q_ov, prec);
      sdp0::get_crt_backend_stats(*gpu, st1);
      check(st1.assemble_redos == st0.assemble_redos + 1, "GPU overflow redo did not trigger");
      check(max_componentwise_err_log2(Q_ov, Q_ref, Q_ref, prec) <= limit_log2,
            "GPU overflow redo accuracy failed");

      std::vector<int64_t> too_large(N, 600);
      sdp0::set_crt_backend_pred_exps(*gpu, too_large);
      sdp0::BigMat Q_lo;
      gpu->assemble_schur(lp_inv_s, facs, Q_lo, prec);
      sdp0::get_crt_backend_stats(*gpu, st2);
      check(st2.assemble_redos == st1.assemble_redos + 1,
            "GPU precision-loss redo did not trigger");
      check(max_componentwise_err_log2(Q_lo, Q_ref, Q_ref, prec) <= limit_log2,
            "GPU precision-loss redo accuracy failed");
      std::printf("[PASS] GPU overflow + precision-loss redos @ %ld bits\n", prec);
    }

    // 3-way row-range partitioning + forced host-streaming mode + apply_B / apply_BT parity.
    if (prec == 512 || prec == 1024) {
      sdp0::RowRange r0{0, 100, 0, 4};
      sdp0::RowRange r1{100, 260, 4, 8};
      sdp0::RowRange r2{260, num_lp, 8, num_psd};
      sdp0::BigMat Q0, Q1, Q2, Qsum(N, N, prec);
      gpu->assemble_schur_range(r0, lp_inv_s, facs, Q0, prec);
      gpu->assemble_schur_range(r1, lp_inv_s, facs, Q1, prec);
      gpu->assemble_schur_range(r2, lp_inv_s, facs, Q2, prec);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
          mpfr_add(Qsum(i, j).raw(), Q0(i, j).raw(), Q1(i, j).raw(), MPFR_RNDN);
          mpfr_add(Qsum(i, j).raw(), Qsum(i, j).raw(), Q2(i, j).raw(), MPFR_RNDN);
        }
      }
      const double part_err = max_componentwise_err_log2(Qsum, Q_ref, Q_ref, prec);
      check(part_err <= limit_log2, "3-way GPU Schur mismatch");

      // Forced pinned-host streaming mode must match VRAM-resident bit-for-bit!
      setenv("SDP0_CUDA_FORCE_STREAM", "1", 1);
      auto gpu_stream = sdp0::create_cuda_backend(2);
      gpu_stream->init(prob);
      unsetenv("SDP0_CUDA_FORCE_STREAM");
      check(std::string(gpu_stream->name()) == "cuda_crt_streaming",
            "forced streaming mode not active");

      sdp0::BigMat Q_stream;
      gpu_stream->assemble_schur(lp_inv_s, facs, Q_stream, prec);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
          check(mpfr_cmp(Q_stream(i, j).raw(), Q_gpu(i, j).raw()) == 0,
                "streaming vs resident Q not bit-for-bit equal");
        }
      }

      // apply_B & apply_BT parity vs ref (both resident and streaming).
      sdp0::BigVec y(N, prec);
      for (size_t a = 0; a < N; ++a) y[a] = rand_bigfloat(rng, prec);
      sdp0::BigVec lp_ref, lp_gpu, lp_str;
      std::vector<sdp0::BigVec> psd_ref, psd_gpu, psd_str;
      ref->apply_B(y, lp_ref, psd_ref, prec);
      gpu->apply_B(y, lp_gpu, psd_gpu, prec);
      gpu_stream->apply_B(y, lp_str, psd_str, prec);

      const double b_limit = -static_cast<double>(prec) + 10.0;
      check(vec_rel_err_log2(lp_gpu, lp_ref, prec) <= b_limit, "GPU apply_B LP mismatch");
      check(vec_rel_err_log2(lp_str, lp_ref, prec) <= b_limit, "GPU streaming apply_B LP mismatch");
      for (size_t j = 0; j < num_psd; ++j) {
        check(vec_rel_err_log2(psd_gpu[j], psd_ref[j], prec) <= b_limit,
              "GPU apply_B PSD mismatch");
        check(vec_rel_err_log2(psd_str[j], psd_ref[j], prec) <= b_limit,
              "GPU streaming apply_B PSD mismatch");
      }

      sdp0::BigVec bt_ref, bt_gpu, bt_str;
      ref->apply_BT(lp_ref, psd_ref, bt_ref, prec);
      gpu->apply_BT(lp_ref, psd_ref, bt_gpu, prec);
      gpu_stream->apply_BT(lp_ref, psd_ref, bt_str, prec);
      check(vec_rel_err_log2(bt_gpu, bt_ref, prec) <= b_limit, "GPU apply_BT mismatch");
      check(vec_rel_err_log2(bt_str, bt_ref, prec) <= b_limit, "GPU streaming apply_BT mismatch");

      std::printf("[PASS] Row-range partition + streaming bit-for-bit + apply_B/BT @ %ld bits\n", prec);
    }
  }
}

// Synthetic ill-conditioned GPU recursive Cholesky against the accuracy requirement
// (componentwise relative to sqrt(Q_aa * Q_bb) + dy bits criterion) at kappa = 1e60, 1e100, 1e150.
// Schur row grouping (SDP0_SCHUR_GROUP) and cold-buffer overflow.
// > 1024 rows so group 4 = one full 1024-row group + short tail; group 3 splits unevenly. Resident
// and forced-streaming paths; 512/768/1024 hit the DevFloatT<9/13/17> specializations, 1536 the
// generic fallback. A *fresh* backend whose first assembly overflows must match bit-for-bit:
// the residue buffer is cold cudaMalloc storage there, unlike the warm-buffer overflow test
// above (worth running under an uninitialized-memory checker).
void test_g6_schur_grouping() {
  std::mt19937_64 rng(20261205ULL);
  for (long prec : {512L, 768L, 1024L, 1536L}) {
    const size_t N = 16, num_lp = 1100, num_psd = 6;
    sdp0::SdpProblem prob;
    sdp0::BigVec lp_inv_s;
    std::vector<sdp0::PsdBlockFactor> facs;
    make_random_sdp(N, num_lp, num_psd, prec, rng, prob, lp_inv_s, facs);

    auto assemble = [&](const char* group, bool stream, bool cold_overflow, uint64_t* rows_used) {
      setenv("SDP0_SCHUR_GROUP", group, 1);
      if (stream) setenv("SDP0_CUDA_FORCE_STREAM", "1", 1);
      auto gpu = sdp0::create_cuda_backend(2);
      gpu->init(prob);
      unsetenv("SDP0_CUDA_FORCE_STREAM");
      if (stream) {
        check(std::string(gpu->name()) == "cuda_crt_streaming", "forced streaming mode not active");
      }
      if (cold_overflow) {
        check(sdp0::set_crt_backend_pred_exps(*gpu, std::vector<int64_t>(N, -500)),
              "set_crt_backend_pred_exps");
      }
      sdp0::BigMat Q;
      gpu->assemble_schur(lp_inv_s, facs, Q, prec);
      sdp0::CrtBackendStats st;
      check(sdp0::get_crt_backend_stats(*gpu, st), "get_crt_backend_stats");
      if (cold_overflow) check(st.assemble_redos == 1, "cold overflow redo did not trigger");
      if (rows_used) *rows_used = st.last_group_rows;
      unsetenv("SDP0_SCHUR_GROUP");
      return Q;
    };

    uint64_t rows1 = 0, rows4 = 0;
    const sdp0::BigMat Q1 = assemble("1", false, false, &rows1);
    check(rows1 == 256, "group 1 effective rows != 256");
    struct Variant { const char* g; bool stream; bool ov; const char* what; };
    const Variant vars[] = {{"3", false, false, "group 3 resident"},
                            {"4", false, false, "group 4 resident"},
                            {"4", true, false, "group 4 streaming"},
                            {"1", true, false, "group 1 streaming"},
                            {"4", false, true, "group 4 resident cold overflow"},
                            {"4", true, true, "group 4 streaming cold overflow"}};
    for (const Variant& v : vars) {
      uint64_t rows = 0;
      const sdp0::BigMat Qv = assemble(v.g, v.stream, v.ov, &rows);
      if (std::string(v.g) == "4") rows4 = rows;
      for (size_t i = 0; i < N; ++i)
        for (size_t j = 0; j < N; ++j)
          check(mpfr_cmp(Qv(i, j).raw(), Q1(i, j).raw()) == 0,
                std::string("Schur grouping: ") + v.what + " vs group 1 not bit-for-bit @ " + std::to_string(prec));
    }
    check(rows4 == 1024, "group 4 effective rows != 1024 (VRAM cap hit on a tiny instance?)");
    std::printf("[PASS] Schur grouping + cold overflow bit-for-bit @ %ld bits (%zu rows)\n", prec,
                num_lp);
  }
}

void test_g3_cholesky_r5() {
  std::mt19937_64 rng(987654321ULL);
  const size_t N = 72;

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
      {1024, 150.0, true, 16},
  };

  auto ref = sdp0::create_cpu_ref_backend(2);
  auto gpu = sdp0::create_cuda_backend(2);

  for (const auto& tc : cases) {
    sdp0::BigMat Q = make_synthetic_spd(N, tc.log10_kappa, tc.graded, tc.prec, rng);
    sdp0::BigMat L_ref, L_gpu;
    double cond_ref = 0.0, cond_gpu = 0.0;

    check(ref->cholesky_factor(Q, L_ref, cond_ref, tc.prec), "MPFR ref Cholesky failed");
    check(sdp0::cuda_cholesky_recursive(Q, L_gpu, cond_gpu, tc.prec, 0, tc.base_size),
          "GPU recursive Cholesky failed");

    // Criterion 1: max_{ab} |Q - L L^T|_{ab} / sqrt(Q_{aa} Q_{bb}) <= 2^{-b + log2(N) + 8}.
    sdp0::BigMat LLt = lower_gram(L_gpu, tc.prec);
    const double bw_log2 = max_componentwise_err_log2(Q, LLt, Q, tc.prec);
    const double bw_bar = -static_cast<double>(tc.prec) + std::log2(static_cast<double>(N)) + 8.0;
    check(bw_log2 <= bw_bar,
          "GPU Cholesky backward error exceeded bound: 2^" + std::to_string(bw_log2) +
              " > 2^" + std::to_string(bw_bar));

    // Criterion 2: solve Q dy = r matches MPFR ref to >= b - log2(kappa) - 16 bits.
    sdp0::BigVec rhs_ref(N, tc.prec), rhs_gpu(N, tc.prec);
    for (size_t i = 0; i < N; ++i) {
      rhs_ref[i] = rand_bigfloat(rng, tc.prec);
      mpfr_set(rhs_gpu[i].raw(), rhs_ref[i].raw(), MPFR_RNDN);
    }
    ref->cholesky_solve(L_ref, rhs_ref, tc.prec);
    gpu->cholesky_solve(L_gpu, rhs_gpu, tc.prec);

    const double dy_err_log2 = vec_rel_err_log2(rhs_gpu, rhs_ref, tc.prec);
    const double log2_kappa = tc.log10_kappa * std::log2(10.0);
    const double dy_bar = -(static_cast<double>(tc.prec) - log2_kappa - 16.0);
    check(dy_err_log2 <= dy_bar,
          "GPU Cholesky dy error exceeded bound: 2^" + std::to_string(dy_err_log2) + " > 2^" +
              std::to_string(dy_bar));

    std::printf(
        "[PASS] GPU Cholesky @ %ld bits, kappa=1e%.0f, graded=%d, b0=%zu: bw=2^%.1f, dy=2^%.1f\n",
        tc.prec, tc.log10_kappa, tc.graded ? 1 : 0, tc.base_size, bw_log2, dy_err_log2);
  }
}

// End-to-end IPM parity (CPU crt vs GPU cuda) + sdp0-verify (y and X) at 512, 768, 1024 bits.
void test_g5_e2e_parity(const std::string& verify_bin) {
  namespace fs = std::filesystem;
  const fs::path src_dir(SDP0_SOURCE_DIR);
  const bool have_verify = !verify_bin.empty();

  const fs::path t0_pmp = src_dir / "tests" / "data" / "T0_tiny.pmp.json";
  const fs::path t4_pmp = src_dir / "tests" / "data" / "T4_infeas_tiny.pmp.json";

  for (long prec : {512L, 768L, 1024L}) {
    sdp0::PmpInput pmp = sdp0::read_pmp_json(t0_pmp.string(), prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    sdp0::compress_sdp_problem(sdp, 2);

    sdp0::SolverOptions opts;
    opts.precision_bits = prec;
    opts.duality_gap_threshold = "1e-30";
    opts.primal_error_threshold = "1e-30";
    opts.dual_error_threshold = "1e-30";
    opts.verbosity = 0;
    opts.profile_dir = true;
    opts.return_final_state = true;

    auto cpu = sdp0::create_cpu_crt_backend(2);
    auto gpu = sdp0::create_cuda_backend(2);

    sdp0::SolveResult r_cpu = sdp0::solve_sdp(sdp, *cpu, opts);
    sdp0::SolveResult r_gpu = sdp0::solve_sdp(sdp, *gpu, opts);

    check(r_gpu.terminate_reason == r_cpu.terminate_reason, "terminateReason mismatch");
    check(r_gpu.optimal(), "T0 not primal-dual optimal");
    check(r_gpu.iterations == r_cpu.iterations,
          "T0 iteration mismatch: cpu=" + std::to_string(r_cpu.iterations) +
              " gpu=" + std::to_string(r_gpu.iterations));

    sdp0::BigFloat diff(prec), denom(prec);
    mpfr_sub(diff.raw(), r_gpu.primal_objective.raw(), r_cpu.primal_objective.raw(), MPFR_RNDN);
    mpfr_abs(diff.raw(), diff.raw(), MPFR_RNDN);
    mpfr_abs(denom.raw(), r_cpu.primal_objective.raw(), MPFR_RNDN);
    if (mpfr_cmp_d(denom.raw(), 1.0) < 0) denom.set_d(1.0);
    mpfr_div(diff.raw(), diff.raw(), denom.raw(), MPFR_RNDN);
    const double rel = mpfr_get_d(diff.raw(), MPFR_RNDN);
    check(rel <= 1e-30, "T0 objective mismatch: rel=" + std::to_string(rel));

    // Verify GPU DirTimings breakdown (host_blk, B_BT, xfer, sync) sums to solve_dir_sec.
    {
      const auto& d = r_gpu.timings.dir;
      check(d.host_blk_sec >= 0.0 && d.b_bt_sec >= 0.0 && d.xfer_sec >= 0.0 && d.sync_sec >= 0.0,
            "GPU dir timings non-negative");
      check(d.host_blk_sec > 0.0 && d.b_bt_sec > 0.0 && d.xfer_sec > 0.0,
            "GPU dir timings host_blk, B_BT, xfer > 0");
      const double sum = d.host_blk_sec + d.b_bt_sec + d.xfer_sec + d.sync_sec;
      check(std::abs(sum - r_gpu.timings.solve_dir_sec) <=
                0.05 * r_gpu.timings.solve_dir_sec + 0.02,
            "GPU dir timings sum matches solve_dir_sec");
    }

    if (have_verify) {
      const fs::path tmp_out =
          fs::temp_directory_path() / ("sdp0_g5_t0_" + std::to_string(prec));
      fs::create_directories(tmp_out);
      sdp0::write_sdpb_output(tmp_out.string(), r_gpu, prec, true);
      sdp0::write_primal_X_output(tmp_out.string(), sdp, r_gpu, prec);
      const long vprec = std::max<long>(1024, prec + 256);
      const int rc = run_verifier(
          verify_bin, {"--pmp", t0_pmp.string(), "--y", (tmp_out / "y.txt").string(),
                       "--out", (tmp_out / "out.txt").string(), "--X", (tmp_out / "X.txt").string(),
                       "--tol", "1e-25", "--prec", std::to_string(vprec)});
      fs::remove_all(tmp_out);
      check(rc == 0, "sdp0-verify (y and X) failed on GPU T0 output @ " + std::to_string(prec));
    }

    std::printf("[PASS] GPU vs CPU e2e T0 @ %ld bits (iters=%ld, rel=%.2e, verify=%s)\n", prec,
                r_gpu.iterations, rel, have_verify ? "PASS" : "skipped");
  }

  // Check infeasible termination on the shared regression fixture.
  {
    const long prec = 512;
    sdp0::PmpInput pmp = sdp0::read_pmp_json(t4_pmp.string(), prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    sdp0::SolverOptions opts;
    opts.precision_bits = prec;
    opts.duality_gap_threshold = "1e-10";
    opts.primal_error_threshold = "1e-10";
    opts.dual_error_threshold = "1e-10";
    opts.verbosity = 0;

    auto cpu = sdp0::create_cpu_crt_backend(2);
    auto gpu = sdp0::create_cuda_backend(2);
    sdp0::SolveResult r_cpu = sdp0::solve_sdp(sdp, *cpu, opts);
    sdp0::SolveResult r_gpu = sdp0::solve_sdp(sdp, *gpu, opts);
    check(r_cpu.terminate_reason == "maxComplementarity exceeded",
          "T4_infeas_tiny unexpected CPU termination");
    check(r_gpu.terminate_reason == r_cpu.terminate_reason,
          "T4_infeas_tiny terminateReason mismatch");
    std::printf("[PASS] GPU vs CPU e2e T4_infeas_tiny @ 512 bits (iters cpu=%ld gpu=%ld)\n",
                r_cpu.iterations, r_gpu.iterations);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string verify_bin = argc > 1 ? argv[1] : "";
  check(sdp0::has_cuda_backend(), "has_cuda_backend() must be true");
  test_g1_g2_g4();
  test_g6_schur_grouping();
  test_g3_cholesky_r5();
  test_g5_e2e_parity(verify_bin);
  std::printf("All CUDA tests passed!\n");
  return 0;
}
