#include "sdp0/backend.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#ifndef SDP0_TEST_DATA_DIR
#define SDP0_TEST_DATA_DIR "tests/data"
#endif

namespace {

void check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

double abs_diff_d(const sdp0::BigFloat& a, const sdp0::BigFloat& b, long prec) {
  sdp0::BigFloat d(prec);
  mpfr_sub(d.raw(), a.raw(), b.raw(), MPFR_RNDN);
  mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
  return d.to_double();
}

// 1. Exact closed-form test T0_exact: max y0 + y1 s.t. y0 <= 2, |y0| <= 1, y0^2 + y1^2 <= 4.
// Exact solution: y0* = 1, y1* = sqrt(3), obj* = 1 + sqrt(3).
void test_exact_multi_precision() {
  const std::string path = std::string(SDP0_TEST_DATA_DIR) + "/T0_exact.pmp.json";
  const long precs[] = {256, 512, 768, 1024};
  const char* tols[] = {"1e-30", "1e-60", "1e-80", "1e-100"};

  for (int idx = 0; idx < 4; ++idx) {
    const long prec = precs[idx];
    sdp0::PmpInput pmp = sdp0::read_pmp_json(path, prec);
    sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
    check(sdp.num_vars == 2, "T0_exact N == 2");
    check(sdp.pivot_index == 2, "T0_exact pivot == 2 for n = e_N");
    check(sdp.lp_c.size() == 1, "T0_exact 1 batched LP row");
    check(sdp.psd_blocks.size() == 2, "T0_exact 2 PSD blocks");

    sdp0::SolverOptions opts;
    opts.precision_bits = prec;
    opts.max_iterations = 600;
    opts.duality_gap_threshold = tols[idx];
    opts.primal_error_threshold = tols[idx];
    opts.dual_error_threshold = tols[idx];
    opts.initial_matrix_scale_primal = "1e6";
    opts.initial_matrix_scale_dual = "1e6";
    opts.verbosity = 0;

    auto backend = sdp0::create_cpu_ref_backend(1);
    sdp0::SolveResult res = sdp0::solve_sdp(sdp, *backend, opts);
    check(res.optimal(), "T0_exact must terminate primal-dual optimal");
    check(!res.numerical_failure, "T0_exact no numerical failure");

    sdp0::BigFloat sqrt3(prec), exact_obj(prec), exact_y0(prec), tol(prec);
    mpfr_set_ui(sqrt3.raw(), 3, MPFR_RNDN);
    mpfr_sqrt(sqrt3.raw(), sqrt3.raw(), MPFR_RNDN);
    mpfr_add_ui(exact_obj.raw(), sqrt3.raw(), 1, MPFR_RNDN);
    exact_y0.set_si(1);
    tol.set_str(tols[idx]);
    mpfr_mul_ui(tol.raw(), tol.raw(), 1000, MPFR_RNDN);

    sdp0::BigFloat err_p(prec), err_d(prec), err_y0(prec), err_y1(prec);
    mpfr_sub(err_p.raw(), res.primal_objective.raw(), exact_obj.raw(), MPFR_RNDN);
    mpfr_abs(err_p.raw(), err_p.raw(), MPFR_RNDN);
    mpfr_sub(err_d.raw(), res.dual_objective.raw(), exact_obj.raw(), MPFR_RNDN);
    mpfr_abs(err_d.raw(), err_d.raw(), MPFR_RNDN);
    mpfr_sub(err_y0.raw(), res.y[0].raw(), exact_y0.raw(), MPFR_RNDN);
    mpfr_abs(err_y0.raw(), err_y0.raw(), MPFR_RNDN);
    mpfr_sub(err_y1.raw(), res.y[1].raw(), sqrt3.raw(), MPFR_RNDN);
    mpfr_abs(err_y1.raw(), err_y1.raw(), MPFR_RNDN);

    check(mpfr_cmp(err_p.raw(), tol.raw()) < 0, "T0_exact primal objective accuracy");
    check(mpfr_cmp(err_d.raw(), tol.raw()) < 0, "T0_exact dual objective accuracy");
    check(mpfr_cmp(err_y0.raw(), tol.raw()) < 0, "T0_exact y[0] == 1 accuracy");
    check(mpfr_cmp(err_y1.raw(), tol.raw()) < 0, "T0_exact y[1] == sqrt(3) accuracy");
    std::printf("[PASS] T0_exact @ %ld bits (tol=%s): %ld iters, |P-exact|=%.2e\n", prec, tols[idx],
                res.iterations, err_p.to_double());
  }
}

// 2. T0_tiny: exact agreement between 1 thread and 4 threads, plus SDPB exact value obj=14.
void test_t0_tiny_and_threading() {
  const std::string path = std::string(SDP0_TEST_DATA_DIR) + "/T0_tiny.pmp.json";
  const long prec = 512;
  sdp0::PmpInput pmp = sdp0::read_pmp_json(path, prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  check(sdp.num_vars == 3, "T0_tiny N == 3");
  check(sdp.primal_dim == 11, "T0_tiny P == 11");
  check(sdp.lp_c.size() == 2, "T0_tiny 2 batched LP rows");
  check(sdp.psd_blocks.size() == 2, "T0_tiny 2 PSD blocks");

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;

  auto b1 = sdp0::create_cpu_ref_backend(1);
  auto b4 = sdp0::create_cpu_ref_backend(4);
  sdp0::SolveResult r1 = sdp0::solve_sdp(sdp, *b1, opts);
  sdp0::SolveResult r4 = sdp0::solve_sdp(sdp, *b4, opts);

  check(r1.optimal() && r4.optimal(), "T0_tiny optimal on 1 and 4 threads");
  check(r1.iterations == r4.iterations, "T0_tiny identical iteration count across thread counts");
  check(abs_diff_d(r1.dual_objective, r4.dual_objective, prec) < 1e-100,
        "T0_tiny 1-thread vs 4-thread objective match");

  sdp0::BigFloat fourteen(prec);
  fourteen.set_si(14);
  check(abs_diff_d(r1.dual_objective, fourteen, prec) < 1e-28, "T0_tiny dual objective == 14");
  std::printf("[PASS] T0_tiny (1 vs 4 threads): %ld iters, D-obj=%.15g\n", r1.iterations,
              r1.dual_objective.to_double());
}

// 3. Verify batched 1x1 LP rows produce the exact same optimum as representing them as 2x2 diag PSD.
void test_lp_batching_equivalence() {
  const std::string path = std::string(SDP0_TEST_DATA_DIR) + "/T0_tiny.pmp.json";
  const long prec = 512;
  sdp0::PmpInput pmp = sdp0::read_pmp_json(path, prec);
  sdp0::SdpProblem sdp_batched = sdp0::build_sdp_from_pmp(pmp);

  // Convert all 1x1 LP rows into 2x2 diagonal PSD blocks diag(f, f) >= 0 (identical feasible set).
  sdp0::PmpInput pmp_psd = pmp;
  for (auto& blk : pmp_psd.blocks) {
    if (blk.dim == 1) {
      sdp0::PmpBlockRaw b2;
      b2.dim = 2;
      const size_t nv = pmp.num_vars_raw;
      b2.entries.resize(3 * nv, sdp0::BigFloat(prec));
      // (0,0) = entry 0, (0,1) = 0, (1,1) = entry 0
      for (size_t a = 0; a < nv; ++a) {
        mpfr_set(b2.entries[0 * nv + a].raw(), blk.entries[a].raw(), MPFR_RNDN);
        mpfr_set(b2.entries[2 * nv + a].raw(), blk.entries[a].raw(), MPFR_RNDN);
      }
      blk = std::move(b2);
    }
  }
  sdp0::SdpProblem sdp_unbatched = sdp0::build_sdp_from_pmp(pmp_psd);
  check(sdp_unbatched.lp_c.empty(), "unbatched version has 0 LP rows");

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;

  auto b1 = sdp0::create_cpu_ref_backend(1);
  auto b2 = sdp0::create_cpu_ref_backend(1);
  sdp0::SolveResult r_batched = sdp0::solve_sdp(sdp_batched, *b1, opts);
  sdp0::SolveResult r_unbatched = sdp0::solve_sdp(sdp_unbatched, *b2, opts);
  check(r_batched.optimal() && r_unbatched.optimal(), "batched & unbatched both optimal");
  check(abs_diff_d(r_batched.dual_objective, r_unbatched.dual_objective, prec) < 1e-28,
        "batched LP vs PSD optimum agreement");
  std::printf("[PASS] LP batching equivalence: |diff|=%.2e\n",
              abs_diff_d(r_batched.dual_objective, r_unbatched.dual_objective, prec));
}

// 4. General non-trivial normalization elimination: rescale z_last -> 2 * z_last and add shift.
void test_general_normalization() {
  const std::string path = std::string(SDP0_TEST_DATA_DIR) + "/T0_exact.pmp.json";
  const long prec = 512;
  sdp0::PmpInput pmp = sdp0::read_pmp_json(path, prec);
  // Replace normalization [0, 0, 1] with [0, 0, 5] and scale last column of objective & blocks by 5.
  // Feasible set in (z0, z1) is unchanged because 5*z2 = 1 => z2 = 1/5 => 5*M_last*z2 = M_last.
  pmp.normalization[2].set_si(5);
  mpfr_mul_ui(pmp.objective[2].raw(), pmp.objective[2].raw(), 5, MPFR_RNDN);
  for (auto& blk : pmp.blocks) {
    const size_t p_size = sdp0::sdpb_tri_size(blk.dim);
    for (size_t p = 0; p < p_size; ++p) {
      mpfr_mul_ui(blk.entries[p * 3 + 2].raw(), blk.entries[p * 3 + 2].raw(), 5, MPFR_RNDN);
    }
  }
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.initial_matrix_scale_primal = "1e6";
  opts.initial_matrix_scale_dual = "1e6";
  opts.verbosity = 0;
  auto b = sdp0::create_cpu_ref_backend(1);
  sdp0::SolveResult res = sdp0::solve_sdp(sdp, *b, opts);
  check(res.optimal(), "general normalization optimal");

  sdp0::BigFloat exact(prec);
  mpfr_set_ui(exact.raw(), 3, MPFR_RNDN);
  mpfr_sqrt(exact.raw(), exact.raw(), MPFR_RNDN);
  mpfr_add_ui(exact.raw(), exact.raw(), 1, MPFR_RNDN);
  check(abs_diff_d(res.dual_objective, exact, prec) < 1e-28, "general normalization exact optimum");

  // Also test tie-break: n = (1, 1) must eliminate FIRST index (pivot = 0), matching SDPB 3.1.0.
  sdp0::PmpInput tie_pmp;
  tie_pmp.prec_bits = prec;
  tie_pmp.num_vars_raw = 2;
  tie_pmp.objective.resize(2, prec);
  tie_pmp.objective[0].set_si(1);
  tie_pmp.objective[1].set_si(0);
  tie_pmp.normalization.resize(2, prec);
  tie_pmp.normalization[0].set_si(1);
  tie_pmp.normalization[1].set_si(1);
  for (int k = 0; k < 2; ++k) {
    sdp0::PmpBlockRaw blk;
    blk.dim = 1;
    blk.entries.resize(2, sdp0::BigFloat(prec));
    blk.entries[k].set_si(1);
    tie_pmp.blocks.push_back(std::move(blk));
  }
  sdp0::SdpProblem tie_sdp = sdp0::build_sdp_from_pmp(tie_pmp);
  check(tie_sdp.pivot_index == 0, "normalization tie-break eliminates FIRST index");
  auto bt = sdp0::create_cpu_ref_backend(1);
  sdp0::SolveResult tie_res = sdp0::solve_sdp(tie_sdp, *bt, opts);
  check(tie_res.optimal(), "tie problem optimal");
  sdp0::BigFloat zero_bf(prec), one_bf(prec);
  zero_bf.set_zero();
  one_bf.set_si(1);
  check(abs_diff_d(tie_res.y[0], zero_bf, prec) < 1e-28, "tie problem y[0] == z1 == 0");
  check(abs_diff_d(tie_res.dual_objective, one_bf, prec) < 1e-28, "tie problem obj == 1");
  std::printf("[PASS] General normalization elimination + tie-break (pivot=0)\n");
}

// 5. T4_infeas_tiny: strictly infeasible dual problem must hit maxComplementarity cleanly (exit 0).
void test_infeasible_termination() {
  const std::string path = std::string(SDP0_TEST_DATA_DIR) + "/T4_infeas_tiny.pmp.json";
  const long prec = 512;
  sdp0::PmpInput pmp = sdp0::read_pmp_json(path, prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.max_iterations = 500;
  opts.max_complementarity = "1e100";
  opts.verbosity = 0;

  auto b = sdp0::create_cpu_ref_backend(1);
  sdp0::SolveResult res = sdp0::solve_sdp(sdp, *b, opts);
  check(!res.optimal(), "T4_infeas_tiny must not report optimal");
  check(!res.numerical_failure, "T4_infeas_tiny must terminate cleanly (not numerical failure)");
  check(res.terminate_reason == "maxComplementarity exceeded",
        "T4_infeas_tiny terminateReason == maxComplementarity exceeded");
  std::printf("[PASS] T4_infeas_tiny: '%s' in %ld iters\n", res.terminate_reason.c_str(),
              res.iterations);
}

// 6. SDPB 3.1.0 parity for findPrimalFeasible, findDualFeasible,
//        detectPrimalFeasibleJump, detectDualFeasibleJump, and priority order.
void test_feasibility_and_jump_flags() {
  const long prec = 512;
  const std::string t0_path = std::string(SDP0_TEST_DATA_DIR) + "/T0_tiny.pmp.json";
  sdp0::SdpProblem t0 = sdp0::build_sdp_from_pmp(sdp0::read_pmp_json(t0_path, prec));

  auto run_t0 = [&](auto cfg) {
    sdp0::SolverOptions opts;
    opts.precision_bits = prec;
    opts.verbosity = 0;
    cfg(opts);
    auto b = sdp0::create_cpu_ref_backend(1);
    return sdp0::solve_sdp(t0, *b, opts);
  };

  // findPrimalFeasible stops after iter 2 (P-step=1 => iter 3 primalError ~ 1e-135)
  auto r_fp = run_t0([](sdp0::SolverOptions& o) { o.find_primal_feasible = true; });
  check(r_fp.terminate_reason == "found primal feasible solution", "findPrimalFeasible reason");
  check(r_fp.iterations == 2, "findPrimalFeasible stops after 2 iters (matches SDPB)");

  // findDualFeasible stops when dualError < 1e-30
  auto r_fd = run_t0([](sdp0::SolverOptions& o) { o.find_dual_feasible = true; });
  check(r_fd.terminate_reason == "found dual feasible solution", "findDualFeasible reason");

  // detectPrimalFeasibleJump triggers on P-step == 1 EVEN when primalError > threshold (1e-200)
  auto r_jp = run_t0([](sdp0::SolverOptions& o) {
    o.primal_error_threshold = "1e-200";
    o.dual_error_threshold = "1e-200";
    o.detect_primal_feasible_jump = true;
  });
  check(r_jp.terminate_reason == "primal feasible jump detected",
        "detectPrimalFeasibleJump triggers on step==1 even at 1e-200 threshold");
  check(r_jp.iterations == 2, "detectPrimalFeasibleJump stops after 2 iters (matches SDPB)");

  // detectDualFeasibleJump triggers on D-step == 1 EVEN when dualError > threshold (1e-200)
  auto r_jd = run_t0([](sdp0::SolverOptions& o) {
    o.primal_error_threshold = "1e-200";
    o.dual_error_threshold = "1e-200";
    o.detect_dual_feasible_jump = true;
  });
  check(r_jd.terminate_reason == "dual feasible jump detected",
        "detectDualFeasibleJump triggers on step==1 even at 1e-200 threshold");
  check(r_jd.iterations == r_fd.iterations, "detectDualFeasibleJump iter matches findDualFeasible");

  // Priority: findDualFeasible beats findPrimalFeasible when both are feasible (gap = 1)
  auto r_prio_fd = run_t0([](sdp0::SolverOptions& o) {
    o.primal_error_threshold = "1e20";
    o.dual_error_threshold = "6e19";
    o.find_primal_feasible = true;
    o.find_dual_feasible = true;
  });
  check(r_prio_fd.terminate_reason == "found dual feasible solution",
        "findDualFeasible has priority over findPrimalFeasible");

  // Priority: findPrimalFeasible beats detectPrimalFeasibleJump
  auto r_prio_fp_jp = run_t0([](sdp0::SolverOptions& o) {
    o.find_primal_feasible = true;
    o.detect_primal_feasible_jump = true;
  });
  check(r_prio_fp_jp.terminate_reason == "found primal feasible solution",
        "findPrimalFeasible has priority over detectPrimalFeasibleJump");

  // Priority: detectDualFeasibleJump beats detectPrimalFeasibleJump when both step==1
  const std::string ex_path = std::string(SDP0_TEST_DATA_DIR) + "/T0_exact.pmp.json";
  sdp0::SdpProblem ex = sdp0::build_sdp_from_pmp(sdp0::read_pmp_json(ex_path, prec));
  sdp0::SolverOptions o_both_j;
  o_both_j.precision_bits = prec;
  o_both_j.initial_matrix_scale_primal = "10";
  o_both_j.initial_matrix_scale_dual = "1";
  o_both_j.primal_error_threshold = "1e-200";
  o_both_j.dual_error_threshold = "1e-200";
  o_both_j.detect_primal_feasible_jump = true;
  o_both_j.detect_dual_feasible_jump = true;
  o_both_j.verbosity = 0;
  auto b_ex = sdp0::create_cpu_ref_backend(1);
  auto r_both_j = sdp0::solve_sdp(ex, *b_ex, o_both_j);
  check(r_both_j.terminate_reason == "dual feasible jump detected",
        "detectDualFeasibleJump has priority over detectPrimalFeasibleJump");
  check(r_both_j.iterations == 1, "both jump flags stop after iter 1 on T0_exact");

  std::printf("[PASS] Feasibility & jump termination flags (SDPB 3.1.0 parity)\n");
}

// 7. Row-partitioned assemble_schur_range, apply_B_range, apply_BT_range additivity.
void test_row_partitioning() {
  const long prec = 512;
  const std::string t0_path = std::string(SDP0_TEST_DATA_DIR) + "/T0_tiny.pmp.json";
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(sdp0::read_pmp_json(t0_path, prec));
  auto b = sdp0::create_cpu_ref_backend(2);
  b->init(sdp);

  const size_t N = sdp.num_vars;
  const size_t n_lp = sdp.lp_c.size();
  const size_t n_psd = sdp.psd_blocks.size();

  sdp0::BigVec lp_inv_s(n_lp, prec);
  for (size_t k = 0; k < n_lp; ++k) lp_inv_s[k].set_d(1.5 + 0.7 * static_cast<double>(k));

  std::vector<sdp0::PsdBlockFactor> facs(n_psd);
  for (size_t j = 0; j < n_psd; ++j) {
    const size_t p = sdp.psd_blocks[j].num_rows;
    facs[j].L.resize(p, p, prec);
    for (size_t r = 0; r < p; ++r) {
      facs[j].L(r, r).set_d(2.0 + 0.3 * static_cast<double>(r));
      for (size_t c = 0; c < r; ++c) facs[j].L(r, c).set_d(0.1 * static_cast<double>(r + c));
    }
  }

  sdp0::BigMat Q_full, Q_p0, Q_p1;
  b->assemble_schur(lp_inv_s, facs, Q_full, prec);
  sdp0::RowRange r0{0, n_lp / 2, 0, n_psd / 2};
  sdp0::RowRange r1{n_lp / 2, n_lp, n_psd / 2, n_psd};
  b->assemble_schur_range(r0, lp_inv_s, facs, Q_p0, prec);
  b->assemble_schur_range(r1, lp_inv_s, facs, Q_p1, prec);

  sdp0::BigFloat sum(prec);
  for (size_t i = 0; i < N; ++i) {
    for (size_t j = 0; j < N; ++j) {
      mpfr_add(sum.raw(), Q_p0(i, j).raw(), Q_p1(i, j).raw(), MPFR_RNDN);
      check(abs_diff_d(Q_full(i, j), sum, prec) < 1e-145, "assemble_schur_range sum matches full");
    }
  }

  sdp0::BigVec y(N, prec);
  for (size_t i = 0; i < N; ++i) y[i].set_d(0.75 * static_cast<double>(i + 1) - 0.5);
  sdp0::BigVec By_lp, By_lp0, By_lp1;
  std::vector<sdp0::BigVec> By_psd, By_psd0, By_psd1;
  b->apply_B(y, By_lp, By_psd, prec);
  b->apply_B_range(r0, y, By_lp0, By_psd0, prec);
  b->apply_B_range(r1, y, By_lp1, By_psd1, prec);
  check(By_lp0.size() == r0.lp_end - r0.lp_begin && By_lp1.size() == r1.lp_end - r1.lp_begin,
        "apply_B_range lp sizes");
  for (size_t k = 0; k < By_lp0.size(); ++k)
    check(abs_diff_d(By_lp[k], By_lp0[k], prec) < 1e-150, "apply_B_range lp part 0");
  for (size_t k = 0; k < By_lp1.size(); ++k)
    check(abs_diff_d(By_lp[r1.lp_begin + k], By_lp1[k], prec) < 1e-150, "apply_B_range lp part 1");

  sdp0::BigVec BT_full, BT_p0, BT_p1;
  b->apply_BT(By_lp, By_psd, BT_full, prec);
  b->apply_BT_range(r0, By_lp0, By_psd0, BT_p0, prec);
  b->apply_BT_range(r1, By_lp1, By_psd1, BT_p1, prec);
  for (size_t i = 0; i < N; ++i) {
    mpfr_add(sum.raw(), BT_p0[i].raw(), BT_p1[i].raw(), MPFR_RNDN);
    check(abs_diff_d(BT_full[i], sum, prec) < 1e-145, "apply_BT_range sum matches full");
  }
  std::printf("[PASS] Row-partitioned assemble_schur/apply_B/apply_BT (CpuRefBackend)\n");
}

}  // namespace

int main() {
  test_exact_multi_precision();
  test_t0_tiny_and_threading();
  test_lp_batching_equivalence();
  test_general_normalization();
  test_infeasible_termination();
  test_feasibility_and_jump_flags();
  test_row_partitioning();
  std::printf("All solver tests passed!\n");
  return 0;
}
