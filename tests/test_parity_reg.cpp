#include "sdp0/backend.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"

#include "run_verifier.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <regex>
#include <sstream>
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

struct RefOut {
  std::string terminate_reason;
  std::string primal_obj;
  std::string dual_obj;
};

RefOut parse_out_txt(const std::string& path) {
  std::ifstream is(path);
  check(static_cast<bool>(is), "cannot open " + path);
  std::string content((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());

  auto extract = [&](const std::string& key) -> std::string {
    std::regex re(key + R"RE(\s*=\s*"?([^";\n]*)"?\s*;)RE");
    std::smatch m;
    check(std::regex_search(content, m, re), "missing key " + key + " in " + path);
    return m[1].str();
  };

  RefOut r;
  r.terminate_reason = extract("terminateReason");
  r.primal_obj = extract("primalObjective");
  r.dual_obj = extract("dualObjective");
  return r;
}

struct RefIterRow {
  long iter = 0;
  double mu = 0.0;
  double p_step = 0.0;
  double d_step = 0.0;
  double beta = 0.0;
};

std::vector<RefIterRow> parse_iterations_tsv(const std::string& path) {
  std::ifstream is(path);
  check(static_cast<bool>(is), "cannot open " + path);
  std::string line;
  std::getline(is, line);  // header
  std::vector<RefIterRow> rows;
  while (std::getline(is, line)) {
    if (line.empty()) continue;
    std::istringstream ss(line);
    RefIterRow r;
    ss >> r.iter >> r.mu >> r.p_step >> r.d_step >> r.beta;
    check(static_cast<bool>(ss), "malformed row in " + path + ": " + line);
    rows.push_back(r);
  }
  return rows;
}

double rel_diff_d(double a, double b) {
  const double denom = std::max({1e-300, std::abs(a), std::abs(b)});
  return std::abs(a - b) / denom;
}

double rel_diff_bf(const sdp0::BigFloat& a, const std::string& b_str, long prec) {
  sdp0::BigFloat b(prec), d(prec), aa(prec), ab(prec), denom(prec);
  b.set_str(b_str);
  mpfr_sub(d.raw(), a.raw(), b.raw(), MPFR_RNDN);
  mpfr_abs(d.raw(), d.raw(), MPFR_RNDN);
  mpfr_abs(aa.raw(), a.raw(), MPFR_RNDN);
  mpfr_abs(ab.raw(), b.raw(), MPFR_RNDN);
  mpfr_set_ui(denom.raw(), 1, MPFR_RNDN);
  if (mpfr_cmp(aa.raw(), denom.raw()) > 0) mpfr_set(denom.raw(), aa.raw(), MPFR_RNDN);
  if (mpfr_cmp(ab.raw(), denom.raw()) > 0) mpfr_set(denom.raw(), ab.raw(), MPFR_RNDN);
  mpfr_div(d.raw(), d.raw(), denom.raw(), MPFR_RNDN);
  return d.to_double();
}

struct ParityCase {
  std::string name;
  std::string pmp_path;
  std::string ref_dir;
  bool expect_optimal;
  std::string verify_tol;
};

void run_case(const ParityCase& tc, sdp0::LinearAlgebraBackend& backend,
              const std::string& verify_bin, bool compress) {
  namespace fs = std::filesystem;
  const long prec = 512;

  sdp0::PmpInput pmp = sdp0::read_pmp_json(tc.pmp_path, prec);
  sdp0::SdpProblem sdp = sdp0::build_sdp_from_pmp(pmp);
  if (compress) sdp0::compress_sdp_problem(sdp, 2);

  sdp0::SolverOptions opts;
  opts.precision_bits = prec;
  opts.max_iterations = 500;
  opts.duality_gap_threshold = "1e-30";
  opts.primal_error_threshold = "1e-30";
  opts.dual_error_threshold = "1e-30";
  opts.verbosity = 0;

  sdp0::SolveResult res = sdp0::solve_sdp(sdp, backend, opts);
  check(!res.numerical_failure, tc.name + " (" + backend.name() + "): numerical failure");

  const RefOut ref_out = parse_out_txt(tc.ref_dir + "/out.txt");
  const auto ref_iters = parse_iterations_tsv(tc.ref_dir + "/iterations.tsv");

  check(res.terminate_reason == ref_out.terminate_reason,
        tc.name + " (" + backend.name() + "): terminateReason mismatch: got '" +
            res.terminate_reason + "', expected '" + ref_out.terminate_reason + "'");
  check(res.iterations == static_cast<long>(ref_iters.size()),
        tc.name + " (" + backend.name() + "): iteration count mismatch: got " +
            std::to_string(res.iterations) + ", expected " + std::to_string(ref_iters.size()));
  check(res.history.size() == ref_iters.size(), tc.name + ": history size mismatch");

  double max_mu_rel = 0.0;
  double max_ps_rel = 0.0;
  double max_ds_rel = 0.0;
  for (size_t i = 0; i < ref_iters.size(); ++i) {
    const auto& got = res.history[i];
    const auto& exp = ref_iters[i];
    check(got.iter == exp.iter, tc.name + ": iter index mismatch");
    const double r_mu = rel_diff_d(got.mu, exp.mu);
    const double r_ps = rel_diff_d(got.alpha_p, exp.p_step);
    const double r_ds = rel_diff_d(got.alpha_d, exp.d_step);
    max_mu_rel = std::max(max_mu_rel, r_mu);
    max_ps_rel = std::max(max_ps_rel, r_ps);
    max_ds_rel = std::max(max_ds_rel, r_ds);
    if (r_mu > 1e-10 || r_ps > 1e-10 || r_ds > 1e-10) {
      std::fprintf(stderr,
                   "FAIL: %s (%s) iter %ld: mu_rel=%.3e (%.15e vs %.15e), "
                   "ps_rel=%.3e (%.15e vs %.15e), ds_rel=%.3e (%.15e vs %.15e)\n",
                   tc.name.c_str(), backend.name(), got.iter, r_mu, got.mu, exp.mu, r_ps,
                   got.alpha_p, exp.p_step, r_ds, got.alpha_d, exp.d_step);
      std::exit(1);
    }
  }

  const double p_rel = rel_diff_bf(res.primal_objective, ref_out.primal_obj, prec);
  const double d_rel = rel_diff_bf(res.dual_objective, ref_out.dual_obj, prec);
  check(p_rel <= 1e-10, tc.name + " (" + backend.name() +
                            "): primalObjective rel diff = " + std::to_string(p_rel));
  check(d_rel <= 1e-10, tc.name + " (" + backend.name() +
                            "): dualObjective rel diff = " + std::to_string(d_rel));

  std::string verification = "skipped";
  if (!verify_bin.empty()) {
    const fs::path tmp_dir =
        fs::temp_directory_path() / ("sdp0_parity_reg_" + tc.name + "_" + backend.name());
    fs::remove_all(tmp_dir);
    sdp0::write_sdpb_output(tmp_dir.string(), res, prec, true);
    const int code =
        run_verifier(verify_bin, {"--pmp", tc.pmp_path, "--y", (tmp_dir / "y.txt").string(),
                                  "--out", (tmp_dir / "out.txt").string(), "--tol", tc.verify_tol});
    fs::remove_all(tmp_dir);

    const int expected = tc.expect_optimal ? 0 : 1;
    check(code == expected, tc.name + " (" + backend.name() + "): sdp0-verify expected exit " +
                                std::to_string(expected) + ", got " + std::to_string(code));
    verification = std::to_string(code);
  }

  std::printf(
      "[PASS] %-14s [%-12s]: %3ld iters, reason='%s', max_rel(mu=%.2e, Ps=%.2e, Ds=%.2e), "
      "obj_rel(P=%.2e, D=%.2e), verify=%s\n",
      tc.name.c_str(), backend.name(), res.iterations, res.terminate_reason.c_str(), max_mu_rel,
      max_ps_rel, max_ds_rel, p_rel, d_rel, verification.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  const std::string root = SDP0_SOURCE_DIR;
  const std::string verify_bin = argc > 1 ? argv[1] : "";

  const std::vector<ParityCase> cases = {
      {"T0_tiny", root + "/tests/data/T0_tiny.pmp.json", root + "/tests/data/sdpb_ref/T0_tiny",
       true, "1e-25"},
      {"T4_infeas_tiny", root + "/tests/data/T4_infeas_tiny.pmp.json",
       root + "/tests/data/sdpb_ref/T4_infeas_tiny", false, "1e-10"},
      {"t3", root + "/examples/three_blocks.pmp.json", root + "/tests/data/sdpb_ref/t3", true,
       "1e-25"},
  };

  for (const auto& tc : cases) {
    auto ref_backend = sdp0::create_cpu_ref_backend(2);
    run_case(tc, *ref_backend, verify_bin, false);
    auto crt_backend = sdp0::create_cpu_crt_backend(2);
    run_case(tc, *crt_backend, verify_bin, false);
    auto crt_comp_backend = sdp0::create_cpu_crt_backend(2);
    run_case(tc, *crt_comp_backend, verify_bin, true);
  }

  std::printf("All SDPB 3.1.0 parity regression checks passed!\n");
  return 0;
}
