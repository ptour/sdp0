#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"
#include "sdp0/version.hpp"

#include <flint/flint.h>
#include <gmp.h>
#include <mpfr.h>

#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

void print_usage() {
  std::printf(
      "SDP0 %s - arbitrary-precision solver for degree-zero semidefinite programs\n"
      "\n"
      "Usage:\n"
      "  sdp0 --input <pmp.json|problem.sdp0> -o <out_dir> [options]\n"
      "  sdp0 --convert-pmp <pmp.json> <out.sdp0> [--precision <bits>] [--compressMode <mode>]\n"
      "\n"
      "Input and output:\n"
      "  --input, --pmp, -i <path>             Degree-zero PMP JSON or .sdp0 binary input\n"
      "  -o, --outDir <dir>                    Directory for out.txt, y.txt, X.txt, sdp0_meta.json\n"
      "  --writeSolution <spec>                Comma-separated subset of {y,X} (default: y)\n"
      "  --diagnostics <path>                  Write per-block termination diagnostics (TSV)\n"
      "  --sourcePmpSha256 <64-hex>            SHA-256 of the PMP a .sdp0 input was converted from\n"
      "\n"
      "Arithmetic and backend:\n"
      "  --precision <bits>                    Working precision in bits (default: 512)\n"
      "  --backend <crt|ref|gpu>               crt: CPU (default); ref: plain MPFR; gpu: one NVIDIA GPU\n"
      "  --threads <n>                         CPU threads (default: SDP0_THREADS or 1)\n"
      "  --compressMode <tol|strict|none>      Proportional-row compression (default: none for JSON)\n"
      "  --noCompress                          Same as --compressMode none\n"
      "  --adaptivePrecision                   Start at reduced precision and raise it as needed\n"
      "\n"
      "Stopping criteria:\n"
      "  --dualityGapThreshold <val>           Default: 1e-30\n"
      "  --primalErrorThreshold <val>          Default: 1e-30\n"
      "  --dualErrorThreshold <val>            Default: 1e-30\n"
      "  --maxIterations <n>                   Default: 500\n"
      "  --maxRuntime <sec>                    Default: 0 (unlimited)\n"
      "  --maxComplementarity <val>            Default: 1e100\n"
      "  --findPrimalFeasible                  Stop when primal feasible\n"
      "  --findDualFeasible                    Stop when dual feasible\n"
      "  --detectPrimalFeasibleJump            Stop on a full primal step\n"
      "  --detectDualFeasibleJump              Stop on a full dual step\n"
      "\n"
      "Interior-point parameters (same meaning as in SDPB):\n"
      "  --initialMatrixScalePrimal <val>      Default: 1e20\n"
      "  --initialMatrixScaleDual <val>        Default: 1e20\n"
      "  --feasibleCenteringParameter <val>    Default: 0.1\n"
      "  --infeasibleCenteringParameter <val>  Default: 0.3\n"
      "  --stepLengthReduction <val>           Default: 0.7\n"
      "  --minPrimalStep <val>                 Default: 0\n"
      "  --minDualStep <val>                   Default: 0\n"
      "\n"
      "Checkpoints:\n"
      "  -c, --checkpointDir <dir>             Write checkpoints here; resume if one matches\n"
      "  --initialCheckpointDir <dir>          Start from this checkpoint\n"
      "  --checkpointInterval <sec>            Periodic checkpoint interval (default: 0 = off)\n"
      "  --noFinalCheckpoint                   Do not write a checkpoint at the end\n"
      "  --warmStart                           Allow a checkpoint from a different problem or precision\n"
      "  --allowBlockAddition                  Allow a checkpoint with fewer blocks than the input\n"
      "\n"
      "SDPB-style invocation (for existing scripts):\n"
      "  -s, --sdpDir <dir|file>               Input given as a directory or file; with -s,\n"
      "                                        -i names the initial checkpoint directory\n"
      "\n"
      "Other:\n"
      "  --verbosity <0|1|2>                   0: silent; 1: iteration table (default); 2: timings\n"
      "  --version                             Print version and library versions\n"
      "  -h, --help                            Show this help\n"
      "\n"
      "Exit status: 0 if the solver stopped on one of its criteria (read terminateReason in\n"
      "out.txt), 1 on a numerical failure or checkpoint error, 2 on a usage or input error.\n",
      sdp0::kVersion);
}

bool ends_with(const std::string& s, const std::string& suffix) {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

// Resolve a -s/--sdpDir path to the underlying .sdp0 or pmp.json file.
std::string resolve_sdp_input(const std::string& path) {
  namespace fs = std::filesystem;
  const fs::path p(path);
  if (fs::is_regular_file(p)) return path;
  if (fs::is_directory(p)) {
    const fs::path cand0 = p / "problem.sdp0";
    if (fs::is_regular_file(cand0)) return cand0.string();
    const fs::path cand1 = p / "problem.pmp.json";
    if (fs::is_regular_file(cand1)) return cand1.string();
    const fs::path cand2 = p / "pmp.json";
    if (fs::is_regular_file(cand2)) return cand2.string();
    throw std::runtime_error(
        "sdpDir does not contain SDP0 problem.sdp0, problem.pmp.json, or pmp.json: " + path);
  }
  throw std::runtime_error("input path does not exist: " + path);
}

struct WriteSolutionFlags {
  bool write_y = false;
  bool write_X = false;
};

WriteSolutionFlags parse_write_solution_spec(const std::string& spec) {
  WriteSolutionFlags flags;
  if (spec.empty()) return flags;
  std::stringstream ss(spec);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (tok == "y") {
      flags.write_y = true;
    } else if (tok == "X") {
      flags.write_X = true;
    } else if (tok == "x" || tok == "Y" || tok == "z") {
      std::fprintf(stderr,
                   "warning: --writeSolution token '%s' is accepted for SDPB CLI compatibility "
                   "but SDP0 currently writes only 'y' and 'X'\n",
                   tok.c_str());
    } else {
      throw std::runtime_error("invalid --writeSolution token: '" + tok + "'");
    }
  }
  return flags;
}

long parse_integer(const std::string& flag, const std::string& value,
                   long minimum = LONG_MIN, long maximum = LONG_MAX) {
  const char* begin = value.c_str();
  char* end = nullptr;
  errno = 0;
  const long parsed = std::strtol(begin, &end, 10);
  if (end == begin || *end != '\0' || errno == ERANGE || parsed < minimum || parsed > maximum) {
    throw std::invalid_argument("invalid integer for " + flag + ": '" + value + "'");
  }
  return parsed;
}

double parse_seconds(const std::string& flag, const std::string& value) {
  const char* begin = value.c_str();
  char* end = nullptr;
  errno = 0;
  const double parsed = std::strtod(begin, &end);
  if (end == begin || *end != '\0' || errno == ERANGE || !std::isfinite(parsed)) {
    throw std::invalid_argument("invalid number of seconds for " + flag + ": '" + value + "'");
  }
  return parsed;
}

struct CheckpointError : public std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace

int main(int argc, char** argv) try {
  if (argc <= 1) {
    std::printf("SDP0 %s (GMP %s, MPFR %s, FLINT %s)\n", sdp0::kVersion, gmp_version,
                mpfr_get_version(), FLINT_VERSION);
    return 0;
  }

  bool has_sdp_dir_flag = false;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-s" || a == "--sdpDir") {
      has_sdp_dir_flag = true;
      break;
    }
  }

  std::string sdp_dir_arg;
  std::string input_path;
  std::string out_dir;
  bool low_precision_for_thresholds = false;
  std::string ckpt_dir;
  std::string init_ckpt_dir;
  std::string diag_path;
  std::string source_pmp_sha256;
  std::string convert_in;
  std::string convert_out;
  bool no_final_checkpoint = false;
  bool warm_start = false;
  bool allow_block_addition = false;
  sdp0::CompressionMode compress_mode = sdp0::CompressionMode::None;
  bool compression_explicit = false;
  WriteSolutionFlags write_flags{true, false};
  std::string backend_name = "crt";
  int threads = 1;
  if (const char* env_t = std::getenv("SDP0_THREADS")) {
    int parsed = std::atoi(env_t);
    if (parsed > 0) threads = parsed;
  }

  sdp0::SolverOptions opts;

  auto next_val = [&](int& idx, const char* flag) -> std::string {
    if (idx + 1 >= argc) {
      throw std::invalid_argument(std::string("missing argument for ") + flag);
    }
    return argv[++idx];
  };

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else if (a == "--version") {
      std::printf("SDP0 %s (GMP %s, MPFR %s, FLINT %s)\n", sdp0::kVersion, gmp_version,
                  mpfr_get_version(), FLINT_VERSION);
      return 0;
    } else if (a == "--convert-pmp") {
      convert_in = next_val(i, "--convert-pmp");
      convert_out = next_val(i, "--convert-pmp");
    } else if (a == "-s" || a == "--sdpDir") {
      sdp_dir_arg = next_val(i, a.c_str());
    } else if (a == "--input" || a == "--pmp") {
      input_path = next_val(i, a.c_str());
    } else if (a == "-i") {
      std::string v = next_val(i, a.c_str());
      if (has_sdp_dir_flag) {
        init_ckpt_dir = v;
      } else {
        input_path = v;
      }
    } else if (a == "--initialCheckpointDir") {
      init_ckpt_dir = next_val(i, a.c_str());
    } else if (a == "-c" || a == "--checkpointDir") {
      ckpt_dir = next_val(i, a.c_str());
    } else if (a == "--warmStart") {
      warm_start = true;
    } else if (a == "--allowBlockAddition") {
      allow_block_addition = true;
    } else if (a == "--noFinalCheckpoint") {
      no_final_checkpoint = true;
    } else if (a == "--checkpointInterval") {
      opts.checkpoint_interval_seconds = parse_seconds(a, next_val(i, a.c_str()));
    } else if (a == "--writeSolution") {
      write_flags = parse_write_solution_spec(next_val(i, a.c_str()));
    } else if (a == "--diagnostics") {
      diag_path = next_val(i, a.c_str());
      opts.collect_block_diagnostics = true;
    } else if (a == "--sourcePmpSha256") {
      source_pmp_sha256 = next_val(i, a.c_str());
      bool ok_hex = (source_pmp_sha256.size() == 64);
      for (char ch : source_pmp_sha256) {
        if (!((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f'))) ok_hex = false;
      }
      if (!ok_hex) {
        std::fprintf(stderr,
                     "error: --sourcePmpSha256 must be 64 lowercase hex characters, got '%s'\n",
                     source_pmp_sha256.c_str());
        return 2;
      }
    } else if (a == "-o" || a == "--outDir") {
      out_dir = next_val(i, a.c_str());
    } else if (a == "--precision") {
      opts.precision_bits =
          parse_integer(a, next_val(i, a.c_str()), MPFR_PREC_MIN, MPFR_PREC_MAX);
    } else if (a == "--threads") {
      threads = static_cast<int>(parse_integer(a, next_val(i, a.c_str()), INT_MIN, INT_MAX));
    } else if (a == "--backend") {
      backend_name = next_val(i, a.c_str());
      if (backend_name == "gpu") backend_name = "cuda";
      if (backend_name != "ref" && backend_name != "crt" && backend_name != "cuda") {
        std::fprintf(stderr, "error: invalid --backend '%s' (expected 'ref', 'crt', or 'gpu')\n",
                     backend_name.c_str());
        return 2;
      }
    } else if (a == "--compressMode") {
      compression_explicit = true;
      compress_mode = sdp0::parse_compression_mode(next_val(i, a.c_str()));
    } else if (a == "--noCompress") {
      compression_explicit = true;
      compress_mode = sdp0::CompressionMode::None;
    } else if (a == "--adaptivePrecision") {
      opts.adaptive_precision = true;
    } else if (a == "--maxIterations") {
      opts.max_iterations = parse_integer(a, next_val(i, a.c_str()));
    } else if (a == "--maxRuntime") {
      opts.max_runtime_seconds = parse_seconds(a, next_val(i, a.c_str()));
    } else if (a == "--dualityGapThreshold") {
      opts.duality_gap_threshold = next_val(i, a.c_str());
    } else if (a == "--primalErrorThreshold") {
      opts.primal_error_threshold = next_val(i, a.c_str());
    } else if (a == "--dualErrorThreshold") {
      opts.dual_error_threshold = next_val(i, a.c_str());
    } else if (a == "--initialMatrixScalePrimal") {
      opts.initial_matrix_scale_primal = next_val(i, a.c_str());
    } else if (a == "--initialMatrixScaleDual") {
      opts.initial_matrix_scale_dual = next_val(i, a.c_str());
    } else if (a == "--feasibleCenteringParameter") {
      opts.feasible_centering_parameter = next_val(i, a.c_str());
    } else if (a == "--infeasibleCenteringParameter") {
      opts.infeasible_centering_parameter = next_val(i, a.c_str());
    } else if (a == "--stepLengthReduction") {
      opts.step_length_reduction = next_val(i, a.c_str());
    } else if (a == "--maxComplementarity") {
      opts.max_complementarity = next_val(i, a.c_str());
    } else if (a == "--minPrimalStep") {
      opts.min_primal_step = next_val(i, a.c_str());
    } else if (a == "--minDualStep") {
      opts.min_dual_step = next_val(i, a.c_str());
    } else if (a == "--findPrimalFeasible") {
      opts.find_primal_feasible = true;
    } else if (a == "--findDualFeasible") {
      opts.find_dual_feasible = true;
    } else if (a == "--detectPrimalFeasibleJump") {
      opts.detect_primal_feasible_jump = true;
    } else if (a == "--detectDualFeasibleJump") {
      opts.detect_dual_feasible_jump = true;
    } else if (a == "--verbosity") {
      opts.verbosity =
          static_cast<int>(parse_integer(a, next_val(i, a.c_str()), INT_MIN, INT_MAX));
    } else if (a == "--maxSharedMemory" || a == "--procGranularity" || a == "--procsPerNode") {
      std::string ignored = next_val(i, a.c_str());
      std::fprintf(stderr, "warning: ignoring SDPB-specific flag %s %s\n", a.c_str(),
                   ignored.c_str());
    } else {
      std::fprintf(stderr, "error: unknown flag: %s\n", a.c_str());
      return 2;
    }
  }

  const auto warn_approx = [] {
    std::fprintf(stderr, "warning: compression can change the optimum. Verify against the "
                         "original JSON with sdp0-verify --tol 0.\n");
  };

  // Standalone conversion mode: streaming multi-threaded pmp.json -> compact binary .sdp0.
  if (!convert_in.empty()) {
    try {
      const double t0 = sdp0::wall_seconds();
      const auto summary = sdp0::convert_pmp_json_to_sdp0_streaming(
          convert_in, convert_out, opts.precision_bits, compress_mode, threads);
      if (summary.compressed_dim < summary.primal_dim) warn_approx();
      if (opts.verbosity >= 1) {
        std::printf(
            "Converted %s -> %s in %.3f s (N=%zu, P=%zu -> P~=%zu, %ld bits, %d threads)\n",
            convert_in.c_str(), convert_out.c_str(), sdp0::wall_seconds() - t0, summary.num_vars,
            summary.primal_dim, summary.compressed_dim, opts.precision_bits, threads);
      }
      return 0;
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "error: %s\n", ex.what());
      return 2;
    }
  }

  if (input_path.empty() && sdp_dir_arg.empty()) {
    std::fprintf(stderr, "error: no input given; use --input <pmp.json|problem.sdp0>\n");
    return 2;
  }
  if (out_dir.empty()) {
    std::fprintf(stderr,
                 "warning: no output directory given (-o <dir>); the solution will not be saved\n");
  }
  {
    // A working precision of p bits carries about 0.3 p decimal digits. Thresholds that ask for
    // more than half of them usually end in a numerical failure instead of convergence.
    const double reachable = std::pow(10.0, -0.30103 * static_cast<double>(opts.precision_bits) / 2);
    double tightest = 1.0;
    for (const std::string* t : {&opts.duality_gap_threshold, &opts.primal_error_threshold,
                                 &opts.dual_error_threshold}) {
      const double v = std::strtod(t->c_str(), nullptr);
      if (v > 0 && v < tightest) tightest = v;
    }
    low_precision_for_thresholds = tightest < reachable;
    if (low_precision_for_thresholds) {
      std::fprintf(stderr,
                   "warning: thresholds as small as %.0e may be out of reach at %ld bits; "
                   "raise --precision or loosen the thresholds\n",
                   tightest, opts.precision_bits);
    }
  }

  try {
    const std::string resolved_input =
        !input_path.empty() ? input_path : resolve_sdp_input(sdp_dir_arg);

    const double t_load0 = sdp0::wall_seconds();
    sdp0::SdpProblem sdp;
    bool loaded_binary = false;
    if (ends_with(resolved_input, ".sdp0")) {
      sdp = sdp0::read_sdp0_binary(resolved_input, opts.precision_bits);
      loaded_binary = true;
    } else {
      sdp0::PmpInput pmp = sdp0::read_pmp_json(resolved_input, opts.precision_bits);
      sdp = sdp0::build_sdp_from_pmp(pmp);
    }
    const double t_load = sdp0::wall_seconds() - t_load0;

    sdp0::CompressionStats cstats;
    cstats.rows_before = sdp.primal_dim;
    cstats.rows_after = sdp.compressed_dim;
    const bool packed_input = loaded_binary && sdp.compressed_dim < sdp.primal_dim;
    const bool expand = packed_input && compression_explicit &&
                        compress_mode == sdp0::CompressionMode::None;
    if (!loaded_binary && compress_mode != sdp0::CompressionMode::None) {
      cstats = sdp0::compress_sdp_problem(sdp, threads, compress_mode);
      if (cstats.blocks_compressed) warn_approx();
    }
    if (loaded_binary && compress_mode != sdp0::CompressionMode::None) {
      std::fprintf(stderr, "warning: binary input uses its stored rows. Select compression "
                           "during --convert-pmp instead.\n");
    }
    if (packed_input) warn_approx();
    if (expand) {
      std::fprintf(stderr, "warning: expanding compressed rows cannot recover the original "
                           "coefficients. Solve the original JSON for an uncompressed reference.\n");
      sdp0::uncompress_sdp_problem(sdp);
      cstats.rows_after = sdp.compressed_dim;
    }
    const char* mode_label = loaded_binary
        ? (packed_input ? (expand ? "expanded_sdp0" : "loaded_sdp0") : "none")
        : sdp0::compression_mode_name(compress_mode);

    // Resolve the checkpoint to load.
    sdp0::SolverState init_state;
    std::string load_ckpt_dir;
    if (!init_ckpt_dir.empty()) {
      auto probe = sdp0::probe_checkpoint_dir(init_ckpt_dir);
      if (probe != sdp0::CheckpointProbe::ValidSdp0) {
        throw CheckpointError(
            "initialCheckpointDir is not a valid SDP0 checkpoint (refusing foreign/missing dir): " +
            init_ckpt_dir);
      }
      load_ckpt_dir = init_ckpt_dir;
    } else if (!ckpt_dir.empty()) {
      auto probe = sdp0::probe_checkpoint_dir(ckpt_dir);
      if (probe == sdp0::CheckpointProbe::ValidSdp0) {
        load_ckpt_dir = ckpt_dir;
      } else if (probe == sdp0::CheckpointProbe::InvalidOrForeign) {
        throw CheckpointError(
            "checkpointDir contains a non-SDP0 or invalid checkpoint (refusing to load): " +
            ckpt_dir);
      }
    }

    if (!load_ckpt_dir.empty()) {
      const sdp0::CheckpointLoadMode ckpt_mode =
          allow_block_addition
              ? sdp0::CheckpointLoadMode::BlockAdditionWarmStart
              : (warm_start ? sdp0::CheckpointLoadMode::ExplicitWarmStart
                            : sdp0::CheckpointLoadMode::AutoResumeExact);
      sdp0::CheckpointLoadInfo ckpt_info;
      try {
        ckpt_info = sdp0::read_checkpoint(load_ckpt_dir, sdp, init_state, opts.precision_bits,
                                          ckpt_mode, opts.initial_matrix_scale_primal,
                                          opts.initial_matrix_scale_dual, threads);
      } catch (const std::exception& ex) {
        throw CheckpointError(ex.what());
      }
      opts.initial_state = &init_state;
      if (opts.verbosity >= 1) {
        std::printf(
            "Loaded SDP0 checkpoint from %s [mode=%s, ver=%llu, ckpt_prec=%lld, "
            "exact_match=%s, prefix_match=%s, prob_sha256=%.16s]\n",
            load_ckpt_dir.c_str(), sdp0::checkpoint_load_mode_name(ckpt_info.mode),
            static_cast<unsigned long long>(ckpt_info.ckpt_version),
            static_cast<long long>(ckpt_info.ckpt_prec_bits),
            ckpt_info.exact_content_match ? "yes" : "no",
            ckpt_info.prefix_content_match ? "yes" : "no",
            ckpt_info.problem_content_sha256.c_str());
        std::fflush(stdout);
      }
    }

    const bool save_final_ckpt = !ckpt_dir.empty() && !no_final_checkpoint;
    opts.return_final_state = save_final_ckpt || write_flags.write_X;
    if (!ckpt_dir.empty() && opts.checkpoint_interval_seconds > 0.0) {
      opts.checkpoint_callback = [&](const sdp0::SolverState& st) {
        sdp0::write_checkpoint(ckpt_dir, sdp, st, opts.precision_bits, threads);
      };
    }

    std::unique_ptr<sdp0::LinearAlgebraBackend> backend;
    if (backend_name == "ref") {
      backend = sdp0::create_cpu_ref_backend(threads);
    } else if (backend_name == "cuda") {
      backend = sdp0::create_cuda_backend(threads);
    } else {
      backend = sdp0::create_cpu_crt_backend(threads);
    }
    if (opts.verbosity >= 1) {
      std::printf("SDP0 %s (%s, %d threads, %ld bits%s)\n", sdp0::kVersion, backend->name(),
                  threads, opts.precision_bits,
                  opts.adaptive_precision ? ", adaptivePrecision=ON" : "");
      std::printf(
          "Loaded %s in %.3f s: N=%zu, P=%zu -> P~=%zu (LP=%zu, PSD blocks=%zu, total dim=%zu)\n",
          resolved_input.c_str(), t_load, sdp.num_vars, sdp.primal_dim, sdp.compressed_dim,
          sdp.lp_c.size(), sdp.psd_blocks.size(), sdp.total_mat_dim);
      if (cstats.blocks_compressed > 0 || cstats.blocks_fallback > 0) {
        std::printf(
            "Block compression: %zu/%zu PSD blocks compressed (fallback=%zu), rows %zu -> %zu "
            "(%.2fx), max_rel_res=%.2e\n",
            cstats.blocks_compressed, cstats.blocks_total, cstats.blocks_fallback,
            cstats.rows_before, cstats.rows_after,
            cstats.rows_after > 0
                ? static_cast<double>(cstats.rows_before) / static_cast<double>(cstats.rows_after)
                : 1.0,
            cstats.max_rel_residual);
      }
      std::fflush(stdout);
    }

    sdp0::SolveResult res = sdp0::solve_sdp(sdp, *backend, opts);

    if (opts.verbosity >= 2) {
      std::printf(
          "Phase timings (s): total=%.3f, blk=%.3f, schur=%.3f, cholQ=%.3f, dir=%.3f, res=%.3f, "
          "step=%.3f\n",
          res.timings.total_sec, res.timings.schur_block_sec, res.timings.schur_assemble_sec,
          res.timings.cholesky_Q_sec, res.timings.solve_dir_sec, res.timings.residuals_sec,
          res.timings.step_length_sec);
      std::printf(
          "Dir timings (s): total=%.3f, host_blk=%.3f, B_BT=%.3f, xfer=%.3f, sync=%.3f, "
          "alloc_free=%.3f, ovh=%.3f\n",
          res.timings.solve_dir_sec, res.timings.dir.host_blk_sec, res.timings.dir.b_bt_sec,
          res.timings.dir.xfer_sec, res.timings.dir.sync_sec, res.timings.dir.alloc_free_sec,
          res.timings.dir.backend_ovh_sec);
      sdp0::CrtBackendStats cst;
      if (sdp0::get_crt_backend_stats(*backend, cst)) {
        std::printf("CRT stats: assemble_calls=%llu, assemble_redos=%llu, group_rows=%llu, "
                    "num_primes=%llu\n",
                    static_cast<unsigned long long>(cst.assemble_calls),
                    static_cast<unsigned long long>(cst.assemble_redos),
                    static_cast<unsigned long long>(cst.last_group_rows),
                    static_cast<unsigned long long>(cst.last_num_primes));
      }
    }

    if (opts.verbosity >= 1) {
      std::printf("\nTermination: %s\nCompression: %s (rows %zu -> %zu)\n",
                  res.terminate_reason.c_str(), mode_label, cstats.rows_before, cstats.rows_after);
      if (!res.numerical_failure) {
        std::printf("Dual objective: %s\nGap: %s    Primal error: %s    Dual error: %s\n",
                    res.dual_objective.to_string(20).c_str(), res.duality_gap.to_string(5).c_str(),
                    res.primal_error.to_string(5).c_str(), res.dual_error.to_string(5).c_str());
      }
      std::puts("Certification: unchecked (run sdp0-verify on the original JSON)");
    }
    if (!out_dir.empty()) {
      sdp0::write_sdpb_output(out_dir, res, opts.precision_bits, write_flags.write_y);
      const bool wrote_X = write_flags.write_X && res.final_state.valid;
      if (wrote_X) {
        sdp0::write_primal_X_output(out_dir, sdp, res, opts.precision_bits);
      }
      sdp0::RunMetadata meta;
      meta.solver_prec_bits = opts.precision_bits;
      meta.compression_mode = mode_label;
      meta.compression_max_rel_res = cstats.max_rel_residual;
      meta.input_path = resolved_input;
      meta.input_format = loaded_binary ? "sdp0" : "pmp.json";
      meta.source_pmp_sha256 = source_pmp_sha256;
      meta.has_y = write_flags.write_y;
      meta.has_X = wrote_X;
      (void)sdp0::write_run_metadata(out_dir, sdp, meta, threads);
    }
    if (!diag_path.empty()) {
      sdp0::write_block_diagnostics(diag_path, res);
    }
    if (save_final_ckpt && !res.numerical_failure && res.final_state.valid) {
      sdp0::write_checkpoint(ckpt_dir, sdp, res.final_state, opts.precision_bits, threads);
    }

    if (res.numerical_failure) {
      std::fprintf(stderr,
                   "error: the solve stopped on a numerical failure (%s).%s\n"
                   "       See docs/troubleshooting.md.\n",
                   res.terminate_reason.c_str(),
                   low_precision_for_thresholds
                       ? " The thresholds are probably too tight for this precision."
                       : " Raising --precision is the usual remedy.");
    } else if (opts.verbosity >= 1 && !out_dir.empty()) {
      std::printf("Results written to %s\n", out_dir.c_str());
    }
    return res.numerical_failure ? 1 : 0;
  } catch (const CheckpointError& ex) {
    std::fprintf(stderr, "error (checkpoint): %s\n", ex.what());
    return 1;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 2;
  }
} catch (const std::exception& ex) {
  std::fprintf(stderr, "error: %s\n", ex.what());
  return 2;
}
