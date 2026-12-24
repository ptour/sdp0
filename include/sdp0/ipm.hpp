#pragma once

#include "sdp0/backend.hpp"
#include "sdp0/problem.hpp"

#include <functional>
#include <string>
#include <vector>

namespace sdp0 {

struct SolverState {
  BigVec x_lp;
  BigVec X_lp;
  BigVec Y_lp;
  std::vector<BigVec> x_psd;
  std::vector<BigMat> X_psd;
  std::vector<BigMat> Y_psd;
  BigVec y;
  bool valid = false;
};

struct SolverOptions {
  long precision_bits = 512;
  long max_iterations = 500;
  double max_runtime_seconds = 0.0;  // 0 = unlimited

  std::string duality_gap_threshold = "1e-30";
  std::string primal_error_threshold = "1e-30";
  std::string dual_error_threshold = "1e-30";

  std::string initial_matrix_scale_primal = "1e20";
  std::string initial_matrix_scale_dual = "1e20";

  std::string feasible_centering_parameter = "0.1";
  std::string infeasible_centering_parameter = "0.3";
  std::string step_length_reduction = "0.7";
  std::string max_complementarity = "1e100";
  std::string min_primal_step = "0";
  std::string min_dual_step = "0";

  bool find_primal_feasible = false;
  bool find_dual_feasible = false;
  bool detect_primal_feasible_jump = false;
  bool detect_dual_feasible_jump = false;

  // Optional hot-start initial iterate.
  const SolverState* initial_state = nullptr;
  // Populate SolveResult::final_state on exit (for final checkpoint writing).
  bool return_final_state = false;
  // Optional periodic checkpoint callback invoked every `checkpoint_interval_seconds` (>0).
  double checkpoint_interval_seconds = 0.0;
  std::function<void(const SolverState&)> checkpoint_callback;

  // Strictly opt-in adaptive per-iteration working precision.
  // NEVER enabled by default. When true, residuals/objectives/gap and final iterations always
  // run at full precision_bits, while Schur/Cholesky promote irreversibly upward to precision_bits.
  bool adaptive_precision = false;

  // Optional per-block termination diagnostics.
  bool collect_block_diagnostics = false;

  // Optional opt-in fine-grained direction sub-phase profiling (auto-enabled when verbosity >= 2).
  bool profile_dir = false;

  int verbosity = 1;  // 0 = silent, 1 = SDPB-style iteration table, 2 = debug timings + kappa
};

struct BlockDiagnostic {
  size_t orig_block_index = 0;
  size_t dim = 0;
  bool is_lp = false;
  double tr_XY = 0.0;
  double lam_min_X = 0.0;
  double lam_min_Y = 0.0;
  double max_P_err = 0.0;
  double max_D_err = 0.0;
  std::string status;  // "active", "inactive", "interior"
};

struct IterRecord {
  long iter = 0;
  double elapsed_sec = 0.0;
  double mu = 0.0;
  double primal_obj = 0.0;
  double dual_obj = 0.0;
  double duality_gap = 0.0;
  double P_err = 0.0;
  double p_err = 0.0;
  double D_err = 0.0;
  double alpha_p = 0.0;
  double alpha_d = 0.0;
  double beta = 0.0;
  double cond_est = 0.0;
};

struct DirTimings {
  double host_blk_sec = 0.0;     // Host block algebra (RHS, L_j/L_Q solves, dX/dY recovery, E/E^T)
  double b_bt_sec = 0.0;         // Core B*y and B^T*x compute (GPU kernels or CPU B_packed matvecs)
  double xfer_sec = 0.0;         // Host<->device transfers + AoS pack/unpack marshalling
  double sync_sec = 0.0;         // GPU stream synchronization / launch / wait overhead
  double alloc_free_sec = 0.0;   // Direct wall time of temporary direction buffer destruction
  double backend_ovh_sec = 0.0;  // Residual host-side apply_B/apply_BT overhead outside GPU events
};

struct PhaseTimings {
  double total_sec = 0.0;
  double schur_block_sec = 0.0;
  double schur_assemble_sec = 0.0;
  double cholesky_Q_sec = 0.0;
  double solve_dir_sec = 0.0;
  double residuals_sec = 0.0;
  double step_length_sec = 0.0;
  DirTimings dir;
};

struct SolveResult {
  std::string terminate_reason;
  bool numerical_failure = false;  // true => CLI must exit non-zero (cold-retry trigger)

  BigFloat primal_objective;
  BigFloat dual_objective;
  BigFloat duality_gap;
  BigFloat primal_error;
  BigFloat dual_error;
  BigVec y;
  SolverState final_state;

  long iterations = 0;
  double runtime_seconds = 0.0;
  PhaseTimings timings;
  std::vector<IterRecord> history;
  std::vector<BlockDiagnostic> block_diagnostics;
  long final_work_prec = 0;

  bool optimal() const { return terminate_reason == "found primal-dual optimal solution"; }
};

// Run the exact SDPB-HKM primal-dual Mehrotra predictor-corrector IPM solver.
SolveResult solve_sdp(const SdpProblem& problem, LinearAlgebraBackend& backend,
                      const SolverOptions& opts);

}  // namespace sdp0
