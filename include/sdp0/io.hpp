#pragma once

#include "sdp0/problem.hpp"

#include <cstdint>
#include <string>

namespace sdp0 {

struct SolveResult;
struct SolverState;

// Stream-parse a degree-0 pmp.json file at `prec_bits` precision.
// Rejects non-degree-0 polynomials or prefactors with poles / non-unit base.
PmpInput read_pmp_json(const std::string& path, long prec_bits);

// Write/read single-file binary .sdp0 problem format.
// Input generators can write this format directly.
void write_sdp0_binary(const std::string& path, const SdpProblem& problem);
SdpProblem read_sdp0_binary(const std::string& path, long target_prec_bits = -1);

// Summary returned by streaming multi-threaded pmp.json -> .sdp0 conversion.
struct StreamConvertSummary {
  size_t num_vars = 0;
  size_t total_blocks = 0;
  size_t num_lp = 0;
  size_t num_psd = 0;
  size_t primal_dim = 0;
  size_t compressed_dim = 0;
  size_t total_mat_dim = 0;
  long inferred_digits = 0;
  CompressionStats compress_stats;
};

// Streaming multi-threaded converter: pmp.json -> exact .sdp0 v3 binary file.
// Produces bit-for-bit identical output to read_pmp_json + build_sdp_from_pmp +
// compress_sdp_problem + write_sdp0_binary while bounding peak RSS (~64-128 MiB).
StreamConvertSummary convert_pmp_json_to_sdp0_streaming(const std::string& pmp_path,
                                                        const std::string& out_sdp0_path,
                                                        long prec_bits,
                                                        CompressionMode compress_mode,
                                                        int num_threads = 1);

inline StreamConvertSummary convert_pmp_json_to_sdp0_streaming(const std::string& pmp_path,
                                                               const std::string& out_sdp0_path,
                                                               long prec_bits,
                                                               bool enable_compress,
                                                               int num_threads = 1) {
  return convert_pmp_json_to_sdp0_streaming(
      pmp_path, out_sdp0_path, prec_bits,
      enable_compress ? CompressionMode::Tol : CompressionMode::None, num_threads);
}

// Write SDPB-compatible <out_dir>/out.txt and <out_dir>/y.txt.
void write_sdpb_output(const std::string& out_dir, const SolveResult& result, long prec_bits,
                       bool write_y = true);

// Write Level-2 primal certificate <out_dir>/X.txt in original pmp.json block order and PMP
// coordinates (undoing prefactor.constant, normalization, and block compression).
void write_primal_X_output(const std::string& out_dir, const SdpProblem& problem,
                           const SolveResult& result, long prec_bits);

// Write per-block termination diagnostics TSV report.
void write_block_diagnostics(const std::string& path, const SolveResult& result);

// Structured provenance & coordinate-convention metadata written to <out_dir>/sdp0_meta.json
// alongside SDPB-compatible out.txt / y.txt / X.txt (keeping out.txt untouched for upstream
// parsers while cryptographically binding pivot/coordinates to input and output artifacts).
struct RunMetadata {
  int schema_version = 1;
  std::string sdp0_version;
  size_t pivot_index = 0;
  size_t num_vars_raw = 0;
  size_t num_vars_free = 0;
  std::string coordinate_convention = "eliminated_pivot_ascending_free";
  long solver_prec_bits = 0;
  bool compressed = false;
  std::string compression_mode = "none";
  size_t blocks_total = 0;
  size_t blocks_compressed = 0;
  double compression_max_rel_res = 0.0;

  std::string input_path;
  std::string input_format;
  uint64_t input_size_bytes = 0;
  std::string input_sha256;
  std::string source_pmp_sha256;  // optional validated raw-PMP SHA-256 for binary .sdp0 inputs
  std::string problem_structure_hash;
  std::string problem_content_sha256;

  std::string out_txt_sha256;
  bool has_y = false;
  std::string y_txt_sha256;
  bool has_X = false;
  std::string X_txt_sha256;
};

// Write <out_dir>/sdp0_meta.json atomically, hashing out.txt / y.txt / X.txt (and input_path if
// not pre-populated) to cryptographically bind metadata to the artifacts.
RunMetadata write_run_metadata(const std::string& out_dir, const SdpProblem& problem,
                               const RunMetadata& meta_in, int num_threads = 1);

// Load and strictly verify <out_dir>/sdp0_meta.json against the on-disk artifacts (and against
// expected_input_path / expected_source_pmp_path when non-empty). Throws std::runtime_error on
// any tampering or mismatch.
RunMetadata verify_run_metadata(const std::string& out_dir,
                                const std::string& expected_input_path = "",
                                const std::string& expected_source_pmp_path = "");

// Compute 64-bit structural hash of problem dimensions & block sizes for checkpoint validation.
uint64_t problem_structure_hash(const SdpProblem& problem);

enum class CheckpointProbe {
  Missing,           // directory does not exist or is empty
  ValidSdp0,         // contains checkpoint.sdp0 with valid SDP0_CKPT_V1 magic header
  InvalidOrForeign,  // non-empty directory without valid SDP0 checkpoint (e.g. SDPB checkpoint)
};

CheckpointProbe probe_checkpoint_dir(const std::string& dir);

enum class CheckpointLoadMode {
  AutoResumeExact,         // Default: requires checkpoint v2 + exact problem content SHA-256 match
  ExplicitWarmStart,       // --warmStart: allows coefficient/precision changes on matching structure/mapping
  BlockAdditionWarmStart,  // --allowBlockAddition: verifies pivot, num_vars, and prefix block mapping
};

const char* checkpoint_load_mode_name(CheckpointLoadMode mode) noexcept;

struct CheckpointLoadInfo {
  CheckpointLoadMode mode = CheckpointLoadMode::AutoResumeExact;
  uint64_t ckpt_version = 0;
  int64_t ckpt_prec_bits = 0;
  bool exact_content_match = false;
  bool prefix_content_match = false;
  std::string ckpt_content_sha256;
  std::string problem_content_sha256;
  size_t loaded_lp = 0;
  size_t loaded_psd = 0;
};

// Write exact binary checkpoint v2 (magic + structure hash + content SHA-256 + block mapping +
// (x, X, y, Y)) atomically.
void write_checkpoint(const std::string& ckpt_dir, const SdpProblem& problem,
                      const SolverState& state, long prec_bits, int num_threads = 1);

// Load exact binary checkpoint; enforces exact content identity for AutoResumeExact, explicit
// structure/mapping verification for ExplicitWarmStart, and verified prefix mapping for
// BlockAdditionWarmStart.
CheckpointLoadInfo read_checkpoint(const std::string& ckpt_dir, const SdpProblem& problem,
                                   SolverState& state_out, long target_prec_bits,
                                   CheckpointLoadMode mode,
                                   const std::string& omega_p = "1e20",
                                   const std::string& omega_d = "1e20", int num_threads = 1);

// Legacy overload preserved for existing tests/callers:
// allow_block_addition=false -> AutoResumeExact; true -> BlockAdditionWarmStart.
inline CheckpointLoadInfo read_checkpoint(const std::string& ckpt_dir, const SdpProblem& problem,
                                          SolverState& state_out, long target_prec_bits,
                                          bool allow_block_addition = false,
                                          const std::string& omega_p = "1e20",
                                          const std::string& omega_d = "1e20",
                                          int num_threads = 1) {
  return read_checkpoint(ckpt_dir, problem, state_out, target_prec_bits,
                         allow_block_addition ? CheckpointLoadMode::BlockAdditionWarmStart
                                              : CheckpointLoadMode::AutoResumeExact,
                         omega_p, omega_d, num_threads);
}

}  // namespace sdp0
