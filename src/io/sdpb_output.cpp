#include "sdp0/hash.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"
#include "sdp0/version.hpp"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace sdp0 {
namespace {

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20U) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          out += buf;
        } else {
          out.push_back(static_cast<char>(c));
        }
        break;
    }
  }
  return out;
}

bool is_lower_hex64(const std::string& s) noexcept {
  if (s.size() != 64) return false;
  for (char c : s) {
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
  }
  return true;
}

// Minimal recursive-descent JSON reader for sdp0_meta.json validation.
struct MetaJsonReader {
  const std::string& s;
  size_t pos = 0;

  void skip_ws() {
    while (pos < s.size() && (s[pos] == ' ' || s[pos] == '\n' || s[pos] == '\r' || s[pos] == '\t')) {
      ++pos;
    }
  }
  char peek() {
    skip_ws();
    return (pos < s.size()) ? s[pos] : '\0';
  }
  void expect(char c) {
    skip_ws();
    if (pos >= s.size() || s[pos] != c) {
      throw std::runtime_error(std::string("sdp0_meta.json: expected '") + c + "'");
    }
    ++pos;
  }
  std::string read_string() {
    expect('"');
    std::string out;
    while (pos < s.size()) {
      char c = s[pos++];
      if (c == '"') return out;
      if (c == '\\') {
        if (pos >= s.size()) throw std::runtime_error("sdp0_meta.json: truncated escape");
        char e = s[pos++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    throw std::runtime_error("sdp0_meta.json: unterminated string");
  }
  std::string read_raw_token() {
    skip_ws();
    size_t start = pos;
    while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' && s[pos] != ' ' &&
           s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
      ++pos;
    }
    if (pos == start) throw std::runtime_error("sdp0_meta.json: expected value token");
    return s.substr(start, pos - start);
  }
  bool read_bool() {
    const std::string t = read_raw_token();
    if (t == "true") return true;
    if (t == "false") return false;
    throw std::runtime_error("sdp0_meta.json: expected boolean, got '" + t + "'");
  }
  uint64_t read_u64() {
    const std::string t = read_raw_token();
    return std::stoull(t);
  }
  int64_t read_i64() {
    const std::string t = read_raw_token();
    return std::stoll(t);
  }
  double read_double() {
    const std::string t = read_raw_token();
    return std::stod(t);
  }
  void skip_value() {
    const char c = peek();
    if (c == '"') {
      (void)read_string();
    } else if (c == '{') {
      expect('{');
      if (peek() != '}') {
        for (;;) {
          (void)read_string();
          expect(':');
          skip_value();
          if (peek() == ',') {
            expect(',');
            continue;
          }
          break;
        }
      }
      expect('}');
    } else if (c == '[') {
      expect('[');
      if (peek() != ']') {
        for (;;) {
          skip_value();
          if (peek() == ',') {
            expect(',');
            continue;
          }
          break;
        }
      }
      expect(']');
    } else {
      (void)read_raw_token();
    }
  }
};

}  // namespace

void write_sdpb_output(const std::string& out_dir, const SolveResult& result, long prec_bits,
                       bool write_y) {
  namespace fs = std::filesystem;
  fs::create_directories(out_dir);

  const long digits = decimal_digits_for_bits(prec_bits);

  {
    const std::string out_path = (fs::path(out_dir) / "out.txt").string();
    std::ofstream os(out_path);
    if (!os) throw std::runtime_error("cannot write " + out_path);
    os << "terminateReason = \"" << result.terminate_reason << "\";\n";
    os << "primalObjective = " << result.primal_objective.to_string(digits) << ";\n";
    os << "dualObjective   = " << result.dual_objective.to_string(digits) << ";\n";
    os << "dualityGap      = " << result.duality_gap.to_string(digits) << ";\n";
    os << "primalError     = " << result.primal_error.to_string(digits) << ";\n";
    os << "dualError       = " << result.dual_error.to_string(digits) << ";\n";
    os << "Solver runtime  = " << static_cast<long>(std::llround(result.runtime_seconds)) << ";\n";
  }

  if (write_y) {
    const std::string y_path = (fs::path(out_dir) / "y.txt").string();
    std::ofstream ys(y_path);
    if (!ys) throw std::runtime_error("cannot write " + y_path);
    ys << result.y.size() << " 1\n";
    for (size_t i = 0; i < result.y.size(); ++i) {
      ys << result.y[i].to_string(digits) << "\n";
    }
  }
}

void write_primal_X_output(const std::string& out_dir, const SdpProblem& problem,
                           const SolveResult& result, long prec_bits) {
  namespace fs = std::filesystem;
  if (!result.final_state.valid) {
    throw std::runtime_error("cannot write X.txt: final solver state not captured");
  }
  fs::create_directories(out_dir);

  const size_t J = problem.total_blocks;
  struct Loc {
    bool is_lp = false;
    size_t idx = 0;
    bool assigned = false;
  };
  std::vector<Loc> order(J);
  for (size_t k = 0; k < problem.lp_orig_block_indices.size(); ++k) {
    const size_t orig = problem.lp_orig_block_indices[k];
    if (orig >= J) throw std::runtime_error("write_primal_X_output: LP block index out of range");
    order[orig] = {true, k, true};
  }
  for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
    const size_t orig = problem.psd_blocks[j].orig_block_index;
    if (orig >= J) throw std::runtime_error("write_primal_X_output: PSD block index out of range");
    order[orig] = {false, j, true};
  }
  for (size_t orig = 0; orig < J; ++orig) {
    if (!order[orig].assigned) {
      throw std::runtime_error("write_primal_X_output: missing original block " +
                               std::to_string(orig));
    }
  }

  const long digits = decimal_digits_for_bits(prec_bits);
  const std::string x_path = (fs::path(out_dir) / "X.txt").string();
  std::ofstream xs(x_path);
  if (!xs) throw std::runtime_error("cannot write " + x_path);

  xs << J << "\n";
  BigFloat val(prec_bits), sym(prec_bits);
  for (size_t orig = 0; orig < J; ++orig) {
    if (order[orig].is_lp) {
      const size_t k = order[orig].idx;
      xs << "1\n";
      if (k < problem.lp_prefactor_const.size() && !problem.lp_prefactor_const[k].is_zero()) {
        mpfr_mul(val.raw(), result.final_state.X_lp[k].raw(),
                 problem.lp_prefactor_const[k].raw(), MPFR_RNDN);
      } else {
        mpfr_set(val.raw(), result.final_state.X_lp[k].raw(), MPFR_RNDN);
      }
      xs << val.to_string(digits) << "\n";
    } else {
      const size_t j = order[orig].idx;
      const auto& blk = problem.psd_blocks[j];
      const auto& X = result.final_state.X_psd[j];
      const size_t m = blk.dim;
      const bool has_pref = !blk.prefactor_const.is_zero();
      xs << m << "\n";
      for (size_t r = 0; r < m; ++r) {
        for (size_t c = 0; c < m; ++c) {
          if (r == c) {
            mpfr_set(sym.raw(), X(r, r).raw(), MPFR_RNDN);
          } else {
            mpfr_add(sym.raw(), X(r, c).raw(), X(c, r).raw(), MPFR_RNDN);
            mpfr_mul_2si(sym.raw(), sym.raw(), -1, MPFR_RNDN);
          }
          if (has_pref) {
            mpfr_mul(val.raw(), sym.raw(), blk.prefactor_const.raw(), MPFR_RNDN);
          } else {
            mpfr_set(val.raw(), sym.raw(), MPFR_RNDN);
          }
          if (c > 0) xs << ' ';
          xs << val.to_string(digits);
        }
        xs << "\n";
      }
    }
  }
}

void write_block_diagnostics(const std::string& path, const SolveResult& result) {
  namespace fs = std::filesystem;
  const fs::path p(path);
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::ofstream os(path);
  if (!os) throw std::runtime_error("cannot write diagnostics file: " + path);
  os << "block\tdim\ttype\ttr_XY\tlam_min_X\tlam_min_Y\tmax_P_err\tmax_D_err\tstatus\n";
  char buf[256];
  for (const auto& bd : result.block_diagnostics) {
    std::snprintf(buf, sizeof(buf), "%zu\t%zu\t%s\t%.6e\t%.6e\t%.6e\t%.6e\t%.6e\t%s\n",
                  bd.orig_block_index, bd.dim, bd.is_lp ? "LP" : "PSD", bd.tr_XY, bd.lam_min_X,
                  bd.lam_min_Y, bd.max_P_err, bd.max_D_err, bd.status.c_str());
    os << buf;
  }
}

RunMetadata write_run_metadata(const std::string& out_dir, const SdpProblem& problem,
                               const RunMetadata& meta_in, int num_threads) {
  namespace fs = std::filesystem;
  fs::create_directories(out_dir);

  RunMetadata m = meta_in;
  m.schema_version = 1;
  if (m.sdp0_version.empty()) m.sdp0_version = kVersion;
  m.pivot_index = problem.pivot_index;
  m.num_vars_free = problem.num_vars;
  m.num_vars_raw = problem.num_vars + 1;
  if (m.coordinate_convention.empty()) {
    m.coordinate_convention = "eliminated_pivot_ascending_free";
  }
  if (m.solver_prec_bits <= 0) m.solver_prec_bits = problem.prec_bits;
  m.blocks_total = problem.total_blocks;
  size_t comp_cnt = 0;
  for (const auto& blk : problem.psd_blocks) {
    if (blk.is_compressed) ++comp_cnt;
  }
  m.blocks_compressed = comp_cnt;
  m.compressed = (comp_cnt > 0);

  if (m.problem_structure_hash.empty()) {
    m.problem_structure_hash = u64_to_hex(problem_structure_hash(problem));
  }
  if (m.problem_content_sha256.empty()) {
    m.problem_content_sha256 = problem_content_sha256_hex(problem, num_threads);
  }
  if (!m.input_path.empty() && fs::is_regular_file(m.input_path)) {
    if (m.input_size_bytes == 0) {
      m.input_size_bytes = static_cast<uint64_t>(fs::file_size(m.input_path));
    }
    if (m.input_sha256.empty()) {
      m.input_sha256 = sha256_file_hex(m.input_path);
    }
  }

  if (!m.source_pmp_sha256.empty()) {
    if (!is_lower_hex64(m.source_pmp_sha256)) {
      throw std::runtime_error(
          "write_run_metadata: input.source_pmp_sha256 must be 64 lowercase hex characters: '" +
          m.source_pmp_sha256 + "'");
    }
    if (m.input_format == "pmp.json" && !m.input_sha256.empty() &&
        m.source_pmp_sha256 != m.input_sha256) {
      throw std::runtime_error(
          "write_run_metadata: source_pmp_sha256 conflicts with direct pmp.json input.sha256");
    }
  }

  const fs::path out_p = fs::path(out_dir) / "out.txt";
  if (!fs::is_regular_file(out_p)) {
    throw std::runtime_error("write_run_metadata: missing " + out_p.string());
  }
  m.out_txt_sha256 = sha256_file_hex(out_p.string());

  if (m.has_y) {
    const fs::path y_p = fs::path(out_dir) / "y.txt";
    if (!fs::is_regular_file(y_p)) {
      throw std::runtime_error("write_run_metadata: has_y=true but missing " + y_p.string());
    }
    m.y_txt_sha256 = sha256_file_hex(y_p.string());
  } else {
    m.y_txt_sha256.clear();
  }

  if (m.has_X) {
    const fs::path x_p = fs::path(out_dir) / "X.txt";
    if (!fs::is_regular_file(x_p)) {
      throw std::runtime_error("write_run_metadata: has_X=true but missing " + x_p.string());
    }
    m.X_txt_sha256 = sha256_file_hex(x_p.string());
  } else {
    m.X_txt_sha256.clear();
  }

  const fs::path final_path = fs::path(out_dir) / "sdp0_meta.json";
  const fs::path tmp_path = fs::path(out_dir) / "sdp0_meta.json.tmp";
  std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
  if (!os) throw std::runtime_error("cannot write " + tmp_path.string());

  char res_buf[64];
  std::snprintf(res_buf, sizeof(res_buf), "%.17g", m.compression_max_rel_res);

  os << "{\n";
  os << "  \"schema_version\": " << m.schema_version << ",\n";
  os << "  \"sdp0_version\": \"" << json_escape(m.sdp0_version) << "\",\n";
  os << "  \"pivot_index\": " << m.pivot_index << ",\n";
  os << "  \"num_vars_raw\": " << m.num_vars_raw << ",\n";
  os << "  \"num_vars_free\": " << m.num_vars_free << ",\n";
  os << "  \"coordinate_convention\": \"" << json_escape(m.coordinate_convention) << "\",\n";
  os << "  \"solver_prec_bits\": " << m.solver_prec_bits << ",\n";
  os << "  \"compressed\": " << (m.compressed ? "true" : "false") << ",\n";
  os << "  \"compression_mode\": \"" << json_escape(m.compression_mode) << "\",\n";
  os << "  \"blocks_total\": " << m.blocks_total << ",\n";
  os << "  \"blocks_compressed\": " << m.blocks_compressed << ",\n";
  os << "  \"compression_max_rel_res\": " << res_buf << ",\n";
  os << "  \"input\": {\n";
  os << "    \"path\": \"" << json_escape(m.input_path) << "\",\n";
  os << "    \"format\": \"" << json_escape(m.input_format) << "\",\n";
  os << "    \"size_bytes\": " << m.input_size_bytes << ",\n";
  os << "    \"sha256\": \"" << json_escape(m.input_sha256) << "\",\n";
  if (!m.source_pmp_sha256.empty()) {
    os << "    \"source_pmp_sha256\": \"" << json_escape(m.source_pmp_sha256) << "\",\n";
  }
  os << "    \"problem_structure_hash\": \"" << json_escape(m.problem_structure_hash) << "\",\n";
  os << "    \"problem_content_sha256\": \"" << json_escape(m.problem_content_sha256) << "\"\n";
  os << "  },\n";
  os << "  \"artifacts\": {\n";
  os << "    \"out_txt\": {\"file\": \"out.txt\", \"sha256\": \"" << json_escape(m.out_txt_sha256)
     << "\"},\n";
  if (m.has_y) {
    os << "    \"y_txt\": {\"file\": \"y.txt\", \"sha256\": \"" << json_escape(m.y_txt_sha256)
       << "\"},\n";
  } else {
    os << "    \"y_txt\": null,\n";
  }
  if (m.has_X) {
    os << "    \"X_txt\": {\"file\": \"X.txt\", \"sha256\": \"" << json_escape(m.X_txt_sha256)
       << "\"}\n";
  } else {
    os << "    \"X_txt\": null\n";
  }
  os << "  }\n";
  os << "}\n";
  os.flush();
  if (!os) throw std::runtime_error("flush failed for " + tmp_path.string());
  os.close();
  fs::rename(tmp_path, final_path);
  return m;
}

RunMetadata verify_run_metadata(const std::string& out_dir,
                                const std::string& expected_input_path,
                                const std::string& expected_source_pmp_path) {
  namespace fs = std::filesystem;
  const fs::path meta_path = fs::path(out_dir) / "sdp0_meta.json";
  std::ifstream is(meta_path, std::ios::binary);
  if (!is) throw std::runtime_error("cannot open " + meta_path.string());
  const std::string content((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());

  RunMetadata m;
  m.schema_version = 0;
  m.coordinate_convention.clear();
  bool has_pivot = false, has_nraw = false, has_nfree = false, has_out = false;

  MetaJsonReader r{content, 0};
  auto parse_artifact_obj = [&](std::string& file_out, std::string& sha_out) -> bool {
    if (r.peek() == 'n') {
      const std::string tok = r.read_raw_token();
      if (tok != "null") throw std::runtime_error("sdp0_meta.json: expected null or object");
      return false;
    }
    r.expect('{');
    if (r.peek() != '}') {
      for (;;) {
        const std::string k = r.read_string();
        r.expect(':');
        if (k == "file") {
          file_out = r.read_string();
        } else if (k == "sha256") {
          sha_out = r.read_string();
        } else {
          r.skip_value();
        }
        if (r.peek() == ',') {
          r.expect(',');
          continue;
        }
        break;
      }
    }
    r.expect('}');
    return true;
  };

  r.expect('{');
  if (r.peek() != '}') {
    for (;;) {
      const std::string k = r.read_string();
      r.expect(':');
      if (k == "schema_version") {
        m.schema_version = static_cast<int>(r.read_i64());
      } else if (k == "sdp0_version") {
        m.sdp0_version = r.read_string();
      } else if (k == "pivot_index") {
        m.pivot_index = static_cast<size_t>(r.read_u64());
        has_pivot = true;
      } else if (k == "num_vars_raw") {
        m.num_vars_raw = static_cast<size_t>(r.read_u64());
        has_nraw = true;
      } else if (k == "num_vars_free") {
        m.num_vars_free = static_cast<size_t>(r.read_u64());
        has_nfree = true;
      } else if (k == "coordinate_convention") {
        m.coordinate_convention = r.read_string();
      } else if (k == "solver_prec_bits") {
        m.solver_prec_bits = static_cast<long>(r.read_i64());
      } else if (k == "compressed") {
        m.compressed = r.read_bool();
      } else if (k == "compression_mode") {
        m.compression_mode = r.read_string();
      } else if (k == "blocks_total") {
        m.blocks_total = static_cast<size_t>(r.read_u64());
      } else if (k == "blocks_compressed") {
        m.blocks_compressed = static_cast<size_t>(r.read_u64());
      } else if (k == "compression_max_rel_res") {
        m.compression_max_rel_res = r.read_double();
      } else if (k == "input") {
        r.expect('{');
        if (r.peek() != '}') {
          for (;;) {
            const std::string ik = r.read_string();
            r.expect(':');
            if (ik == "path") {
              m.input_path = r.read_string();
            } else if (ik == "format") {
              m.input_format = r.read_string();
            } else if (ik == "size_bytes") {
              m.input_size_bytes = r.read_u64();
            } else if (ik == "sha256") {
              m.input_sha256 = r.read_string();
            } else if (ik == "source_pmp_sha256") {
              m.source_pmp_sha256 = r.read_string();
            } else if (ik == "problem_structure_hash") {
              m.problem_structure_hash = r.read_string();
            } else if (ik == "problem_content_sha256") {
              m.problem_content_sha256 = r.read_string();
            } else {
              r.skip_value();
            }
            if (r.peek() == ',') {
              r.expect(',');
              continue;
            }
            break;
          }
        }
        r.expect('}');
      } else if (k == "artifacts") {
        r.expect('{');
        if (r.peek() != '}') {
          for (;;) {
            const std::string ak = r.read_string();
            r.expect(':');
            std::string ftmp, stmp;
            if (ak == "out_txt") {
              has_out = parse_artifact_obj(ftmp, m.out_txt_sha256);
            } else if (ak == "y_txt") {
              m.has_y = parse_artifact_obj(ftmp, m.y_txt_sha256);
            } else if (ak == "X_txt") {
              m.has_X = parse_artifact_obj(ftmp, m.X_txt_sha256);
            } else {
              r.skip_value();
            }
            if (r.peek() == ',') {
              r.expect(',');
              continue;
            }
            break;
          }
        }
        r.expect('}');
      } else {
        r.skip_value();
      }
      if (r.peek() == ',') {
        r.expect(',');
        continue;
      }
      break;
    }
  }
  r.expect('}');

  if (m.schema_version != 1) {
    throw std::runtime_error("sdp0_meta.json: unsupported schema_version");
  }
  if (!has_pivot || !has_nraw || !has_nfree || !has_out) {
    throw std::runtime_error("sdp0_meta.json: missing required fields");
  }
  if (m.coordinate_convention != "eliminated_pivot_ascending_free") {
    throw std::runtime_error("sdp0_meta.json: unsupported coordinate_convention '" +
                             m.coordinate_convention + "'");
  }
  if (m.num_vars_raw != m.num_vars_free + 1 || m.pivot_index >= m.num_vars_raw) {
    throw std::runtime_error("sdp0_meta.json: inconsistent pivot_index / variable counts");
  }

  auto check_art = [&](const std::string& fname, const std::string& expected_sha) {
    if (expected_sha.size() != 64) {
      throw std::runtime_error("sdp0_meta.json: invalid sha256 for " + fname);
    }
    const fs::path p = fs::path(out_dir) / fname;
    const std::string actual = sha256_file_hex(p.string());
    if (actual != expected_sha) {
      throw std::runtime_error("sdp0_meta.json: sha256 mismatch for " + fname + " (expected " +
                               expected_sha + ", actual " + actual + ")");
    }
  };

  check_art("out.txt", m.out_txt_sha256);
  if (m.has_y) check_art("y.txt", m.y_txt_sha256);
  if (m.has_X) check_art("X.txt", m.X_txt_sha256);

  if (!m.source_pmp_sha256.empty() && !is_lower_hex64(m.source_pmp_sha256)) {
    throw std::runtime_error("sdp0_meta.json: malformed input.source_pmp_sha256");
  }
  if (!expected_input_path.empty()) {
    if (!is_lower_hex64(m.input_sha256)) {
      throw std::runtime_error("sdp0_meta.json: missing/invalid input.sha256 for input binding check");
    }
    const std::string actual_in = sha256_file_hex(expected_input_path);
    if (actual_in != m.input_sha256) {
      throw std::runtime_error("sdp0_meta.json: input sha256 mismatch for " + expected_input_path +
                               " (expected " + m.input_sha256 + ", actual " + actual_in + ")");
    }
  }
  if (!expected_source_pmp_path.empty()) {
    const std::string actual_pmp = sha256_file_hex(expected_source_pmp_path);
    const std::string& bound_sha =
        !m.source_pmp_sha256.empty() ? m.source_pmp_sha256
                                     : (m.input_format == "pmp.json" ? m.input_sha256 : std::string());
    if (!is_lower_hex64(bound_sha)) {
      throw std::runtime_error(
          "sdp0_meta.json: missing raw-PMP binding (source_pmp_sha256) for " +
          expected_source_pmp_path);
    }
    if (actual_pmp != bound_sha) {
      throw std::runtime_error("sdp0_meta.json: source_pmp_sha256 mismatch for " +
                               expected_source_pmp_path + " (expected " + bound_sha + ", actual " +
                               actual_pmp + ")");
    }
  }
  return m;
}

}  // namespace sdp0
