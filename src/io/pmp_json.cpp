#include "sdp0/io.hpp"
#include "sdp0/parallel.hpp"
#include "sdp0_binary_internal.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdp0 {
namespace {

// Lightweight streaming JSON pull-parser (zero DOM overhead, handles multi-GB pmp.json).
class JsonStream {
 public:
  explicit JsonStream(const std::string& path) : file_(std::fopen(path.c_str(), "rb")) {
    if (!file_) throw std::runtime_error("cannot open JSON file: " + path);
    buf_.resize(4 << 20);  // 4 MiB read buffer for high sequential throughput
  }
  ~JsonStream() {
    if (file_) std::fclose(file_);
  }

  void skip_ws() {
    while (true) {
      int c = peek();
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        get();
      } else {
        break;
      }
    }
  }

  int peek() {
    if (pos_ >= len_) refill();
    return pos_ < len_ ? static_cast<unsigned char>(buf_[pos_]) : EOF;
  }

  int get() {
    if (pos_ >= len_) refill();
    if (pos_ >= len_) return EOF;
    int c = static_cast<unsigned char>(buf_[pos_++]);
    if (c == '\n') ++line_;
    return c;
  }

  void expect(char expected) {
    skip_ws();
    int c = get();
    if (c != static_cast<unsigned char>(expected)) {
      throw std::runtime_error(
          "JSON parse error at line " + std::to_string(line_) + ": expected '" + expected +
          "', got '" + (c == EOF ? std::string("EOF") : std::string(1, static_cast<char>(c))) +
          "'");
    }
  }

  bool try_consume(char expected) {
    skip_ws();
    if (peek() == static_cast<unsigned char>(expected)) {
      get();
      return true;
    }
    return false;
  }

  std::string read_string() {
    expect('"');
    std::string out;
    while (true) {
      int c = get();
      if (c == EOF) throw std::runtime_error("JSON parse error: unterminated string");
      if (c == '"') break;
      if (c == '\\') {
        int esc = get();
        if (esc == EOF) throw std::runtime_error("JSON parse error: unterminated escape");
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(static_cast<char>(esc)); break;
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    return out;
  }

  std::string read_number_or_string() {
    skip_ws();
    if (peek() == '"') return read_string();
    std::string out;
    while (true) {
      int c = peek();
      if (c == EOF) break;
      if (std::isdigit(c) || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
        out.push_back(static_cast<char>(get()));
      } else {
        break;
      }
    }
    if (out.empty()) {
      throw std::runtime_error("JSON parse error at line " + std::to_string(line_) +
                               ": expected number or numeric string");
    }
    return out;
  }

  // Extract a complete raw JSON object `{ ... }` in chunked slices for worker-thread parsing.
  std::string read_raw_object() {
    skip_ws();
    expect('{');
    std::string out;
    out.push_back('{');
    int depth = 1;
    bool in_string = false;
    bool escape = false;
    while (depth > 0) {
      if (pos_ >= len_) {
        refill();
        if (pos_ >= len_) {
          throw std::runtime_error("JSON parse error: unterminated object");
        }
      }
      const size_t start = pos_;
      while (pos_ < len_ && depth > 0) {
        const char ch = buf_[pos_++];
        if (ch == '\n') ++line_;
        if (in_string) {
          if (escape) {
            escape = false;
          } else if (ch == '\\') {
            escape = true;
          } else if (ch == '"') {
            in_string = false;
          }
        } else {
          if (ch == '"') {
            in_string = true;
          } else if (ch == '{') {
            ++depth;
          } else if (ch == '}') {
            --depth;
          }
        }
      }
      out.append(buf_.data() + start, pos_ - start);
    }
    return out;
  }

  void skip_value() {
    skip_ws();
    int c = peek();
    if (c == '"') {
      (void)read_string();
    } else if (c == '{') {
      get();
      int depth = 1;
      bool in_string = false;
      bool escape = false;
      while (depth > 0) {
        if (pos_ >= len_) {
          refill();
          if (pos_ >= len_) throw std::runtime_error("JSON parse error: unterminated object");
        }
        while (pos_ < len_ && depth > 0) {
          const char ch = buf_[pos_++];
          if (ch == '\n') ++line_;
          if (in_string) {
            if (escape) {
              escape = false;
            } else if (ch == '\\') {
              escape = true;
            } else if (ch == '"') {
              in_string = false;
            }
          } else {
            if (ch == '"') {
              in_string = true;
            } else if (ch == '{') {
              ++depth;
            } else if (ch == '}') {
              --depth;
            }
          }
        }
      }
    } else if (c == '[') {
      get();
      int depth = 1;
      bool in_string = false;
      bool escape = false;
      while (depth > 0) {
        if (pos_ >= len_) {
          refill();
          if (pos_ >= len_) throw std::runtime_error("JSON parse error: unterminated array");
        }
        while (pos_ < len_ && depth > 0) {
          const char ch = buf_[pos_++];
          if (ch == '\n') ++line_;
          if (in_string) {
            if (escape) {
              escape = false;
            } else if (ch == '\\') {
              escape = true;
            } else if (ch == '"') {
              in_string = false;
            }
          } else {
            if (ch == '"') {
              in_string = true;
            } else if (ch == '[') {
              ++depth;
            } else if (ch == ']') {
              --depth;
            }
          }
        }
      }
    } else {
      while (true) {
        int ch = peek();
        if (ch == EOF || ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' ||
            ch == '\r' || ch == '\n') {
          break;
        }
        get();
      }
    }
  }

  size_t line() const { return line_; }

 private:
  void refill() {
    pos_ = 0;
    len_ = std::fread(buf_.data(), 1, buf_.size(), file_);
  }

  FILE* file_ = nullptr;
  std::vector<char> buf_;
  size_t pos_ = 0;
  size_t len_ = 0;
  size_t line_ = 1;
};

// In-memory JSON pull-parser for parallel worker threads parsing raw block strings.
class MemoryJsonStream {
 public:
  MemoryJsonStream(const char* data, size_t len, size_t start_line = 1)
      : data_(data), len_(len), line_(start_line) {}

  void skip_ws() {
    while (pos_ < len_) {
      const char c = data_[pos_];
      if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
        if (c == '\n') ++line_;
        ++pos_;
      } else {
        break;
      }
    }
  }

  int peek() const {
    return (pos_ < len_) ? static_cast<unsigned char>(data_[pos_]) : EOF;
  }

  int get() {
    if (pos_ >= len_) return EOF;
    const unsigned char c = static_cast<unsigned char>(data_[pos_++]);
    if (c == '\n') ++line_;
    return c;
  }

  void expect(char expected) {
    skip_ws();
    int c = get();
    if (c != static_cast<unsigned char>(expected)) {
      throw std::runtime_error(
          "JSON parse error at line " + std::to_string(line_) + ": expected '" + expected +
          "', got '" + (c == EOF ? std::string("EOF") : std::string(1, static_cast<char>(c))) +
          "'");
    }
  }

  bool try_consume(char expected) {
    skip_ws();
    if (peek() == static_cast<unsigned char>(expected)) {
      get();
      return true;
    }
    return false;
  }

  std::string read_string() {
    expect('"');
    const size_t start = pos_;
    while (pos_ < len_) {
      const char ch = data_[pos_];
      if (ch == '"') {
        std::string out(data_ + start, pos_ - start);
        ++pos_;
        return out;
      }
      if (ch == '\\') break;
      if (ch == '\n') ++line_;
      ++pos_;
    }
    std::string out(data_ + start, pos_ - start);
    while (true) {
      int c = get();
      if (c == EOF) throw std::runtime_error("JSON parse error: unterminated string");
      if (c == '"') break;
      if (c == '\\') {
        int esc = get();
        if (esc == EOF) throw std::runtime_error("JSON parse error: unterminated escape");
        switch (esc) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          default: out.push_back(static_cast<char>(esc)); break;
        }
      } else {
        out.push_back(static_cast<char>(c));
      }
    }
    return out;
  }

  std::string read_number_or_string() {
    skip_ws();
    if (peek() == '"') return read_string();
    const size_t start = pos_;
    while (pos_ < len_) {
      const unsigned char c = static_cast<unsigned char>(data_[pos_]);
      if (std::isdigit(c) || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') {
        ++pos_;
      } else {
        break;
      }
    }
    if (pos_ == start) {
      throw std::runtime_error("JSON parse error at line " + std::to_string(line_) +
                               ": expected number or numeric string");
    }
    return std::string(data_ + start, pos_ - start);
  }

  void skip_value() {
    skip_ws();
    int c = peek();
    if (c == '"') {
      (void)read_string();
    } else if (c == '{') {
      get();
      if (!try_consume('}')) {
        while (true) {
          (void)read_string();
          expect(':');
          skip_value();
          if (try_consume('}')) break;
          expect(',');
        }
      }
    } else if (c == '[') {
      get();
      if (!try_consume(']')) {
        while (true) {
          skip_value();
          if (try_consume(']')) break;
          expect(',');
        }
      }
    } else {
      while (true) {
        int ch = peek();
        if (ch == EOF || ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' ||
            ch == '\r' || ch == '\n') {
          break;
        }
        get();
      }
    }
  }

  size_t line() const { return line_; }

 private:
  const char* data_ = nullptr;
  size_t len_ = 0;
  size_t pos_ = 0;
  size_t line_ = 1;
};

template <class Stream>
BigVec parse_bigfloat_array(Stream& js, long prec_bits) {
  js.expect('[');
  std::vector<BigFloat> vals;
  if (!js.try_consume(']')) {
    while (true) {
      std::string s = js.read_number_or_string();
      BigFloat x(prec_bits);
      x.set_str(s);
      vals.push_back(std::move(x));
      if (js.try_consume(']')) break;
      js.expect(',');
    }
  }
  BigVec out;
  out.prec = prec_bits;
  out.data = std::move(vals);
  return out;
}

template <class Stream>
BigFloat parse_prefactor_constant(Stream& js, long prec_bits) {
  js.expect('{');
  BigFloat constant(prec_bits);
  constant.set_si(1);
  if (!js.try_consume('}')) {
    while (true) {
      std::string key = js.read_string();
      js.expect(':');
      if (key == "constant") {
        constant.set_str(js.read_number_or_string());
      } else if (key == "base") {
        BigFloat base(prec_bits);
        base.set_str(js.read_number_or_string());
        if (mpfr_cmp_si(base.raw(), 1) != 0) {
          throw std::runtime_error("SDP0 supports degree-0 blocks only (prefactor.base != 1)");
        }
      } else if (key == "poles") {
        js.expect('[');
        if (!js.try_consume(']')) {
          throw std::runtime_error("SDP0 supports degree-0 blocks only (prefactor.poles non-empty)");
        }
      } else {
        js.skip_value();
      }
      if (js.try_consume('}')) break;
      js.expect(',');
    }
  }
  if (constant.sgn() <= 0) {
    throw std::runtime_error("prefactor.constant must be strictly positive");
  }
  return constant;
}

long count_significant_digits(const std::string& s) {
  bool seen_nonzero = false;
  long count = 0;
  for (char ch : s) {
    if (ch == 'e' || ch == 'E') break;
    if (ch >= '1' && ch <= '9') {
      seen_nonzero = true;
      ++count;
    } else if (ch == '0' && seen_nonzero) {
      ++count;
    }
  }
  return count;
}

// Parse one block object directly into upper-triangular SDPB storage (halves peak per-block RAM).
template <class Stream>
PmpBlockRaw parse_block(Stream& js, size_t num_vars_raw, long prec_bits) {
  js.expect('{');
  BigFloat prefactor_const(prec_bits);
  prefactor_const.set_si(1);
  bool has_polys = false;
  size_t dim = 0;
  size_t nv = num_vars_raw;
  long max_nontrivial_digits = 0;
  std::vector<BigFloat> tri_entries;

  BigFloat c_tmp(prec_bits);
  if (!js.try_consume('}')) {
    while (true) {
      std::string key = js.read_string();
      js.expect(':');
      if (key == "prefactor") {
        prefactor_const = parse_prefactor_constant(js, prec_bits);
      } else if (key == "polynomials") {
        has_polys = true;
        js.expect('[');
        size_t r = 0;
        std::vector<std::vector<BigFloat>> row0_buf;
        if (!js.try_consume(']')) {
          while (true) {
            js.expect('[');
            size_t s = 0;
            if (!js.try_consume(']')) {
              while (true) {
                js.expect('[');
                if (r == 0) {
                  std::vector<BigFloat> coeffs;
                  if (nv > 0) coeffs.reserve(nv);
                  if (!js.try_consume(']')) {
                    while (true) {
                      js.expect('[');
                      BigFloat c(prec_bits);
                      if (!js.try_consume(']')) {
                        std::string tok = js.read_number_or_string();
                        const long sd = count_significant_digits(tok);
                        if (sd > 6 && sd > max_nontrivial_digits) max_nontrivial_digits = sd;
                        c.set_str(tok);
                        if (!js.try_consume(']')) {
                          throw std::runtime_error("SDP0 supports degree-0 polynomials only (line " +
                                                   std::to_string(js.line()) + ")");
                        }
                      }
                      coeffs.push_back(std::move(c));
                      if (js.try_consume(']')) break;
                      js.expect(',');
                    }
                  }
                  if (nv == 0) {
                    nv = coeffs.size();
                  } else if (coeffs.size() != nv) {
                    throw std::runtime_error("block entry variable count mismatch at line " +
                                             std::to_string(js.line()));
                  }
                  row0_buf.push_back(std::move(coeffs));
                } else {
                  if (s >= dim) {
                    throw std::runtime_error("non-rectangular polynomial matrix in block");
                  }
                  const bool is_upper = (r <= s);
                  const size_t p = is_upper ? (s * (s + 1) / 2 + r) : (r * (r + 1) / 2 + s);
                  const size_t base = p * nv;
                  size_t a = 0;
                  if (!js.try_consume(']')) {
                    while (true) {
                      js.expect('[');
                      c_tmp.set_zero();
                      if (!js.try_consume(']')) {
                        std::string tok = js.read_number_or_string();
                        const long sd = count_significant_digits(tok);
                        if (sd > 6 && sd > max_nontrivial_digits) max_nontrivial_digits = sd;
                        c_tmp.set_str(tok);
                        if (!js.try_consume(']')) {
                          throw std::runtime_error("SDP0 supports degree-0 polynomials only (line " +
                                                   std::to_string(js.line()) + ")");
                        }
                      }
                      if (a >= nv) {
                        throw std::runtime_error("block entry variable count mismatch at line " +
                                                 std::to_string(js.line()));
                      }
                      BigFloat& dst = tri_entries[base + a];
                      if (is_upper) {
                        mpfr_set(dst.raw(), c_tmp.raw(), MPFR_RNDN);
                      } else {
                        mpfr_add(dst.raw(), dst.raw(), c_tmp.raw(), MPFR_RNDN);
                        mpfr_mul_2si(dst.raw(), dst.raw(), -1, MPFR_RNDN);
                      }
                      ++a;
                      if (js.try_consume(']')) break;
                      js.expect(',');
                    }
                  }
                  if (a != nv) {
                    throw std::runtime_error("block entry variable count mismatch at line " +
                                             std::to_string(js.line()));
                  }
                }
                ++s;
                if (js.try_consume(']')) break;
                js.expect(',');
              }
            }
            if (r == 0) {
              dim = s;
              if (dim == 0 || nv == 0) {
                throw std::runtime_error("polynomial matrix must be non-empty and square");
              }
              const size_t p_size = sdpb_tri_size(dim);
              tri_entries.resize(p_size * nv, BigFloat(prec_bits));
              for (size_t col = 0; col < dim; ++col) {
                const size_t p = col * (col + 1) / 2;
                const size_t base = p * nv;
                for (size_t a = 0; a < nv; ++a) {
                  tri_entries[base + a] = std::move(row0_buf[col][a]);
                }
              }
              std::vector<std::vector<BigFloat>>().swap(row0_buf);
            } else if (s != dim) {
              throw std::runtime_error("non-rectangular polynomial matrix in block");
            }
            ++r;
            if (js.try_consume(']')) break;
            js.expect(',');
          }
        }
        if (r != dim || dim == 0) {
          throw std::runtime_error("polynomial matrix must be non-empty and square");
        }
      } else {
        js.skip_value();
      }
      if (js.try_consume('}')) break;
      js.expect(',');
    }
  }

  if (!has_polys) throw std::runtime_error("block missing 'polynomials' field");
  if (mpfr_cmp_si(prefactor_const.raw(), 1) != 0) {
    for (auto& v : tri_entries) {
      mpfr_mul(v.raw(), v.raw(), prefactor_const.raw(), MPFR_RNDN);
    }
  }

  PmpBlockRaw blk;
  blk.dim = dim;
  blk.inferred_digits = max_nontrivial_digits;
  blk.prefactor_const = std::move(prefactor_const);
  blk.entries = std::move(tri_entries);
  return blk;
}

struct TempFileCleanup {
  std::vector<std::filesystem::path> paths;
  bool active = true;
  ~TempFileCleanup() {
    if (!active) return;
    for (const auto& p : paths) {
      std::error_code ec;
      std::filesystem::remove(p, ec);
    }
  }
};

void stream_copy_file(const std::filesystem::path& src_path, std::ostream& dst) {
  std::ifstream is(src_path, std::ios::binary);
  if (!is) throw std::runtime_error("cannot open temporary file for assembly: " + src_path.string());
  std::vector<char> buf(4 << 20);
  while (is) {
    is.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = is.gcount();
    if (got > 0) {
      dst.write(buf.data(), got);
      if (!dst) throw std::runtime_error("sdp0 binary assembly write error");
    }
  }
  if (!is.eof()) throw std::runtime_error("sdp0 binary assembly read error: " + src_path.string());
}

}  // namespace

PmpInput read_pmp_json(const std::string& path, long prec_bits) {
  JsonStream js(path);
  PmpInput out;
  out.prec_bits = prec_bits;

  bool has_obj = false;
  bool has_norm = false;
  bool has_blocks = false;

  js.expect('{');
  if (!js.try_consume('}')) {
    while (true) {
      std::string key = js.read_string();
      js.expect(':');
      if (key == "objective") {
        out.objective = parse_bigfloat_array(js, prec_bits);
        out.num_vars_raw = out.objective.size();
        has_obj = true;
      } else if (key == "normalization") {
        out.normalization = parse_bigfloat_array(js, prec_bits);
        has_norm = true;
      } else if (key == "PositiveMatrixWithPrefactorArray") {
        has_blocks = true;
        js.expect('[');
        if (!js.try_consume(']')) {
          while (true) {
            out.blocks.push_back(parse_block(js, out.num_vars_raw, prec_bits));
            if (js.try_consume(']')) break;
            js.expect(',');
          }
        }
      } else {
        js.skip_value();
      }
      if (js.try_consume('}')) break;
      js.expect(',');
    }
  }

  if (!has_obj || !has_norm || !has_blocks) {
    throw std::runtime_error(
        "pmp.json missing required fields (objective, normalization, or PositiveMatrixWithPrefactorArray)");
  }
  if (out.num_vars_raw < 2) {
    throw std::runtime_error("pmp.json must have at least 2 variables (1 free + 1 normalization)");
  }
  if (out.normalization.size() != out.num_vars_raw) {
    throw std::runtime_error("pmp.json normalization length does not match objective length");
  }
  if (out.blocks.empty()) {
    throw std::runtime_error("pmp.json has no blocks");
  }
  for (const auto& blk : out.blocks) {
    if (blk.entries.size() != sdpb_tri_size(blk.dim) * out.num_vars_raw) {
      throw std::runtime_error("pmp.json block variable count mismatch");
    }
    if (blk.inferred_digits > out.inferred_digits) out.inferred_digits = blk.inferred_digits;
  }
  return out;
}

StreamConvertSummary convert_pmp_json_to_sdp0_streaming(const std::string& pmp_path,
                                                        const std::string& out_sdp0_path,
                                                        long prec_bits,
                                                        CompressionMode compress_mode,
                                                        int num_threads) {
  namespace fs = std::filesystem;
  const int nt = std::max(1, num_threads);

  BigVec objective, normalization;
  bool has_obj = false;
  bool has_norm = false;
  bool has_blocks = false;
  bool blocks_deferred = false;

  // Elimination parameters (initialized once both objective & normalization are known).
  size_t nv = 0;
  size_t N = 0;
  size_t pivot = 0;
  std::vector<size_t> free_idx;
  BigFloat inv_nk(prec_bits);
  BigVec ratio;
  bool trivial_norm = false;
  BigFloat obj_constant(prec_bits);
  BigVec b_vec;
  bool elim_ready = false;

  auto prepare_elimination = [&]() {
    if (elim_ready) return;
    nv = objective.size();
    if (nv < 2) {
      throw std::runtime_error("pmp.json must have at least 2 variables (1 free + 1 normalization)");
    }
    if (normalization.size() != nv) {
      throw std::runtime_error("pmp.json normalization length does not match objective length");
    }
    N = nv - 1;

    pivot = 0;
    BigFloat max_abs(prec_bits), cur_abs(prec_bits);
    max_abs.set_zero();
    for (size_t a = 0; a < nv; ++a) {
      mpfr_abs(cur_abs.raw(), normalization[a].raw(), MPFR_RNDN);
      if (mpfr_cmp(cur_abs.raw(), max_abs.raw()) > 0) {
        mpfr_set(max_abs.raw(), cur_abs.raw(), MPFR_RNDN);
        pivot = a;
      }
    }
    if (max_abs.is_zero()) {
      throw std::runtime_error("PMP normalization vector is identically zero");
    }

    free_idx.clear();
    free_idx.reserve(N);
    for (size_t a = 0; a < nv; ++a) {
      if (a != pivot) free_idx.push_back(a);
    }

    mpfr_ui_div(inv_nk.raw(), 1, normalization[pivot].raw(), MPFR_RNDN);
    ratio.resize(N, prec_bits);
    bool is_unit_pivot = true;
    for (size_t i = 0; i < N; ++i) {
      mpfr_mul(ratio[i].raw(), normalization[free_idx[i]].raw(), inv_nk.raw(), MPFR_RNDN);
      if (!ratio[i].is_zero()) is_unit_pivot = false;
    }
    trivial_norm = is_unit_pivot && (mpfr_cmp_si(inv_nk.raw(), 1) == 0);

    obj_constant.set_prec_zero(prec_bits);
    b_vec.resize(N, prec_bits);
    BigFloat tmp(prec_bits);
    mpfr_mul(obj_constant.raw(), objective[pivot].raw(), inv_nk.raw(), MPFR_RNDN);
    for (size_t i = 0; i < N; ++i) {
      if (trivial_norm) {
        mpfr_set(b_vec[i].raw(), objective[free_idx[i]].raw(), MPFR_RNDN);
      } else {
        mpfr_mul(tmp.raw(), objective[pivot].raw(), ratio[i].raw(), MPFR_RNDN);
        mpfr_sub(b_vec[i].raw(), objective[free_idx[i]].raw(), tmp.raw(), MPFR_RNDN);
      }
    }
    elim_ready = true;
  };

  const fs::path final_path(out_sdp0_path);
  if (final_path.has_parent_path()) fs::create_directories(final_path.parent_path());
  const fs::path lp_tmp_path(out_sdp0_path + ".lp_b.tmp");
  const fs::path psd_tmp_path(out_sdp0_path + ".psd.tmp");
  const fs::path out_tmp_path(out_sdp0_path + ".tmp");

  TempFileCleanup cleanup;
  cleanup.paths = {lp_tmp_path, psd_tmp_path, out_tmp_path};

  std::ofstream lp_os(lp_tmp_path, std::ios::binary | std::ios::trunc);
  if (!lp_os) {
    throw std::runtime_error("cannot open temp LP file: " + lp_tmp_path.string());
  }
  std::ofstream psd_os(psd_tmp_path, std::ios::binary | std::ios::trunc);
  if (!psd_os) {
    throw std::runtime_error("cannot open temp PSD file: " + psd_tmp_path.string());
  }

  std::vector<size_t> lp_orig_indices;
  std::vector<BigFloat> lp_prefactors;
  std::vector<BigFloat> lp_c_vals;
  StreamConvertSummary summary;

  mpz_t ztmp;
  mpz_init(ztmp);
  try {
    struct RawBlockItem {
      size_t orig_index = 0;
      size_t start_line = 1;
      std::string json;
    };

    struct ProcessedBlock {
      bool is_lp = false;
      size_t orig_index = 0;
      long inferred_digits = 0;
      // LP fields
      BigFloat lp_prefactor;
      BigFloat lp_c;
      PackedMatrix lp_b_row;
      // PSD fields
      PsdBlock psd_blk;
      int compress_status = 0;
      double compress_res = 0.0;
    };

    auto process_batch = [&](std::vector<RawBlockItem>& batch) {
      if (batch.empty()) return;
      const size_t B = batch.size();
      std::vector<ProcessedBlock> results(B);

      parallel_for_dynamic(B, nt, [&](int, size_t bi) {
        const auto& item = batch[bi];
        MemoryJsonStream mjs(item.json.data(), item.json.size(), item.start_line);
        PmpBlockRaw raw = parse_block(mjs, nv, prec_bits);
        if (raw.entries.size() != sdpb_tri_size(raw.dim) * nv) {
          throw std::runtime_error("pmp.json block variable count mismatch");
        }

        ProcessedBlock& out = results[bi];
        out.orig_index = item.orig_index;
        out.inferred_digits = raw.inferred_digits;

        BigFloat tmp(prec_bits), val_buf(prec_bits);
        if (raw.dim == 1) {
          out.is_lp = true;
          out.lp_prefactor.set_prec_zero(prec_bits);
          if (!raw.prefactor_const.is_zero()) {
            mpfr_set(out.lp_prefactor.raw(), raw.prefactor_const.raw(), MPFR_RNDN);
          } else {
            out.lp_prefactor.set_si(1);
          }
          out.lp_c.set_prec_zero(prec_bits);
          out.lp_b_row.resize(1, N, prec_bits);
          const BigFloat& m_k = raw.entries[pivot];
          if (trivial_norm) {
            mpfr_set(out.lp_c.raw(), m_k.raw(), MPFR_RNDN);
            for (size_t i = 0; i < N; ++i) {
              mpfr_neg(val_buf.raw(), raw.entries[free_idx[i]].raw(), MPFR_RNDN);
              out.lp_b_row.set_from_mpfr(0, i, val_buf.raw());
            }
          } else {
            mpfr_mul(out.lp_c.raw(), m_k.raw(), inv_nk.raw(), MPFR_RNDN);
            for (size_t i = 0; i < N; ++i) {
              mpfr_mul(tmp.raw(), m_k.raw(), ratio[i].raw(), MPFR_RNDN);
              mpfr_sub(val_buf.raw(), tmp.raw(), raw.entries[free_idx[i]].raw(), MPFR_RNDN);
              out.lp_b_row.set_from_mpfr(0, i, val_buf.raw());
            }
          }
        } else {
          out.is_lp = false;
          const size_t p_size = sdpb_tri_size(raw.dim);
          PsdBlock& pb = out.psd_blk;
          pb.orig_block_index = item.orig_index;
          pb.dim = raw.dim;
          pb.num_rows = p_size;
          pb.compressed_rows = p_size;
          pb.is_compressed = false;
          pb.inferred_digits = raw.inferred_digits;
          pb.prefactor_const.set_prec_zero(prec_bits);
          if (!raw.prefactor_const.is_zero()) {
            mpfr_set(pb.prefactor_const.raw(), raw.prefactor_const.raw(), MPFR_RNDN);
          } else {
            pb.prefactor_const.set_si(1);
          }
          pb.c.resize(p_size, prec_bits);
          pb.B_packed.resize(p_size, N, prec_bits);
          for (size_t p = 0; p < p_size; ++p) {
            const size_t base = p * nv;
            const BigFloat& m_k = raw.entries[base + pivot];
            if (trivial_norm) {
              mpfr_set(pb.c[p].raw(), m_k.raw(), MPFR_RNDN);
              for (size_t i = 0; i < N; ++i) {
                mpfr_neg(val_buf.raw(), raw.entries[base + free_idx[i]].raw(), MPFR_RNDN);
                pb.B_packed.set_from_mpfr(p, i, val_buf.raw());
              }
            } else {
              mpfr_mul(pb.c[p].raw(), m_k.raw(), inv_nk.raw(), MPFR_RNDN);
              for (size_t i = 0; i < N; ++i) {
                mpfr_mul(tmp.raw(), m_k.raw(), ratio[i].raw(), MPFR_RNDN);
                mpfr_sub(val_buf.raw(), tmp.raw(), raw.entries[base + free_idx[i]].raw(), MPFR_RNDN);
                pb.B_packed.set_from_mpfr(p, i, val_buf.raw());
              }
            }
          }
          if (compress_mode != CompressionMode::None && N > 0) {
            out.compress_status =
                compress_psd_block(pb, N, prec_bits, out.compress_res, compress_mode);
          }
        }
      });

      // Deterministic sequential commit in exact original block order.
      for (size_t bi = 0; bi < B; ++bi) {
        ProcessedBlock& res = results[bi];
        ++summary.total_blocks;
        if (res.inferred_digits > summary.inferred_digits) {
          summary.inferred_digits = res.inferred_digits;
        }
        if (res.is_lp) {
          ++summary.num_lp;
          summary.primal_dim += 1;
          summary.compressed_dim += 1;
          summary.total_mat_dim += 1;
          lp_orig_indices.push_back(res.orig_index);
          lp_prefactors.push_back(std::move(res.lp_prefactor));
          lp_c_vals.push_back(std::move(res.lp_c));
          if (res.lp_b_row.num_words() > 0) {
            lp_os.write(reinterpret_cast<const char*>(res.lp_b_row.raw_words()),
                        static_cast<std::streamsize>(res.lp_b_row.num_words() * sizeof(uint64_t)));
            if (!lp_os) throw std::runtime_error("streaming convert: temp LP write failed");
          }
        } else {
          ++summary.num_psd;
          summary.primal_dim += res.psd_blk.num_rows;
          summary.compressed_dim += res.psd_blk.compressed_rows;
          summary.total_mat_dim += res.psd_blk.dim;
          summary.compress_stats.blocks_total += 1;
          if (res.compress_status > 0) {
            summary.compress_stats.blocks_compressed += 1;
            if (res.compress_res > summary.compress_stats.max_rel_residual) {
              summary.compress_stats.max_rel_residual = res.compress_res;
            }
          } else if (res.compress_status < 0) {
            summary.compress_stats.blocks_fallback += 1;
          }
          io_detail::write_psd_block(psd_os, res.psd_blk, prec_bits, ztmp);
        }
      }
      batch.clear();
    };

    auto stream_blocks_array = [&](JsonStream& js) {
      constexpr size_t kMaxBatchBytes = 64ULL << 20;  // 64 MiB bounded JSON batch
      const size_t max_batch_items = static_cast<size_t>(std::max(64, nt * 8));
      std::vector<RawBlockItem> batch;
      batch.reserve(max_batch_items);
      size_t batch_bytes = 0;
      size_t block_idx = 0;

      js.expect('[');
      if (!js.try_consume(']')) {
        while (true) {
          js.skip_ws();
          RawBlockItem item;
          item.orig_index = block_idx++;
          item.start_line = js.line();
          item.json = js.read_raw_object();
          batch_bytes += item.json.size();
          batch.push_back(std::move(item));

          if (batch_bytes >= kMaxBatchBytes || batch.size() >= max_batch_items) {
            process_batch(batch);
            batch_bytes = 0;
          }
          if (js.try_consume(']')) break;
          js.expect(',');
        }
      }
      process_batch(batch);
    };

    // Pass 1: parse top-level JSON; stream blocks immediately if objective & normalization came first.
    {
      JsonStream js(pmp_path);
      js.expect('{');
      if (!js.try_consume('}')) {
        while (true) {
          std::string key = js.read_string();
          js.expect(':');
          if (key == "objective") {
            objective = parse_bigfloat_array(js, prec_bits);
            has_obj = true;
          } else if (key == "normalization") {
            normalization = parse_bigfloat_array(js, prec_bits);
            has_norm = true;
          } else if (key == "PositiveMatrixWithPrefactorArray") {
            has_blocks = true;
            if (has_obj && has_norm) {
              prepare_elimination();
              stream_blocks_array(js);
            } else {
              blocks_deferred = true;
              js.skip_value();
            }
          } else {
            js.skip_value();
          }
          if (js.try_consume('}')) break;
          js.expect(',');
        }
      }
    }

    if (!has_obj || !has_norm || !has_blocks) {
      throw std::runtime_error(
          "pmp.json missing required fields (objective, normalization, or PositiveMatrixWithPrefactorArray)");
    }
    prepare_elimination();

    // Pass 2 (only if PositiveMatrixWithPrefactorArray appeared before objective/normalization).
    if (blocks_deferred) {
      JsonStream js2(pmp_path);
      js2.expect('{');
      if (!js2.try_consume('}')) {
        while (true) {
          std::string key = js2.read_string();
          js2.expect(':');
          if (key == "PositiveMatrixWithPrefactorArray") {
            stream_blocks_array(js2);
          } else {
            js2.skip_value();
          }
          if (js2.try_consume('}')) break;
          js2.expect(',');
        }
      }
    }

    if (summary.total_blocks == 0) {
      throw std::runtime_error("pmp.json has no blocks");
    }

    lp_os.flush();
    psd_os.flush();
    if (!lp_os || !psd_os) throw std::runtime_error("streaming convert: temp file flush failed");
    lp_os.close();
    psd_os.close();

    summary.num_vars = N;
    summary.compress_stats.rows_before = summary.primal_dim;
    summary.compress_stats.rows_after = summary.compressed_dim;

    // Assemble final .sdp0 v2 file atomically (bit-for-bit identical to write_sdp0_binary).
    std::ofstream os(out_tmp_path, std::ios::binary | std::ios::trunc);
    if (!os) throw std::runtime_error("cannot open .sdp0 file for writing: " + out_tmp_path.string());

    os.write(io_detail::kProbMagic, 16);
    io_detail::write_pod(os, io_detail::kProbVersion);
    const int64_t pbits = prec_bits;
    const uint64_t nvars = N;
    const uint64_t piv = pivot;
    const uint64_t total_blk = summary.total_blocks;
    const uint64_t primal_dim = summary.primal_dim;
    const uint64_t comp_dim = summary.compressed_dim;
    const uint64_t total_mdim = summary.total_mat_dim;
    const int64_t inf_dig = summary.inferred_digits;
    const uint64_t num_lp = summary.num_lp;
    const uint64_t num_psd = summary.num_psd;

    io_detail::write_pod(os, pbits);
    io_detail::write_pod(os, nvars);
    io_detail::write_pod(os, piv);
    io_detail::write_pod(os, total_blk);
    io_detail::write_pod(os, primal_dim);
    io_detail::write_pod(os, comp_dim);
    io_detail::write_pod(os, total_mdim);
    io_detail::write_pod(os, inf_dig);
    io_detail::write_pod(os, num_lp);
    io_detail::write_pod(os, num_psd);

    io_detail::write_bf(os, obj_constant, ztmp);
    io_detail::write_vec(os, b_vec, ztmp);

    for (size_t k = 0; k < lp_orig_indices.size(); ++k) {
      const uint64_t idx = lp_orig_indices[k];
      io_detail::write_pod(os, idx);
    }
    BigVec lp_pref_vec;
    lp_pref_vec.prec = prec_bits;
    lp_pref_vec.data = std::move(lp_prefactors);
    io_detail::write_vec(os, lp_pref_vec, ztmp);

    BigVec lp_c_vec;
    lp_c_vec.prec = prec_bits;
    lp_c_vec.data = std::move(lp_c_vals);
    io_detail::write_vec(os, lp_c_vec, ztmp);

    // lp_B_packed header + streamed raw words from lp_tmp_path.
    const size_t limbs_per_entry = static_cast<size_t>((prec_bits + 63) / 64);
    const size_t stride_words = 1 + limbs_per_entry;
    const uint64_t lp_rows = num_lp;
    const uint64_t lp_cols = N;
    const int64_t lp_prec = prec_bits;
    const uint64_t lp_nw = static_cast<uint64_t>(num_lp) * N * stride_words;
    io_detail::write_pod(os, lp_rows);
    io_detail::write_pod(os, lp_cols);
    io_detail::write_pod(os, lp_prec);
    io_detail::write_pod(os, lp_nw);
    if (lp_nw > 0) stream_copy_file(lp_tmp_path, os);

    // Stream all serialized PSD blocks from psd_tmp_path.
    if (num_psd > 0) stream_copy_file(psd_tmp_path, os);

    os.flush();
    if (!os) throw std::runtime_error("sdp0 binary flush failed: " + out_tmp_path.string());
    os.close();

    fs::rename(out_tmp_path, final_path);
    cleanup.active = false;
    std::error_code ec;
    fs::remove(lp_tmp_path, ec);
    fs::remove(psd_tmp_path, ec);
  } catch (...) {
    mpz_clear(ztmp);
    throw;
  }
  mpz_clear(ztmp);
  return summary;
}

}  // namespace sdp0
