// sdp0-verify: independent Arb check of a degree-0 PMP solution (Level 1).
//
// Given the PMP (pmp.json, the input of SDPB's pmp2sdp and of SDP0) and a solver's y.txt, it forms
// z = (y with the normalization component restored), builds every block M_j(z) = sum_a z_a M_{j,a} in
// Arb interval arithmetic, and certifies a lower bound on lambda_min(M_j(z)) for each block. It also
// evaluates the objective b_raw . z and compares it with out.txt.
//
// What is rigorous: the decimal strings in pmp.json and y.txt are taken as exact data; every reported
// "certified" bound holds for that data (Arb ball arithmetic + Arb interval Cholesky). Nothing is
// trusted from the solver except the numbers it printed.
//
// The verifier reads the PMP JSON format and uses SDPB's documented conventions.
// It shares no code with the SDP0 solver.
//
// Level 2 (rigorous primal bound from X.txt) and strict bracket options are described in README.md.

#include <flint/arb.h>
#include <flint/arb_mat.h>
#include <flint/flint.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cerrno>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <mutex>
#include <optional>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

// ---------------------------------------------------------------- small Arb RAII helpers

struct Ball {
  arb_struct v;
  Ball() { arb_init(&v); }
  ~Ball() { arb_clear(&v); }
  Ball(const Ball& o) { arb_init(&v); arb_set(&v, &o.v); }
  Ball& operator=(const Ball& o) { arb_set(&v, &o.v); return *this; }
  arb_ptr get() { return &v; }
  arb_srcptr get() const { return &v; }
};

struct Mat {
  arb_mat_t m;
  Mat(slong r, slong c) { arb_mat_init(m, r, c); }
  ~Mat() { arb_mat_clear(m); }
  Mat(const Mat&) = delete;
  Mat& operator=(const Mat&) = delete;
};

[[noreturn]] void fail(const std::string& msg) { throw std::runtime_error(msg); }

void parse_decimal(arb_ptr x, const std::string& s, slong prec, const char* what) {
  if (s.empty() || arb_set_str(x, s.c_str(), prec) != 0) fail(std::string("cannot parse ") + what + " number: '" + s + "'");
}

double to_double(arb_srcptr x) { return arf_get_d(arb_midref(x), ARF_RND_NEAR); }

// Upper bound of |x| as a double (rounded up), for reporting only.
double abs_ub(arb_srcptr x) {
  arf_t u;
  arf_init(u);
  arb_get_abs_ubound_arf(u, x, 53);
  double d = arf_get_d(u, ARF_RND_UP);
  arf_clear(u);
  return d;
}

// ---------------------------------------------------------------- SHA-256 (FIPS 180-4), own implementation
//
// Used only to bind sdp0_meta.json to the files actually verified. Written here (not shared with the
// solver) so that the checker stays independent; tested against the FIPS "abc" vector (--self-test).

class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                   0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::memcpy(h_, h0, sizeof h_);
    len_ = 0;
    nbuf_ = 0;
  }
  void update(const unsigned char* p, size_t n) {
    len_ += n;
    while (n > 0) {
      const size_t k = std::min(n, size_t(64) - nbuf_);
      std::memcpy(buf_ + nbuf_, p, k);
      nbuf_ += k;
      p += k;
      n -= k;
      if (nbuf_ == 64) { block(buf_); nbuf_ = 0; }
    }
  }
  std::string hex() {
    const uint64_t bits = len_ * 8;
    const unsigned char pad = 0x80, zero = 0;
    update(&pad, 1);
    while (nbuf_ != 56) update(&zero, 1);
    unsigned char lb[8];
    for (int i = 0; i < 8; ++i) lb[i] = static_cast<unsigned char>(bits >> (56 - 8 * i));
    update(lb, 8);
    char out[65];
    for (int i = 0; i < 8; ++i) std::snprintf(out + 8 * i, 9, "%08x", h_[i]);
    return std::string(out, 64);
  }

 private:
  static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void block(const unsigned char* p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i];
      const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
      h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
  }
  uint32_t h_[8];
  uint64_t len_;
  unsigned char buf_[64];
  size_t nbuf_;
};

std::string sha256_file(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) fail("cannot open " + path + " for hashing: " + std::strerror(errno));
  Sha256 h;
  std::vector<unsigned char> buf(1 << 20);
  size_t n;
  while ((n = std::fread(buf.data(), 1, buf.size(), f)) > 0) h.update(buf.data(), n);
  const bool err = std::ferror(f) != 0;
  std::fclose(f);
  if (err) fail("read error while hashing " + path);
  return h.hex();
}

// ---------------------------------------------------------------- wall timers and machine-readable status

double now_sec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Timing {
  double read = 0, hash = 0, l1 = 0, l2_gram_build = 0, l2_gram_solve = 0, l2_psd_check = 0;
};

// Everything --status-json reports. Filled as the run proceeds; written once at exit (also on errors).
struct RunStatus {
  std::string error;
  long pivot = -1;
  std::string pivot_source;          // meta | cli | legacy
  std::string meta_path;
  bool meta_bound = false;           // out/y/X hashes in sdp0_meta.json match the files verified
  std::string pmp_binding = "none";  // verified (input or source PMP hash matches --pmp) | not_bound | none
  bool l1_exact = false, l1_tolerance_only = false, obj_mismatch = false;
  bool l2_ran = false, l2_certified = false, l2_fast_path = false;
  bool bracket = false;
  std::string lo, hi, width_ub, max_width;
  bool width_ok = true;
  Timing t;
};
RunStatus g_status;

std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') { o += '\\'; o += c; }
    else if (static_cast<unsigned char>(c) < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
    else o += c;
  }
  return o + "\"";
}

// Returns false if the requested report could not be published (the caller then fails the run).
bool write_status_json(const std::string& path, int rc) {
  if (path.empty()) return true;
  const RunStatus& s = g_status;
  const std::string tmp = path + ".tmp";
  std::FILE* f = std::fopen(tmp.c_str(), "w");
  if (!f) { std::fprintf(stderr, "sdp0-verify: error: cannot write %s: %s\n", tmp.c_str(), std::strerror(errno)); return false; }
  auto b = [](bool v) { return v ? "true" : "false"; };
  std::fprintf(f, "{\n  \"schema_version\": 1,\n  \"exit_code\": %d,\n  \"error\": %s,\n", rc, json_str(s.error).c_str());
  std::fprintf(f, "  \"pivot\": {\"index\": %ld, \"source\": %s},\n", s.pivot, json_str(s.pivot_source).c_str());
  std::fprintf(f, "  \"meta\": {\"path\": %s, \"artifacts_bound\": %s, \"pmp_binding\": %s},\n", json_str(s.meta_path).c_str(),
               b(s.meta_bound), json_str(s.pmp_binding).c_str());
  std::fprintf(f, "  \"level1\": {\"exact_dual_feasible\": %s, \"tolerance_pass_only\": %s, \"objective_mismatch\": %s},\n",
               b(s.l1_exact), b(s.l1_tolerance_only), b(s.obj_mismatch));
  std::fprintf(f, "  \"level2\": {\"ran\": %s, \"certified\": %s, \"exact_identity_fast_path\": %s},\n", b(s.l2_ran),
               b(s.l2_certified), b(s.l2_fast_path));
  std::fprintf(f, "  \"bracket\": {\"rigorous\": %s, \"lower\": %s, \"upper\": %s, \"width_upper_bound\": %s, "
               "\"max_width\": %s, \"width_ok\": %s},\n", b(s.bracket), json_str(s.lo).c_str(), json_str(s.hi).c_str(),
               json_str(s.width_ub).c_str(), json_str(s.max_width).c_str(), b(s.width_ok));
  std::fprintf(f, "  \"timing_sec\": {\"read\": %.3f, \"hash\": %.3f, \"l1\": %.3f, \"l2_gram_build\": %.3f, "
               "\"l2_gram_solve\": %.3f, \"l2_psd_check\": %.3f}\n}\n", s.t.read, s.t.hash, s.t.l1, s.t.l2_gram_build,
               s.t.l2_gram_solve, s.t.l2_psd_check);
  const bool wrote = !std::ferror(f);
  if (std::fclose(f) != 0 || !wrote || std::rename(tmp.c_str(), path.c_str()) != 0) {
    std::fprintf(stderr, "sdp0-verify: error: cannot publish status report %s: %s\n", path.c_str(), std::strerror(errno));
    std::remove(tmp.c_str());
    return false;
  }
  return true;
}

// ---------------------------------------------------------------- minimal streaming JSON reader

// Reads from a FILE* or from an in-memory string. Optionally copies every consumed char to `cap`.
class Src {
 public:
  explicit Src(FILE* f) : f_(f) {}
  explicit Src(const std::string& s) : p_(s.data()), end_(s.data() + s.size()) {}
  int peek() {
    if (ahead_ == kNone) ahead_ = raw();
    return ahead_;
  }
  int get() {
    int c = peek();
    ahead_ = kNone;
    if (c != EOF) {
      ++pos_;
      if (cap_) cap_->push_back(static_cast<char>(c));
    }
    return c;
  }
  void capture(std::string* s) { cap_ = s; }
  long long pos() const { return pos_; }

 private:
  static constexpr int kNone = -2;
  int raw() {
    if (f_) return getc_unlocked(f_);
    return p_ < end_ ? static_cast<unsigned char>(*p_++) : EOF;
  }
  FILE* f_ = nullptr;
  const char* p_ = nullptr;
  const char* end_ = nullptr;
  int ahead_ = kNone;
  long long pos_ = 0;
  std::string* cap_ = nullptr;
};

void skip_ws(Src& s) {
  for (int c = s.peek(); c == ' ' || c == '\n' || c == '\r' || c == '\t'; c = s.peek()) s.get();
}

[[noreturn]] void json_fail(Src& s, const std::string& msg) {
  fail("JSON: " + msg + " at byte " + std::to_string(s.pos()));
}

void expect(Src& s, char c) {
  skip_ws(s);
  int g = s.get();
  if (g != c) json_fail(s, std::string("expected '") + c + "', got " + (g == EOF ? std::string("EOF") : std::string(1, static_cast<char>(g))));
}

// Next significant char after whitespace (not consumed).
int next(Src& s) {
  skip_ws(s);
  return s.peek();
}

void parse_string(Src& s, std::string* out) {
  expect(s, '"');
  for (;;) {
    int c = s.get();
    if (c == EOF) json_fail(s, "unterminated string");
    if (c == '"') return;
    if (c == '\\') {
      int e = s.get();
      char r;
      switch (e) {
        case '"': r = '"'; break;
        case '\\': r = '\\'; break;
        case '/': r = '/'; break;
        case 'b': r = '\b'; break;
        case 'f': r = '\f'; break;
        case 'n': r = '\n'; break;
        case 'r': r = '\r'; break;
        case 't': r = '\t'; break;
        default: json_fail(s, "unsupported string escape");
      }
      if (out) out->push_back(r);
    } else if (out) {
      out->push_back(static_cast<char>(c));
    }
  }
}

bool is_token_char(int c) { return c != EOF && std::strchr(",]}: \t\r\n\"[{", c) == nullptr; }

// A number given either as a JSON string ("1.5e-3") or as a bare JSON number (1.5e-3).
std::string parse_scalar(Src& s) {
  std::string out;
  if (next(s) == '"') {
    parse_string(s, &out);
  } else {
    while (is_token_char(s.peek())) out.push_back(static_cast<char>(s.get()));
    if (out.empty()) json_fail(s, "expected a number");
  }
  return out;
}

void skip_value(Src& s) {
  int c = next(s);
  if (c == '{') {
    s.get();
    if (next(s) == '}') { s.get(); return; }
    for (;;) {
      parse_string(s, nullptr);
      expect(s, ':');
      skip_value(s);
      skip_ws(s);
      int d = s.get();
      if (d == '}') return;
      if (d != ',') json_fail(s, "expected ',' or '}'");
    }
  } else if (c == '[') {
    s.get();
    if (next(s) == ']') { s.get(); return; }
    for (;;) {
      skip_value(s);
      skip_ws(s);
      int d = s.get();
      if (d == ']') return;
      if (d != ',') json_fail(s, "expected ',' or ']'");
    }
  } else if (c == '"') {
    parse_string(s, nullptr);
  } else {
    if (!is_token_char(c)) json_fail(s, "unexpected character");
    while (is_token_char(s.peek())) s.get();
  }
}

// Iterates over the elements of a JSON array, calling f(src) positioned at each element.
template <class F>
void for_each_element(Src& s, F&& f) {
  expect(s, '[');
  if (next(s) == ']') { s.get(); return; }
  for (;;) {
    f(s);
    skip_ws(s);
    int d = s.get();
    if (d == ']') return;
    if (d != ',') json_fail(s, "expected ',' or ']' in array");
  }
}

// Iterates over the members of a JSON object, calling f(key, src) positioned at each value.
template <class F>
void for_each_member(Src& s, F&& f) {
  expect(s, '{');
  if (next(s) == '}') { s.get(); return; }
  for (;;) {
    std::string key;
    parse_string(s, &key);
    expect(s, ':');
    f(key, s);
    skip_ws(s);
    int d = s.get();
    if (d == '}') return;
    if (d != ',') json_fail(s, "expected ',' or '}' in object");
  }
}

std::vector<std::string> parse_scalar_array(Src& s) {
  std::vector<std::string> v;
  for_each_element(s, [&](Src& e) { v.push_back(parse_scalar(e)); });
  return v;
}

// ---------------------------------------------------------------- problem data

struct Options {
  std::string pmp, y, out, report, X;
  bool symmetrize_pmp = false;  // average M_rc and M_cr instead of rejecting asymmetric PMP blocks
  std::string l2_method = "gram";  // gram (default) | subset (experimental)
  slong prec = 1024;
  double tol = 1e-10;
  double objtol = 1e-25;  // relative |b.z - dualObjective| allowed (dualObjective is printed to many digits)
  int threads = 0;
  int worst = 10;
  // Certificate checking options.
  std::string meta;             // sdp0_meta.json (auto-detected next to --out when present and --pivot is absent)
  bool no_meta = false;         // disable auto-detection
  long pivot = -1;              // explicit eliminated index (legacy SDPB outputs)
  bool require_bracket = false; // exit 1 unless both endpoints are rigorous
  std::string max_width;        // decimal; implies require_bracket
  std::string status_json;
};

// ---------------------------------------------------------------- sdp0_meta.json (schema 1)

struct Meta {
  long schema_version = -1, pivot_index = -1, num_vars_raw = -1, num_vars_free = -1;
  std::string convention, input_format, input_sha256, source_pmp_sha256;
  std::string out_sha, y_sha, X_sha;
  bool has_y = false, has_X = false, has_out = false;
};

Meta read_meta(const std::string& path) {
  std::ifstream fin(path);
  if (!fin) fail("cannot read " + path);
  std::stringstream ss;
  ss << fin.rdbuf();
  const std::string text = ss.str();
  Src s(text);
  Meta m;
  auto as_long = [&](const std::string& v, const char* what) {
    char* end = nullptr;
    errno = 0;
    const long x = std::strtol(v.c_str(), &end, 10);
    if (v.empty() || *end != '\0' || errno) fail(path + ": " + what + " is not an integer: '" + v + "'");
    return x;
  };
  auto artifact = [&](Src& v, std::string* sha) -> bool {
    if (next(v) == 'n') {
      const std::string tok = parse_scalar(v);
      if (tok != "null") fail(path + ": artifact must be an object or null");
      return false;
    }
    for_each_member(v, [&](const std::string& k, Src& w) {
      if (k == "sha256") parse_string(w, sha);
      else skip_value(w);
    });
    return true;
  };
  for_each_member(s, [&](const std::string& key, Src& v) {
    if (key == "schema_version") m.schema_version = as_long(parse_scalar(v), "schema_version");
    else if (key == "pivot_index") m.pivot_index = as_long(parse_scalar(v), "pivot_index");
    else if (key == "num_vars_raw") m.num_vars_raw = as_long(parse_scalar(v), "num_vars_raw");
    else if (key == "num_vars_free") m.num_vars_free = as_long(parse_scalar(v), "num_vars_free");
    else if (key == "coordinate_convention") parse_string(v, &m.convention);
    else if (key == "input")
      for_each_member(v, [&](const std::string& k, Src& w) {
        if (k == "format") parse_string(w, &m.input_format);
        else if (k == "sha256") parse_string(w, &m.input_sha256);
        else if (k == "source_pmp_sha256") parse_string(w, &m.source_pmp_sha256);
        else skip_value(w);
      });
    else if (key == "artifacts")
      for_each_member(v, [&](const std::string& k, Src& w) {
        if (k == "out_txt") m.has_out = artifact(w, &m.out_sha);
        else if (k == "y_txt") m.has_y = artifact(w, &m.y_sha);
        else if (k == "X_txt") m.has_X = artifact(w, &m.X_sha);
        else skip_value(w);
      });
    else skip_value(v);
  });
  return m;
}

// Checks sdp0_meta.json against the files being verified (before any of its contents is used).
// Returns the pivot it prescribes. Fails (exit 2) on any inconsistency.
long bind_meta(const Options& o, long nz) {
  const double t0 = now_sec();
  const Meta m = read_meta(o.meta);
  auto bad = [&](const std::string& why) { fail("sdp0_meta.json binding failed (" + o.meta + "): " + why); };
  if (m.schema_version != 1) bad("schema_version is " + std::to_string(m.schema_version) + ", expected 1");
  if (m.convention != "eliminated_pivot_ascending_free") bad("unknown coordinate_convention '" + m.convention + "'");
  if (m.num_vars_raw != nz) bad("num_vars_raw = " + std::to_string(m.num_vars_raw) + ", pmp.json has " + std::to_string(nz));
  if (m.num_vars_free != nz - 1) bad("num_vars_free = " + std::to_string(m.num_vars_free) + ", expected " + std::to_string(nz - 1));
  if (m.pivot_index < 0 || m.pivot_index >= nz) bad("pivot_index " + std::to_string(m.pivot_index) + " out of range");
  auto check = [&](const char* what, bool present, const std::string& want, const std::string& file) {
    if (file.empty()) return;
    if (!present) bad(std::string(what) + " is verified but sdp0_meta.json records no hash for it");
    if (want.size() != 64) bad(std::string("invalid sha256 for ") + what);
    const std::string got = sha256_file(file);
    if (got != want) bad(std::string(what) + " sha256 mismatch: meta " + want + ", file " + got);
  };
  check("out.txt", m.has_out, m.out_sha, o.out);
  check("y.txt", m.has_y, m.y_sha, o.y);
  check("X.txt", m.has_X, m.X_sha, o.X);
  g_status.meta_bound = true;
  // Raw-PMP provenance: either the solver read this very pmp.json, or its binary input records the PMP
  // it was converted from. Otherwise the certificate is still valid for --pmp, but the link between
  // the solver's input and --pmp is not proved, and this is reported.
  // A digest that is present must be well formed; a direct-PMP solve must record one.
  auto is_hex64 = [](const std::string& h) {
    return h.size() == 64 && std::all_of(h.begin(), h.end(), [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
  };
  if (m.input_format == "pmp.json" && !is_hex64(m.input_sha256))
    bad("input.format is pmp.json but input.sha256 is missing or not 64 lowercase hex: '" + m.input_sha256 + "'");
  if (!m.source_pmp_sha256.empty() && !is_hex64(m.source_pmp_sha256))
    bad("input.source_pmp_sha256 is not 64 lowercase hex: '" + m.source_pmp_sha256 + "'");
  const bool want_input = m.input_format == "pmp.json";
  const bool want_source = !m.source_pmp_sha256.empty();
  if (want_input || want_source) {
    const std::string got = sha256_file(o.pmp);
    if (want_input && got != m.input_sha256) bad("solver input was pmp.json " + m.input_sha256 + ", --pmp is " + got);
    if (want_source && got != m.source_pmp_sha256) bad("source_pmp_sha256 " + m.source_pmp_sha256 + ", --pmp is " + got);
    g_status.pmp_binding = "verified";
  } else {
    g_status.pmp_binding = "not_bound";
  }
  g_status.t.hash += now_sec() - t0;
  std::fprintf(stderr, "note: sdp0_meta.json bound (out/y%s hashes match); pivot_index %ld; raw-PMP binding: %s\n",
               o.X.empty() ? "" : "/X", m.pivot_index, g_status.pmp_binding.c_str());
  return m.pivot_index;
}

struct Shared {
  slong prec;
  long nz = 0;                 // N + 1
  std::vector<Ball> z;         // full z, size N + 1
};

enum class Status { PD, PSD_TAU, ZERO, UNCERTIFIED };

struct BlockResult {
  long index = -1;
  long m = 0;
  long scale_exp = 0;          // block scaled by 2^-scale_exp so that every entry's sum_a |z_a coef_a| <= 1
  Status status = Status::UNCERTIFIED;
  double viol_ub = 0;          // certified: lambda_min(M / 2^scale_exp) >= -viol_ub
  bool exact_lambda = false;   // m <= 2: lambda_min enclosure computed in closed form
  double lambda_rel = 0;       // midpoint of lambda_min(M / 2^scale_exp) when exact_lambda
  bool definitely_violated = false;  // certified lambda_min < -tol (only known for m <= 2)
  long asym = 0;               // number of (r, c) pairs with M_rc and M_cr not overlapping
  std::string error;
};

// Builds M = sum_a z_a coef_a for one block from its raw JSON text, then certifies it.
BlockResult check_block(long index, const std::string& text, const Shared& sh, double tol, bool symmetrize) {
  BlockResult R;
  R.index = index;
  const slong prec = sh.prec;
  std::vector<std::vector<Ball>> entries;  // row-major, rows of entries
  std::vector<std::vector<Ball>> sizes;    // sum_a |z_a coef_a| per entry: the scale of the cancellation
  Ball coef, acc, absacc, term;
  try {
    Src s(text);
    for_each_member(s, [&](const std::string& key, Src& v) {
      if (key == "polynomials") {
        for_each_element(v, [&](Src& row) {
          entries.emplace_back();
          sizes.emplace_back();
          for_each_element(row, [&](Src& entry) {
            arb_zero(acc.get());
            arb_zero(absacc.get());
            long a = 0;
            for_each_element(entry, [&](Src& poly) {
              if (a >= sh.nz) fail("block entry has more components than the objective");
              long deg = 0;
              for_each_element(poly, [&](Src& c) {
                std::string str = parse_scalar(c);
                if (deg == 0) {
                  parse_decimal(coef.get(), str, prec, "coefficient");
                  arb_mul(term.get(), coef.get(), sh.z[a].get(), prec);
                  arb_add(acc.get(), acc.get(), term.get(), prec);
                  arb_abs(term.get(), term.get());
                  arb_add(absacc.get(), absacc.get(), term.get(), prec);
                } else {
                  parse_decimal(coef.get(), str, prec, "coefficient");
                  if (!arb_is_zero(coef.get())) fail("polynomial of degree > 0 (only degree-0 PMPs are supported)");
                }
                ++deg;
              });
              if (deg == 0) fail("empty polynomial");
              ++a;
            });
            if (a != sh.nz) fail("block entry has " + std::to_string(a) + " components, expected " + std::to_string(sh.nz));
            entries.back().push_back(acc);
            sizes.back().push_back(absacc);
          });
        });
      } else if (key == "prefactor") {
        for_each_member(v, [&](const std::string& k2, Src& w) {
          if (k2 == "base") {
            Ball bs;
            parse_decimal(bs.get(), parse_scalar(w), prec, "prefactor base");
            if (!arb_is_one(bs.get())) fail("prefactor.base must be 1 for degree-0 verification");
          } else if (k2 == "poles") {
            for_each_element(w, [&](Src&) { fail("prefactor.poles must be empty for degree-0 verification"); });
          } else if (k2 == "constant") {
            Ball c;
            parse_decimal(c.get(), parse_scalar(w), prec, "prefactor constant");
            if (!arb_is_positive(c.get())) fail("prefactor.constant must be strictly positive");
          } else {
            skip_value(w);
          }
        });
      } else {
        skip_value(v);
      }
    });
    const long m = static_cast<long>(entries.size());
    if (m == 0) fail("block without polynomials");
    for (const auto& row : entries)
      if (static_cast<long>(row.size()) != m) fail("block is not square");
    R.m = m;

    // Symmetric input required; with --symmetrize-pmp, use the symmetric part (as the SDP0 parser does).
    Mat M(m, m);
    for (long r = 0; r < m; ++r)
      for (long c = r; c < m; ++c) {
        if (c > r && !arb_overlaps(entries[r][c].get(), entries[c][r].get())) {
          ++R.asym;
          if (!symmetrize)
            fail("block is not symmetric: entry (" + std::to_string(r) + "," + std::to_string(c) +
                 ") differs from its transpose (use --symmetrize-pmp to average the triangles)");
        }
        arb_ptr entry = arb_mat_entry(M.m, r, c);
        arb_set(entry, entries[r][c].get());
        if (c > r) {
          arb_add(entry, entry, entries[c][r].get(), prec);
          arb_mul_2exp_si(entry, entry, -1);
          arb_set(arb_mat_entry(M.m, c, r), entry);
        }
      }

    // Scale by an exact power of 2 so that the largest *term size* sum_a |z_a coef_a| of any entry is
    // <= 1. Measuring violations against the size of the cancelling terms (not against the result)
    // makes a nearly cancelled active LP row show as a small violation, as it should.
    slong e = LONG_MIN;
    {
      arf_t u;
      arf_init(u);
      for (long r = 0; r < m; ++r)
        for (long c = 0; c < m; ++c) {
          arb_srcptr x = sizes[r][c].get();
          if (arb_is_zero(x)) continue;
          arb_get_abs_ubound_arf(u, x, 64);  // |x| <= u < 2^ue
          if (!arf_is_zero(u)) e = std::max(e, arf_abs_bound_lt_2exp_si(u));
        }
      arf_clear(u);
    }
    if (e == LONG_MIN) {  // every entry exactly zero: PSD
      R.status = Status::ZERO;
      return R;
    }
    R.scale_exp = e;
    arb_mat_scalar_mul_2exp_si(M.m, M.m, -e);

    // m <= 2: closed-form lambda_min enclosure.
    if (m <= 2) {
      Ball lam;
      if (m == 1) {
        arb_set(lam.get(), arb_mat_entry(M.m, 0, 0));
      } else {
        Ball h, d, b2, rad;
        arb_add(h.get(), arb_mat_entry(M.m, 0, 0), arb_mat_entry(M.m, 1, 1), prec);
        arb_mul_2exp_si(h.get(), h.get(), -1);
        arb_sub(d.get(), arb_mat_entry(M.m, 0, 0), arb_mat_entry(M.m, 1, 1), prec);
        arb_mul_2exp_si(d.get(), d.get(), -1);
        arb_sqr(d.get(), d.get(), prec);
        arb_sqr(b2.get(), arb_mat_entry(M.m, 0, 1), prec);
        arb_add(rad.get(), d.get(), b2.get(), prec);
        arb_sqrtpos(rad.get(), rad.get(), prec);
        arb_sub(lam.get(), h.get(), rad.get(), prec);
      }
      R.exact_lambda = true;
      R.lambda_rel = to_double(lam.get());
      if (arb_is_positive(lam.get())) {
        R.status = Status::PD;
        R.viol_ub = 0;
      } else {
        // viol_ub = upper bound of max(0, -lambda)
        Ball neg;
        arb_neg(neg.get(), lam.get());
        arf_t u;
        arf_init(u);
        arb_get_ubound_arf(u, neg.get(), 53);
        double ub = arf_get_d(u, ARF_RND_UP);
        arf_clear(u);
        R.viol_ub = std::max(0.0, ub);
        R.status = Status::PSD_TAU;
        Ball t;
        arb_set_d(t.get(), tol);
        arb_neg(t.get(), t.get());
        if (arb_lt(lam.get(), t.get())) R.definitely_violated = true;
      }
      return R;
    }

    // m >= 3: certify M + tau I > 0 by interval Cholesky; find the smallest tau = 2^-k that works.
    Mat L(m, m), A(m, m);
    auto certify = [&](slong k, bool zero) {
      arb_mat_set(A.m, M.m);
      if (!zero) {
        Ball t;
        arb_one(t.get());
        arb_mul_2exp_si(t.get(), t.get(), -k);
        for (long i = 0; i < m; ++i) arb_add(arb_mat_entry(A.m, i, i), arb_mat_entry(A.m, i, i), t.get(), prec);
      }
      return arb_mat_cho(L.m, A.m, prec) != 0;
    };
    if (certify(0, true)) {
      R.status = Status::PD;
      R.viol_ub = 0;
      return R;
    }
    // tau = 2^-k; kmax stays within double range for reporting (2^-1000 ~ 1e-301).
    const slong kmax = std::min<slong>(prec - 32, 1000), kmin = -64;
    if (certify(kmax, false)) {
      R.status = Status::PSD_TAU;
      R.viol_ub = std::ldexp(1.0, static_cast<int>(-kmax));
      return R;
    }
    if (!certify(kmin, false)) {
      R.status = Status::UNCERTIFIED;
      R.viol_ub = INFINITY;
      return R;
    }
    slong lo = kmin, hi = kmax;  // certify(lo) true, certify(hi) false
    while (hi - lo > 1) {
      slong mid = lo + (hi - lo) / 2;
      if (certify(mid, false)) lo = mid; else hi = mid;
    }
    R.status = Status::PSD_TAU;
    R.viol_ub = std::ldexp(1.0, static_cast<int>(-lo));
    return R;
  } catch (const std::exception& ex) {
    R.error = ex.what();
    return R;
  }
}

// ---------------------------------------------------------------- driver

std::vector<std::string> read_y(const std::string& path) {
  std::ifstream f(path);
  if (!f) fail("cannot read " + path);
  long rows = 0, cols = 0;
  if (!(f >> rows >> cols) || rows < 0 || cols < 1) fail(path + ": bad header (expected '<rows> <cols>')");
  std::vector<std::string> y;
  std::string v;
  for (long i = 0; i < rows * cols && (f >> v); ++i) y.push_back(v);
  if (static_cast<long>(y.size()) != rows * cols) fail(path + ": expected " + std::to_string(rows * cols) + " values, got " + std::to_string(y.size()));
  if (cols != 1) std::fprintf(stderr, "warning: %s has %ld columns; using all values in row-major order\n", path.c_str(), cols);
  return y;
}

std::string out_field(const std::string& text, const std::string& key) {
  std::regex re(key + "\\s*=\\s*\"?([^\";]*)\"?;");
  std::smatch m;
  return std::regex_search(text, m, re) ? m[1].str() : std::string();
}

std::string out_field_file(const std::string& path, const std::string& key) {
  std::ifstream f(path);
  if (!f) fail("cannot read " + path);
  std::stringstream ss;
  ss << f.rdbuf();
  return out_field(ss.str(), key);
}

const char* status_name(const BlockResult& r) {
  if (!r.error.empty()) return "ERROR";
  switch (r.status) {
    case Status::PD: return "PD";
    case Status::PSD_TAU: return "PSD_TAU";
    case Status::ZERO: return "ZERO";
    case Status::UNCERTIFIED: return "UNCERTIFIED";
  }
  return "?";
}

void usage() {
  std::fprintf(stderr,
               "usage: sdp0-verify --pmp pmp.json --y y.txt [--out out.txt] [--prec BITS] [--tol REL]\n"
               "                   [--objtol REL] [--threads T] [--report blocks.tsv] [--worst K]\n"
               "Certifies lambda_min(M_j(z)) >= -tol * 2^e_j for every block, where 2^e_j bounds the largest\n"
               "term size sum_a |z_a coef_a| of its entries (the scale of the cancellation),\n"
               "with z = y plus the normalization component, in Arb interval arithmetic.\n"
               "With --out, b.z must also match out.txt's dualObjective to --objtol (default 1e-25, relative).\n"
               "Level 2 (--X X.txt --out out.txt): certifies b.z <= primalObjective for EVERY feasible z, by\n"
               "removing the identity residuals of X exactly and certifying the corrected X_j >= 0.\n"
               "Exit: 0 all checks pass, 1 some block fails / cannot be certified / objective mismatch,\n"
               "2 input error. Asymmetric PMP blocks are rejected (exit 2) unless --symmetrize-pmp (average\n"
               "the triangles, as the SDP0 parser does); asymmetric X.txt blocks always fail Level 2.\n"
               "Coordinates: --meta sdp0_meta.json (auto-detected next to --out unless --no-meta or --pivot) binds\n"
               "out/y/X by SHA-256 and gives the eliminated index; --pivot K sets it for legacy outputs. Without\n"
               "either, an unresolved |n_a| comparison is an input error (exit 2), not a silent tie.\n"
               "Gate: --require-bracket exits 1 unless Level 1 is exact and Level 2 certified; --max-bracket-width W\n"
               "(implies it) also needs an outward-rounded width <= W. --status-json PATH writes a summary.\n");
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) fail("missing value for " + a);
      return argv[++i];
    };
    if (a == "--pmp") o.pmp = val();
    else if (a == "--y") o.y = val();
    else if (a == "--out") o.out = val();
    else if (a == "--report") o.report = val();
    else if (a == "--X") o.X = val();
    else if (a == "--symmetrize-pmp") o.symmetrize_pmp = true;
    else if (a == "--l2-method") { o.l2_method = val(); if (o.l2_method != "subset" && o.l2_method != "gram") fail("--l2-method subset|gram"); }
    else if (a == "--prec") o.prec = std::stol(val());
    else if (a == "--tol") o.tol = std::stod(val());
    else if (a == "--objtol") o.objtol = std::stod(val());
    else if (a == "--threads") o.threads = std::stoi(val());
    else if (a == "--worst") o.worst = std::stoi(val());
    else if (a == "--meta") o.meta = val();
    else if (a == "--no-meta") o.no_meta = true;
    else if (a == "--pivot") o.pivot = std::stol(val());
    else if (a == "--require-bracket") o.require_bracket = true;
    else if (a == "--max-bracket-width") { o.max_width = val(); o.require_bracket = true; }
    else if (a == "--status-json") o.status_json = val();
    else if (a == "--self-test") {
      Sha256 h;
      h.update(reinterpret_cast<const unsigned char*>("abc"), 3);
      const bool ok = h.hex() == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
      std::printf("sha256 self-test %s\n", ok ? "PASS" : "FAIL");
      std::exit(ok ? 0 : 1);
    }
    else if (a == "-h" || a == "--help") { usage(); std::exit(0); }
    else fail("unknown argument " + a);
  }
  if (o.pmp.empty() || o.y.empty()) { usage(); fail("--pmp and --y are required"); }
  if (o.prec < 64) fail("--prec must be >= 64");
  if (o.require_bracket && (o.X.empty() || o.out.empty())) fail("--require-bracket / --max-bracket-width need --X and --out");
  if (!o.meta.empty() && o.no_meta) fail("--meta and --no-meta are exclusive");
  if (o.meta.empty() && !o.no_meta && o.pivot < 0 && !o.out.empty()) {
    // Auto-detect the solver's sidecar next to out.txt: if present it must bind, otherwise exit 2.
    const size_t sl = o.out.find_last_of('/');
    const std::string cand = (sl == std::string::npos ? std::string() : o.out.substr(0, sl + 1)) + "sdp0_meta.json";
    if (std::ifstream(cand)) o.meta = cand;
  }
  if (o.threads <= 0) o.threads = std::max(1u, std::thread::hardware_concurrency());
  return o;
}

// ---------------------------------------------------------------- Level 2: rigorous primal bound
//
// PMP: maximize b.z subject to n.z = 1 and M_j(z) = sum_a z_a M_{j,a} >= 0.
// Given X_j (X.txt, PMP coordinates) and t (out.txt primalObjective), with exact identity
//   sum_j Tr(M_{j,a} X_j) + b_a - n_a t = 0   for all a,                         (*)
// and X_j >= 0, every feasible z satisfies 0 <= sum_j Tr(M_j(z) X_j) = t (n.z) - b.z = t - b.z,
// i.e. b.z <= t. The printed X satisfies (*) only up to residuals r_a. We remove them exactly with
// X'_j = X_j - sum_a c_a M_{j,a}, where G c = r and G_ab = sum_j Tr(M_{j,a} M_{j,b}) (Arb solve,
// rigorous enclosure), then certify X'_j >= 0 by interval Cholesky (1x1: X' >= 0). If every block is
// certified, "b.z <= t for all feasible z" holds rigorously for the printed data.

// Calls f(index, raw block text) for every element of PositiveMatrixWithPrefactorArray, in order.
template <class F>
void for_each_block_text(const std::string& path, F&& f) {
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) fail("cannot open " + path + ": " + std::strerror(errno));
  std::vector<char> buf(1 << 22);
  std::setvbuf(fp, buf.data(), _IOFBF, buf.size());
  bool found = false;
  try {
    Src s(fp);
    for_each_member(s, [&](const std::string& key, Src& v) {
      if (key != "PositiveMatrixWithPrefactorArray") { skip_value(v); return; }
      found = true;
      long idx = 0;
      for_each_element(v, [&](Src& e) {
        skip_ws(e);
        std::string text;
        e.capture(&text);
        skip_value(e);
        e.capture(nullptr);
        f(idx++, std::move(text));
      });
    });
  } catch (...) {
    std::fclose(fp);
    throw;
  }
  std::fclose(fp);
  if (!found) fail("pmp.json has no 'PositiveMatrixWithPrefactorArray'");
}

// Degree-0 coefficients of one block: coef[(r * m + c) * nz + a] = (M_{j,a})_{rc}.
struct BlockCoefs {
  long m = 0;
  std::vector<Ball> coef;
};

BlockCoefs parse_block_coefs(const std::string& text, long nz, slong prec, bool symmetrize) {
  std::vector<std::vector<std::vector<Ball>>> rows;
  Src s(text);
  for_each_member(s, [&](const std::string& key, Src& v) {
    if (key != "polynomials") { skip_value(v); return; }
    for_each_element(v, [&](Src& row) {
      rows.emplace_back();
      for_each_element(row, [&](Src& entry) {
        rows.back().emplace_back();
        std::vector<Ball>& vec = rows.back().back();
        vec.reserve(static_cast<size_t>(nz));
        for_each_element(entry, [&](Src& poly) {
          Ball x, t;
          long deg = 0;
          for_each_element(poly, [&](Src& c) {
            const std::string str = parse_scalar(c);
            if (deg == 0) {
              parse_decimal(x.get(), str, prec, "coefficient");
            } else {
              parse_decimal(t.get(), str, prec, "coefficient");
              if (!arb_is_zero(t.get())) fail("polynomial of degree > 0 (only degree-0 PMPs are supported)");
            }
            ++deg;
          });
          if (deg == 0) fail("empty polynomial");
          vec.push_back(x);
        });
        if (static_cast<long>(vec.size()) != nz) fail("block entry component count differs from the objective");
      });
    });
  });
  BlockCoefs B;
  B.m = static_cast<long>(rows.size());
  if (B.m == 0) fail("block without polynomials");
  B.coef.reserve(static_cast<size_t>(B.m * B.m * nz));
  for (const auto& row : rows) {
    if (static_cast<long>(row.size()) != B.m) fail("block is not square");
    for (const auto& vec : row)
      for (const auto& x : vec) B.coef.push_back(x);
  }
  for (long r = 0; r < B.m; ++r)
    for (long c = r + 1; c < B.m; ++c)
      for (long a = 0; a < nz; ++a) {
        auto& upper = B.coef[static_cast<size_t>((r * B.m + c) * nz + a)];
        auto& lower = B.coef[static_cast<size_t>((c * B.m + r) * nz + a)];
        if (!symmetrize && !arb_overlaps(upper.get(), lower.get()))
          fail("block is not symmetric (use --symmetrize-pmp to average the triangles)");
        arb_add(upper.get(), upper.get(), lower.get(), prec);
        arb_mul_2exp_si(upper.get(), upper.get(), -1);
        arb_set(lower.get(), upper.get());
      }
  return B;
}

// X.txt: "<J>" then per block "<m_j>" and m_j * m_j decimals (row-major, full symmetric).
std::vector<std::vector<Ball>> read_X(const std::string& path, slong prec, std::vector<long>& dims) {
  std::ifstream f(path);
  if (!f) fail("cannot read " + path);
  long J = 0;
  if (!(f >> J) || J < 0) fail(path + ": bad header (expected the number of blocks)");
  std::vector<std::vector<Ball>> X(static_cast<size_t>(J));
  dims.assign(static_cast<size_t>(J), 0);
  std::string v;
  for (long j = 0; j < J; ++j) {
    long m = 0;
    if (!(f >> m) || m <= 0) fail(path + ": bad dimension for block " + std::to_string(j));
    dims[j] = m;
    X[j].resize(static_cast<size_t>(m * m));
    for (long k = 0; k < m * m; ++k) {
      if (!(f >> v)) fail(path + ": truncated in block " + std::to_string(j));
      parse_decimal(X[j][k].get(), v, prec, "X");
    }
  }
  return X;
}

// Runs fn(index, text) over all blocks in parallel batches; reading stays sequential.
template <class Fn>
void parallel_over_blocks(const std::string& pmp, int threads, Fn&& fn) {
  std::vector<std::pair<long, std::string>> batch;
  const size_t kBatch = static_cast<size_t>(std::max(64, threads * 16));
  auto flush = [&]() {
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    std::vector<std::string> errors(static_cast<size_t>(threads));
    for (int t = 0; t < threads; ++t)
      pool.emplace_back([&, t]() {
        try {
          for (size_t i; (i = next++) < batch.size();) fn(t, batch[i].first, batch[i].second);
        } catch (const std::exception& e) {
          errors[t] = e.what();
        }
        flint_cleanup();
      });
    for (auto& th : pool) th.join();
    for (const auto& e : errors)
      if (!e.empty()) fail(e);
    batch.clear();
  };
  for_each_block_text(pmp, [&](long idx, std::string&& text) {
    batch.emplace_back(idx, std::move(text));
    if (batch.size() >= kBatch) flush();
  });
  if (!batch.empty()) flush();
}

// Returns 0 if the primal bound is certified, 1 if not, 2 on input error (via exception).
int run_level2_gram(const Options& o, long nz, const std::vector<std::string>& obj, const std::vector<std::string>& norm,
                    std::string* t_certified) {
  const slong prec = o.prec;
  if (o.out.empty()) fail("--X needs --out (primalObjective t is read from out.txt)");
  std::string out_text;
  {
    std::ifstream f(o.out);
    if (!f) fail("cannot read " + o.out);
    std::stringstream ss;
    ss << f.rdbuf();
    out_text = ss.str();
  }
  const std::string tstr = out_field(out_text, "primalObjective");
  if (tstr.empty()) fail(o.out + " has no primalObjective");
  Ball t;
  parse_decimal(t.get(), tstr, prec, "primalObjective");

  std::vector<long> dims;
  const std::vector<std::vector<Ball>> X = read_X(o.X, prec, dims);
  const long J = static_cast<long>(X.size());

  // Memory guard for the Gram matrix: one lower triangle of (N+1)^2/2 balls per thread.
  const size_t tri = static_cast<size_t>(nz) * static_cast<size_t>(nz + 1) / 2;
  const size_t per_thread_bytes = tri * (sizeof(arb_struct) + static_cast<size_t>(prec / 8) + 16);
  int threads = o.threads;
  const size_t budget = size_t(4) << 30;  // 4 GiB of thread-local accumulators
  while (threads > 1 && per_thread_bytes * static_cast<size_t>(threads) > budget) --threads;

  g_status.l2_ran = true;
  const double t_build0 = now_sec();
  // Pass A: r_a = sum_j Tr(M_{j,a} X_j), G_ab = sum_j Tr(M_{j,a} M_{j,b}) (lower triangle).
  std::vector<std::vector<Ball>> r_loc(static_cast<size_t>(threads), std::vector<Ball>(static_cast<size_t>(nz)));
  std::vector<std::vector<Ball>> G_loc(static_cast<size_t>(threads), std::vector<Ball>(tri));
  std::atomic<long> nblocks{0}, n_asym{0};
  parallel_over_blocks(o.pmp, threads, [&](int tid, long j, const std::string& text) {
    if (j >= J) fail("X.txt has fewer blocks than pmp.json");
    const BlockCoefs B = parse_block_coefs(text, nz, prec, o.symmetrize_pmp);
    if (B.m != dims[j]) fail("X.txt block " + std::to_string(j) + " has dimension " + std::to_string(dims[j]) +
                             ", pmp.json has " + std::to_string(B.m));
    const long m = B.m;
    for (long r = 0; r < m; ++r)
      for (long c = r + 1; c < m; ++c)
        if (!arb_overlaps(X[j][r * m + c].get(), X[j][c * m + r].get())) ++n_asym;
    auto& rl = r_loc[tid];
    auto& Gl = G_loc[tid];
    Ball tmp;
    // Upper triangle only, off-diagonal weight 2: Tr(M X) = sum_r M_rr X_rr + 2 sum_{r<c} M_rc X_rc for
    // symmetric M and X. Pass B certifies exactly this X (upper triangle mirrored).
    Ball wa;
    for (long r = 0; r < m; ++r)
      for (long c = r; c < m; ++c) {
        const Ball* col = &B.coef[static_cast<size_t>((r * m + c) * nz)];
        arb_srcptr xrc = X[j][r * m + c].get();
        for (long a = 0; a < nz; ++a) {
          if (arb_is_zero(col[a].get())) continue;
          arb_set(wa.get(), col[a].get());
          if (c > r) arb_mul_2exp_si(wa.get(), wa.get(), 1);
          arb_addmul(rl[a].get(), wa.get(), xrc, prec);
          const size_t row_off = static_cast<size_t>(a) * static_cast<size_t>(a + 1) / 2;
          for (long b = 0; b <= a; ++b)
            if (!arb_is_zero(col[b].get())) arb_addmul(Gl[row_off + b].get(), wa.get(), col[b].get(), prec);
        }
      }
    ++nblocks;
  });
  if (nblocks.load() != J) fail("X.txt has " + std::to_string(J) + " blocks, pmp.json has " + std::to_string(nblocks.load()));

  // r_a += b_a - n_a t; reduce thread-local sums.
  std::vector<Ball> r(static_cast<size_t>(nz));
  Mat G(nz, nz);
  for (int tid = 0; tid < threads; ++tid) {
    for (long a = 0; a < nz; ++a) arb_add(r[a].get(), r[a].get(), r_loc[tid][a].get(), prec);
    for (long a = 0; a < nz; ++a)
      for (long b = 0; b <= a; ++b) {
        const size_t k = static_cast<size_t>(a) * static_cast<size_t>(a + 1) / 2 + static_cast<size_t>(b);
        arb_add(arb_mat_entry(G.m, a, b), arb_mat_entry(G.m, a, b), G_loc[tid][k].get(), prec);
      }
  }
  r_loc.clear();
  G_loc.clear();
  for (long a = 0; a < nz; ++a)
    for (long b = 0; b < a; ++b) arb_set(arb_mat_entry(G.m, b, a), arb_mat_entry(G.m, a, b));
  {
    Ball ba, na;
    for (long a = 0; a < nz; ++a) {
      parse_decimal(ba.get(), obj[a], prec, "objective");
      parse_decimal(na.get(), norm[a], prec, "normalization");
      arb_add(r[a].get(), r[a].get(), ba.get(), prec);
      arb_submul(r[a].get(), na.get(), t.get(), prec);
    }
  }
  double r_max = 0;
  for (long a = 0; a < nz; ++a) r_max = std::max(r_max, abs_ub(r[a].get()));
  g_status.t.l2_gram_build = now_sec() - t_build0;
  const double t_solve0 = now_sec();
  // Exact-identity fast path: if every residual is exactly zero, c = 0 is the
  // exact correction and no solve is needed, even when the active columns of G are dependent.
  bool r_zero = true;
  for (long a = 0; a < nz && r_zero; ++a) r_zero = arb_is_zero(r[a].get());

  // Solve G c = r on the variables that appear in some block. A variable that appears nowhere has
  // G_aa = 0 and its identity reads b_a - n_a t = 0 exactly; it cannot be corrected.
  std::vector<long> act;
  bool exact_fail = false;
  for (long a = 0; a < nz; ++a) {
    if (arb_is_zero(arb_mat_entry(G.m, a, a))) {
      if (!arb_is_zero(r[a].get())) exact_fail = true;
    } else {
      act.push_back(a);
    }
  }
  std::vector<Ball> c(static_cast<size_t>(nz));
  bool solved = !exact_fail;
  if (r_zero) g_status.l2_fast_path = true;
  if (solved && !r_zero && !act.empty()) {
    const long na = static_cast<long>(act.size());
    Mat Ga(na, na), ra(na, 1), ca(na, 1);
    for (long i = 0; i < na; ++i) {
      arb_set(arb_mat_entry(ra.m, i, 0), r[act[i]].get());
      for (long k = 0; k < na; ++k) arb_set(arb_mat_entry(Ga.m, i, k), arb_mat_entry(G.m, act[i], act[k]));
    }
    solved = arb_mat_spd_solve(ca.m, Ga.m, ra.m, prec) || arb_mat_solve(ca.m, Ga.m, ra.m, prec);
    if (solved)
      for (long i = 0; i < na; ++i) arb_set(c[act[i]].get(), arb_mat_entry(ca.m, i, 0));
  }
  double c_max = 0;
  for (long a = 0; a < nz; ++a) c_max = std::max(c_max, abs_ub(c[a].get()));
  g_status.t.l2_gram_solve = now_sec() - t_solve0;

  std::printf("sdp0-verify Level 2 (rigorous primal bound, Arb %ld bits)\n", static_cast<long>(prec));
  std::printf("  X: %s (%ld blocks)\n", o.X.c_str(), J);
  char* ts = arb_get_str(t.get(), 40, 0);
  std::printf("  t = primalObjective = %s\n", ts);
  flint_free(ts);
  std::printf("  identity residual max_a |sum_j Tr(M_ja X_j) + b_a - n_a t| <= %.3e\n", r_max);
  if (n_asym) {
    std::printf("  NOT CERTIFIED: %ld blocks of X.txt are not symmetric (a certificate must be symmetric)\n", n_asym.load());
    return 1;
  }
  if (!solved) {
    std::printf("  NOT CERTIFIED: %s\n", exact_fail ? "a variable absent from every block has b_a != n_a t"
                                                    : "the Gram system G c = r could not be solved rigorously");
    return 1;
  }
  if (r_zero)
    std::printf("  correction: identity residuals are exactly zero, c = 0 (no Gram solve)\n");
  else
    std::printf("  correction: G c = r solved on %zu of %ld variables, max |c_a| <= %.3e\n", act.size(), nz, c_max);
  const double t_psd0 = now_sec();

  // Pass B: X'_j = X_j - sum_a c_a M_{j,a}; certify X'_j >= 0.
  std::vector<char> cert(static_cast<size_t>(J), 0);
  parallel_over_blocks(o.pmp, threads, [&](int, long j, const std::string& text) {
    const BlockCoefs B = parse_block_coefs(text, nz, prec, o.symmetrize_pmp);
    const long m = B.m;
    Mat Xp(m, m);
    for (long r0 = 0; r0 < m; ++r0)
      for (long c0 = r0; c0 < m; ++c0) {
        arb_ptr e = arb_mat_entry(Xp.m, r0, c0);
        arb_set(e, X[j][r0 * m + c0].get());
        const Ball* col = &B.coef[static_cast<size_t>((r0 * m + c0) * nz)];
        for (long a = 0; a < nz; ++a)
          if (!arb_is_zero(col[a].get())) arb_submul(e, c[a].get(), col[a].get(), prec);
        arb_set(arb_mat_entry(Xp.m, c0, r0), e);
      }
    bool ok;
    if (m == 1) {
      ok = arb_is_nonnegative(arb_mat_entry(Xp.m, 0, 0));
    } else {
      Mat L(m, m);
      ok = arb_mat_cho(L.m, Xp.m, prec) != 0;
    }
    cert[j] = ok ? 1 : 0;
  });
  long n_ok = 0;
  std::vector<long> bad;
  for (long j = 0; j < J; ++j) {
    if (cert[j]) ++n_ok; else bad.push_back(j);
  }
  g_status.t.l2_psd_check = now_sec() - t_psd0;
  std::printf("  corrected blocks certified PSD: %ld of %ld\n", n_ok, J);
  if (!bad.empty()) {
    std::printf("  NOT CERTIFIED: %zu blocks of the corrected X could not be certified (first:", bad.size());
    for (size_t i = 0; i < std::min<size_t>(bad.size(), 10); ++i) std::printf(" %ld", bad[i]);
    std::printf(")\n");
    return 1;
  }
  ts = arb_get_str(t.get(), 40, 0);
  std::printf("  CERTIFIED: every z with n.z = 1 and all M_j(z) >= 0 has b.z <= %s\n", ts);
  if (t_certified) *t_certified = ts;
  flint_free(ts);
  return 0;
}

// Smallest eigenvalue of a small symmetric matrix in double (cyclic Jacobi). Heuristic use only.
double approx_lambda_min(std::vector<double> A, long m) {
  if (m == 1) return A[0];
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0, tot = 0;
    for (long p = 0; p < m; ++p)
      for (long q = 0; q < m; ++q) { tot += A[p * m + q] * A[p * m + q]; if (p != q) off += A[p * m + q] * A[p * m + q]; }
    if (off <= 1e-30 * tot) break;
    for (long p = 0; p < m; ++p)
      for (long q = p + 1; q < m; ++q) {
        const double apq = A[p * m + q];
        if (apq == 0) continue;
        const double tau = (A[q * m + q] - A[p * m + p]) / (2 * apq);
        const double tt = (tau >= 0 ? 1 : -1) / (std::fabs(tau) + std::hypot(1.0, tau));
        const double c = 1 / std::hypot(1.0, tt), sn = tt * c;
        for (long k = 0; k < m; ++k) {
          const double akp = A[k * m + p], akq = A[k * m + q];
          A[k * m + p] = c * akp - sn * akq;
          A[k * m + q] = sn * akp + c * akq;
        }
        for (long k = 0; k < m; ++k) {
          const double apk = A[p * m + k], aqk = A[q * m + k];
          A[p * m + k] = c * apk - sn * aqk;
          A[q * m + k] = sn * apk + c * aqk;
        }
      }
  }
  double lm = A[0];
  for (long i = 1; i < m; ++i) lm = std::min(lm, A[i * m + i]);
  return lm;
}

// Level 2, subset method (default). Same theorem as the Gram method, cheaper certificate: the residuals
// are removed by changing only N+1 symmetric coordinates (j, r, c) of X, chosen among the blocks with the
// largest positivity slack. Sigma_k v_k[a] delta_k = -r_a with v_k[a] = w (M_{j,a})_rc is solved rigorously
// (Arb; off-diagonal columns carry weight 2), then every block X'_j is certified >= 0. Cost: one pmp.json pass for the residuals plus one
// pass that parses only the selected blocks, and an O(N^3) solve, instead of the O(P N^2) Gram build.
// Returns 0 certified, 1 not certified by this method (caller may fall back to the Gram method).
int run_level2_subset(const Options& o, long nz, const std::vector<std::string>& obj, const std::vector<std::string>& norm,
                      std::string* t_certified, bool* inconclusive) {
  *inconclusive = true;
  const slong prec = o.prec;
  if (o.out.empty()) fail("--X needs --out (primalObjective t is read from out.txt)");
  const std::string tstr = out_field_file(o.out, "primalObjective");
  if (tstr.empty()) fail(o.out + " has no primalObjective");
  Ball t;
  parse_decimal(t.get(), tstr, prec, "primalObjective");
  std::vector<long> dims;
  const std::vector<std::vector<Ball>> X = read_X(o.X, prec, dims);
  const long J = static_cast<long>(X.size());

  std::printf("sdp0-verify Level 2 (rigorous primal bound, subset method, Arb %ld bits)\n", static_cast<long>(prec));
  std::printf("  X: %s (%ld blocks)\n", o.X.c_str(), J);
  long n_asym = 0;
  for (long j = 0; j < J; ++j)
    for (long r = 0; r < dims[j]; ++r)
      for (long c = r + 1; c < dims[j]; ++c)
        if (!arb_overlaps(X[j][r * dims[j] + c].get(), X[j][c * dims[j] + r].get())) ++n_asym;
  if (n_asym) {
    std::printf("  NOT CERTIFIED: %ld X.txt entries are not symmetric (a certificate must be symmetric)\n", n_asym);
    *inconclusive = false;
    return 1;
  }

  // Heuristic slack per block (midpoints, Gershgorin lower bound on lambda_min). Not part of the proof.
  std::vector<double> slack(static_cast<size_t>(J));
  for (long j = 0; j < J; ++j) {
    const long m = dims[j];
    std::vector<double> A(static_cast<size_t>(m * m));
    for (long r = 0; r < m; ++r)
      for (long c = 0; c < m; ++c) A[r * m + c] = to_double(X[j][std::min(r, c) * m + std::max(r, c)].get());
    slack[j] = approx_lambda_min(std::move(A), m);
  }
  struct Cand { long j, r, c; };  // symmetric coordinate pair (r <= c)
  std::vector<Cand> cand;
  {
    std::vector<long> order;
    for (long j = 0; j < J; ++j)
      if (slack[j] > 0 && std::isfinite(slack[j])) order.push_back(j);
    std::sort(order.begin(), order.end(), [&](long a, long b) { return slack[a] > slack[b]; });
    const size_t K = static_cast<size_t>(std::max<long>(64 * nz, 1024));
    for (long j : order) {
      for (long r = 0; r < dims[j] && cand.size() < K; ++r)
        for (long c = r; c < dims[j] && cand.size() < K; ++c) cand.push_back({j, r, c});
      if (cand.size() >= K) break;
    }
  }
  if (static_cast<long>(cand.size()) < nz) {
    std::printf("  subset method: only %zu candidate coordinates for %ld equations\n", cand.size(), nz);
    return 1;
  }
  std::vector<std::vector<long>> cand_of_block(static_cast<size_t>(J));
  for (size_t k = 0; k < cand.size(); ++k) cand_of_block[cand[k].j].push_back(static_cast<long>(k));

  // Pass A: residuals r_a = sum_j Tr(M_{j,a} X_j) (symmetric, upper triangle, weight 2 off-diagonal),
  // plus double columns of the candidates.
  const int threads = o.threads;
  std::vector<std::vector<Ball>> r_loc(static_cast<size_t>(threads), std::vector<Ball>(static_cast<size_t>(nz)));
  std::vector<std::vector<double>> col(cand.size());
  std::atomic<long> nblocks{0};
  parallel_over_blocks(o.pmp, threads, [&](int tid, long j, const std::string& text) {
    if (j >= J) fail("X.txt has fewer blocks than pmp.json");
    const BlockCoefs B = parse_block_coefs(text, nz, prec, o.symmetrize_pmp);
    if (B.m != dims[j]) fail("X.txt block " + std::to_string(j) + " has dimension " + std::to_string(dims[j]) +
                             ", pmp.json has " + std::to_string(B.m));
    const long m = B.m;
    auto& rl = r_loc[tid];
    Ball wx;
    for (long r = 0; r < m; ++r)
      for (long c = r; c < m; ++c) {
        const Ball* cf = &B.coef[static_cast<size_t>((r * m + c) * nz)];
        arb_set(wx.get(), X[j][r * m + c].get());
        if (c > r) arb_mul_2exp_si(wx.get(), wx.get(), 1);
        for (long a = 0; a < nz; ++a)
          if (!arb_is_zero(cf[a].get())) arb_addmul(rl[a].get(), cf[a].get(), wx.get(), prec);
      }
    for (long k : cand_of_block[j]) {
      const long r = cand[k].r, c = cand[k].c;
      const Ball* cf = &B.coef[static_cast<size_t>((r * m + c) * nz)];
      const double w = (c > r ? 2.0 : 1.0);  // effect of X_rc = X_cr += delta
      std::vector<double> v(static_cast<size_t>(nz));
      for (long a = 0; a < nz; ++a) v[a] = to_double(cf[a].get()) * w;  // slack-weighted for selection
      col[k] = std::move(v);
    }
    ++nblocks;
  });
  if (nblocks.load() != J) fail("X.txt has " + std::to_string(J) + " blocks, pmp.json has " + std::to_string(nblocks.load()));
  std::vector<Ball> res(static_cast<size_t>(nz));
  {
    Ball ba, na;
    for (long a = 0; a < nz; ++a) {
      for (int tid = 0; tid < threads; ++tid) arb_add(res[a].get(), res[a].get(), r_loc[tid][a].get(), prec);
      parse_decimal(ba.get(), obj[a], prec, "objective");
      parse_decimal(na.get(), norm[a], prec, "normalization");
      arb_add(res[a].get(), res[a].get(), ba.get(), prec);
      arb_submul(res[a].get(), na.get(), t.get(), prec);
    }
  }
  r_loc.clear();
  double r_max = 0;
  for (long a = 0; a < nz; ++a) r_max = std::max(r_max, abs_ub(res[a].get()));
  char* ts = arb_get_str(t.get(), 40, 0);
  std::printf("  t = primalObjective = %s\n", ts);
  std::printf("  identity residual max_a |sum_j Tr(M_ja X_j) + b_a - n_a t| <= %.3e\n", r_max);

  // Column-pivoted modified Gram-Schmidt (double, heuristic): pick nz independent candidate columns.
  std::vector<long> chosen;
  {
    std::vector<std::vector<double>> Q = col;
    // Equilibrate each equation (row a) over the candidates: coefficients of one variable can be
    // 1e-200 everywhere, which an unscaled pivot threshold would discard. Row scaling does not
    // change which column subsets are independent.
    for (long a = 0; a < nz; ++a) {
      double mx = 0;
      for (const auto& q : Q) mx = std::max(mx, std::fabs(q[a]));
      if (mx > 0 && std::isfinite(mx))
        for (auto& q : Q) q[a] /= mx;
    }
    // Normalize columns; rn[k] = squared norm of the part of column k independent of the chosen ones.
    std::vector<double> rn(Q.size(), 0.0);
    for (size_t k = 0; k < Q.size(); ++k) {
      double s2 = 0;
      for (double x : Q[k]) s2 += x * x;
      if (s2 > 0 && std::isfinite(s2)) {
        const double inv = 1 / std::sqrt(s2);
        for (double& x : Q[k]) x *= inv;
        rn[k] = 1;
      }
    }
    std::vector<char> used(Q.size(), 0);
    for (long it = 0; it < nz; ++it) {
      double best_rn = 0;
      for (size_t k = 0; k < Q.size(); ++k)
        if (!used[k]) best_rn = std::max(best_rn, rn[k]);
      if (!(best_rn > 1e-20)) break;  // remaining candidates (numerically) dependent
      // Among well-independent columns, prefer the block with the most positivity slack.
      long best = -1;
      for (size_t k = 0; k < Q.size(); ++k)
        if (!used[k] && rn[k] >= 0.25 * best_rn &&
            (best < 0 || slack[cand[k].j] > slack[cand[best].j])) best = static_cast<long>(k);
      used[best] = 1;
      chosen.push_back(best);
      std::vector<double> q(Q[best]);
      const double inv = 1 / std::sqrt(rn[best]);
      for (double& x : q) x *= inv;
      for (size_t k = 0; k < Q.size(); ++k) {
        if (used[k] || rn[k] == 0) continue;
        double d = 0;
        for (long a = 0; a < nz; ++a) d += q[a] * Q[k][a];
        double s2 = 0;
        for (long a = 0; a < nz; ++a) { Q[k][a] -= d * q[a]; s2 += Q[k][a] * Q[k][a]; }
        rn[k] = s2;
      }
    }
  }
  if (static_cast<long>(chosen.size()) < nz) {
    std::printf("  subset method: candidates span only %zu of %ld equations\n", chosen.size(), nz);
    flint_free(ts);
    return 1;
  }

  // Pass C: exact columns of the chosen coordinates (parse only their blocks), then A delta = -r.
  std::vector<std::vector<long>> chosen_of_block(static_cast<size_t>(J));
  for (long i = 0; i < nz; ++i) chosen_of_block[cand[chosen[i]].j].push_back(i);
  Mat A(nz, nz), rhs(nz, 1), delta(nz, 1);
  parallel_over_blocks(o.pmp, threads, [&](int, long j, const std::string& text) {
    if (chosen_of_block[j].empty()) return;
    const BlockCoefs B = parse_block_coefs(text, nz, prec, o.symmetrize_pmp);
    for (long i : chosen_of_block[j]) {
      const long r = cand[chosen[i]].r, c = cand[chosen[i]].c;
      const Ball* cf = &B.coef[static_cast<size_t>((r * B.m + c) * nz)];
      for (long a = 0; a < nz; ++a) {
        arb_set(arb_mat_entry(A.m, a, i), cf[a].get());
        if (c > r) arb_mul_2exp_si(arb_mat_entry(A.m, a, i), arb_mat_entry(A.m, a, i), 1);
      }  // column i: distinct per thread
    }
  });
  for (long a = 0; a < nz; ++a) arb_neg(arb_mat_entry(rhs.m, a, 0), res[a].get());
  if (!arb_mat_solve(delta.m, A.m, rhs.m, prec)) {
    std::printf("  subset method: the selected %ld x %ld system could not be solved rigorously\n", nz, nz);
    flint_free(ts);
    return 1;
  }
  double d_max = 0;
  for (long i = 0; i < nz; ++i) d_max = std::max(d_max, abs_ub(arb_mat_entry(delta.m, i, 0)));
  std::printf("  correction: %ld symmetric coordinates in %zu blocks, max |delta| <= %.3e\n", nz,
              static_cast<size_t>(std::count_if(chosen_of_block.begin(), chosen_of_block.end(),
                                                [](const std::vector<long>& v) { return !v.empty(); })),
              d_max);

  // Certify every X'_j >= 0 (only the chosen blocks change).
  std::vector<char> cert(static_cast<size_t>(J), 0);
  {
    std::atomic<long> next{0};
    std::vector<std::thread> pool;
    for (int tid = 0; tid < threads; ++tid)
      pool.emplace_back([&]() {
        for (long j; (j = next++) < J;) {
          const long m = dims[j];
          Mat Xp(m, m);
          for (long r = 0; r < m; ++r)
            for (long c = r; c < m; ++c) {
              arb_set(arb_mat_entry(Xp.m, r, c), X[j][r * m + c].get());
              arb_set(arb_mat_entry(Xp.m, c, r), X[j][r * m + c].get());
            }
          for (long i : chosen_of_block[j]) {
            const long r = cand[chosen[i]].r, c = cand[chosen[i]].c;
            arb_add(arb_mat_entry(Xp.m, r, c), arb_mat_entry(Xp.m, r, c), arb_mat_entry(delta.m, i, 0), prec);
            if (c != r) arb_set(arb_mat_entry(Xp.m, c, r), arb_mat_entry(Xp.m, r, c));
          }
          bool ok;
          if (m == 1) {
            ok = arb_is_nonnegative(arb_mat_entry(Xp.m, 0, 0));
          } else {
            Mat L(m, m);
            ok = arb_mat_cho(L.m, Xp.m, prec) != 0;
          }
          cert[j] = ok ? 1 : 0;
        }
        flint_cleanup();
      });
    for (auto& th : pool) th.join();
  }
  long n_ok = 0;
  std::vector<long> bad;
  for (long j = 0; j < J; ++j) {
    if (cert[j]) ++n_ok; else bad.push_back(j);
  }
  std::printf("  corrected blocks certified PSD: %ld of %ld\n", n_ok, J);
  if (!bad.empty()) {
    std::printf("  subset method: %zu blocks could not be certified (first:", bad.size());
    for (size_t i = 0; i < std::min<size_t>(bad.size(), 10); ++i) std::printf(" %ld", bad[i]);
    std::printf(")\n");
    flint_free(ts);
    return 1;
  }
  std::printf("  CERTIFIED: every z with n.z = 1 and all M_j(z) >= 0 has b.z <= %s\n", ts);
  if (t_certified) *t_certified = ts;
  flint_free(ts);
  *inconclusive = false;
  return 0;
}

int run_level2(const Options& o, long nz, const std::vector<std::string>& obj, const std::vector<std::string>& norm,
               std::string* t_certified) {
  if (o.l2_method == "gram") return run_level2_gram(o, nz, obj, norm, t_certified);
  bool inconclusive = true;
  if (run_level2_subset(o, nz, obj, norm, t_certified, &inconclusive) == 0) return 0;
  if (!inconclusive) return 1;
  std::printf("  -> falling back to the Gram method\n\n");
  return run_level2_gram(o, nz, obj, norm, t_certified);
}

int run(const Options& o) {
  const double t_read0 = now_sec();
  const std::vector<std::string> ystr = read_y(o.y);
  g_status.t.read += now_sec() - t_read0;
  const double t_l1_0 = now_sec();

  // Pass 1: objective + normalization; blocks are processed in the same pass when they come after
  // both (the usual layout), otherwise in a second pass.
  std::vector<std::string> obj, norm;
  Shared sh;
  sh.prec = o.prec;

  std::vector<BlockResult> results;
  std::mutex res_mu;
  long nblocks = 0;

  auto setup_z = [&]() {
    if (obj.empty()) fail("pmp.json has no 'objective'");
    if (norm.empty()) fail("pmp.json has no 'normalization'");
    if (obj.size() != norm.size()) fail("objective and normalization lengths differ");
    sh.nz = static_cast<long>(obj.size());
    if (static_cast<long>(ystr.size()) != sh.nz - 1)
      fail("y.txt has " + std::to_string(ystr.size()) + " values, expected N = " + std::to_string(sh.nz - 1));
    std::vector<Ball> n(sh.nz);
    for (long a = 0; a < sh.nz; ++a) parse_decimal(n[a].get(), norm[a], o.prec, "normalization");
    // Pivot (the eliminated index; y holds the other components in ascending order). Sources, in order:
    // sdp0_meta.json (bound to the files first), --pivot, else the SDPB 3.1.0 rule "largest |n_a|, first
    // on ties". The rule is applied only when every comparison is decided: an Arb overlap that is not a
    // proved tie would make the choice depend on --prec, so it is an input error.
    long k = -1;
    if (!o.meta.empty()) {
      k = bind_meta(o, sh.nz);
      if (o.pivot >= 0 && o.pivot != k) fail("--pivot " + std::to_string(o.pivot) + " contradicts sdp0_meta.json pivot_index " + std::to_string(k));
      g_status.meta_path = o.meta;
      g_status.pivot_source = "meta";
    } else if (o.pivot >= 0) {
      if (o.pivot >= sh.nz) fail("--pivot " + std::to_string(o.pivot) + " out of range [0, " + std::to_string(sh.nz) + ")");
      k = o.pivot;
      g_status.pivot_source = "cli";
    } else {
      for (long a = 0; a < sh.nz; ++a) {
        if (arb_is_zero(n[a].get())) continue;
        if (k < 0) { k = a; continue; }
        Ball x, y2;
        arb_abs(x.get(), n[a].get());
        arb_abs(y2.get(), n[k].get());
        if (arb_gt(x.get(), y2.get())) k = a;
      }
      if (k < 0) fail("normalization vector is zero");
      auto mag = [](std::string v) { if (!v.empty() && (v[0] == '-' || v[0] == '+')) v.erase(0, 1); return v; };
      Ball ak, aa;
      arb_abs(ak.get(), n[k].get());
      for (long a = 0; a < sh.nz; ++a) {
        if (a == k) continue;
        arb_abs(aa.get(), n[a].get());
        if (arb_lt(aa.get(), ak.get())) continue;
        const bool proved_tie = (arb_is_exact(aa.get()) && arb_is_exact(ak.get()) && arb_equal(aa.get(), ak.get())) ||
                                mag(norm[a]) == mag(norm[k]);
        if (proved_tie && a > k) continue;  // first index wins a proved tie
        fail("pivot ambiguous at --prec " + std::to_string(o.prec) + ": |n_" + std::to_string(a) + "| and |n_" +
             std::to_string(k) + "| cannot be ordered (overlapping balls, not a proved tie). Pass --meta sdp0_meta.json, "
             "--pivot K, or a higher --prec");
      }
      g_status.pivot_source = "legacy";
    }
    if (arb_is_zero(n[k].get()) || arb_contains_zero(n[k].get())) fail("normalization component at the pivot is (possibly) zero");
    g_status.pivot = k;
    bool unit_last = (k == sh.nz - 1) && arb_is_one(n[k].get());
    for (long a = 0; a < sh.nz - 1 && unit_last; ++a)
      if (!arb_is_zero(n[a].get())) unit_last = false;
    if (!unit_last)
      std::fprintf(stderr,
                   g_status.pivot_source == "legacy"
                       ? "note: normalization is not e_N; eliminating index %ld (largest |n_a|, first on ties: the SDPB 3.1.0\n"
                         "      convention, checked 2026-12-01 on n = (1,1) and (1,2), tests/tie_*)\n"
                       : "note: normalization is not e_N; eliminating index %ld (given by --meta / --pivot)\n", k);
    sh.z.assign(sh.nz, Ball());
    long yi = 0;
    for (long a = 0; a < sh.nz; ++a)
      if (a != k) parse_decimal(sh.z[a].get(), ystr[yi++], o.prec, "y");
    Ball acc;
    arb_one(acc.get());
    for (long a = 0; a < sh.nz; ++a)
      if (a != k) arb_submul(acc.get(), n[a].get(), sh.z[a].get(), o.prec);
    arb_div(sh.z[k].get(), acc.get(), n[k].get(), o.prec);
  };

  // Worker pool over raw block texts.
  std::deque<std::pair<long, std::string>> queue;
  std::mutex qmu;
  std::condition_variable qcv_put, qcv_get;
  bool done = false;
  const size_t qmax = static_cast<size_t>(o.threads) * 8;
  std::vector<std::thread> pool;
  auto stop_pool = [&]() {
    {
      std::lock_guard<std::mutex> lk(qmu);
      done = true;
    }
    qcv_get.notify_all();
    for (auto& t : pool) t.join();
    pool.clear();
  };
  // Joins the workers on every exit path (a parse error on the main thread must not leave them blocked).
  struct PoolGuard {
    std::function<void()> f;
    ~PoolGuard() { f(); }
  } guard{stop_pool};
  auto start_pool = [&]() {
    for (int t = 0; t < o.threads; ++t)
      pool.emplace_back([&]() {
        for (;;) {
          std::pair<long, std::string> item;
          {
            std::unique_lock<std::mutex> lk(qmu);
            qcv_get.wait(lk, [&] { return done || !queue.empty(); });
            if (queue.empty()) break;
            item = std::move(queue.front());
            queue.pop_front();
          }
          qcv_put.notify_one();
          BlockResult r = check_block(item.first, item.second, sh, o.tol, o.symmetrize_pmp);
          std::lock_guard<std::mutex> lk(res_mu);
          results.push_back(std::move(r));
        }
        flint_cleanup();
      });
  };
  auto push = [&](long idx, std::string&& text) {
    std::unique_lock<std::mutex> lk(qmu);
    qcv_put.wait(lk, [&] { return queue.size() < qmax; });
    queue.emplace_back(idx, std::move(text));
    qcv_get.notify_one();
  };
  auto stream_blocks = [&](Src& s) {
    for_each_element(s, [&](Src& e) {
      skip_ws(e);
      std::string text;
      e.capture(&text);
      skip_value(e);
      e.capture(nullptr);
      push(nblocks++, std::move(text));
    });
  };

  auto open = [&]() {
    FILE* f = std::fopen(o.pmp.c_str(), "rb");
    if (!f) fail("cannot open " + o.pmp + ": " + std::strerror(errno));
    static std::vector<char> buf(1 << 22);
    std::setvbuf(f, buf.data(), _IOFBF, buf.size());
    return f;
  };

  bool processed = false;
  {
    FILE* f = open();
    Src s(f);
    for_each_member(s, [&](const std::string& key, Src& v) {
      if (key == "objective") obj = parse_scalar_array(v);
      else if (key == "normalization") norm = parse_scalar_array(v);
      else if (key == "PositiveMatrixWithPrefactorArray" && !obj.empty() && !norm.empty()) {
        setup_z();
        start_pool();
        stream_blocks(v);
        processed = true;
      } else {
        skip_value(v);
      }
    });
    std::fclose(f);
  }
  if (!processed) {
    setup_z();
    start_pool();
    FILE* f = open();
    Src s(f);
    for_each_member(s, [&](const std::string& key, Src& v) {
      if (key == "PositiveMatrixWithPrefactorArray") { stream_blocks(v); processed = true; }
      else skip_value(v);
    });
    std::fclose(f);
    if (!processed) fail("pmp.json has no 'PositiveMatrixWithPrefactorArray'");
  }
  stop_pool();
  g_status.t.l1 = now_sec() - t_l1_0 - g_status.t.hash;  // PMP streaming is fused with the Level 1 block checks
  std::sort(results.begin(), results.end(), [](const BlockResult& a, const BlockResult& b) { return a.index < b.index; });

  // The PMP maximizes b_raw . z. To minimize, negate the objective in the input.
  Ball objv, c;
  for (long a = 0; a < sh.nz; ++a) {
    parse_decimal(c.get(), obj[a], o.prec, "objective");
    arb_addmul(objv.get(), c.get(), sh.z[a].get(), o.prec);
  }

  // ---- report
  long n_err = 0, n_pd = 0, n_tau = 0, n_zero = 0, n_unc = 0, n_fail = 0, n_def = 0, n_asym = 0;
  std::vector<long> by_m;
  for (const auto& r : results) {
    if (r.m >= static_cast<long>(by_m.size())) by_m.resize(r.m + 1, 0);
    if (r.m > 0) ++by_m[r.m];
    if (!r.error.empty()) { ++n_err; continue; }
    if (r.asym) ++n_asym;
    switch (r.status) {
      case Status::PD: ++n_pd; break;
      case Status::PSD_TAU: ++n_tau; break;
      case Status::ZERO: ++n_zero; break;
      case Status::UNCERTIFIED: ++n_unc; break;
    }
    if (r.status == Status::UNCERTIFIED || r.viol_ub > o.tol) ++n_fail;
    if (r.definitely_violated) ++n_def;
  }

  std::printf("sdp0-verify (Level 1: dual feasibility of y, Arb %ld bits)\n", static_cast<long>(o.prec));
  std::printf("  pmp: %s\n  y:   %s\n", o.pmp.c_str(), o.y.c_str());
  std::printf("  N = %ld free variables, %ld blocks:", sh.nz - 1, nblocks);
  for (size_t m = 1; m < by_m.size(); ++m)
    if (by_m[m]) std::printf(" %ld x (%zux%zu)", by_m[m], m, m);
  std::printf("\n");
  char* os = arb_get_str(objv.get(), 40, 0);
  std::printf("  objective b.z = %s\n", os);
  flint_free(os);
  bool obj_mismatch = false;
  if (!o.out.empty()) {
    std::ifstream f(o.out);
    if (!f) fail("cannot read " + o.out);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string text = ss.str();
    std::printf("  out.txt terminateReason = \"%s\"\n", out_field(text, "terminateReason").c_str());
    // b.z must equal the solver's dualObjective up to the digits it printed (the solver's dual
    // objective is b_raw . z by definition). A mismatch means the y <-> z convention or the
    // objective differs between the solver and this checker, so it fails the check.
    // primalObjective differs from b.z by the duality gap and is reported for information only.
    for (const char* key : {"dualObjective", "primalObjective"}) {
      const bool is_dual = std::string(key) == "dualObjective";
      const std::string v = out_field(text, key);
      if (v.empty()) {
        std::printf("  out.txt has no %s\n", key);
        if (is_dual) obj_mismatch = true;
        continue;
      }
      Ball ref, diff, den;
      parse_decimal(ref.get(), v, o.prec, key);
      arb_sub(diff.get(), objv.get(), ref.get(), o.prec);
      arb_abs(den.get(), ref.get());
      Ball one;
      arb_one(one.get());
      arb_max(den.get(), den.get(), one.get(), o.prec);
      arb_div(diff.get(), diff.get(), den.get(), o.prec);
      const double rel = abs_ub(diff.get());
      const bool bad = is_dual && !(rel <= o.objtol);
      if (bad) obj_mismatch = true;
      std::printf("  |b.z - %s| / max(1, |%s|) <= %.3e%s\n", key, key, rel,
                  bad ? "   MISMATCH (> --objtol): y <-> z convention or objective differs" : "");
    }
  }
  std::printf("  blocks: %ld certified PD, %ld PSD up to tau, %ld zero, %ld uncertified, %ld errors\n", n_pd, n_tau, n_zero,
              n_unc, n_err);
  if (n_asym) std::printf("  WARNING: %ld blocks have M_rc != M_cr (triangles averaged)\n", n_asym);
  double worst = 0;
  for (const auto& r : results)
    if (r.error.empty()) worst = std::max(worst, r.viol_ub);
  std::printf("  worst certified violation: lambda_min(M_j / 2^e_j) >= -%.3e\n", worst);
  std::printf("  tolerance %.3e: %ld blocks exceed it", o.tol, n_fail);
  if (n_def) std::printf(" (%ld certainly violate it)", n_def);
  std::printf("\n");
  // Exact dual feasibility: every block certified lambda_min >= 0 (PD, zero, or closed-form bound 0).
  // Only then is b.z a rigorous lower bound on the optimum; a pass within --tol is not.
  long n_exact = 0;
  for (const auto& r : results)
    if (r.error.empty() && r.status != Status::UNCERTIFIED && r.viol_ub == 0) ++n_exact;
  const bool exact_dual = n_err == 0 && n_exact == static_cast<long>(results.size());
  if (exact_dual)
    std::printf("  EXACT DUAL FEASIBILITY CERTIFIED: all %ld blocks have lambda_min >= 0, so b.z is a rigorous lower bound\n",
                n_exact);
  else if (n_err == 0 && n_fail == 0)
    std::printf("  TOLERANCE PASS ONLY: %ld of %zu blocks certified lambda_min >= 0; b.z is NOT a rigorous lower bound\n",
                n_exact, results.size());

  std::vector<const BlockResult*> order;
  for (const auto& r : results) order.push_back(&r);
  std::sort(order.begin(), order.end(), [](const BlockResult* a, const BlockResult* b) {
    if (a->error.empty() != b->error.empty()) return !a->error.empty();
    if (a->viol_ub != b->viol_ub) return a->viol_ub > b->viol_ub;
    // Among blocks with equal bounds (e.g. all certified PD), show the tightest closed-form ones first.
    const double la = a->exact_lambda ? a->lambda_rel : INFINITY, lb = b->exact_lambda ? b->lambda_rel : INFINITY;
    if (la != lb) return la < lb;
    return a->index < b->index;
  });
  const int k = std::min<int>(o.worst, static_cast<int>(order.size()));
  if (k > 0) {
    std::printf("  worst %d blocks (index, size, status, violation bound, lambda_min/2^e if closed form, log2 scale):\n", k);
    for (int i = 0; i < k; ++i) {
      const BlockResult& r = *order[i];
      if (!r.error.empty()) {
        std::printf("    %8ld  ERROR %s\n", r.index, r.error.c_str());
        continue;
      }
      std::printf("    %8ld  %2ldx%-2ld %-11s %.3e", r.index, r.m, r.m, status_name(r), r.viol_ub);
      if (r.exact_lambda) std::printf("  %+.6e", r.lambda_rel); else std::printf("  %13s", "-");
      std::printf("  %ld\n", r.scale_exp);
    }
  }
  if (!o.report.empty()) {
    std::FILE* f = std::fopen(o.report.c_str(), "w");
    if (!f) fail("cannot write " + o.report);
    std::fprintf(f, "block\tm\tstatus\tviol_ub_rel\tlambda_min_rel\tlog2_scale\tasym_pairs\terror\n");
    for (const auto& r : results) {
      std::fprintf(f, "%ld\t%ld\t%s\t%.6e\t", r.index, r.m, status_name(r), r.viol_ub);
      if (r.exact_lambda) std::fprintf(f, "%.17e", r.lambda_rel); else std::fprintf(f, "NA");
      std::fprintf(f, "\t%ld\t%ld\t%s\n", r.scale_exp, r.asym, r.error.c_str());
    }
    std::fclose(f);
  }
  g_status.l1_exact = exact_dual;
  g_status.l1_tolerance_only = !exact_dual && n_err == 0 && n_fail == 0;
  g_status.obj_mismatch = obj_mismatch;
  if (n_err) return 2;
  int rc = (n_fail || obj_mismatch) ? 1 : 0;
  if (!o.X.empty()) {
    std::printf("\n");
    std::string t_cert;
    if (run_level2(o, sh.nz, obj, norm, &t_cert) != 0) {
      rc = 1;
    } else {
      g_status.l2_certified = true;
      if (exact_dual && !obj_mismatch) {
        // Outward width: [t] - [b.z] in Arb; its upper endpoint (rounded up) is reported and compared.
        Ball tb, w;
        parse_decimal(tb.get(), out_field_file(o.out, "primalObjective"), o.prec, "primalObjective");
        arb_sub(w.get(), tb.get(), objv.get(), o.prec);
        arf_t ub;
        arf_init(ub);
        arb_get_ubound_arf(ub, w.get(), o.prec);
        char* ubs = arf_get_str(ub, 20);
        char* lo = arb_get_str(objv.get(), 40, 0);
        std::printf("\nRIGOROUS BRACKET: %s <= optimum <= %s   (width <= %.3e)\n", lo, t_cert.c_str(), abs_ub(w.get()));
        g_status.bracket = true;
        g_status.lo = lo;
        g_status.hi = t_cert;
        g_status.width_ub = ubs;
        flint_free(lo);
        if (!o.max_width.empty()) {
          Ball mw;
          parse_decimal(mw.get(), o.max_width, o.prec, "--max-bracket-width");
          g_status.max_width = o.max_width;
          // Pass only if every point of the width enclosure is <= every point of the limit's enclosure.
          g_status.width_ok = arb_le(w.get(), mw.get());
          std::printf("BRACKET WIDTH %s: outward width <= %s, limit %s\n", g_status.width_ok ? "PASS" : "FAIL", ubs,
                      o.max_width.c_str());
          if (!g_status.width_ok) rc = 1;
        }
        flint_free(ubs);
        arf_clear(ub);
      } else {
        std::printf("\nNo rigorous bracket: Level 2 upper bound is certified, but Level 1 is %s.\n",
                    obj_mismatch ? "inconsistent with out.txt" :
                    n_fail ? "outside tolerance or uncertified" : "a tolerance pass only");
      }
    }
  }
  if (o.require_bracket && !g_status.bracket) {
    std::printf("REQUIRE-BRACKET FAIL: no rigorous bracket (Level 1 exact: %s, Level 2 certified: %s)\n",
                g_status.l1_exact ? "yes" : "no", g_status.l2_certified ? "yes" : "no");
    rc = 1;
  }
  if (o.require_bracket && rc == 0) std::printf("REQUIRE-BRACKET PASS\n");
  const Timing& T = g_status.t;
  std::printf("TIMING: read_sec=%.3f hash_sec=%.3f l1_sec=%.3f l2_gram_build_sec=%.3f l2_gram_solve_sec=%.3f "
              "l2_psd_check_sec=%.3f\n", T.read, T.hash, T.l1, T.l2_gram_build, T.l2_gram_solve, T.l2_psd_check);
  return rc;
}

}  // namespace

int main(int argc, char** argv) {
  int rc;
  std::string status_path;
  try {
    const Options o = parse_args(argc, argv);
    status_path = o.status_json;
    rc = run(o);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "sdp0-verify: error: %s\n", e.what());
    g_status.error = e.what();
    rc = 2;
  }
  // A requested report that cannot be published is a failure: a gate must never read a stale or missing one.
  if (!write_status_json(status_path, rc) && rc == 0) rc = 2;
  flint_cleanup_master();
  return rc;
}
