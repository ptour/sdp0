#include "sdp0/hash.hpp"
#include "sdp0/parallel.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace sdp0 {
namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U};

inline uint32_t rotr32(uint32_t x, uint32_t n) noexcept { return (x >> n) | (x << (32U - n)); }

void hash_packed_rows(Sha256& h, const PackedMatrix& pm, size_t max_rows) {
  const size_t rows = (max_rows <= pm.rows()) ? max_rows : pm.rows();
  h.update_u64(static_cast<uint64_t>(rows));
  h.update_u64(static_cast<uint64_t>(pm.cols()));
  h.update_i64(static_cast<int64_t>(pm.prec_bits()));
  if (rows > 0 && pm.cols() > 0 && pm.raw_words() != nullptr) {
    const size_t nwords = rows * pm.cols() * pm.stride_words();
    h.update(pm.raw_words(), nwords * sizeof(uint64_t));
  }
}

void hash_bigmat_rows(Sha256& h, const BigMat& M, size_t max_rows, mpz_t ztmp) {
  const size_t rows = (max_rows <= M.rows) ? max_rows : M.rows;
  h.update_u64(static_cast<uint64_t>(rows));
  h.update_u64(static_cast<uint64_t>(M.cols));
  for (size_t r = 0; r < rows; ++r) {
    for (size_t c = 0; c < M.cols; ++c) {
      h.update_bigfloat(M(r, c), ztmp);
    }
  }
}

std::array<uint8_t, 32> hash_psd_block(const PsdBlock& blk) {
  Sha256 h;
  mpz_t ztmp;
  mpz_init(ztmp);
  h.update_u64(static_cast<uint64_t>(blk.orig_block_index));
  h.update_u64(static_cast<uint64_t>(blk.dim));
  h.update_u64(static_cast<uint64_t>(blk.num_rows));
  h.update_u64(static_cast<uint64_t>(blk.compressed_rows));
  h.update_u8(blk.is_compressed ? 1U : 0U);
  h.update_bigfloat(blk.prefactor_const, ztmp);
  h.update_bigvec(blk.c, ztmp);
  if (blk.is_compressed) {
    h.update_u64(static_cast<uint64_t>(blk.E_rep.size()));
    for (int32_t rep : blk.E_rep) h.update_i32(rep);
    h.update_bigvec(blk.E_lambda, ztmp);
  }
  if (!blk.B_packed.empty()) {
    h.update_u8(1U);
    h.update_packed(blk.B_packed);
  } else {
    h.update_u8(0U);
    hash_bigmat_rows(h, blk.B, blk.B.rows, ztmp);
  }
  mpz_clear(ztmp);
  return h.finalize();
}

}  // namespace

Sha256::Sha256() {
  state_[0] = 0x6a09e667U;
  state_[1] = 0xbb67ae85U;
  state_[2] = 0x3c6ef372U;
  state_[3] = 0xa54ff53aU;
  state_[4] = 0x510e527fU;
  state_[5] = 0x9b05688cU;
  state_[6] = 0x1f83d9abU;
  state_[7] = 0x5be0cd19U;
}

void Sha256::transform(const uint8_t block[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
           (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
           (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
           (static_cast<uint32_t>(block[4 * i + 3]));
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }

  uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
  uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
    const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }

  state_[0] += a;
  state_[1] += b;
  state_[2] += c;
  state_[3] += d;
  state_[4] += e;
  state_[5] += f;
  state_[6] += g;
  state_[7] += h;
}

void Sha256::update(const void* data, size_t len) {
  if (finalized_) throw std::runtime_error("Sha256::update called after finalize");
  const auto* ptr = static_cast<const uint8_t*>(data);
  bit_len_ += static_cast<uint64_t>(len) * 8ULL;
  if (buf_len_ > 0) {
    const size_t take = std::min(len, 64 - buf_len_);
    std::memcpy(buf_ + buf_len_, ptr, take);
    buf_len_ += take;
    ptr += take;
    len -= take;
    if (buf_len_ == 64) {
      transform(buf_);
      buf_len_ = 0;
    }
  }
  while (len >= 64) {
    transform(ptr);
    ptr += 64;
    len -= 64;
  }
  if (len > 0) {
    std::memcpy(buf_, ptr, len);
    buf_len_ = len;
  }
}

void Sha256::update_u8(uint8_t v) { update(&v, 1); }
void Sha256::update_i8(int8_t v) { update(&v, 1); }

void Sha256::update_i32(int32_t v) {
  update_u32(static_cast<uint32_t>(v));
}

void Sha256::update_u32(uint32_t v) {
  uint8_t b[4] = {static_cast<uint8_t>(v & 0xffU), static_cast<uint8_t>((v >> 8) & 0xffU),
                  static_cast<uint8_t>((v >> 16) & 0xffU), static_cast<uint8_t>((v >> 24) & 0xffU)};
  update(b, 4);
}

void Sha256::update_i64(int64_t v) { update_u64(static_cast<uint64_t>(v)); }

void Sha256::update_u64(uint64_t v) {
  uint8_t b[8];
  for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffULL);
  update(b, 8);
}

void Sha256::update_bigfloat(const BigFloat& x, mpz_t ztmp) {
  if (x.is_zero()) {
    update_i8(0);
    return;
  }
  const int8_t tag = (x.sgn() < 0) ? -1 : 1;
  mpfr_exp_t exp = mpfr_get_z_2exp(ztmp, x.raw());
  mpz_abs(ztmp, ztmp);
  const uint32_t nlimbs = static_cast<uint32_t>(mpz_size(ztmp));
  update_i8(tag);
  update_i64(static_cast<int64_t>(exp));
  update_u32(nlimbs);
  if (nlimbs > 0) {
    update(mpz_limbs_read(ztmp), static_cast<size_t>(nlimbs) * sizeof(mp_limb_t));
  }
}

void Sha256::update_bigvec(const BigVec& v, mpz_t ztmp) {
  update_u64(static_cast<uint64_t>(v.size()));
  for (size_t i = 0; i < v.size(); ++i) update_bigfloat(v[i], ztmp);
}

void Sha256::update_packed(const PackedMatrix& pm) { hash_packed_rows(*this, pm, pm.rows()); }

std::array<uint8_t, 32> Sha256::finalize() {
  if (!finalized_) {
    buf_[buf_len_++] = 0x80U;
    if (buf_len_ > 56) {
      std::memset(buf_ + buf_len_, 0, 64 - buf_len_);
      transform(buf_);
      buf_len_ = 0;
    }
    std::memset(buf_ + buf_len_, 0, 56 - buf_len_);
    for (int i = 0; i < 8; ++i) {
      buf_[56 + i] = static_cast<uint8_t>((bit_len_ >> (56 - 8 * i)) & 0xffULL);
    }
    transform(buf_);
    finalized_ = true;
  }
  std::array<uint8_t, 32> out{};
  for (int i = 0; i < 8; ++i) {
    out[4 * i] = static_cast<uint8_t>((state_[i] >> 24) & 0xffU);
    out[4 * i + 1] = static_cast<uint8_t>((state_[i] >> 16) & 0xffU);
    out[4 * i + 2] = static_cast<uint8_t>((state_[i] >> 8) & 0xffU);
    out[4 * i + 3] = static_cast<uint8_t>(state_[i] & 0xffU);
  }
  return out;
}

std::string Sha256::finalize_hex() {
  const auto d = finalize();
  return bytes_to_hex(d.data(), d.size());
}

std::string bytes_to_hex(const uint8_t* data, size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(len * 2, '0');
  for (size_t i = 0; i < len; ++i) {
    out[2 * i] = kHex[(data[i] >> 4) & 0x0fU];
    out[2 * i + 1] = kHex[data[i] & 0x0fU];
  }
  return out;
}

std::string u64_to_hex(uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
  return std::string(buf);
}

std::string sha256_bytes_hex(const void* data, size_t len) {
  Sha256 h;
  h.update(data, len);
  return h.finalize_hex();
}

std::string sha256_file_hex(const std::string& path) {
  std::ifstream is(path, std::ios::binary);
  if (!is) throw std::runtime_error("sha256_file_hex: cannot open " + path);
  Sha256 h;
  std::vector<char> buf(1U << 20);
  while (is) {
    is.read(buf.data(), static_cast<std::streamsize>(buf.size()));
    const std::streamsize n = is.gcount();
    if (n > 0) h.update(buf.data(), static_cast<size_t>(n));
  }
  if (!is.eof() && is.fail()) {
    throw std::runtime_error("sha256_file_hex: read error on " + path);
  }
  return h.finalize_hex();
}

std::array<uint8_t, 32> problem_prefix_content_sha256_bytes(const SdpProblem& problem,
                                                            size_t lp_prefix, size_t psd_prefix,
                                                            int num_threads) {
  if (lp_prefix > problem.lp_c.size() || psd_prefix > problem.psd_blocks.size()) {
    throw std::runtime_error("problem_prefix_content_sha256: prefix exceeds problem size");
  }
  Sha256 hdr;
  mpz_t ztmp;
  mpz_init(ztmp);
  hdr.update("SDP0_PROB_HDR_V1", 16);
  hdr.update_i64(static_cast<int64_t>(problem.prec_bits));
  hdr.update_u64(static_cast<uint64_t>(problem.num_vars));
  hdr.update_u64(static_cast<uint64_t>(problem.pivot_index));
  hdr.update_bigfloat(problem.obj_constant, ztmp);
  hdr.update_bigvec(problem.b, ztmp);

  hdr.update_u64(static_cast<uint64_t>(lp_prefix));
  for (size_t k = 0; k < lp_prefix; ++k) {
    const uint64_t orig = (k < problem.lp_orig_block_indices.size())
                              ? static_cast<uint64_t>(problem.lp_orig_block_indices[k])
                              : static_cast<uint64_t>(k);
    hdr.update_u64(orig);
    if (k < problem.lp_prefactor_const.size()) {
      hdr.update_bigfloat(problem.lp_prefactor_const[k], ztmp);
    } else {
      hdr.update_i8(0);
    }
    hdr.update_bigfloat(problem.lp_c[k], ztmp);
  }
  if (!problem.lp_B_packed.empty()) {
    hdr.update_u8(1U);
    hash_packed_rows(hdr, problem.lp_B_packed, lp_prefix);
  } else {
    hdr.update_u8(0U);
    hash_bigmat_rows(hdr, problem.lp_B, lp_prefix, ztmp);
  }
  mpz_clear(ztmp);
  const auto h_hdr = hdr.finalize();

  std::vector<std::array<uint8_t, 32>> blk_hashes(psd_prefix);
  if (psd_prefix > 0) {
    parallel_for_dynamic(psd_prefix, num_threads, [&](int, size_t j) {
      blk_hashes[j] = hash_psd_block(problem.psd_blocks[j]);
    });
  }

  Sha256 root;
  root.update("SDP0_PROB_MERKLE_V1", 19);
  root.update(h_hdr.data(), h_hdr.size());
  root.update_u64(static_cast<uint64_t>(psd_prefix));
  for (size_t j = 0; j < psd_prefix; ++j) {
    root.update(blk_hashes[j].data(), blk_hashes[j].size());
  }
  return root.finalize();
}

std::array<uint8_t, 32> problem_content_sha256_bytes(const SdpProblem& problem, int num_threads) {
  return problem_prefix_content_sha256_bytes(problem, problem.lp_c.size(),
                                             problem.psd_blocks.size(), num_threads);
}

std::string problem_content_sha256_hex(const SdpProblem& problem, int num_threads) {
  const auto d = problem_content_sha256_bytes(problem, num_threads);
  return bytes_to_hex(d.data(), d.size());
}

}  // namespace sdp0
