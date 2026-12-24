#pragma once

#include "sdp0/packed.hpp"
#include "sdp0/problem.hpp"
#include "sdp0/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace sdp0 {

// Minimal self-contained FIPS 180-4 SHA-256 hasher (zero external dependencies).
class Sha256 {
 public:
  Sha256();

  void update(const void* data, size_t len);
  void update_u8(uint8_t v);
  void update_i8(int8_t v);
  void update_i32(int32_t v);
  void update_u32(uint32_t v);
  void update_i64(int64_t v);
  void update_u64(uint64_t v);
  void update_bigfloat(const BigFloat& x, mpz_t ztmp);
  void update_bigvec(const BigVec& v, mpz_t ztmp);
  void update_packed(const PackedMatrix& pm);

  std::array<uint8_t, 32> finalize();
  std::string finalize_hex();

 private:
  void transform(const uint8_t block[64]);

  uint32_t state_[8];
  uint64_t bit_len_ = 0;
  uint8_t buf_[64];
  size_t buf_len_ = 0;
  bool finalized_ = false;
};

std::string bytes_to_hex(const uint8_t* data, size_t len);
std::string u64_to_hex(uint64_t v);
std::string sha256_bytes_hex(const void* data, size_t len);
std::string sha256_file_hex(const std::string& path);

// Deterministic thread-count-independent Merkle SHA-256 digest of the full loaded SdpProblem
// (covers pivot, dimensions, objective, LP rows, and all PSD blocks including sparse E & B_packed).
std::array<uint8_t, 32> problem_content_sha256_bytes(const SdpProblem& problem,
                                                     int num_threads = 1);
std::string problem_content_sha256_hex(const SdpProblem& problem, int num_threads = 1);

// Deterministic Merkle SHA-256 digest over a prefix of LP and PSD blocks (for block-addition
// prefix verification).
std::array<uint8_t, 32> problem_prefix_content_sha256_bytes(const SdpProblem& problem,
                                                            size_t lp_prefix, size_t psd_prefix,
                                                            int num_threads = 1);

}  // namespace sdp0
