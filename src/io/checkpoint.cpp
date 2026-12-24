#include "sdp0/hash.hpp"
#include "sdp0/io.hpp"
#include "sdp0/ipm.hpp"

#include <gmp.h>
#include <mpfr.h>

#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdp0 {
namespace {

constexpr char kCkptMagic[16] = {'S', 'D', 'P', '0', '_', 'C', 'K', 'P',
                                 'T', '_', 'V', '1', '\0', '\0', '\0', '\0'};
constexpr uint64_t kCkptVersionV1 = 1;
constexpr uint64_t kCkptVersion = 2;
constexpr const char* kCkptFilename = "checkpoint.sdp0";

uint64_t fnv1a_mix(uint64_t h, uint64_t v) noexcept {
  for (int b = 0; b < 8; ++b) {
    h ^= (v >> (8 * b)) & 0xFFULL;
    h *= 1099511628211ULL;
  }
  return h;
}

template <class T>
void write_pod(std::ostream& os, const T& v) {
  os.write(reinterpret_cast<const char*>(&v), sizeof(T));
  if (!os) throw std::runtime_error("checkpoint write error");
}

template <class T>
void read_pod(std::istream& is, T& v) {
  is.read(reinterpret_cast<char*>(&v), sizeof(T));
  if (!is) throw std::runtime_error("checkpoint truncated or read error");
}

void write_bigfloat(std::ostream& os, const BigFloat& x, mpz_t ztmp) {
  if (x.is_nan() || x.is_inf()) {
    throw std::runtime_error("checkpoint: cannot serialize NaN/Inf");
  }
  if (x.is_zero()) {
    const int8_t tag = 0;
    write_pod(os, tag);
    return;
  }
  const int8_t tag = (x.sgn() < 0) ? -1 : 1;
  mpfr_exp_t exp = mpfr_get_z_2exp(ztmp, x.raw());
  mpz_abs(ztmp, ztmp);
  const int64_t exp64 = static_cast<int64_t>(exp);
  const uint32_t nlimbs = static_cast<uint32_t>(mpz_size(ztmp));
  write_pod(os, tag);
  write_pod(os, exp64);
  write_pod(os, nlimbs);
  if (nlimbs > 0) {
    os.write(reinterpret_cast<const char*>(mpz_limbs_read(ztmp)),
             static_cast<std::streamsize>(nlimbs * sizeof(mp_limb_t)));
    if (!os) throw std::runtime_error("checkpoint write error");
  }
}

void read_bigfloat(std::istream& is, BigFloat& x, long target_prec, mpz_t ztmp) {
  x.set_prec_zero(target_prec);
  int8_t tag = 0;
  read_pod(is, tag);
  if (tag == 0) {
    x.set_zero();
    return;
  }
  if (tag != 1 && tag != -1) {
    throw std::runtime_error("checkpoint: invalid BigFloat sign tag");
  }
  int64_t exp64 = 0;
  uint32_t nlimbs = 0;
  read_pod(is, exp64);
  read_pod(is, nlimbs);
  if (nlimbs > (1U << 20)) {
    throw std::runtime_error("checkpoint: unreasonable limb count");
  }
  mp_limb_t* dst = mpz_limbs_write(ztmp, nlimbs);
  if (nlimbs > 0) {
    is.read(reinterpret_cast<char*>(dst),
            static_cast<std::streamsize>(nlimbs * sizeof(mp_limb_t)));
    if (!is) throw std::runtime_error("checkpoint truncated while reading limbs");
  }
  mpz_limbs_finish(ztmp, static_cast<mp_size_t>(nlimbs));
  if (tag < 0) mpz_neg(ztmp, ztmp);
  mpfr_set_z_2exp(x.raw(), ztmp, static_cast<mpfr_exp_t>(exp64), MPFR_RNDN);
}

void write_bigvec(std::ostream& os, const BigVec& v, mpz_t ztmp) {
  const uint64_t n = v.size();
  write_pod(os, n);
  for (size_t i = 0; i < v.size(); ++i) write_bigfloat(os, v[i], ztmp);
}

void read_bigvec(std::istream& is, BigVec& v, size_t expected_n, long target_prec, mpz_t ztmp) {
  uint64_t n = 0;
  read_pod(is, n);
  if (n != expected_n) throw std::runtime_error("checkpoint: vector length mismatch");
  v.resize(expected_n, target_prec);
  for (size_t i = 0; i < expected_n; ++i) read_bigfloat(is, v[i], target_prec, ztmp);
}

void write_bigmat_sym(std::ostream& os, const BigMat& M, mpz_t ztmp) {
  const uint64_t m = M.rows;
  write_pod(os, m);
  for (size_t r = 0; r < m; ++r) {
    for (size_t c = 0; c <= r; ++c) write_bigfloat(os, M(r, c), ztmp);
  }
}

void read_bigmat_sym(std::istream& is, BigMat& M, size_t expected_m, long target_prec, mpz_t ztmp) {
  uint64_t m = 0;
  read_pod(is, m);
  if (m != expected_m) throw std::runtime_error("checkpoint: matrix dimension mismatch");
  M.resize(expected_m, expected_m, target_prec);
  for (size_t r = 0; r < expected_m; ++r) {
    for (size_t c = 0; c <= r; ++c) {
      read_bigfloat(is, M(r, c), target_prec, ztmp);
      if (r != c) mpfr_set(M(c, r).raw(), M(r, c).raw(), MPFR_RNDN);
    }
  }
}

}  // namespace

uint64_t problem_structure_hash(const SdpProblem& problem) {
  uint64_t h = 14695981039346656037ULL;
  h = fnv1a_mix(h, problem.num_vars);
  h = fnv1a_mix(h, problem.pivot_index);
  h = fnv1a_mix(h, problem.total_blocks);
  h = fnv1a_mix(h, problem.lp_c.size());
  h = fnv1a_mix(h, problem.psd_blocks.size());
  for (const auto& blk : problem.psd_blocks) {
    h = fnv1a_mix(h, blk.dim);
    h = fnv1a_mix(h, blk.num_rows);
  }
  return h;
}

CheckpointProbe probe_checkpoint_dir(const std::string& dir) {
  namespace fs = std::filesystem;
  const fs::path p(dir);
  if (!fs::exists(p)) return CheckpointProbe::Missing;
  if (!fs::is_directory(p)) return CheckpointProbe::InvalidOrForeign;

  const fs::path ckpt_file = p / kCkptFilename;
  if (fs::is_regular_file(ckpt_file)) {
    std::ifstream is(ckpt_file, std::ios::binary);
    char magic[16] = {};
    if (is && is.read(magic, 16) && std::memcmp(magic, kCkptMagic, 16) == 0) {
      return CheckpointProbe::ValidSdp0;
    }
    return CheckpointProbe::InvalidOrForeign;
  }

  // Directory exists without checkpoint.sdp0: empty => Missing (fresh dir), non-empty => Foreign.
  for (const auto& entry : fs::directory_iterator(p)) {
    (void)entry;
    return CheckpointProbe::InvalidOrForeign;
  }
  return CheckpointProbe::Missing;
}

const char* checkpoint_load_mode_name(CheckpointLoadMode mode) noexcept {
  switch (mode) {
    case CheckpointLoadMode::AutoResumeExact:
      return "AUTO_RESUME_EXACT";
    case CheckpointLoadMode::ExplicitWarmStart:
      return "EXPLICIT_WARM_START";
    case CheckpointLoadMode::BlockAdditionWarmStart:
      return "BLOCK_ADDITION_WARM_START";
  }
  return "AUTO_RESUME_EXACT";
}

void write_checkpoint(const std::string& ckpt_dir, const SdpProblem& problem,
                      const SolverState& state, long prec_bits, int num_threads) {
  namespace fs = std::filesystem;
  if (!state.valid) throw std::runtime_error("write_checkpoint: SolverState is not valid");
  fs::create_directories(ckpt_dir);

  const fs::path final_path = fs::path(ckpt_dir) / kCkptFilename;
  const fs::path tmp_path = fs::path(ckpt_dir) / (std::string(kCkptFilename) + ".tmp");

  std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
  if (!os) throw std::runtime_error("cannot open checkpoint for writing: " + tmp_path.string());

  os.write(kCkptMagic, 16);
  write_pod(os, kCkptVersion);
  const uint64_t shash = problem_structure_hash(problem);
  write_pod(os, shash);
  const int64_t pbits = static_cast<int64_t>(prec_bits);
  const uint64_t limb_bits = static_cast<uint64_t>(GMP_NUMB_BITS);
  const uint64_t nvars = problem.num_vars;
  const uint64_t nlp = problem.lp_c.size();
  const uint64_t npsd = problem.psd_blocks.size();
  write_pod(os, pbits);
  write_pod(os, limb_bits);
  write_pod(os, nvars);
  write_pod(os, nlp);
  write_pod(os, npsd);

  // V2 identity & coordinate/block mapping metadata.
  const uint64_t pivot = problem.pivot_index;
  write_pod(os, pivot);
  const std::array<uint8_t, 32> chash = problem_content_sha256_bytes(problem, num_threads);
  os.write(reinterpret_cast<const char*>(chash.data()), static_cast<std::streamsize>(chash.size()));
  if (!os) throw std::runtime_error("checkpoint write error (content hash)");
  for (size_t k = 0; k < problem.lp_c.size(); ++k) {
    const uint64_t orig = (k < problem.lp_orig_block_indices.size())
                              ? static_cast<uint64_t>(problem.lp_orig_block_indices[k])
                              : static_cast<uint64_t>(k);
    write_pod(os, orig);
  }
  for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
    const uint64_t orig = static_cast<uint64_t>(problem.psd_blocks[j].orig_block_index);
    const uint64_t dim = static_cast<uint64_t>(problem.psd_blocks[j].dim);
    const uint64_t nrows = static_cast<uint64_t>(problem.psd_blocks[j].num_rows);
    write_pod(os, orig);
    write_pod(os, dim);
    write_pod(os, nrows);
  }

  mpz_t ztmp;
  mpz_init(ztmp);
  try {
    write_bigvec(os, state.y, ztmp);
    write_bigvec(os, state.x_lp, ztmp);
    write_bigvec(os, state.X_lp, ztmp);
    write_bigvec(os, state.Y_lp, ztmp);
    for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
      write_bigvec(os, state.x_psd[j], ztmp);
      write_bigmat_sym(os, state.X_psd[j], ztmp);
      write_bigmat_sym(os, state.Y_psd[j], ztmp);
    }
  } catch (...) {
    mpz_clear(ztmp);
    throw;
  }
  mpz_clear(ztmp);

  os.flush();
  if (!os) throw std::runtime_error("checkpoint flush failed: " + tmp_path.string());
  os.close();
  fs::rename(tmp_path, final_path);
}

CheckpointLoadInfo read_checkpoint(const std::string& ckpt_dir, const SdpProblem& problem,
                                   SolverState& state_out, long target_prec_bits,
                                   CheckpointLoadMode mode, const std::string& omega_p,
                                   const std::string& omega_d, int num_threads) {
  namespace fs = std::filesystem;
  const fs::path file_path = fs::path(ckpt_dir) / kCkptFilename;
  if (!fs::is_regular_file(file_path)) {
    throw std::runtime_error("not a valid SDP0 checkpoint directory (missing " +
                             std::string(kCkptFilename) + "): " + ckpt_dir);
  }
  std::ifstream is(file_path, std::ios::binary);
  if (!is) throw std::runtime_error("cannot open checkpoint: " + file_path.string());

  char magic[16] = {};
  is.read(magic, 16);
  if (!is || std::memcmp(magic, kCkptMagic, 16) != 0) {
    throw std::runtime_error("invalid SDP0 checkpoint magic header in " + ckpt_dir);
  }

  uint64_t ver = 0, shash = 0, limb_bits = 0, nvars = 0, nlp = 0, npsd = 0;
  int64_t pbits = 0;
  read_pod(is, ver);
  if (ver != kCkptVersion && ver != kCkptVersionV1) {
    throw std::runtime_error("unsupported SDP0 checkpoint version in " + ckpt_dir);
  }
  read_pod(is, shash);
  const uint64_t expected_shash = problem_structure_hash(problem);
  if (mode != CheckpointLoadMode::BlockAdditionWarmStart && shash != expected_shash) {
    throw std::runtime_error("SDP0 checkpoint structure hash mismatch in " + ckpt_dir);
  }
  read_pod(is, pbits);
  read_pod(is, limb_bits);
  if (limb_bits != static_cast<uint64_t>(GMP_NUMB_BITS)) {
    throw std::runtime_error("SDP0 checkpoint limb-width mismatch");
  }
  read_pod(is, nvars);
  read_pod(is, nlp);
  read_pod(is, npsd);
  if (nvars != problem.num_vars) {
    throw std::runtime_error("SDP0 checkpoint variable count mismatch");
  }
  if (mode != CheckpointLoadMode::BlockAdditionWarmStart) {
    if (nlp != problem.lp_c.size() || npsd != problem.psd_blocks.size()) {
      throw std::runtime_error("SDP0 checkpoint dimension mismatch");
    }
  } else {
    if (nlp > problem.lp_c.size() || npsd > problem.psd_blocks.size()) {
      throw std::runtime_error(
          "SDP0 block-addition checkpoint has more blocks than target problem");
    }
  }

  CheckpointLoadInfo info;
  info.mode = mode;
  info.ckpt_version = ver;
  info.ckpt_prec_bits = pbits;
  info.loaded_lp = static_cast<size_t>(nlp);
  info.loaded_psd = static_cast<size_t>(npsd);

  const std::array<uint8_t, 32> prob_chash = problem_content_sha256_bytes(problem, num_threads);
  info.problem_content_sha256 = bytes_to_hex(prob_chash.data(), prob_chash.size());

  if (ver == kCkptVersionV1) {
    if (mode == CheckpointLoadMode::AutoResumeExact) {
      throw std::runtime_error(
          "SDP0 checkpoint v1 lacks problem content identity hash; refusing automatic "
          "continuation (pass --warmStart for deliberate equal-structure warm start): " +
          ckpt_dir);
    }
    if (mode == CheckpointLoadMode::BlockAdditionWarmStart) {
      throw std::runtime_error(
          "SDP0 checkpoint v1 lacks explicit pivot_index and prefix block mapping metadata; "
          "refusing --allowBlockAddition restart on legacy v1 checkpoint (re-save as v2 "
          "checkpoint first): " +
          ckpt_dir);
    }
  } else {
    uint64_t ckpt_pivot = 0;
    read_pod(is, ckpt_pivot);
    if (ckpt_pivot != problem.pivot_index) {
      throw std::runtime_error("SDP0 checkpoint pivot_index mismatch (checkpoint=" +
                               std::to_string(ckpt_pivot) +
                               ", problem=" + std::to_string(problem.pivot_index) + ")");
    }
    std::array<uint8_t, 32> ckpt_chash{};
    is.read(reinterpret_cast<char*>(ckpt_chash.data()),
            static_cast<std::streamsize>(ckpt_chash.size()));
    if (!is) throw std::runtime_error("checkpoint truncated reading content hash");
    info.ckpt_content_sha256 = bytes_to_hex(ckpt_chash.data(), ckpt_chash.size());

    for (size_t k = 0; k < static_cast<size_t>(nlp); ++k) {
      uint64_t ckpt_orig = 0;
      read_pod(is, ckpt_orig);
      const uint64_t prob_orig = (k < problem.lp_orig_block_indices.size())
                                     ? static_cast<uint64_t>(problem.lp_orig_block_indices[k])
                                     : static_cast<uint64_t>(k);
      if (ckpt_orig != prob_orig) {
        throw std::runtime_error("SDP0 checkpoint LP block mapping mismatch at index " +
                                 std::to_string(k) + " (checkpoint orig=" +
                                 std::to_string(ckpt_orig) +
                                 ", problem orig=" + std::to_string(prob_orig) + ")");
      }
    }
    for (size_t j = 0; j < static_cast<size_t>(npsd); ++j) {
      uint64_t ckpt_orig = 0, ckpt_dim = 0, ckpt_nrows = 0;
      read_pod(is, ckpt_orig);
      read_pod(is, ckpt_dim);
      read_pod(is, ckpt_nrows);
      const auto& blk = problem.psd_blocks[j];
      if (ckpt_orig != static_cast<uint64_t>(blk.orig_block_index) ||
          ckpt_dim != static_cast<uint64_t>(blk.dim) ||
          ckpt_nrows != static_cast<uint64_t>(blk.num_rows)) {
        throw std::runtime_error("SDP0 checkpoint PSD block mapping mismatch at index " +
                                 std::to_string(j) + " (checkpoint orig=" +
                                 std::to_string(ckpt_orig) + ", dim=" + std::to_string(ckpt_dim) +
                                 "; problem orig=" + std::to_string(blk.orig_block_index) +
                                 ", dim=" + std::to_string(blk.dim) + ")");
      }
    }

    info.exact_content_match = (ckpt_chash == prob_chash);
    if (mode == CheckpointLoadMode::AutoResumeExact) {
      if (!info.exact_content_match) {
        throw std::runtime_error(
            "SDP0 checkpoint content hash mismatch on automatic continuation (checkpoint=" +
            info.ckpt_content_sha256 + ", problem=" + info.problem_content_sha256 +
            "; pass --warmStart for deliberate cross-point warm start)");
      }
      info.prefix_content_match = true;
    } else if (mode == CheckpointLoadMode::BlockAdditionWarmStart) {
      const std::array<uint8_t, 32> prefix_chash = problem_prefix_content_sha256_bytes(
          problem, static_cast<size_t>(nlp), static_cast<size_t>(npsd), num_threads);
      info.prefix_content_match = (ckpt_chash == prefix_chash);
    } else {
      info.prefix_content_match = info.exact_content_match;
    }
  }

  SolverState st;
  mpz_t ztmp;
  mpz_init(ztmp);
  try {
    read_bigvec(is, st.y, problem.num_vars, target_prec_bits, ztmp);

    BigVec ck_x_lp, ck_X_lp, ck_Y_lp;
    read_bigvec(is, ck_x_lp, static_cast<size_t>(nlp), target_prec_bits, ztmp);
    read_bigvec(is, ck_X_lp, static_cast<size_t>(nlp), target_prec_bits, ztmp);
    read_bigvec(is, ck_Y_lp, static_cast<size_t>(nlp), target_prec_bits, ztmp);

    BigFloat op(target_prec_bits), od(target_prec_bits);
    op.set_str(omega_p);
    od.set_str(omega_d);

    st.x_lp.resize(problem.lp_c.size(), target_prec_bits);
    st.X_lp.resize(problem.lp_c.size(), target_prec_bits);
    st.Y_lp.resize(problem.lp_c.size(), target_prec_bits);
    for (size_t k = 0; k < static_cast<size_t>(nlp); ++k) {
      mpfr_set(st.x_lp[k].raw(), ck_x_lp[k].raw(), MPFR_RNDN);
      mpfr_set(st.X_lp[k].raw(), ck_X_lp[k].raw(), MPFR_RNDN);
      mpfr_set(st.Y_lp[k].raw(), ck_Y_lp[k].raw(), MPFR_RNDN);
    }
    for (size_t k = static_cast<size_t>(nlp); k < problem.lp_c.size(); ++k) {
      st.x_lp[k].set_zero();
      mpfr_set(st.X_lp[k].raw(), op.raw(), MPFR_RNDN);
      mpfr_set(st.Y_lp[k].raw(), od.raw(), MPFR_RNDN);
    }

    st.x_psd.resize(problem.psd_blocks.size());
    st.X_psd.resize(problem.psd_blocks.size());
    st.Y_psd.resize(problem.psd_blocks.size());
    for (size_t j = 0; j < static_cast<size_t>(npsd); ++j) {
      read_bigvec(is, st.x_psd[j], problem.psd_blocks[j].num_rows, target_prec_bits, ztmp);
      read_bigmat_sym(is, st.X_psd[j], problem.psd_blocks[j].dim, target_prec_bits, ztmp);
      read_bigmat_sym(is, st.Y_psd[j], problem.psd_blocks[j].dim, target_prec_bits, ztmp);
    }
    for (size_t j = static_cast<size_t>(npsd); j < problem.psd_blocks.size(); ++j) {
      const size_t m = problem.psd_blocks[j].dim;
      st.x_psd[j].resize(problem.psd_blocks[j].num_rows, target_prec_bits);
      st.X_psd[j].resize(m, m, target_prec_bits);
      st.Y_psd[j].resize(m, m, target_prec_bits);
      for (size_t r = 0; r < m; ++r) {
        mpfr_set(st.X_psd[j](r, r).raw(), op.raw(), MPFR_RNDN);
        mpfr_set(st.Y_psd[j](r, r).raw(), od.raw(), MPFR_RNDN);
      }
    }
  } catch (...) {
    mpz_clear(ztmp);
    throw;
  }
  mpz_clear(ztmp);

  if (is.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("SDP0 checkpoint has unexpected trailing bytes");
  }
  st.valid = true;
  state_out = std::move(st);
  return info;
}

}  // namespace sdp0
