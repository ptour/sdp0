#include "sdp0/io.hpp"
#include "sdp0_binary_internal.hpp"

#include <gmp.h>
#include <mpfr.h>

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace sdp0 {
namespace {

using io_detail::kProbMagic;
using io_detail::kProbVersion;
using io_detail::write_bf;
using io_detail::write_packed;
using io_detail::write_pod;
using io_detail::write_psd_block;
using io_detail::write_vec;

template <class T>
void read_pod(std::istream& is, T& v) {
  is.read(reinterpret_cast<char*>(&v), sizeof(T));
  if (!is) throw std::runtime_error("sdp0 binary truncated or read error");
}

void read_bf(std::istream& is, BigFloat& x, long prec, mpz_t ztmp) {
  x.set_prec_zero(prec);
  int8_t tag = 0;
  read_pod(is, tag);
  if (tag == 0) return;
  if (tag != 1 && tag != -1) throw std::runtime_error("sdp0 binary: bad sign tag");
  int64_t exp64 = 0;
  uint32_t nlimbs = 0;
  read_pod(is, exp64);
  read_pod(is, nlimbs);
  if (nlimbs > (1U << 20)) throw std::runtime_error("sdp0 binary: bad limb count");
  mp_limb_t* dst = mpz_limbs_write(ztmp, nlimbs);
  if (nlimbs > 0) {
    is.read(reinterpret_cast<char*>(dst),
            static_cast<std::streamsize>(nlimbs * sizeof(mp_limb_t)));
    if (!is) throw std::runtime_error("sdp0 binary truncated");
  }
  mpz_limbs_finish(ztmp, static_cast<mp_size_t>(nlimbs));
  if (tag < 0) mpz_neg(ztmp, ztmp);
  mpfr_set_z_2exp(x.raw(), ztmp, static_cast<mpfr_exp_t>(exp64), MPFR_RNDN);
}

void read_vec(std::istream& is, BigVec& v, long prec, mpz_t ztmp) {
  uint64_t n = 0;
  read_pod(is, n);
  v.resize(static_cast<size_t>(n), prec);
  for (size_t i = 0; i < v.size(); ++i) read_bf(is, v[i], prec, ztmp);
}

PackedMatrix read_packed(std::istream& is, long target_prec) {
  uint64_t r = 0, c = 0, nw = 0;
  int64_t p = 0;
  read_pod(is, r);
  read_pod(is, c);
  read_pod(is, p);
  read_pod(is, nw);
  PackedMatrix pm(static_cast<size_t>(r), static_cast<size_t>(c), static_cast<long>(p));
  if (nw != pm.num_words()) throw std::runtime_error("sdp0 binary: packed word count mismatch");
  if (nw > 0) {
    is.read(reinterpret_cast<char*>(pm.raw_words()),
            static_cast<std::streamsize>(nw * sizeof(uint64_t)));
    if (!is) throw std::runtime_error("sdp0 binary truncated reading packed matrix");
  }
  if (target_prec > 0 && target_prec != p) {
    PackedMatrix repacked(pm.rows(), pm.cols(), target_prec);
    BigFloat tmp(target_prec);
    for (size_t i = 0; i < pm.rows(); ++i) {
      for (size_t j = 0; j < pm.cols(); ++j) {
        pm.get_mpfr(i, j, tmp.raw(), target_prec);
        repacked.set_from_mpfr(i, j, tmp.raw());
      }
    }
    return repacked;
  }
  return pm;
}

}  // namespace

void write_sdp0_binary(const std::string& path, const SdpProblem& problem_in) {
  namespace fs = std::filesystem;
  SdpProblem tmp_copy;
  const SdpProblem* prob = &problem_in;
  if ((!problem_in.lp_B.data.empty() && problem_in.lp_B_packed.empty()) ||
      (!problem_in.psd_blocks.empty() && problem_in.psd_blocks[0].B_packed.empty() &&
       !problem_in.psd_blocks[0].B.data.empty())) {
    tmp_copy = problem_in;
    tmp_copy.ensure_packed();
    prob = &tmp_copy;
  }

  const fs::path final_path(path);
  if (final_path.has_parent_path()) fs::create_directories(final_path.parent_path());
  const fs::path tmp_path = path + ".tmp";

  std::ofstream os(tmp_path, std::ios::binary | std::ios::trunc);
  if (!os) throw std::runtime_error("cannot open .sdp0 file for writing: " + tmp_path.string());

  os.write(kProbMagic, 16);
  write_pod(os, kProbVersion);
  const int64_t pbits = prob->prec_bits;
  const uint64_t nvars = prob->num_vars;
  const uint64_t pivot = prob->pivot_index;
  const uint64_t total_blk = prob->total_blocks;
  const uint64_t primal_dim = prob->primal_dim;
  const uint64_t comp_dim = prob->compressed_dim;
  const uint64_t total_mdim = prob->total_mat_dim;
  const int64_t inf_dig = prob->inferred_digits;
  const uint64_t num_lp = prob->lp_c.size();
  const uint64_t num_psd = prob->psd_blocks.size();

  write_pod(os, pbits);
  write_pod(os, nvars);
  write_pod(os, pivot);
  write_pod(os, total_blk);
  write_pod(os, primal_dim);
  write_pod(os, comp_dim);
  write_pod(os, total_mdim);
  write_pod(os, inf_dig);
  write_pod(os, num_lp);
  write_pod(os, num_psd);

  mpz_t ztmp;
  mpz_init(ztmp);
  try {
    write_bf(os, prob->obj_constant, ztmp);
    write_vec(os, prob->b, ztmp);

    for (size_t k = 0; k < prob->lp_orig_block_indices.size(); ++k) {
      const uint64_t idx = prob->lp_orig_block_indices[k];
      write_pod(os, idx);
    }
    if (prob->lp_prefactor_const.size() == prob->lp_c.size()) {
      write_vec(os, prob->lp_prefactor_const, ztmp);
    } else {
      BigVec ones(prob->lp_c.size(), prob->prec_bits);
      for (size_t k = 0; k < ones.size(); ++k) ones[k].set_si(1);
      write_vec(os, ones, ztmp);
    }
    write_vec(os, prob->lp_c, ztmp);
    write_packed(os, prob->lp_B_packed);

    for (const auto& blk : prob->psd_blocks) {
      write_psd_block(os, blk, prob->prec_bits, ztmp);
    }
  } catch (...) {
    mpz_clear(ztmp);
    throw;
  }
  mpz_clear(ztmp);

  os.flush();
  if (!os) throw std::runtime_error("sdp0 binary flush failed: " + tmp_path.string());
  os.close();
  fs::rename(tmp_path, final_path);
}

SdpProblem read_sdp0_binary(const std::string& path, long target_prec_bits) {
  std::ifstream is(path, std::ios::binary);
  if (!is) throw std::runtime_error("cannot open .sdp0 file: " + path);

  char magic[16] = {};
  is.read(magic, 16);
  if (!is || std::memcmp(magic, kProbMagic, 16) != 0) {
    throw std::runtime_error("invalid .sdp0 magic header in " + path);
  }
  uint64_t ver = 0;
  read_pod(is, ver);
  if (ver != 1 && ver != 2 && ver != 3) throw std::runtime_error("unsupported .sdp0 version");

  int64_t pbits = 0, inf_dig = 0;
  uint64_t nvars = 0, pivot = 0, total_blk = 0, primal_dim = 0, comp_dim = 0, total_mdim = 0,
           num_lp = 0, num_psd = 0;
  read_pod(is, pbits);
  read_pod(is, nvars);
  read_pod(is, pivot);
  read_pod(is, total_blk);
  read_pod(is, primal_dim);
  read_pod(is, comp_dim);
  read_pod(is, total_mdim);
  read_pod(is, inf_dig);
  read_pod(is, num_lp);
  read_pod(is, num_psd);

  const long prec = (target_prec_bits > 0) ? target_prec_bits : static_cast<long>(pbits);
  if (target_prec_bits > 0 && target_prec_bits > static_cast<long>(pbits)) {
    std::fprintf(stderr,
                 "warning: %s was stored at %lld bits but loaded at %ld bits "
                 "(input coefficients only carry %lld bits; re-run pmp2sdp with --precision %ld "
                 "for full precision)\n",
                 path.c_str(), static_cast<long long>(pbits), target_prec_bits,
                 static_cast<long long>(pbits), target_prec_bits);
  }

  SdpProblem sdp;
  sdp.prec_bits = prec;
  sdp.num_vars = static_cast<size_t>(nvars);
  sdp.pivot_index = static_cast<size_t>(pivot);
  sdp.total_blocks = static_cast<size_t>(total_blk);
  sdp.primal_dim = static_cast<size_t>(primal_dim);
  sdp.compressed_dim = static_cast<size_t>(comp_dim);
  sdp.total_mat_dim = static_cast<size_t>(total_mdim);
  sdp.inferred_digits = static_cast<long>(inf_dig);

  mpz_t ztmp;
  mpz_init(ztmp);
  try {
    read_bf(is, sdp.obj_constant, prec, ztmp);
    read_vec(is, sdp.b, prec, ztmp);

    sdp.lp_orig_block_indices.resize(static_cast<size_t>(num_lp));
    for (size_t k = 0; k < sdp.lp_orig_block_indices.size(); ++k) {
      uint64_t idx = 0;
      read_pod(is, idx);
      sdp.lp_orig_block_indices[k] = static_cast<size_t>(idx);
    }
    if (ver >= 2) {
      read_vec(is, sdp.lp_prefactor_const, prec, ztmp);
    } else {
      sdp.lp_prefactor_const.resize(static_cast<size_t>(num_lp), prec);
      for (size_t k = 0; k < sdp.lp_prefactor_const.size(); ++k) sdp.lp_prefactor_const[k].set_si(1);
    }
    read_vec(is, sdp.lp_c, prec, ztmp);
    sdp.lp_B_packed = read_packed(is, prec);

    sdp.psd_blocks.resize(static_cast<size_t>(num_psd));
    for (size_t j = 0; j < sdp.psd_blocks.size(); ++j) {
      PsdBlock& blk = sdp.psd_blocks[j];
      uint64_t orig = 0, dim = 0, nrows = 0, crows = 0;
      uint8_t comp = 0;
      int64_t bdig = 0;
      read_pod(is, orig);
      read_pod(is, dim);
      read_pod(is, nrows);
      read_pod(is, crows);
      read_pod(is, comp);
      read_pod(is, bdig);
      blk.orig_block_index = static_cast<size_t>(orig);
      blk.dim = static_cast<size_t>(dim);
      blk.num_rows = static_cast<size_t>(nrows);
      blk.compressed_rows = static_cast<size_t>(crows);
      blk.is_compressed = (comp != 0);
      blk.inferred_digits = static_cast<long>(bdig);
      if (ver >= 2) {
        read_bf(is, blk.prefactor_const, prec, ztmp);
      } else {
        blk.prefactor_const.set_prec_zero(prec);
        blk.prefactor_const.set_si(1);
      }
      read_vec(is, blk.c, prec, ztmp);
      if (blk.is_compressed) {
        uint64_t er = 0, ec = 0;
        read_pod(is, er);
        read_pod(is, ec);
        if (er != blk.num_rows || ec != blk.compressed_rows) {
          throw std::runtime_error("sdp0 binary: compressed block E dimensions mismatch");
        }
        blk.E_rep.assign(blk.num_rows, -1);
        blk.E_lambda.resize(blk.num_rows, prec);
        blk.E_lambda.set_zero();
        if (ver >= 3) {
          if (blk.num_rows > 0) {
            is.read(reinterpret_cast<char*>(blk.E_rep.data()),
                    static_cast<std::streamsize>(blk.num_rows * sizeof(int32_t)));
            if (!is) throw std::runtime_error("sdp0 binary read sparse E_rep failed");
          }
          read_vec(is, blk.E_lambda, prec, ztmp);
          if (blk.E_lambda.size() != blk.num_rows) {
            throw std::runtime_error("sdp0 binary: sparse E_lambda length mismatch");
          }
          for (size_t r = 0; r < blk.num_rows; ++r) {
            const int32_t rep = blk.E_rep[r];
            if (rep < -1 || (rep >= 0 && static_cast<size_t>(rep) >= blk.compressed_rows)) {
              throw std::runtime_error("sdp0 binary: sparse E_rep index out of range");
            }
            if (rep < 0) blk.E_lambda[r].set_zero();
          }
        } else {
          // Backward-compatible v1/v2 reader: stream dense er x ec E directly into 1-nnz sparse form.
          BigFloat entry(prec);
          for (size_t r = 0; r < blk.num_rows; ++r) {
            int32_t found_col = -1;
            for (size_t c = 0; c < blk.compressed_rows; ++c) {
              read_bf(is, entry, prec, ztmp);
              if (!entry.is_zero()) {
                if (found_col >= 0) {
                  throw std::runtime_error(
                      "sdp0 v1/v2 binary compressed block has >1 non-zero in row " +
                      std::to_string(r) + " of E (unsupported by 1-nnz sparse E)");
                }
                found_col = static_cast<int32_t>(c);
                mpfr_set(blk.E_lambda[r].raw(), entry.raw(), MPFR_RNDN);
              }
            }
            blk.E_rep[r] = found_col;
          }
        }
      }
      blk.B_packed = read_packed(is, prec);
    }
  } catch (...) {
    mpz_clear(ztmp);
    throw;
  }
  mpz_clear(ztmp);

  if (is.peek() != std::char_traits<char>::eof()) {
    throw std::runtime_error("sdp0 binary has unexpected trailing bytes");
  }
  return sdp;
}

}  // namespace sdp0
