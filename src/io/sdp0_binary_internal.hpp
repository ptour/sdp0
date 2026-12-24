#pragma once

#include "sdp0/problem.hpp"

#include <gmp.h>
#include <mpfr.h>

#include <cstdint>
#include <ostream>
#include <stdexcept>

namespace sdp0 {
namespace io_detail {

inline constexpr char kProbMagic[16] = {'S', 'D', 'P', '0', '_', 'P', 'R', 'O',
                                        'B', '_', 'V', '1', '\0', '\0', '\0', '\0'};
inline constexpr uint64_t kProbVersion = 3;

template <class T>
inline void write_pod(std::ostream& os, const T& v) {
  os.write(reinterpret_cast<const char*>(&v), sizeof(T));
  if (!os) throw std::runtime_error("sdp0 binary write error");
}

inline void write_bf(std::ostream& os, const BigFloat& x, mpz_t ztmp) {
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
    if (!os) throw std::runtime_error("sdp0 binary write error");
  }
}

inline void write_vec(std::ostream& os, const BigVec& v, mpz_t ztmp) {
  const uint64_t n = v.size();
  write_pod(os, n);
  for (size_t i = 0; i < v.size(); ++i) write_bf(os, v[i], ztmp);
}

inline void write_packed(std::ostream& os, const PackedMatrix& pm) {
  const uint64_t r = pm.rows();
  const uint64_t c = pm.cols();
  const int64_t p = pm.prec_bits();
  const uint64_t nw = pm.num_words();
  write_pod(os, r);
  write_pod(os, c);
  write_pod(os, p);
  write_pod(os, nw);
  if (nw > 0) {
    os.write(reinterpret_cast<const char*>(pm.raw_words()),
             static_cast<std::streamsize>(nw * sizeof(uint64_t)));
    if (!os) throw std::runtime_error("sdp0 binary write packed matrix failed");
  }
}

inline void write_psd_block(std::ostream& os, const PsdBlock& blk, long prec_bits, mpz_t ztmp) {
  const uint64_t orig = blk.orig_block_index;
  const uint64_t dim = blk.dim;
  const uint64_t nrows = blk.num_rows;
  const uint64_t crows = blk.compressed_rows;
  const uint8_t comp = blk.is_compressed ? 1 : 0;
  const int64_t bdig = blk.inferred_digits;
  write_pod(os, orig);
  write_pod(os, dim);
  write_pod(os, nrows);
  write_pod(os, crows);
  write_pod(os, comp);
  write_pod(os, bdig);
  if (!blk.prefactor_const.is_zero()) {
    write_bf(os, blk.prefactor_const, ztmp);
  } else {
    BigFloat one(prec_bits);
    one.set_si(1);
    write_bf(os, one, ztmp);
  }
  write_vec(os, blk.c, ztmp);
  if (blk.is_compressed) {
    if (blk.E_rep.size() != blk.num_rows || blk.E_lambda.size() != blk.num_rows) {
      throw std::runtime_error("sdp0 binary write: invalid sparse E dimensions");
    }
    const uint64_t er = blk.num_rows;
    const uint64_t ec = blk.compressed_rows;
    write_pod(os, er);
    write_pod(os, ec);
    if (er > 0) {
      os.write(reinterpret_cast<const char*>(blk.E_rep.data()),
               static_cast<std::streamsize>(er * sizeof(int32_t)));
      if (!os) throw std::runtime_error("sdp0 binary write sparse E_rep failed");
    }
    write_vec(os, blk.E_lambda, ztmp);
  }
  write_packed(os, blk.B_packed);
}

}  // namespace io_detail
}  // namespace sdp0
