#pragma once

#include <cmath>
#include <cstdint>

#ifdef __CUDACC__
#define SDP0_HD __host__ __device__ __forceinline__
#else
#define SDP0_HD inline
#endif

namespace sdp0 {
namespace cuda_detail {

// Supports up to 2048-bit working precision + guard limbs (34 * 64 = 2176 bits).
inline constexpr int kDevMaxLimbs = 34;
// Rows of the half-limb power table consumed by df_quantize_and_extract_crt.
inline constexpr int kDevPow32Terms = 2 * (kDevMaxLimbs + 2);

// Exact MSB-first normalized floating-point number matching PackedMatrix (include/sdp0/packed.hpp).
// Value = sign * 2^{exp} * sum_{i=0}^{L-1} d[i] * 2^{-64*(i+1)}, where d[0] has bit 63 set if sign != 0.
// CAP is the compile-time limb capacity. Kernels instantiated with CAP == L (the working limb
// count) let the compiler fully unroll the limb loops and keep mantissas in registers instead of
// local memory; DevFloat (CAP = kDevMaxLimbs) is the generic runtime-L fallback. The arithmetic
// is identical for every CAP >= L.
template <int CAP>
struct DevFloatT {
  int32_t exp = 0;
  int32_t sign = 0;  // 0 = zero, +1 = positive, -1 = negative
  uint64_t d[CAP];
};
using DevFloat = DevFloatT<kDevMaxLimbs>;

SDP0_HD uint64_t mul64_hi(uint64_t a, uint64_t b) {
#ifdef __CUDA_ARCH__
  return __umul64hi(a, b);
#else
  return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * b) >> 64);
#endif
}

SDP0_HD int clz64(uint64_t x) {
#ifdef __CUDA_ARCH__
  return __clzll(static_cast<long long>(x));
#else
  return x == 0 ? 64 : __builtin_clzll(x);
#endif
}

SDP0_HD uint32_t dev_barrett_mod_u64(uint64_t x, uint32_t p, uint64_t mu) {
  const uint64_t q = mul64_hi(x, mu);
  uint64_t r = x - q * static_cast<uint64_t>(p);
  if (r >= p) r -= p;
  if (r >= p) r -= p;
  return static_cast<uint32_t>(r);
}

template <int CAP>
SDP0_HD void df_set_zero(DevFloatT<CAP>& a, int L) {
  a.exp = 0;
  a.sign = 0;
  for (int i = 0; i < L; ++i) a.d[i] = 0ULL;
}

// Load a PackedMatrix AoS entry (stride = 1 + stored_L) into DevFloatT<CAP> with L_out limbs.
template <int CAP>
SDP0_HD void df_load_aos(const uint64_t* ep, int stored_L, DevFloatT<CAP>& out, int L_out) {
  const uint64_t meta = ep[0];
  out.exp = static_cast<int32_t>(static_cast<uint32_t>(meta & 0xFFFFFFFFULL));
  out.sign = static_cast<int32_t>(static_cast<uint32_t>(meta >> 32));
  if (out.sign == 0) {
    for (int i = 0; i < L_out; ++i) out.d[i] = 0ULL;
    return;
  }
  const int copy_L = (stored_L < L_out) ? stored_L : L_out;
  for (int i = 0; i < copy_L; ++i) out.d[i] = ep[1 + i];
  for (int i = copy_L; i < L_out; ++i) out.d[i] = 0ULL;
}

// Store DevFloatT<CAP> into PackedMatrix AoS entry (stride = 1 + dst_L).
template <int CAP>
SDP0_HD void df_store_aos(const DevFloatT<CAP>& a, uint64_t* ep, int dst_L) {
  if (a.sign == 0) {
    ep[0] = 0ULL;
    for (int i = 0; i < dst_L; ++i) ep[1 + i] = 0ULL;
    return;
  }
  ep[0] = static_cast<uint64_t>(static_cast<uint32_t>(a.exp)) |
          (static_cast<uint64_t>(static_cast<uint32_t>(a.sign)) << 32);
  for (int i = 0; i < dst_L; ++i) ep[1 + i] = a.d[i];
}

// Load from row-SoA layout: row base points to (1 + stored_L) planes each of length N.
// Plane 0 = meta[0..N-1], plane (1+k) = limb_k[0..N-1].
template <int CAP>
SDP0_HD void df_load_soa(const uint64_t* row_base, size_t col, size_t N, int stored_L,
                         DevFloatT<CAP>& out, int L_out) {
  const uint64_t meta = row_base[col];
  out.exp = static_cast<int32_t>(static_cast<uint32_t>(meta & 0xFFFFFFFFULL));
  out.sign = static_cast<int32_t>(static_cast<uint32_t>(meta >> 32));
  if (out.sign == 0) {
    for (int i = 0; i < L_out; ++i) out.d[i] = 0ULL;
    return;
  }
  const int copy_L = (stored_L < L_out) ? stored_L : L_out;
  for (int i = 0; i < copy_L; ++i) out.d[i] = row_base[(static_cast<size_t>(i) + 1) * N + col];
  for (int i = copy_L; i < L_out; ++i) out.d[i] = 0ULL;
}

template <int CAP>
SDP0_HD void df_store_soa(const DevFloatT<CAP>& a, uint64_t* row_base, size_t col, size_t N, int dst_L) {
  if (a.sign == 0) {
    row_base[col] = 0ULL;
    for (int i = 0; i < dst_L; ++i) row_base[(static_cast<size_t>(i) + 1) * N + col] = 0ULL;
    return;
  }
  row_base[col] = static_cast<uint64_t>(static_cast<uint32_t>(a.exp)) |
                  (static_cast<uint64_t>(static_cast<uint32_t>(a.sign)) << 32);
  for (int i = 0; i < dst_L; ++i) row_base[(static_cast<size_t>(i) + 1) * N + col] = a.d[i];
}

// Normalize a non-zero MSB-first mantissa of length L (adjusting exp left if leading zeros).
template <int CAP>
SDP0_HD void df_normalize(DevFloatT<CAP>& a, int L) {
  int first_nz = -1;
  for (int i = 0; i < L; ++i) {
    if (a.d[i] != 0ULL) {
      first_nz = i;
      break;
    }
  }
  if (first_nz < 0) {
    a.exp = 0;
    a.sign = 0;
    return;
  }
  if (first_nz > 0) {
    for (int i = 0; i < L - first_nz; ++i) a.d[i] = a.d[i + first_nz];
    for (int i = L - first_nz; i < L; ++i) a.d[i] = 0ULL;
    a.exp -= first_nz * 64;
  }
  const int lz = clz64(a.d[0]);
  if (lz > 0) {
    const int rsh = 64 - lz;
    for (int i = 0; i < L - 1; ++i) {
      a.d[i] = (a.d[i] << lz) | (a.d[i + 1] >> rsh);
    }
    a.d[L - 1] <<= lz;
    a.exp -= lz;
  }
}

// Exact magnitude comparison of two aligned MSB-first mantissas (returns >0, 0, <0).
SDP0_HD int df_cmp_mag_same_exp(const uint64_t* a, const uint64_t* b, int L) {
  for (int i = 0; i < L; ++i) {
    if (a[i] != b[i]) return (a[i] > b[i]) ? 1 : -1;
  }
  return 0;
}

// Shift MSB-first array src[0..L-1] right by `shift_bits > 0` into dst[0..L-1] + guard word + sticky.
SDP0_HD void shift_right_msb(const uint64_t* src, int L, int64_t shift_bits, uint64_t* dst,
                             uint64_t& guard_word, bool& sticky) {
  sticky = false;
  guard_word = 0ULL;
  if (shift_bits >= static_cast<int64_t>(L + 1) * 64) {
    for (int i = 0; i < L; ++i) dst[i] = 0ULL;
    for (int i = 0; i < L; ++i) {
      if (src[i] != 0ULL) {
        sticky = true;
        break;
      }
    }
    return;
  }
  const int ws = static_cast<int>(shift_bits >> 6);
  const int bs = static_cast<int>(shift_bits & 63);
  for (int i = 0; i < L; ++i) dst[i] = 0ULL;

  // Extended target has L + 1 words: dst[0..L-1] and guard_word at index L.
  for (int i = 0; i < L; ++i) {
    const uint64_t v = src[i];
    if (v == 0ULL) continue;
    const int dst_i = i + ws;
    if (bs == 0) {
      if (dst_i < L) {
        dst[dst_i] |= v;
      } else if (dst_i == L) {
        guard_word |= v;
      } else {
        sticky = true;
      }
    } else {
      const uint64_t hi = v >> bs;
      const uint64_t lo = v << (64 - bs);
      if (dst_i < L) {
        dst[dst_i] |= hi;
      } else if (dst_i == L) {
        guard_word |= hi;
      } else if (hi != 0ULL) {
        sticky = true;
      }
      const int dst_next = dst_i + 1;
      if (dst_next < L) {
        dst[dst_next] |= lo;
      } else if (dst_next == L) {
        guard_word |= lo;
      } else if (lo != 0ULL) {
        sticky = true;
      }
    }
  }
}

// Round-to-nearest-even an MSB-first mantissa `out.d[0..L-1]` given guard word and sticky bit.
template <int CAP>
SDP0_HD void df_round_rne(DevFloatT<CAP>& out, int L, uint64_t guard_word, bool sticky) {
  const bool half = (guard_word >> 63) != 0ULL;
  const bool rem = ((guard_word & ((1ULL << 63) - 1ULL)) != 0ULL) || sticky;
  const bool lsb = (out.d[L - 1] & 1ULL) != 0ULL;
  if (half && (rem || lsb)) {
    uint64_t carry = 1ULL;
    for (int i = L - 1; i >= 0 && carry; --i) {
      const uint64_t s = out.d[i] + carry;
      carry = (s < out.d[i]) ? 1ULL : 0ULL;
      out.d[i] = s;
    }
    if (carry) {
      // Carry out of MSB: shift right by 1, set bit 63 of d[0], increment exp.
      for (int i = L - 1; i > 0; --i) out.d[i] = (out.d[i] >> 1) | (out.d[i - 1] << 63);
      out.d[0] = (out.d[0] >> 1) | (1ULL << 63);
      out.exp += 1;
    }
  }
}

// Exact signed floating-point addition/subtraction in L limbs (with guard word + RNE rounding).
template <int CAP>
SDP0_HD DevFloatT<CAP> df_add_sub(const DevFloatT<CAP>& a, const DevFloatT<CAP>& b, bool negate_b, int L) {
  DevFloatT<CAP> out;
  const int32_t sb = negate_b ? -b.sign : b.sign;
  if (a.sign == 0) {
    out = b;
    out.sign = sb;
    if (out.sign == 0) df_set_zero(out, L);
    return out;
  }
  if (sb == 0) {
    out = a;
    return out;
  }

  // Order so |big| >= |small|.
  const DevFloatT<CAP>* big = &a;
  const DevFloatT<CAP>* sml = &b;
  int32_t s_big = a.sign;
  int32_t s_sml = sb;
  if (b.exp > a.exp || (b.exp == a.exp && df_cmp_mag_same_exp(b.d, a.d, L) > 0)) {
    big = &b;
    sml = &a;
    s_big = sb;
    s_sml = a.sign;
  }

  const int64_t diff = static_cast<int64_t>(big->exp) - static_cast<int64_t>(sml->exp);
  uint64_t aligned[CAP];
  uint64_t guard = 0ULL;
  bool sticky = false;
  if (diff == 0) {
    for (int i = 0; i < L; ++i) aligned[i] = sml->d[i];
  } else {
    shift_right_msb(sml->d, L, diff, aligned, guard, sticky);
  }

  out.exp = big->exp;
  out.sign = s_big;

  if (s_big == s_sml) {
    // Magnitude addition: big->d + aligned + (guard, sticky)
    uint64_t carry = 0ULL;
    for (int i = L - 1; i >= 0; --i) {
      const uint64_t s1 = big->d[i] + aligned[i];
      const uint64_t c1 = (s1 < big->d[i]) ? 1ULL : 0ULL;
      const uint64_t s2 = s1 + carry;
      const uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
      out.d[i] = s2;
      carry = c1 + c2;
    }
    if (carry) {
      // Shift right by 1 bit into guard/sticky.
      const bool new_sticky = sticky || ((guard & 1ULL) != 0ULL);
      const uint64_t new_guard = (guard >> 1) | (out.d[L - 1] << 63);
      for (int i = L - 1; i > 0; --i) out.d[i] = (out.d[i] >> 1) | (out.d[i - 1] << 63);
      out.d[0] = (out.d[0] >> 1) | (1ULL << 63);
      out.exp += 1;
      df_round_rne(out, L, new_guard, new_sticky);
    } else {
      df_round_rne(out, L, guard, sticky);
    }
  } else {
    // Magnitude subtraction: big->d - (aligned + guard + sticky)
    // Borrow from guard/sticky first.
    uint64_t guard_res = 0ULL;
    uint64_t borrow = 0ULL;
    if (guard != 0ULL || sticky) {
      const uint64_t sub_g = guard + (sticky ? 1ULL : 0ULL);
      const uint64_t c_sub = (sub_g < guard) ? 1ULL : 0ULL;
      guard_res = 0ULL - sub_g;
      borrow = (sub_g != 0ULL || c_sub != 0ULL) ? 1ULL : 0ULL;
    }
    for (int i = L - 1; i >= 0; --i) {
      const uint64_t ai = big->d[i];
      const uint64_t bi = aligned[i];
      const uint64_t d1 = ai - bi;
      const uint64_t b1 = (ai < bi) ? 1ULL : 0ULL;
      const uint64_t d2 = d1 - borrow;
      const uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
      out.d[i] = d2;
      borrow = b1 + b2;
    }
    // Check if result is exact zero.
    bool all_zero = (guard_res == 0ULL && !sticky);
    for (int i = 0; i < L && all_zero; ++i) {
      if (out.d[i] != 0ULL) all_zero = false;
    }
    if (all_zero) {
      df_set_zero(out, L);
      return out;
    }
    // If massive cancellation (diff <= 1), guard_res might have shifted bits to pull in.
    if (out.d[0] < (1ULL << 63)) {
      // Shift left including guard_res as limb L.
      uint64_t ext[CAP + 1];
      for (int i = 0; i < L; ++i) ext[i] = out.d[i];
      ext[L] = guard_res;
      int first_nz = -1;
      for (int i = 0; i <= L; ++i) {
        if (ext[i] != 0ULL) {
          first_nz = i;
          break;
        }
      }
      if (first_nz < 0) {
        df_set_zero(out, L);
        return out;
      }
      if (first_nz > 0) {
        for (int i = 0; i <= L - first_nz; ++i) ext[i] = ext[i + first_nz];
        for (int i = L - first_nz + 1; i <= L; ++i) ext[i] = 0ULL;
        out.exp -= first_nz * 64;
      }
      const int lz = clz64(ext[0]);
      if (lz > 0) {
        const int rsh = 64 - lz;
        for (int i = 0; i < L; ++i) ext[i] = (ext[i] << lz) | (ext[i + 1] >> rsh);
        ext[L] <<= lz;
        out.exp -= lz;
      }
      for (int i = 0; i < L; ++i) out.d[i] = ext[i];
      df_round_rne(out, L, ext[L], sticky);
    } else {
      df_round_rne(out, L, guard_res, sticky);
    }
  }
  return out;
}

// Exact schoolbook floating-point multiply of two MSB-first DevFloats (L_in -> L_out limbs).
// Accumulates all products contributing to the top (L_out + 2) limbs, then normalizes & rounds.
template <int CAP>
SDP0_HD DevFloatT<CAP> df_mul(const DevFloatT<CAP>& a, const DevFloatT<CAP>& b, int L_in, int L_out) {
  DevFloatT<CAP> out;
  if (a.sign == 0 || b.sign == 0) {
    df_set_zero(out, L_out);
    return out;
  }

  // Product of two normalized mantissas in [0.5, 1) lies in [0.25, 1),
  // so either bit 63 or bit 62 of acc[0] is set.
  const int P_len = L_out + 2;
  uint64_t acc[CAP + 3];
  for (int i = 0; i <= P_len; ++i) acc[i] = 0ULL;

  // LSB-friendly accumulation over MSB-first indices (i + j = k => hi at k, lo at k + 1).
  // Include pairs with i + j <= P_len - 1 (exact up to 2^{-(L_out + 1)*64}, > 64 guard bits!).
  for (int i = 0; i < L_in; ++i) {
    const uint64_t ai = a.d[i];
    if (ai == 0ULL) continue;
    const int j_max = (L_in < P_len - i) ? L_in : (P_len - i);
    for (int j = 0; j < j_max; ++j) {
      const uint64_t bj = b.d[j];
      if (bj == 0ULL) continue;
      const uint64_t lo = ai * bj;
      const uint64_t hi = mul64_hi(ai, bj);
      const int k = i + j;
      // Add lo to acc[k + 1], carry into acc[k], then add hi to acc[k], carry left.
      uint64_t s = acc[k + 1] + lo;
      uint64_t c = (s < acc[k + 1]) ? 1ULL : 0ULL;
      acc[k + 1] = s;

      uint64_t s2 = acc[k] + hi;
      uint64_t c2 = (s2 < acc[k]) ? 1ULL : 0ULL;
      uint64_t s3 = s2 + c;
      uint64_t c3 = (s3 < s2) ? 1ULL : 0ULL;
      acc[k] = s3;
      uint64_t carry = c2 + c3;
      for (int t = k - 1; t >= 0 && carry; --t) {
        const uint64_t st = acc[t] + carry;
        carry = (st < acc[t]) ? 1ULL : 0ULL;
        acc[t] = st;
      }
    }
  }

  out.exp = a.exp + b.exp;
  out.sign = (a.sign == b.sign) ? 1 : -1;

  // Normalize (at most 1-2 bits left shift since both operands are in [0.5, 1)).
  const int lz = clz64(acc[0]);
  if (lz > 0) {
    const int rsh = 64 - lz;
    for (int i = 0; i < P_len; ++i) acc[i] = (acc[i] << lz) | (acc[i + 1] >> rsh);
    acc[P_len] <<= lz;
    out.exp -= lz;
  }

  for (int i = 0; i < L_out; ++i) out.d[i] = acc[i];
  const bool sticky = (acc[L_out + 1] != 0ULL) || (acc[P_len] != 0ULL);
  df_round_rne(out, L_out, acc[L_out], sticky);
  return out;
}

// Quantize DevFloatT<CAP> `v` as exact signed integer m = round_RNE(v * 2^{shift_bits}),
// verify |m| < 2^{max_int_bits}, and extract centered double residues for primes[0..K-1].
// Returns false on overflow (|m| >= 2^{max_int_bits}), true otherwise.
template <int CAP>
SDP0_HD bool df_quantize_and_extract_crt(const DevFloatT<CAP>& v, int L, int64_t shift_bits,
                                         int max_int_bits, const uint32_t* p_arr,
                                         const uint32_t* half_p_arr, const uint64_t* mu_arr,
                                         const uint32_t* pow32_arr, int K, double* out_base,
                                         size_t out_stride) {
  if (v.sign == 0) {
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * out_stride] = 0.0;
    return true;
  }

  const int64_t E = static_cast<int64_t>(v.exp) + shift_bits;
  if (E <= -1) {
    // |v * 2^shift| < 0.5 => rounds to 0.
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * out_stride] = 0.0;
    return true;
  }
  if (E > max_int_bits) {
    // Overflow: |m| >= 2^{max_int_bits}. Zero every plane so no consumer (GEMM/SYRK, reducer)
    // ever reads uninitialized storage before the host sees the overflow flag.
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * out_stride] = 0.0;
    return false;
  }

  // E == 0: |v * 2^shift| in [0.5, 1.0). Exact 0.5 rounds to 0 (RNE), > 0.5 rounds to 1.
  if (E == 0) {
    bool strictly_gt_half = (v.d[0] > (1ULL << 63));
    for (int i = 1; i < L && !strictly_gt_half; ++i) {
      if (v.d[i] != 0ULL) strictly_gt_half = true;
    }
    const double val = strictly_gt_half ? static_cast<double>(v.sign) : 0.0;
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * out_stride] = val;
    return true;
  }

  // 1 <= E <= max_int_bits.
  // Extract exact integer magnitude in LSB-first `mag[0..nw-1]` where nw = ceil(E / 64).
  const int nw = static_cast<int>((E + 63) >> 6);
  uint64_t mag[kDevMaxLimbs + 2];
  for (int i = 0; i <= nw; ++i) mag[i] = 0ULL;

  // Total bits in v.d[0..L-1] is 64*L. The integer occupies top E bits (bit indices 0..E-1 from MSB).
  // Bit index `b` from MSB lives in limb `b >> 6`, bit `63 - (b & 63)`.
  // Map integer bit `k` (0 = LSB of integer, k = E-1 = MSB of integer) to MSB bit `b = E - 1 - k`.
  // Equivalently, shift the top nw limbs of v.d right by `rsh = nw * 64 - E` bits!
  const int rsh = nw * 64 - static_cast<int>(E);
  for (int i = 0; i < nw; ++i) {
    const uint64_t cur = (i < L) ? v.d[i] : 0ULL;
    const uint64_t prev = (i > 0 && (i - 1) < L) ? v.d[i - 1] : 0ULL;
    uint64_t w;
    if (rsh == 0) {
      w = cur;
    } else {
      w = (cur >> rsh) | (prev << (64 - rsh));
    }
    // Store LSB-first: i = 0 is MSB of mag => mag[nw - 1 - i].
    mag[nw - 1 - i] = w;
  }

  // Round-to-nearest-even using fractional bits starting at MSB index E.
  const int frac_word = static_cast<int>(E >> 6);
  const int frac_bit_from_msb = static_cast<int>(E & 63);
  bool half = false;
  bool sticky = false;
  if (frac_word < L) {
    const uint64_t fw = v.d[frac_word];
    const int shift_to_lsb = 63 - frac_bit_from_msb;
    half = ((fw >> shift_to_lsb) & 1ULL) != 0ULL;
    if (shift_to_lsb > 0) {
      const uint64_t mask = (1ULL << shift_to_lsb) - 1ULL;
      if ((fw & mask) != 0ULL) sticky = true;
    }
    for (int i = frac_word + 1; i < L && !sticky; ++i) {
      if (v.d[i] != 0ULL) sticky = true;
    }
  }
  const bool lsb = (mag[0] & 1ULL) != 0ULL;
  int eff_nw = nw;
  if (half && (sticky || lsb)) {
    uint64_t carry = 1ULL;
    for (int i = 0; i < nw && carry; ++i) {
      const uint64_t s = mag[i] + carry;
      carry = (s < mag[i]) ? 1ULL : 0ULL;
      mag[i] = s;
    }
    if (carry) {
      mag[nw] = 1ULL;
      eff_nw = nw + 1;
    }
  }

  // Verify |m| < 2^{max_int_bits} (in case rounding carried to 2^{max_int_bits}).
  int top_w = eff_nw - 1;
  while (top_w > 0 && mag[top_w] == 0ULL) --top_w;
  if (mag[top_w] != 0ULL) {
    const int bit_len = top_w * 64 + (64 - clz64(mag[top_w]));
    if (bit_len > max_int_bits) {
      for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * out_stride] = 0.0;
      return false;
    }
  }

  // Exact reduction modulo each 23-bit prime p_ell via a half-limb dot product with the
  // precomputed table pow32_arr[j * K + ell] = 2^{32 j} mod p_ell (kDevPow32Terms rows).
  // Each term is < 2^32 * 2^23 = 2^55 and there are at most 2 * (kDevMaxLimbs + 2) = 72
  // terms, so the uint64 accumulator never overflows (< 2^62); one Barrett reduction per prime.
  const bool neg = (v.sign < 0);
  const int nh = 2 * (top_w + 1);
  for (int ell = 0; ell < K; ++ell) {
    const uint32_t p = p_arr[ell];
    const uint32_t half_p = half_p_arr[ell];
    const uint64_t mu = mu_arr[ell];
    uint64_t acc = 0ULL;
    for (int j = 0; j < nh; ++j) {
      const uint64_t limb = mag[j >> 1];
      const uint64_t h = (j & 1) ? (limb >> 32) : (limb & 0xFFFFFFFFULL);
      acc += h * static_cast<uint64_t>(pow32_arr[static_cast<size_t>(j) * K + ell]);
    }
    uint32_t ru = dev_barrett_mod_u64(acc, p, mu);
    if (neg && ru != 0U) ru = p - ru;
    const int64_t c = (ru > half_p) ? (static_cast<int64_t>(ru) - static_cast<int64_t>(p))
                                    : static_cast<int64_t>(ru);
    out_base[static_cast<size_t>(ell) * out_stride] = static_cast<double>(c);
  }
  return true;
}

}  // namespace cuda_detail
}  // namespace sdp0
