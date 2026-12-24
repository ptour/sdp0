#include "sdp0/backend.hpp"
#include "sdp0/crt.hpp"
#include "sdp0/parallel.hpp"
#include "dev_float.cuh"
#include "../core/chol_inplace.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <type_traits>
#include <utility>
#include <vector>

namespace sdp0 {

namespace {

using cuda_detail::DevFloat;
using cuda_detail::DevFloatT;
using cuda_detail::kDevMaxLimbs;

// Exact multi-limb CRT reconstruction limit on GPU (up to 72 limbs = 4608 bits).
inline constexpr int kMaxCrtLimbs = 72;

inline void cuda_check(cudaError_t err, const char* expr, int line) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("CUDA error at cuda_backend.cu:") + std::to_string(line) +
                             " (" + expr + "): " + cudaGetErrorString(err));
  }
}

inline void cublas_check(cublasStatus_t st, const char* expr, int line) {
  if (st != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string("cuBLAS error at cuda_backend.cu:") +
                             std::to_string(line) + " (" + expr +
                             "): status=" + std::to_string(static_cast<int>(st)));
  }
}

#define SDP0_CUDA_CHECK(x) cuda_check((x), #x, __LINE__)
#define SDP0_CUBLAS_CHECK(x) cublas_check((x), #x, __LINE__)

inline int64_t ceil_div2(int64_t x) noexcept { return (x >= 0) ? ((x + 1) / 2) : (x / 2); }

// Lower-triangular column-major packed index for r >= c in an N x N matrix.
__host__ __device__ inline size_t packed_lower_idx(size_t r, size_t c, size_t N) noexcept {
  return c * N - (c * (c - 1)) / 2 + (r - c);
}

// ============================================================================
// RAII CUDA Resource Wrappers (zero raw cudaMalloc/cudaFree/handle leaks)
// ============================================================================

template <typename T>
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  ~DeviceBuffer() { reset(); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.cap_ = 0;
  }
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      size_ = other.size_;
      cap_ = other.cap_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.cap_ = 0;
    }
    return *this;
  }

  void ensure(size_t count) {
    if (count > cap_) {
      reset();
      if (count > 0) {
        T* p = nullptr;
        SDP0_CUDA_CHECK(cudaMalloc(&p, count * sizeof(T)));
        ptr_ = p;
        cap_ = count;
      }
    }
    size_ = count;
  }

  void reset() noexcept {
    if (ptr_) {
      const cudaError_t err = cudaFree(ptr_);
      (void)err;
      ptr_ = nullptr;
    }
    size_ = 0;
    cap_ = 0;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return cap_; }
  bool empty() const noexcept { return size_ == 0; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;
};

template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  ~PinnedBuffer() { reset(); }
  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;
  PinnedBuffer(PinnedBuffer&& other) noexcept
      : ptr_(other.ptr_), size_(other.size_), cap_(other.cap_) {
    other.ptr_ = nullptr;
    other.size_ = 0;
    other.cap_ = 0;
  }
  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      reset();
      ptr_ = other.ptr_;
      size_ = other.size_;
      cap_ = other.cap_;
      other.ptr_ = nullptr;
      other.size_ = 0;
      other.cap_ = 0;
    }
    return *this;
  }

  void ensure(size_t count) {
    if (count > cap_) {
      reset();
      if (count > 0) {
        T* p = nullptr;
        SDP0_CUDA_CHECK(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocDefault));
        ptr_ = p;
        cap_ = count;
      }
    }
    size_ = count;
  }

  void reset() noexcept {
    if (ptr_) {
      const cudaError_t err = cudaFreeHost(ptr_);
      (void)err;
      ptr_ = nullptr;
    }
    size_ = 0;
    cap_ = 0;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t cap_ = 0;
};

class CudaStreamGuard {
 public:
  CudaStreamGuard() = default;
  ~CudaStreamGuard() { reset(); }
  CudaStreamGuard(const CudaStreamGuard&) = delete;
  CudaStreamGuard& operator=(const CudaStreamGuard&) = delete;

  void create() {
    reset();
    SDP0_CUDA_CHECK(cudaStreamCreate(&stream_));
  }
  void reset() noexcept {
    if (stream_) {
      const cudaError_t err = cudaStreamDestroy(stream_);
      (void)err;
      stream_ = nullptr;
    }
  }
  cudaStream_t get() const noexcept { return stream_; }

 private:
  cudaStream_t stream_ = nullptr;
};

class CudaEventGuard {
 public:
  CudaEventGuard() = default;
  ~CudaEventGuard() { reset(); }
  CudaEventGuard(const CudaEventGuard&) = delete;
  CudaEventGuard& operator=(const CudaEventGuard&) = delete;
  CudaEventGuard(CudaEventGuard&& other) noexcept : ev_(other.ev_) { other.ev_ = nullptr; }
  CudaEventGuard& operator=(CudaEventGuard&&) = delete;

  void create(unsigned int flags = cudaEventDisableTiming) {
    reset();
    SDP0_CUDA_CHECK(cudaEventCreateWithFlags(&ev_, flags));
  }
  void reset() noexcept {
    if (ev_) {
      const cudaError_t err = cudaEventDestroy(ev_);
      (void)err;
      ev_ = nullptr;
    }
  }
  cudaEvent_t get() const noexcept { return ev_; }

 private:
  cudaEvent_t ev_ = nullptr;
};

class CublasHandleGuard {
 public:
  CublasHandleGuard() = default;
  ~CublasHandleGuard() { reset(); }
  CublasHandleGuard(const CublasHandleGuard&) = delete;
  CublasHandleGuard& operator=(const CublasHandleGuard&) = delete;

  void create() {
    reset();
    SDP0_CUBLAS_CHECK(cublasCreate(&handle_));
    SDP0_CUBLAS_CHECK(cublasSetMathMode(handle_, CUBLAS_PEDANTIC_MATH));
  }
  void reset() noexcept {
    if (handle_) {
      const cublasStatus_t st = cublasDestroy(handle_);
      (void)st;
      handle_ = nullptr;
    }
  }
  cublasHandle_t get() const noexcept { return handle_; }

 private:
  cublasHandle_t handle_ = nullptr;
};

// Synchronizes active streams on scope exit (e.g., exception unwind) before any host/device
// buffers are released or reused.
struct StreamSyncGuard {
  cudaStream_t s1 = nullptr;
  cudaStream_t s2 = nullptr;
  ~StreamSyncGuard() {
    if (s1) (void)cudaStreamSynchronize(s1);
    if (s2) (void)cudaStreamSynchronize(s2);
  }
};

// Pure-CPU cache of CrtContext (no CUDA resources, safe at process exit).
const CrtContext& get_cached_host_crt(long req_bits, size_t max_rows = kCrtTileRows) {
  const long bucket = ((req_bits + 63) / 64) * 64;
  static std::mutex mu;
  static std::map<std::pair<long, size_t>, std::unique_ptr<CrtContext>> cache;
  std::lock_guard<std::mutex> lk(mu);
  const auto key = std::make_pair(bucket, max_rows);
  auto it = cache.find(key);
  if (it == cache.end()) {
    it = cache.emplace(key, std::make_unique<CrtContext>(bucket, max_rows)).first;
  }
  return *it->second;
}

// Rows accumulated in FP64 between modular reductions in Schur assembly (SDP0_SCHUR_GROUP x 256,
// default 4). Larger groups use slightly smaller primes but unpack/reduce/repack the packed Gram
// accumulator far less often and give cuBLAS a longer k; the reconstructed Q is identical.
// Read per assembly (one getenv per call) so tests can compare group sizes in one process.
size_t schur_group_rows() {
  size_t g = 4;
  if (const char* e = std::getenv("SDP0_SCHUR_GROUP")) {
    const long x = std::atol(e);
    if (x >= 1 && x <= 64) g = static_cast<size_t>(x);
  }
  return g * kCrtTileRows;
}

// ============================================================================
// Device CRT metadata bundle (owned by CudaCrtCache, never static!)
// ============================================================================
struct DeviceCrtData {
  int K = 0;
  int L_M = 0;
  DeviceBuffer<uint32_t> d_p;
  DeviceBuffer<uint32_t> d_half_p;
  DeviceBuffer<uint64_t> d_mu;
  DeviceBuffer<uint64_t> d_base_mod_p;
  DeviceBuffer<uint32_t> d_pow32;  // [j * K + ell] = 2^{32 j} mod p_ell, j < kDevPow32Terms
  DeviceBuffer<uint32_t> d_w;
  DeviceBuffer<uint64_t> d_M;       // L_M limbs (LSB-first)
  DeviceBuffer<uint64_t> d_half_M;  // L_M limbs (LSB-first)
  DeviceBuffer<uint64_t> d_M_ell;   // K * L_M limbs (LSB-first per prime)

  void build(const CrtContext& crt) {
    K = static_cast<int>(crt.num_primes());
    L_M = static_cast<int>(crt.num_limbs());
    if (L_M > kMaxCrtLimbs) {
      throw std::runtime_error("DeviceCrtData: CRT modulus limbs (" + std::to_string(L_M) +
                               ") exceeds kMaxCrtLimbs (" + std::to_string(kMaxCrtLimbs) + ")");
    }
    std::vector<uint32_t> hp(K), hhalf(K), hw(K);
    std::vector<uint64_t> hmu(K), hbase(K), hM(L_M, 0), hHalfM(L_M, 0);
    std::vector<uint64_t> hMell(static_cast<size_t>(K) * static_cast<size_t>(L_M), 0);

    for (int ell = 0; ell < K; ++ell) {
      const CrtPrime& pr = crt.prime(static_cast<size_t>(ell));
      hp[ell] = pr.p;
      hhalf[ell] = pr.half_p;
      hw[ell] = pr.w;
      hmu[ell] = pr.mu;
      hbase[ell] = pr.base_mod_p;
      for (int l = 0; l < L_M && l < static_cast<int>(pr.M_ell.size()); ++l) {
        hMell[static_cast<size_t>(ell) * L_M + l] = static_cast<uint64_t>(pr.M_ell[l]);
      }
    }
    const size_t nM = mpz_size(crt.modulus());
    const mp_limb_t* ml = mpz_limbs_read(crt.modulus());
    for (size_t l = 0; l < nM && l < static_cast<size_t>(L_M); ++l) hM[l] = static_cast<uint64_t>(ml[l]);
    const size_t nH = mpz_size(crt.half_modulus());
    const mp_limb_t* hl = mpz_limbs_read(crt.half_modulus());
    for (size_t l = 0; l < nH && l < static_cast<size_t>(L_M); ++l) hHalfM[l] = static_cast<uint64_t>(hl[l]);

    d_p.ensure(static_cast<size_t>(K));
    d_half_p.ensure(static_cast<size_t>(K));
    d_w.ensure(static_cast<size_t>(K));
    d_mu.ensure(static_cast<size_t>(K));
    d_base_mod_p.ensure(static_cast<size_t>(K));
    d_M.ensure(static_cast<size_t>(L_M));
    d_half_M.ensure(static_cast<size_t>(L_M));
    d_M_ell.ensure(static_cast<size_t>(K) * static_cast<size_t>(L_M));

    SDP0_CUDA_CHECK(cudaMemcpy(d_p.data(), hp.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_half_p.data(), hhalf.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_w.data(), hw.data(), K * sizeof(uint32_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_mu.data(), hmu.data(), K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_base_mod_p.data(), hbase.data(), K * sizeof(uint64_t), cudaMemcpyHostToDevice));
    {
      std::vector<uint32_t> hpow(static_cast<size_t>(cuda_detail::kDevPow32Terms) * K);
      for (int ell = 0; ell < K; ++ell) {
        const uint64_t p = hp[ell];
        const uint64_t two32 = (1ULL << 32) % p;
        uint64_t v = 1 % p;
        for (int j = 0; j < cuda_detail::kDevPow32Terms; ++j) {
          hpow[static_cast<size_t>(j) * K + ell] = static_cast<uint32_t>(v);
          v = (v * two32) % p;
        }
      }
      d_pow32.ensure(hpow.size());
      SDP0_CUDA_CHECK(cudaMemcpy(d_pow32.data(), hpow.data(), hpow.size() * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice));
    }
    SDP0_CUDA_CHECK(cudaMemcpy(d_M.data(), hM.data(), L_M * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_half_M.data(), hHalfM.data(), L_M * sizeof(uint64_t), cudaMemcpyHostToDevice));
    SDP0_CUDA_CHECK(cudaMemcpy(d_M_ell.data(), hMell.data(),
                               static_cast<size_t>(K) * L_M * sizeof(uint64_t), cudaMemcpyHostToDevice));
  }
};

struct CudaCrtCache {
  std::map<std::pair<long, size_t>, std::unique_ptr<DeviceCrtData>> dev_map;

  const DeviceCrtData& get(long req_bits, size_t max_rows = kCrtTileRows) {
    const long bucket = ((req_bits + 63) / 64) * 64;
    const auto key = std::make_pair(bucket, max_rows);
    auto it = dev_map.find(key);
    if (it != dev_map.end()) return *it->second;
    const CrtContext& host_crt = get_cached_host_crt(bucket, max_rows);
    auto dev = std::make_unique<DeviceCrtData>();
    dev->build(host_crt);
    auto [ins, _] = dev_map.emplace(key, std::move(dev));
    return *ins->second;
  }
};

// Pack a single MPFR value into AoS entry (stride = 1 + L words) on host without per-call malloc.
// `scratch_tmp` must have precision L * 64 bits (only used when mpfr_get_prec(x) != L * 64).
inline void pack_mpfr_to_aos(mpfr_srcptr x, uint64_t* dst, int L, mpfr_ptr scratch_tmp) {
  if (mpfr_zero_p(x)) {
    std::memset(dst, 0, static_cast<size_t>(1 + L) * sizeof(uint64_t));
    return;
  }
  const int32_t sgn = (mpfr_sgn(x) < 0) ? -1 : 1;
  mpfr_srcptr src = x;
  if (mpfr_get_prec(x) != static_cast<mpfr_prec_t>(L) * 64) {
    mpfr_set(scratch_tmp, x, MPFR_RNDN);
    src = scratch_tmp;
  }
  const int32_t ex = static_cast<int32_t>(mpfr_get_exp(src));
  PackedMatrix::set_entry_meta(dst, ex, sgn);
  const mp_limb_t* limbs = src->_mpfr_d;
  for (int i = 0; i < L; ++i) {
    dst[1 + i] = static_cast<uint64_t>(limbs[L - 1 - i]);
  }
}

// Unpack a single AoS entry (stride = 1 + L words) into MPFR on host.
inline void unpack_aos_to_mpfr(const uint64_t* src, int L, mpfr_ptr dst) {
  if (L > kDevMaxLimbs) {
    throw std::runtime_error("unpack_aos_to_mpfr: limb count exceeds kDevMaxLimbs");
  }
  const int32_t sgn = PackedMatrix::entry_sign(src);
  if (sgn == 0) {
    mpfr_set_zero(dst, 0);
    return;
  }
  mp_limb_t limbs[kDevMaxLimbs + 2];
  for (int i = 0; i < L; ++i) limbs[L - 1 - i] = static_cast<mp_limb_t>(src[1 + i]);
  mpfr_t view;
  mpfr_custom_init_set(view, (sgn > 0) ? MPFR_REGULAR_KIND : -MPFR_REGULAR_KIND,
                       static_cast<mpfr_exp_t>(PackedMatrix::entry_exp(src)),
                       static_cast<mpfr_prec_t>(L) * 64, limbs);
  mpfr_set(dst, view, MPFR_RNDN);
}

// Launch-time dispatch of the working limb count L_acc onto a compile-time DevFloatT capacity.
// Specialized capacities keep DevFloat mantissas in registers (no local-memory spill); any other
// L_acc uses the generic kDevMaxLimbs instantiation with identical arithmetic.
template <class F>
void with_lacc_cap(int L_acc, F&& f) {
  switch (L_acc) {
    case 9: f(std::integral_constant<int, 9>{}); return;    // 512 bits
    case 13: f(std::integral_constant<int, 13>{}); return;  // 768 bits
    case 17: f(std::integral_constant<int, 17>{}); return;  // 1024 bits
    default: f(std::integral_constant<int, cuda_detail::kDevMaxLimbs>{}); return;
  }
}

// ============================================================================
// CUDA Kernels
// ============================================================================

// LP tile scaling: U_tile(r, col) = sqw[r] * B_tile(r, col).
template <int CAP>
__global__ void k_tile_lp_scale(const uint64_t* __restrict__ d_B_tile,
                                const uint64_t* __restrict__ d_sqw_aos, size_t t, size_t N,
                                int stored_L, int L_work, int L_acc_rt,
                                uint64_t* __restrict__ d_U_tile) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const size_t r = blockIdx.y;
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= t || col >= N) return;

  const size_t b_row_words = static_cast<size_t>(1 + stored_L) * N;
  const size_t u_row_words = static_cast<size_t>(1 + L_acc) * N;
  const uint64_t* b_row = d_B_tile + r * b_row_words;
  uint64_t* u_row = d_U_tile + r * u_row_words;

  DevFloatT<CAP> w, b;
  cuda_detail::df_load_aos(d_sqw_aos + r * static_cast<size_t>(1 + L_acc), L_acc, w, L_acc);
  if (w.sign == 0) {
    DevFloatT<CAP> z;
    cuda_detail::df_set_zero(z, L_acc);
    cuda_detail::df_store_soa(z, u_row, col, N, L_acc);
    return;
  }
  cuda_detail::df_load_soa(b_row, col, N, stored_L, b, L_acc);
  for (int i = L_work; i < L_acc; ++i) b.d[i] = 0ULL;
  DevFloatT<CAP> u = cuda_detail::df_mul(w, b, L_acc, L_acc);
  cuda_detail::df_store_soa(u, u_row, col, N, L_acc);
}

// Descriptor for one PSD block inside a tile.
struct GpuPsdTileBlock {
  uint32_t tile_row_offset;   // offset inside current tile [0..t)
  uint32_t b_row_offset;      // offset inside d_B_tile (0..t)
  uint32_t num_rows;          // r_cnt (<= 256)
  uint32_t is_compressed;     // 1 => U = L_tilde^T * B, 0 => solve L * U = B
  uint32_t factor_offset;     // offset into d_factors_aos (in entries of (1 + L_acc) words)
  uint32_t inv_diag_offset;   // offset into d_inv_diag_aos (for uncompressed TRSM)
};

// PSD tile multiply / forward-solve (one thread per column per PSD block in tile).
template <int CAP>
__global__ void k_tile_psd_apply(const uint64_t* __restrict__ d_B_tile,
                                 const GpuPsdTileBlock* __restrict__ d_blocks, int num_blocks,
                                 const uint64_t* __restrict__ d_factors_aos,
                                 const uint64_t* __restrict__ d_inv_diag_aos, size_t N,
                                 int stored_L, int L_work, int L_acc_rt,
                                 uint64_t* __restrict__ d_U_tile) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const int bi = blockIdx.y;
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (bi >= num_blocks || col >= N) return;

  const GpuPsdTileBlock blk = d_blocks[bi];
  const uint32_t r_cnt = blk.num_rows;
  const size_t b_row_words = static_cast<size_t>(1 + stored_L) * N;
  const size_t u_row_words = static_cast<size_t>(1 + L_acc) * N;
  const size_t fac_stride = static_cast<size_t>(1 + L_acc);

  if (blk.is_compressed) {
    for (uint32_t i = 0; i < r_cnt; ++i) {
      DevFloatT<CAP> acc;
      cuda_detail::df_set_zero(acc, L_acc);
      for (uint32_t s = i; s < r_cnt; ++s) {
        DevFloatT<CAP> lt, b;
        const size_t fidx = static_cast<size_t>(blk.factor_offset) + static_cast<size_t>(s) * r_cnt + i;
        cuda_detail::df_load_aos(d_factors_aos + fidx * fac_stride, L_acc, lt, L_acc);
        if (lt.sign == 0) continue;
        const uint64_t* b_row = d_B_tile + static_cast<size_t>(blk.b_row_offset + s) * b_row_words;
        cuda_detail::df_load_soa(b_row, col, N, stored_L, b, L_acc);
        if (b.sign == 0) continue;
        for (int k = L_work; k < L_acc; ++k) b.d[k] = 0ULL;
        DevFloatT<CAP> prod = cuda_detail::df_mul(lt, b, L_acc, L_acc);
        acc = cuda_detail::df_add_sub(acc, prod, false, L_acc);
      }
      uint64_t* u_row = d_U_tile + static_cast<size_t>(blk.tile_row_offset + i) * u_row_words;
      cuda_detail::df_store_soa(acc, u_row, col, N, L_acc);
    }
  } else {
    for (uint32_t i = 0; i < r_cnt; ++i) {
      DevFloatT<CAP> sum;
      const uint64_t* b_row = d_B_tile + static_cast<size_t>(blk.b_row_offset + i) * b_row_words;
      cuda_detail::df_load_soa(b_row, col, N, stored_L, sum, L_acc);
      for (int k = L_work; k < L_acc; ++k) sum.d[k] = 0ULL;
      for (uint32_t s = 0; s < i; ++s) {
        DevFloatT<CAP> l_is, u_s;
        const size_t fidx = static_cast<size_t>(blk.factor_offset) + static_cast<size_t>(i) * r_cnt + s;
        cuda_detail::df_load_aos(d_factors_aos + fidx * fac_stride, L_acc, l_is, L_acc);
        if (l_is.sign == 0) continue;
        const uint64_t* u_prev_row =
            d_U_tile + static_cast<size_t>(blk.tile_row_offset + s) * u_row_words;
        cuda_detail::df_load_soa(u_prev_row, col, N, L_acc, u_s, L_acc);
        if (u_s.sign == 0) continue;
        DevFloatT<CAP> prod = cuda_detail::df_mul(l_is, u_s, L_acc, L_acc);
        sum = cuda_detail::df_add_sub(sum, prod, true, L_acc);
      }
      DevFloatT<CAP> inv_d;
      const size_t didx = static_cast<size_t>(blk.inv_diag_offset) + i;
      cuda_detail::df_load_aos(d_inv_diag_aos + didx * fac_stride, L_acc, inv_d, L_acc);
      DevFloatT<CAP> u_i = cuda_detail::df_mul(sum, inv_d, L_acc, L_acc);
      uint64_t* u_row = d_U_tile + static_cast<size_t>(blk.tile_row_offset + i) * u_row_words;
      cuda_detail::df_store_soa(u_i, u_row, col, N, L_acc);
    }
  }
}

// Schur: extract CRT residues from row-SoA d_U_tile(t x N).
template <int CAP>
__global__ void k_extract_residues_crt(const uint64_t* __restrict__ d_U_tile, size_t t, size_t N,
                                       int L_acc_rt, const int64_t* __restrict__ d_col_shift,
                                       int max_int_bits, const uint32_t* __restrict__ d_p,
                                       const uint32_t* __restrict__ d_half_p,
                                       const uint64_t* __restrict__ d_mu,
                                       const uint32_t* __restrict__ d_pow32, int K,
                                       int32_t* __restrict__ d_actual_max_exp,
                                       int* __restrict__ d_overflow_flag,
                                       double* __restrict__ d_A_res, size_t plane_stride,
                                       size_t row_off) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const size_t r = blockIdx.y;
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= t || col >= N) return;

  const size_t u_row_words = static_cast<size_t>(1 + L_acc) * N;
  const uint64_t* u_row = d_U_tile + r * u_row_words;
  DevFloatT<CAP> v;
  cuda_detail::df_load_soa(u_row, col, N, L_acc, v, L_acc);

  if (v.sign != 0) {
    atomicMax(&d_actual_max_exp[col], v.exp);
  }
  // Residue planes hold up to plane_stride / N rows (one accumulation group); this tile's rows
  // start at row_off.
  const size_t stride = plane_stride;
  double* out_base = d_A_res + (row_off + r) * N + col;
  if (*d_overflow_flag != 0) {
    // Attempt already failed: keep tracking exponents (above) for the retry's shifts, and write
    // zeros so the group GEMM/reducer never consumes uninitialized (possibly cold) storage.
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * stride] = 0.0;
    return;
  }
  const bool ok = cuda_detail::df_quantize_and_extract_crt(
      v, L_acc, d_col_shift[col], max_int_bits, d_p, d_half_p, d_mu, d_pow32, K, out_base,
      stride);
  if (!ok) {
    atomicExch(d_overflow_flag, 1);
  }
}

// GPU-side CRT residue extraction for Cholesky GEMM/SYRK from row-major AoS matrix d_M_aos
// (rows x cols, entry stride 1 + L_in) for column slice [s0, s0 + t) into col-major d_M_tile
// [ell * (rows * t) + s * rows + row].
__global__ void k_extract_aos_mat_residues_crt(const uint64_t* __restrict__ d_M_aos, size_t rows,
                                               size_t cols, size_t s0, size_t t, int L_in,
                                               const int64_t* __restrict__ d_row_shift,
                                               const uint8_t* __restrict__ d_zero_row,
                                               int max_int_bits, const uint32_t* __restrict__ d_p,
                                               const uint32_t* __restrict__ d_half_p,
                                               const uint64_t* __restrict__ d_mu,
                                               const uint32_t* __restrict__ d_pow32, int K,
                                               int* __restrict__ d_overflow_flag,
                                               double* __restrict__ d_M_tile) {
  const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t s = blockIdx.y;
  if (row >= rows || s >= t) return;

  const size_t stride = rows * t;
  double* out_base = d_M_tile + s * rows + row;
  if (d_zero_row[row]) {
    for (int ell = 0; ell < K; ++ell) out_base[static_cast<size_t>(ell) * stride] = 0.0;
    return;
  }

  const size_t entry_stride = static_cast<size_t>(1 + L_in);
  const uint64_t* src = d_M_aos + (row * cols + (s0 + s)) * entry_stride;
  DevFloat v;
  cuda_detail::df_load_aos(src, L_in, v, L_in);
  const bool ok = cuda_detail::df_quantize_and_extract_crt(
      v, L_in, d_row_shift[row], max_int_bits, d_p, d_half_p, d_mu, d_pow32, K, out_base,
      stride);
  if (!ok) {
    atomicExch(d_overflow_flag, 1);
  }
}

// Schur accumulation helper: unpack lower-triangular block [r0:r0+nr, c0:c0+nc] from packed d_C_tri.
__global__ void k_unpack_tri_panel(const double* __restrict__ d_C_tri, size_t N, size_t tri_n,
                                   size_t r0, size_t c0, size_t nr, size_t nc, bool is_diag, int K,
                                   double* __restrict__ d_blk) {
  const int ell = blockIdx.z;
  const size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ell >= K || i >= nr || j >= nc) return;

  double* dst = d_blk + static_cast<size_t>(ell) * (nr * nc);
  if (is_diag && i < j) {
    dst[j * nr + i] = 0.0;
    return;
  }
  const size_t r = r0 + i;
  const size_t c = c0 + j;
  const size_t idx = packed_lower_idx(r, c, N);
  dst[j * nr + i] = d_C_tri[static_cast<size_t>(ell) * tri_n + idx];
}

// Schur accumulation helper: reduce dense col-major batched buffer d_blk modulo p_ell and pack back into d_C_tri.
__global__ void k_pack_reduce_tri_panel(const double* __restrict__ d_blk, size_t N, size_t tri_n,
                                        size_t r0, size_t c0, size_t nr, size_t nc, bool is_diag,
                                        const uint32_t* __restrict__ d_p,
                                        const uint32_t* __restrict__ d_half_p,
                                        const uint64_t* __restrict__ d_mu, int K,
                                        double* __restrict__ d_C_tri) {
  const int ell = blockIdx.z;
  const size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ell >= K || i >= nr || j >= nc) return;
  if (is_diag && i < j) return;

  const double val = d_blk[static_cast<size_t>(ell) * (nr * nc) + j * nr + i];
  const int64_t iv = llrint(val);
  const bool neg = (iv < 0);
  const uint64_t av = neg ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
  const uint32_t p = d_p[ell];
  const uint32_t half_p = d_half_p[ell];
  uint32_t rem = cuda_detail::dev_barrett_mod_u64(av, p, d_mu[ell]);
  if (neg && rem != 0U) rem = p - rem;
  const int64_t centered =
      (rem > half_p) ? (static_cast<int64_t>(rem) - static_cast<int64_t>(p)) : static_cast<int64_t>(rem);

  const size_t r = r0 + i;
  const size_t c = c0 + j;
  const size_t idx = packed_lower_idx(r, c, N);
  d_C_tri[static_cast<size_t>(ell) * tri_n + idx] = static_cast<double>(centered);
}

// Reduce an arbitrary batched dense FP64 matrix C[K * M * N] modulo p_ell in-place.
__global__ void k_reduce_dense_crt(double* __restrict__ d_C, size_t mn,
                                   const uint32_t* __restrict__ d_p,
                                   const uint32_t* __restrict__ d_half_p,
                                   const uint64_t* __restrict__ d_mu, int K) {
  const int ell = blockIdx.y;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (ell >= K || idx >= mn) return;

  const size_t pos = static_cast<size_t>(ell) * mn + idx;
  const int64_t iv = llrint(d_C[pos]);
  const bool neg = (iv < 0);
  const uint64_t av = neg ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
  const uint32_t p = d_p[ell];
  const uint32_t half_p = d_half_p[ell];
  uint32_t rem = cuda_detail::dev_barrett_mod_u64(av, p, d_mu[ell]);
  if (neg && rem != 0U) rem = p - rem;
  const int64_t centered =
      (rem > half_p) ? (static_cast<int64_t>(rem) - static_cast<int64_t>(p)) : static_cast<int64_t>(rem);
  d_C[pos] = static_cast<double>(centered);
}

__device__ void crt_reconstruct_one_entry(const double* __restrict__ d_res_base, size_t res_stride,
                                          int K, int L_M, const uint32_t* __restrict__ d_p,
                                          const uint64_t* __restrict__ d_mu,
                                          const uint32_t* __restrict__ d_w,
                                          const uint64_t* __restrict__ d_M,
                                          const uint64_t* __restrict__ d_half_M,
                                          const uint64_t* __restrict__ d_M_ell, int64_t out_shift,
                                          int L_out, uint64_t* __restrict__ dst_aos) {
  uint64_t acc[kMaxCrtLimbs + 2];
  for (int l = 0; l <= L_M; ++l) acc[l] = 0ULL;

  double q_float = 0.0;
  for (int ell = 0; ell < K; ++ell) {
    const int64_t iv = llrint(d_res_base[static_cast<size_t>(ell) * res_stride]);
    const uint32_t p = d_p[ell];
    const uint64_t mu = d_mu[ell];
    const bool neg = (iv < 0);
    const uint64_t av = neg ? static_cast<uint64_t>(-iv) : static_cast<uint64_t>(iv);
    uint32_t r = cuda_detail::dev_barrett_mod_u64(av, p, mu);
    if (neg && r != 0U) r = p - r;
    const uint32_t c_ell =
        cuda_detail::dev_barrett_mod_u64(static_cast<uint64_t>(r) * static_cast<uint64_t>(d_w[ell]),
                                         p, mu);
    if (c_ell == 0U) continue;
    q_float += static_cast<double>(c_ell) / static_cast<double>(p);

    const uint64_t* mell = d_M_ell + static_cast<size_t>(ell) * L_M;
    const uint64_t cm = static_cast<uint64_t>(c_ell);
    uint64_t carry = 0ULL;
    for (int l = 0; l < L_M; ++l) {
      const uint64_t ml = mell[l];
      const uint64_t lo = cm * ml;
      const uint64_t hi = cuda_detail::mul64_hi(cm, ml);
      const uint64_t s1 = acc[l] + lo;
      const uint64_t c1 = (s1 < acc[l]) ? 1ULL : 0ULL;
      const uint64_t s2 = s1 + carry;
      const uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
      acc[l] = s2;
      carry = hi + c1 + c2;
    }
    acc[L_M] += carry;
  }

  const uint64_t q_est = static_cast<uint64_t>(floor(q_float));
  int64_t top_signed = static_cast<int64_t>(acc[L_M]);
  if (q_est > 0ULL) {
    uint64_t mul_carry = 0ULL;
    uint64_t sub_borrow = 0ULL;
    for (int l = 0; l < L_M; ++l) {
      const uint64_t ml = d_M[l];
      const uint64_t lo = q_est * ml;
      const uint64_t hi = cuda_detail::mul64_hi(q_est, ml);
      const uint64_t p_lo = lo + mul_carry;
      const uint64_t p_c = (p_lo < lo) ? 1ULL : 0ULL;
      mul_carry = hi + p_c;

      const uint64_t ai = acc[l];
      const uint64_t d1 = ai - p_lo;
      const uint64_t b1 = (ai < p_lo) ? 1ULL : 0ULL;
      const uint64_t d2 = d1 - sub_borrow;
      const uint64_t b2 = (d1 < sub_borrow) ? 1ULL : 0ULL;
      acc[l] = d2;
      sub_borrow = b1 + b2;
    }
    top_signed -= static_cast<int64_t>(mul_carry) + static_cast<int64_t>(sub_borrow);
  }

  while (top_signed < 0) {
    uint64_t carry = 0ULL;
    for (int l = 0; l < L_M; ++l) {
      const uint64_t s1 = acc[l] + d_M[l];
      const uint64_t c1 = (s1 < acc[l]) ? 1ULL : 0ULL;
      const uint64_t s2 = s1 + carry;
      const uint64_t c2 = (s2 < s1) ? 1ULL : 0ULL;
      acc[l] = s2;
      carry = c1 + c2;
    }
    top_signed += static_cast<int64_t>(carry);
  }
  auto cmp_ge = [&](const uint64_t* a, const uint64_t* b) -> int {
    for (int l = L_M - 1; l >= 0; --l) {
      if (a[l] != b[l]) return (a[l] > b[l]) ? 1 : -1;
    }
    return 0;
  };
  while (top_signed > 0 || cmp_ge(acc, d_M) >= 0) {
    uint64_t borrow = 0ULL;
    for (int l = 0; l < L_M; ++l) {
      const uint64_t ai = acc[l];
      const uint64_t bi = d_M[l];
      const uint64_t d1 = ai - bi;
      const uint64_t b1 = (ai < bi) ? 1ULL : 0ULL;
      const uint64_t d2 = d1 - borrow;
      const uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
      acc[l] = d2;
      borrow = b1 + b2;
    }
    top_signed -= static_cast<int64_t>(borrow);
  }

  int32_t sign = 1;
  if (cmp_ge(acc, d_half_M) > 0) {
    sign = -1;
    uint64_t borrow = 0ULL;
    for (int l = 0; l < L_M; ++l) {
      const uint64_t mi = d_M[l];
      const uint64_t ai = acc[l];
      const uint64_t d1 = mi - ai;
      const uint64_t b1 = (mi < ai) ? 1ULL : 0ULL;
      const uint64_t d2 = d1 - borrow;
      const uint64_t b2 = (d1 < borrow) ? 1ULL : 0ULL;
      acc[l] = d2;
      borrow = b1 + b2;
    }
  }

  int top = L_M - 1;
  while (top >= 0 && acc[top] == 0ULL) --top;
  DevFloat out;
  if (top < 0) {
    cuda_detail::df_set_zero(out, L_out);
    cuda_detail::df_store_aos(out, dst_aos, L_out);
    return;
  }

  const int lz = cuda_detail::clz64(acc[top]);
  const int64_t bit_len = static_cast<int64_t>(top) * 64 + (64 - lz);
  out.sign = sign;
  out.exp = static_cast<int32_t>(bit_len + out_shift);

  auto get_shifted_word = [&](int k_from_top) -> uint64_t {
    const int idx = top - k_from_top;
    const uint64_t hi = (idx >= 0) ? acc[idx] : 0ULL;
    if (lz == 0) return hi;
    const uint64_t lo = (idx - 1 >= 0) ? acc[idx - 1] : 0ULL;
    return (hi << lz) | (lo >> (64 - lz));
  };

  for (int i = 0; i < L_out; ++i) out.d[i] = get_shifted_word(i);
  const uint64_t guard = get_shifted_word(L_out);
  bool sticky = false;
  for (int k = L_out + 1; top - k + 1 >= 0; ++k) {
    if (get_shifted_word(k) != 0ULL) {
      sticky = true;
      break;
    }
  }
  cuda_detail::df_round_rne(out, L_out, guard, sticky);
  cuda_detail::df_store_aos(out, dst_aos, L_out);
}

// Reconstruct packed lower-triangle Q on GPU from d_C_tri[K * tri_n].
__global__ void k_crt_reconstruct_tri(const double* __restrict__ d_C_tri, size_t tri_n,
                                      const uint32_t* __restrict__ d_row_idx,
                                      const uint32_t* __restrict__ d_col_idx,
                                      const int64_t* __restrict__ d_col_shift,
                                      const int32_t* __restrict__ d_actual_max_exp, int K, int L_M,
                                      const uint32_t* __restrict__ d_p,
                                      const uint64_t* __restrict__ d_mu,
                                      const uint32_t* __restrict__ d_w,
                                      const uint64_t* __restrict__ d_M,
                                      const uint64_t* __restrict__ d_half_M,
                                      const uint64_t* __restrict__ d_M_ell, int L_out,
                                      uint64_t* __restrict__ d_Q_aos) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tri_n) return;

  const uint32_t r = d_row_idx[idx];
  const uint32_t c = d_col_idx[idx];
  uint64_t* dst = d_Q_aos + idx * static_cast<size_t>(1 + L_out);
  if (d_actual_max_exp[r] == INT32_MIN || d_actual_max_exp[c] == INT32_MIN) {
    DevFloat z;
    cuda_detail::df_set_zero(z, L_out);
    cuda_detail::df_store_aos(z, dst, L_out);
    return;
  }
  const int64_t out_shift = -(d_col_shift[r] + d_col_shift[c]);
  crt_reconstruct_one_entry(d_C_tri + idx, tri_n, K, L_M, d_p, d_mu, d_w, d_M, d_half_M, d_M_ell,
                            out_shift, L_out, dst);
}

// Reconstruct dense col-major m x n matrix C on GPU from d_C[K * m * n].
__global__ void k_crt_reconstruct_dense(const double* __restrict__ d_C, size_t m, size_t n,
                                        const int64_t* __restrict__ d_row_shift_a,
                                        const int64_t* __restrict__ d_row_shift_b,
                                        const uint8_t* __restrict__ d_zero_a,
                                        const uint8_t* __restrict__ d_zero_b, int K, int L_M,
                                        const uint32_t* __restrict__ d_p,
                                        const uint64_t* __restrict__ d_mu,
                                        const uint32_t* __restrict__ d_w,
                                        const uint64_t* __restrict__ d_M,
                                        const uint64_t* __restrict__ d_half_M,
                                        const uint64_t* __restrict__ d_M_ell, int L_out,
                                        uint64_t* __restrict__ d_out_aos) {
  const size_t mn = m * n;
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= mn) return;

  const size_t r = idx % m;
  const size_t c = idx / m;
  uint64_t* dst = d_out_aos + idx * static_cast<size_t>(1 + L_out);
  if (d_zero_a[r] || d_zero_b[c]) {
    DevFloat z;
    cuda_detail::df_set_zero(z, L_out);
    cuda_detail::df_store_aos(z, dst, L_out);
    return;
  }
  const int64_t out_shift = -(d_row_shift_a[r] + d_row_shift_b[c]);
  crt_reconstruct_one_entry(d_C + idx, mn, K, L_M, d_p, d_mu, d_w, d_M, d_half_M, d_M_ell,
                            out_shift, L_out, dst);
}

// Reconstruct packed lower-triangle symmetric SYRK result from d_C_tri[K * tri_m].
__global__ void k_crt_reconstruct_syrk_tri(const double* __restrict__ d_C_tri, size_t tri_m,
                                           const uint32_t* __restrict__ d_row_idx,
                                           const uint32_t* __restrict__ d_col_idx,
                                           const int64_t* __restrict__ d_row_shift,
                                           const uint8_t* __restrict__ d_zero_row, int K, int L_M,
                                           const uint32_t* __restrict__ d_p,
                                           const uint64_t* __restrict__ d_mu,
                                           const uint32_t* __restrict__ d_w,
                                           const uint64_t* __restrict__ d_M,
                                           const uint64_t* __restrict__ d_half_M,
                                           const uint64_t* __restrict__ d_M_ell, int L_out,
                                           uint64_t* __restrict__ d_out_aos) {
  const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= tri_m) return;

  const uint32_t r = d_row_idx[idx];
  const uint32_t c = d_col_idx[idx];
  uint64_t* dst = d_out_aos + idx * static_cast<size_t>(1 + L_out);
  if (d_zero_row[r] || d_zero_row[c]) {
    DevFloat z;
    cuda_detail::df_set_zero(z, L_out);
    cuda_detail::df_store_aos(z, dst, L_out);
    return;
  }
  const int64_t out_shift = -(d_row_shift[r] + d_row_shift[c]);
  crt_reconstruct_one_entry(d_C_tri + idx, tri_m, K, L_M, d_p, d_mu, d_w, d_M, d_half_M, d_M_ell,
                            out_shift, L_out, dst);
}

// GPU apply_B: out[r] = dot(B_tile[r, 0..N-1], y[0..N-1]) (64 threads per row).
template <int CAP>
__global__ void k_apply_B_rows(const uint64_t* __restrict__ d_B_rows,
                               const uint64_t* __restrict__ d_y_aos, size_t num_rows, size_t N,
                               int stored_L, int L_work, int L_acc_rt,
                               uint64_t* __restrict__ d_out_aos) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const size_t r = blockIdx.x;
  if (r >= num_rows) return;

  const int tid = threadIdx.x;
  const size_t b_row_words = static_cast<size_t>(1 + stored_L) * N;
  const uint64_t* b_row = d_B_rows + r * b_row_words;
  const size_t y_stride = static_cast<size_t>(1 + L_acc);

  DevFloatT<CAP> acc;
  cuda_detail::df_set_zero(acc, L_acc);
  for (size_t col = static_cast<size_t>(tid); col < N; col += static_cast<size_t>(blockDim.x)) {
    DevFloatT<CAP> b, y;
    cuda_detail::df_load_soa(b_row, col, N, stored_L, b, L_acc);
    if (b.sign == 0) continue;
    cuda_detail::df_load_aos(d_y_aos + col * y_stride, L_acc, y, L_acc);
    if (y.sign == 0) continue;
    for (int i = L_work; i < L_acc; ++i) b.d[i] = 0ULL;
    DevFloatT<CAP> prod = cuda_detail::df_mul(b, y, L_acc, L_acc);
    acc = cuda_detail::df_add_sub(acc, prod, false, L_acc);
  }

  __shared__ DevFloatT<CAP> smem[64];
  smem[tid] = acc;
  __syncthreads();
  for (int step = blockDim.x / 2; step > 0; step >>= 1) {
    if (tid < step) {
      smem[tid] = cuda_detail::df_add_sub(smem[tid], smem[tid + step], false, L_acc);
    }
    __syncthreads();
  }
  if (tid == 0) {
    cuda_detail::df_store_aos(smem[0], d_out_aos + r * static_cast<size_t>(1 + L_acc), L_acc);
  }
}

// GPU apply_BT partial chunked accumulation (100% coalesced across columns).
template <int CAP>
__global__ void k_apply_BT_chunk(const uint64_t* __restrict__ d_B_rows,
                                 const uint64_t* __restrict__ d_x_aos, size_t num_rows, size_t N,
                                 int stored_L, int L_work, int L_acc_rt, int num_chunks,
                                 uint64_t* __restrict__ d_partial_aos) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int chunk = blockIdx.y;
  if (col >= N || chunk >= num_chunks) return;

  const size_t chunk_size =
      (num_rows + static_cast<size_t>(num_chunks) - 1) / static_cast<size_t>(num_chunks);
  const size_t r0 = static_cast<size_t>(chunk) * chunk_size;
  const size_t r1 = (r0 + chunk_size < num_rows) ? (r0 + chunk_size) : num_rows;

  const size_t b_row_words = static_cast<size_t>(1 + stored_L) * N;
  const size_t x_stride = static_cast<size_t>(1 + L_acc);

  DevFloatT<CAP> acc;
  cuda_detail::df_set_zero(acc, L_acc);
  for (size_t r = r0; r < r1; ++r) {
    DevFloatT<CAP> x;
    cuda_detail::df_load_aos(d_x_aos + r * x_stride, L_acc, x, L_acc);
    if (x.sign == 0) continue;
    DevFloatT<CAP> b;
    cuda_detail::df_load_soa(d_B_rows + r * b_row_words, col, N, stored_L, b, L_acc);
    if (b.sign == 0) continue;
    for (int i = L_work; i < L_acc; ++i) b.d[i] = 0ULL;
    DevFloatT<CAP> prod = cuda_detail::df_mul(x, b, L_acc, L_acc);
    acc = cuda_detail::df_add_sub(acc, prod, false, L_acc);
  }
  const size_t out_idx = static_cast<size_t>(chunk) * N + col;
  cuda_detail::df_store_aos(acc, d_partial_aos + out_idx * static_cast<size_t>(1 + L_acc), L_acc);
}

template <int CAP>
__global__ void k_reduce_BT_chunks(const uint64_t* __restrict__ d_partial_aos, int num_chunks,
                                   size_t N, int L_acc_rt, uint64_t* __restrict__ d_out_aos) {
  const int L_acc = (CAP < cuda_detail::kDevMaxLimbs) ? CAP : L_acc_rt;
  const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (col >= N) return;
  const size_t stride = static_cast<size_t>(1 + L_acc);
  DevFloatT<CAP> acc;
  cuda_detail::df_set_zero(acc, L_acc);
  for (int c = 0; c < num_chunks; ++c) {
    DevFloatT<CAP> v;
    cuda_detail::df_load_aos(d_partial_aos + (static_cast<size_t>(c) * N + col) * stride, L_acc, v,
                             L_acc);
    acc = cuda_detail::df_add_sub(acc, v, false, L_acc);
  }
  cuda_detail::df_store_aos(acc, d_out_aos + col * stride, L_acc);
}

// ============================================================================
// Verify integer-exact cuBLAS accumulation on each device.
// ============================================================================
void verify_cublas_exactness_once(cublasHandle_t handle, int device_id) {
  static std::mutex mu;
  static std::unordered_set<int> verified_devices;
  std::lock_guard<std::mutex> lk(mu);
  if (verified_devices.count(device_id) > 0) return;

  SDP0_CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
  cudaStream_t stream = nullptr;
  SDP0_CUBLAS_CHECK(cublasGetStream(handle, &stream));

  constexpr uint32_t p_max = 8388593U;
  constexpr uint64_t h_int = (p_max - 1) / 2;
  constexpr int n = 4;
  constexpr int k = static_cast<int>(kCrtTileRows);
  std::vector<double> hA(n * k);
  for (int s = 0; s < k; ++s) {
    hA[0 + s * n] = static_cast<double>(h_int);
    hA[1 + s * n] = (s % 2 == 0) ? static_cast<double>(h_int) : -static_cast<double>(h_int);
    hA[2 + s * n] = (s % 3 == 0) ? -static_cast<double>(h_int) : static_cast<double>(h_int);
    hA[3 + s * n] = static_cast<double>(((s * 17 + 5) % 97) - 48);
  }
  std::vector<double> hC_init(n * n, 0.0);
  for (int c = 0; c < n; ++c) {
    for (int r = c; r < n; ++r) {
      hC_init[r + c * n] =
          ((r + c) % 2 == 0) ? static_cast<double>(h_int) : -static_cast<double>(h_int);
    }
  }

  std::vector<int64_t> C_ref(n * n, 0);
  for (int c = 0; c < n; ++c) {
    for (int r = c; r < n; ++r) {
      int64_t acc = static_cast<int64_t>(std::llround(hC_init[r + c * n]));
      for (int s = 0; s < k; ++s) {
        acc += static_cast<int64_t>(std::llround(hA[r + s * n])) *
               static_cast<int64_t>(std::llround(hA[c + s * n]));
      }
      C_ref[r + c * n] = acc;
    }
  }

  DeviceBuffer<double> dA, dC;
  dA.ensure(hA.size());
  dC.ensure(hC_init.size());
  SDP0_CUDA_CHECK(cudaMemcpyAsync(dA.data(), hA.data(), hA.size() * sizeof(double),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(dC.data(), hC_init.data(), hC_init.size() * sizeof(double),
                                  cudaMemcpyHostToDevice, stream));

  const double one = 1.0;
  SDP0_CUBLAS_CHECK(cublasDsyrk(handle, CUBLAS_FILL_MODE_LOWER, CUBLAS_OP_N, n, k, &one, dA.data(),
                                n, &one, dC.data(), n));
  std::vector<double> hC_syrk(n * n, 0.0);
  SDP0_CUDA_CHECK(cudaMemcpyAsync(hC_syrk.data(), dC.data(), hC_syrk.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream));

  SDP0_CUDA_CHECK(cudaMemcpyAsync(dC.data(), hC_init.data(), hC_init.size() * sizeof(double),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T, n, n, k, &one, dA.data(), n,
                                dA.data(), n, &one, dC.data(), n));
  std::vector<double> hC_gemm(n * n, 0.0);
  SDP0_CUDA_CHECK(cudaMemcpyAsync(hC_gemm.data(), dC.data(), hC_gemm.size() * sizeof(double),
                                  cudaMemcpyDeviceToHost, stream));
  SDP0_CUDA_CHECK(cudaStreamSynchronize(stream));

  for (int c = 0; c < n; ++c) {
    for (int r = c; r < n; ++r) {
      if (static_cast<int64_t>(std::llround(hC_syrk[r + c * n])) != C_ref[r + c * n]) {
        throw std::runtime_error(
            "CudaBackend startup guard FAILED: cublasDsyrk is not integer-exact at worst-case 23-bit residues!");
      }
      if (static_cast<int64_t>(std::llround(hC_gemm[r + c * n])) != C_ref[r + c * n]) {
        throw std::runtime_error(
            "CudaBackend startup guard FAILED: cublasDgemm is not integer-exact at worst-case 23-bit residues!");
      }
    }
  }
  verified_devices.insert(device_id);
}

// ============================================================================
// Persistent Scratch Arena for GPU Recursive Cholesky
// ============================================================================
struct CholScratch {
  DeviceBuffer<uint64_t> d_A_aos;
  DeviceBuffer<uint64_t> d_B_aos;
  DeviceBuffer<double> d_A_tile;
  DeviceBuffer<double> d_B_tile;
  DeviceBuffer<double> d_C;
  DeviceBuffer<double> d_C_blk;
  DeviceBuffer<int64_t> d_sa;
  DeviceBuffer<int64_t> d_sb;
  DeviceBuffer<uint8_t> d_za;
  DeviceBuffer<uint8_t> d_zb;
  DeviceBuffer<int> d_ov;
  DeviceBuffer<uint64_t> d_out_aos;
  DeviceBuffer<uint32_t> d_tri_row;
  DeviceBuffer<uint32_t> d_tri_col;
  size_t cached_tri_m = 0;

  std::vector<uint64_t> h_A_aos;
  std::vector<uint64_t> h_B_aos;
  std::vector<uint64_t> h_out_aos;

  void ensure_tri_index(size_t m, cudaStream_t stream) {
    if (cached_tri_m == m && !d_tri_row.empty()) return;
    const size_t tri_m = m * (m + 1) / 2;
    if (tri_m == 0) return;
    std::vector<uint32_t> hr(tri_m), hc(tri_m);
    size_t idx = 0;
    for (size_t c = 0; c < m; ++c) {
      for (size_t r = c; r < m; ++r, ++idx) {
        hr[idx] = static_cast<uint32_t>(r);
        hc[idx] = static_cast<uint32_t>(c);
      }
    }
    d_tri_row.ensure(tri_m);
    d_tri_col.ensure(tri_m);
    SDP0_CUDA_CHECK(cudaMemcpyAsync(d_tri_row.data(), hr.data(), tri_m * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream));
    SDP0_CUDA_CHECK(cudaMemcpyAsync(d_tri_col.data(), hc.data(), tri_m * sizeof(uint32_t),
                                    cudaMemcpyHostToDevice, stream));
    SDP0_CUDA_CHECK(cudaStreamSynchronize(stream));
    cached_tri_m = m;
  }
};

// ============================================================================
// GPU CRT GEMM (C = A * B^T) & Packed Lower-Tri SYRK (C = A * A^T)
// ============================================================================
// Generic GPU CRT product core: emit(i, j, value) receives each entry of A * B^T rounded to
// work_prec. getA(i, s) / getB(j, s) return const BigFloat& (views into any matrix).
template <class GetA, class GetB, class Emit>
void gpu_crt_gemm_core(size_t m, size_t n, size_t k, GetA getA, GetB getB, Emit emit,
                       long work_prec, int num_threads, cublasHandle_t handle,
                       cudaStream_t stream, CudaCrtCache& crt_cache, CholScratch& sc) {
  if (m == 0 || n == 0 || k == 0) return;

  const int L_work = static_cast<int>((work_prec + 63) / 64);
  if (L_work > kDevMaxLimbs) {
    throw std::runtime_error("gpu_crt_gemm_ABT: work_prec exceeds kDevMaxLimbs");
  }
  constexpr long kGuardLo = 32;
  const long max_int_bits = work_prec + kGuardLo + 4;
  if ((max_int_bits + 63) / 64 > kDevMaxLimbs + 1) {
    throw std::runtime_error("gpu_crt_gemm_ABT: max_int_bits exceeds kDevMaxLimbs+1");
  }
  const long req_bits = CrtContext::required_bits_for_dot(max_int_bits, k);
  const DeviceCrtData& dcrt = crt_cache.get(req_bits);
  const int K = dcrt.K;

  // Compute row shifts and pack A (m x k) and B (n x k) to AoS in parallel on host.
  std::vector<int64_t> shift_a(m, 0), shift_b(n, 0);
  std::vector<uint8_t> zero_a(m, 1), zero_b(n, 1);
  const size_t entry_words = static_cast<size_t>(1 + L_work);
  sc.h_A_aos.resize(m * k * entry_words);
  sc.h_B_aos.resize(n * k * entry_words);

  parallel_for_chunks(m, num_threads, [&](int, size_t i0, size_t i1) {
    BigFloat tmp(static_cast<long>(L_work) * 64);
    for (size_t i = i0; i < i1; ++i) {
      int64_t mx = std::numeric_limits<int64_t>::min();
      for (size_t s = 0; s < k; ++s) {
        const BigFloat& v = getA(i, s);
        if (!v.is_zero()) {
          const int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
          if (ex > mx) mx = ex;
        }
        pack_mpfr_to_aos(v.raw(), sc.h_A_aos.data() + (i * k + s) * entry_words, L_work, tmp.raw());
      }
      if (mx != std::numeric_limits<int64_t>::min()) {
        zero_a[i] = 0;
        shift_a[i] = (work_prec + kGuardLo) - mx;
      }
    }
  });
  parallel_for_chunks(n, num_threads, [&](int, size_t j0, size_t j1) {
    BigFloat tmp(static_cast<long>(L_work) * 64);
    for (size_t j = j0; j < j1; ++j) {
      int64_t mx = std::numeric_limits<int64_t>::min();
      for (size_t s = 0; s < k; ++s) {
        const BigFloat& v = getB(j, s);
        if (!v.is_zero()) {
          const int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
          if (ex > mx) mx = ex;
        }
        pack_mpfr_to_aos(v.raw(), sc.h_B_aos.data() + (j * k + s) * entry_words, L_work, tmp.raw());
      }
      if (mx != std::numeric_limits<int64_t>::min()) {
        zero_b[j] = 0;
        shift_b[j] = (work_prec + kGuardLo) - mx;
      }
    }
  });

  const size_t mn = m * n;
  const size_t t_max = std::min(k, kCrtTileRows);

  sc.d_A_aos.ensure(m * k * entry_words);
  sc.d_B_aos.ensure(n * k * entry_words);
  sc.d_A_tile.ensure(static_cast<size_t>(K) * m * t_max);
  sc.d_B_tile.ensure(static_cast<size_t>(K) * n * t_max);
  sc.d_C.ensure(static_cast<size_t>(K) * mn);
  sc.d_sa.ensure(m);
  sc.d_sb.ensure(n);
  sc.d_za.ensure(m);
  sc.d_zb.ensure(n);
  sc.d_ov.ensure(1);
  sc.d_out_aos.ensure(mn * entry_words);

  StreamSyncGuard sync_guard{stream, nullptr};
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_A_aos.data(), sc.h_A_aos.data(),
                                  sc.h_A_aos.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                  stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_B_aos.data(), sc.h_B_aos.data(),
                                  sc.h_B_aos.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                  stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_sa.data(), shift_a.data(), m * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_sb.data(), shift_b.data(), n * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_za.data(), zero_a.data(), m * sizeof(uint8_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_zb.data(), zero_b.data(), n * sizeof(uint8_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemsetAsync(sc.d_ov.data(), 0, sizeof(int), stream));
  SDP0_CUDA_CHECK(
      cudaMemsetAsync(sc.d_C.data(), 0, static_cast<size_t>(K) * mn * sizeof(double), stream));

  const double one = 1.0;
  for (size_t s0 = 0; s0 < k; s0 += kCrtTileRows) {
    const size_t t = std::min(kCrtTileRows, k - s0);
    {
      const dim3 grd_a(static_cast<unsigned int>((m + 127) / 128), static_cast<unsigned int>(t));
      k_extract_aos_mat_residues_crt<<<grd_a, 128, 0, stream>>>(
          sc.d_A_aos.data(), m, k, s0, t, L_work, sc.d_sa.data(), sc.d_za.data(),
          static_cast<int>(max_int_bits), dcrt.d_p.data(), dcrt.d_half_p.data(), dcrt.d_mu.data(),
          dcrt.d_pow32.data(), K, sc.d_ov.data(), sc.d_A_tile.data());
      SDP0_CUDA_CHECK(cudaGetLastError());

      const dim3 grd_b(static_cast<unsigned int>((n + 127) / 128), static_cast<unsigned int>(t));
      k_extract_aos_mat_residues_crt<<<grd_b, 128, 0, stream>>>(
          sc.d_B_aos.data(), n, k, s0, t, L_work, sc.d_sb.data(), sc.d_zb.data(),
          static_cast<int>(max_int_bits), dcrt.d_p.data(), dcrt.d_half_p.data(), dcrt.d_mu.data(),
          dcrt.d_pow32.data(), K, sc.d_ov.data(), sc.d_B_tile.data());
      SDP0_CUDA_CHECK(cudaGetLastError());
    }

    SDP0_CUBLAS_CHECK(cublasDgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(m), static_cast<int>(n),
        static_cast<int>(t), &one, sc.d_A_tile.data(), static_cast<int>(m),
        static_cast<long long>(m * t), sc.d_B_tile.data(), static_cast<int>(n),
        static_cast<long long>(n * t), &one, sc.d_C.data(), static_cast<int>(m),
        static_cast<long long>(mn), K));

    const dim3 grd_r(static_cast<unsigned int>((mn + 255) / 256), static_cast<unsigned int>(K));
    k_reduce_dense_crt<<<grd_r, 256, 0, stream>>>(sc.d_C.data(), mn, dcrt.d_p.data(),
                                                  dcrt.d_half_p.data(), dcrt.d_mu.data(), K);
    SDP0_CUDA_CHECK(cudaGetLastError());
  }

  const unsigned int rblocks = static_cast<unsigned int>((mn + 127) / 128);
  k_crt_reconstruct_dense<<<rblocks, 128, 0, stream>>>(
      sc.d_C.data(), m, n, sc.d_sa.data(), sc.d_sb.data(), sc.d_za.data(), sc.d_zb.data(), K,
      dcrt.L_M, dcrt.d_p.data(), dcrt.d_mu.data(), dcrt.d_w.data(), dcrt.d_M.data(),
      dcrt.d_half_M.data(), dcrt.d_M_ell.data(), L_work, sc.d_out_aos.data());
  SDP0_CUDA_CHECK(cudaGetLastError());

  int h_ov = 0;
  sc.h_out_aos.resize(mn * entry_words);
  SDP0_CUDA_CHECK(cudaMemcpyAsync(&h_ov, sc.d_ov.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.h_out_aos.data(), sc.d_out_aos.data(),
                                  sc.h_out_aos.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                  stream));
  SDP0_CUDA_CHECK(cudaStreamSynchronize(stream));
  sync_guard.s1 = nullptr;

  if (h_ov != 0) {
    throw std::runtime_error("gpu_crt_gemm_ABT: unexpected CRT quantization overflow");
  }

  parallel_for_chunks(n, num_threads, [&](int, size_t c0, size_t c1) {
    BigFloat val(work_prec);
    for (size_t c = c0; c < c1; ++c) {
      for (size_t r = 0; r < m; ++r) {
        const size_t idx = c * m + r;
        unpack_aos_to_mpfr(sc.h_out_aos.data() + idx * entry_words, L_work, val.raw());
        emit(r, c, val);
      }
    }
  });
}

void gpu_crt_gemm_ABT_impl(const BigMat& A, const BigMat& B, BigMat& C_out, long work_prec,
                           int num_threads, cublasHandle_t handle, cudaStream_t stream,
                           CudaCrtCache& crt_cache, CholScratch& sc) {
  const size_t m = A.rows;
  const size_t k = A.cols;
  const size_t n = B.rows;
  C_out.resize(m, n, work_prec);
  C_out.set_zero();
  gpu_crt_gemm_core(
      m, n, k, [&](size_t i, size_t s) -> const BigFloat& { return A(i, s); },
      [&](size_t j, size_t s) -> const BigFloat& { return B(j, s); },
      [&](size_t i, size_t j, const BigFloat& v) { mpfr_set(C_out(i, j).raw(), v.raw(), MPFR_RNDN); },
      work_prec, num_threads, handle, stream, crt_cache, sc);
}

// True packed lower-triangular symmetric GPU CRT SYRK core: emit(r, c, value) for r >= c.
template <class GetA, class Emit>
void gpu_crt_syrk_core(size_t m, size_t k, GetA getA, Emit emit, long work_prec,
                       int num_threads, cublasHandle_t handle, cudaStream_t stream,
                       CudaCrtCache& crt_cache, CholScratch& sc) {
  if (m == 0 || k == 0) return;

  const int L_work = static_cast<int>((work_prec + 63) / 64);
  if (L_work > kDevMaxLimbs) {
    throw std::runtime_error("gpu_crt_syrk_AAT: work_prec exceeds kDevMaxLimbs");
  }
  constexpr long kGuardLo = 32;
  const long max_int_bits = work_prec + kGuardLo + 4;
  if ((max_int_bits + 63) / 64 > kDevMaxLimbs + 1) {
    throw std::runtime_error("gpu_crt_syrk_AAT: max_int_bits exceeds kDevMaxLimbs+1");
  }
  const long req_bits = CrtContext::required_bits_for_dot(max_int_bits, k);
  const DeviceCrtData& dcrt = crt_cache.get(req_bits);
  const int K = dcrt.K;

  std::vector<int64_t> shift_a(m, 0);
  std::vector<uint8_t> zero_a(m, 1);
  const size_t entry_words = static_cast<size_t>(1 + L_work);
  sc.h_A_aos.resize(m * k * entry_words);

  parallel_for_chunks(m, num_threads, [&](int, size_t i0, size_t i1) {
    BigFloat tmp(static_cast<long>(L_work) * 64);
    for (size_t i = i0; i < i1; ++i) {
      int64_t mx = std::numeric_limits<int64_t>::min();
      for (size_t s = 0; s < k; ++s) {
        const BigFloat& v = getA(i, s);
        if (!v.is_zero()) {
          const int64_t ex = static_cast<int64_t>(mpfr_get_exp(v.raw()));
          if (ex > mx) mx = ex;
        }
        pack_mpfr_to_aos(v.raw(), sc.h_A_aos.data() + (i * k + s) * entry_words, L_work, tmp.raw());
      }
      if (mx != std::numeric_limits<int64_t>::min()) {
        zero_a[i] = 0;
        shift_a[i] = (work_prec + kGuardLo) - mx;
      }
    }
  });

  const size_t tri_m = m * (m + 1) / 2;
  const size_t t_max = std::min(k, kCrtTileRows);
  constexpr size_t kBn = 256;
  const size_t bn_max = std::min(m, kBn);

  sc.ensure_tri_index(m, stream);
  sc.d_A_aos.ensure(m * k * entry_words);
  sc.d_A_tile.ensure(static_cast<size_t>(K) * m * t_max);
  sc.d_C.ensure(static_cast<size_t>(K) * tri_m);
  sc.d_C_blk.ensure(static_cast<size_t>(K) * bn_max * bn_max);
  sc.d_sa.ensure(m);
  sc.d_za.ensure(m);
  sc.d_ov.ensure(1);
  sc.d_out_aos.ensure(tri_m * entry_words);

  StreamSyncGuard sync_guard{stream, nullptr};
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_A_aos.data(), sc.h_A_aos.data(),
                                  sc.h_A_aos.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                  stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_sa.data(), shift_a.data(), m * sizeof(int64_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.d_za.data(), zero_a.data(), m * sizeof(uint8_t),
                                  cudaMemcpyHostToDevice, stream));
  SDP0_CUDA_CHECK(cudaMemsetAsync(sc.d_ov.data(), 0, sizeof(int), stream));
  SDP0_CUDA_CHECK(
      cudaMemsetAsync(sc.d_C.data(), 0, static_cast<size_t>(K) * tri_m * sizeof(double), stream));

  const double one = 1.0;
  const dim3 pblk(16, 16);
  for (size_t s0 = 0; s0 < k; s0 += kCrtTileRows) {
    const size_t t = std::min(kCrtTileRows, k - s0);
    const dim3 grd_a(static_cast<unsigned int>((m + 127) / 128), static_cast<unsigned int>(t));
    k_extract_aos_mat_residues_crt<<<grd_a, 128, 0, stream>>>(
        sc.d_A_aos.data(), m, k, s0, t, L_work, sc.d_sa.data(), sc.d_za.data(),
        static_cast<int>(max_int_bits), dcrt.d_p.data(), dcrt.d_half_p.data(), dcrt.d_mu.data(),
        dcrt.d_pow32.data(), K, sc.d_ov.data(), sc.d_A_tile.data());
    SDP0_CUDA_CHECK(cudaGetLastError());

    const long long strideA = static_cast<long long>(m * t);
    for (size_t c0 = 0; c0 < m; c0 += kBn) {
      const size_t nc = std::min(kBn, m - c0);
      // Diagonal block [c0:c0+nc, c0:c0+nc]
      {
        const dim3 pgrd(static_cast<unsigned int>((nc + 15) / 16),
                        static_cast<unsigned int>((nc + 15) / 16), static_cast<unsigned int>(K));
        k_unpack_tri_panel<<<pgrd, pblk, 0, stream>>>(sc.d_C.data(), m, tri_m, c0, c0, nc, nc, true,
                                                      K, sc.d_C_blk.data());
        SDP0_CUBLAS_CHECK(cublasDgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc), static_cast<int>(nc),
            static_cast<int>(t), &one, sc.d_A_tile.data() + c0, static_cast<int>(m), strideA,
            sc.d_A_tile.data() + c0, static_cast<int>(m), strideA, &one, sc.d_C_blk.data(),
            static_cast<int>(nc), static_cast<long long>(nc * nc), K));
        k_pack_reduce_tri_panel<<<pgrd, pblk, 0, stream>>>(
            sc.d_C_blk.data(), m, tri_m, c0, c0, nc, nc, true, dcrt.d_p.data(),
            dcrt.d_half_p.data(), dcrt.d_mu.data(), K, sc.d_C.data());
        SDP0_CUDA_CHECK(cudaGetLastError());
      }
      // Strictly lower off-diagonal blocks [r0:r0+nr, c0:c0+nc]
      for (size_t r0 = c0 + kBn; r0 < m; r0 += kBn) {
        const size_t nr = std::min(kBn, m - r0);
        const dim3 pgrd(static_cast<unsigned int>((nr + 15) / 16),
                        static_cast<unsigned int>((nc + 15) / 16), static_cast<unsigned int>(K));
        k_unpack_tri_panel<<<pgrd, pblk, 0, stream>>>(sc.d_C.data(), m, tri_m, r0, c0, nr, nc,
                                                      false, K, sc.d_C_blk.data());
        SDP0_CUBLAS_CHECK(cublasDgemmStridedBatched(
            handle, CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nr), static_cast<int>(nc),
            static_cast<int>(t), &one, sc.d_A_tile.data() + r0, static_cast<int>(m), strideA,
            sc.d_A_tile.data() + c0, static_cast<int>(m), strideA, &one, sc.d_C_blk.data(),
            static_cast<int>(nr), static_cast<long long>(nr * nc), K));
        k_pack_reduce_tri_panel<<<pgrd, pblk, 0, stream>>>(
            sc.d_C_blk.data(), m, tri_m, r0, c0, nr, nc, false, dcrt.d_p.data(),
            dcrt.d_half_p.data(), dcrt.d_mu.data(), K, sc.d_C.data());
        SDP0_CUDA_CHECK(cudaGetLastError());
      }
    }
  }

  const unsigned int rblocks = static_cast<unsigned int>((tri_m + 127) / 128);
  k_crt_reconstruct_syrk_tri<<<rblocks, 128, 0, stream>>>(
      sc.d_C.data(), tri_m, sc.d_tri_row.data(), sc.d_tri_col.data(), sc.d_sa.data(),
      sc.d_za.data(), K, dcrt.L_M, dcrt.d_p.data(), dcrt.d_mu.data(), dcrt.d_w.data(),
      dcrt.d_M.data(), dcrt.d_half_M.data(), dcrt.d_M_ell.data(), L_work, sc.d_out_aos.data());
  SDP0_CUDA_CHECK(cudaGetLastError());

  int h_ov = 0;
  sc.h_out_aos.resize(tri_m * entry_words);
  SDP0_CUDA_CHECK(cudaMemcpyAsync(&h_ov, sc.d_ov.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  SDP0_CUDA_CHECK(cudaMemcpyAsync(sc.h_out_aos.data(), sc.d_out_aos.data(),
                                  sc.h_out_aos.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                  stream));
  SDP0_CUDA_CHECK(cudaStreamSynchronize(stream));
  sync_guard.s1 = nullptr;

  if (h_ov != 0) {
    throw std::runtime_error("gpu_crt_syrk_AAT: unexpected CRT quantization overflow");
  }

  parallel_for_chunks(m, num_threads, [&](int, size_t c0, size_t c1) {
    BigFloat val(work_prec);
    for (size_t c = c0; c < c1; ++c) {
      const size_t base = c * m - (c * (c - 1)) / 2;
      for (size_t r = c; r < m; ++r) {
        const size_t idx = base + (r - c);
        unpack_aos_to_mpfr(sc.h_out_aos.data() + idx * entry_words, L_work, val.raw());
        emit(r, c, val);
      }
    }
  });
}

// True packed lower-triangular symmetric GPU CRT SYRK: C_out = A * A^T (half FLOPs & VRAM!).
void gpu_crt_syrk_AAT_impl(const BigMat& A, BigMat& C_out, long work_prec, int num_threads,
                           cublasHandle_t handle, cudaStream_t stream, CudaCrtCache& crt_cache,
                           CholScratch& sc) {
  const size_t m = A.rows;
  const size_t k = A.cols;
  C_out.resize(m, m, work_prec);
  C_out.set_zero();
  gpu_crt_syrk_core(
      m, k, [&](size_t i, size_t s) -> const BigFloat& { return A(i, s); },
      [&](size_t r, size_t c, const BigFloat& v) { mpfr_set(C_out(r, c).raw(), v.raw(), MPFR_RNDN); },
      work_prec, num_threads, handle, stream, crt_cache, sc);
  for (size_t c = 0; c < m; ++c) {
    for (size_t r = c + 1; r < m; ++r) {
      mpfr_set(C_out(c, r).raw(), C_out(r, c).raw(), MPFR_RNDN);
    }
  }
}

// In-place recursive equilibrated Cholesky on the GPU CRT kernels (src/core/chol_inplace.hpp):
// bit-identical to the former copy-based recursion, without per-level submatrix copies.
bool gpu_chol_recursive_impl(const BigMat& A, BigMat& L_out, double* cond_est_out, long work_prec,
                             int num_threads, cublasHandle_t handle, cudaStream_t stream,
                             CudaCrtCache& crt_cache, CholScratch& sc, size_t base_size) {
  auto gemm_sub = [&](BigMat& W, size_t xr0, size_t xc0, size_t m, size_t k1, size_t lr0,
                      size_t k2, size_t br0, size_t bc0) {
    gpu_crt_gemm_core(
        m, k2, k1, [&](size_t i, size_t s) -> const BigFloat& { return W(xr0 + i, xc0 + s); },
        [&](size_t j, size_t s) -> const BigFloat& { return W(lr0 + j, xc0 + s); },
        [&](size_t i, size_t j, const BigFloat& v) {
          BigFloat& dst = W(br0 + i, bc0 + j);
          mpfr_sub(dst.raw(), dst.raw(), v.raw(), MPFR_RNDN);
        },
        work_prec, num_threads, handle, stream, crt_cache, sc);
  };
  auto syrk_sub = [&](BigMat& W, size_t ar0, size_t ac0, size_t m, size_t k, size_t s0) {
    gpu_crt_syrk_core(
        m, k, [&](size_t i, size_t s) -> const BigFloat& { return W(ar0 + i, ac0 + s); },
        [&](size_t r, size_t c, const BigFloat& v) {
          BigFloat& dst = W(s0 + r, s0 + c);
          mpfr_sub(dst.raw(), dst.raw(), v.raw(), MPFR_RNDN);
        },
        work_prec, num_threads, handle, stream, crt_cache, sc);
  };
  return chol_detail::chol_inplace(A, L_out, cond_est_out, work_prec, num_threads,
                                   std::max<size_t>(1, base_size), gemm_sub, syrk_sub);
}

// ============================================================================
// CudaBackend: Full-Device LinearAlgebraBackend (RAII + Persistent Arena)
// ============================================================================
class CudaBackend final : public LinearAlgebraBackend {
 public:
  CudaBackend(int num_threads, int device_id)
      : num_threads_(std::max(1, num_threads)), device_id_(device_id) {
    int count = 0;
    SDP0_CUDA_CHECK(cudaGetDeviceCount(&count));
    if (count <= 0 || device_id_ < 0 || device_id_ >= count) {
      throw std::runtime_error("CudaBackend: no valid CUDA device found");
    }
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    cublas_.create();
    stream_comp_.create();
    stream_xfer_.create();
    SDP0_CUBLAS_CHECK(cublasSetStream(cublas_.get(), stream_comp_.get()));
    ev_xfer_[0].create();
    ev_xfer_[1].create();
    ev_comp_[0].create();
    ev_comp_[1].create();
    for (int i = 0; i < 4; ++i) ev_dir_[i].create(cudaEventDefault);
    verify_cublas_exactness_once(cublas_.get(), device_id_);
  }

  ~CudaBackend() override {
    (void)cudaSetDevice(device_id_);
    if (stream_comp_.get()) (void)cudaStreamSynchronize(stream_comp_.get());
    if (stream_xfer_.get()) (void)cudaStreamSynchronize(stream_xfer_.get());
    // Member destructors automatically release buffers/events/crt_cache_ before streams & cublas_.
  }

  const char* name() const override {
    return resident_ ? "cuda_crt_resident" : "cuda_crt_streaming";
  }
  int num_threads() const override { return num_threads_; }
  void set_dir_profiling(bool enabled) override { dir_profiling_ = enabled; }
  BackendDirProfile dir_profile() const override { return dir_prof_; }
  void reset_dir_profile() override { dir_prof_ = BackendDirProfile{}; }

  void init(const SdpProblem& problem) override {
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    if (stream_comp_.get()) SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
    if (stream_xfer_.get()) SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_xfer_.get()));
    if (!problem.is_packed()) {
      throw std::logic_error("CudaBackend::init: SdpProblem must be packed (call ensure_packed())");
    }
    free_problem_buffers();
    prob_ = &problem;
    N_ = problem.num_vars;
    stored_L_ = static_cast<int>((problem.prec_bits + 63) / 64);
    if (stored_L_ + 2 > kDevMaxLimbs) {
      throw std::runtime_error("CudaBackend: precision exceeds kDevMaxLimbs (2048 bits)");
    }

    has_pred_exp_ = false;
    pred_col_exp_.assign(N_, 0);
    stats_ = CrtBackendStats{};
    dir_prof_ = BackendDirProfile{};

    num_lp_ = problem.lp_c.size();
    psd_row_offsets_.resize(problem.psd_blocks.size());
    size_t cur_row = num_lp_;
    for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
      psd_row_offsets_[j] = cur_row;
      cur_row += problem.psd_blocks[j].compressed_rows;
    }
    total_rows_ = cur_row;
    row_words_ = static_cast<size_t>(1 + stored_L_) * N_;
    const size_t total_words = total_rows_ * row_words_;
    const size_t total_bytes = total_words * sizeof(uint64_t);

    size_t free_vram = 0, total_vram = 0;
    SDP0_CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const bool force_stream = (std::getenv("SDP0_CUDA_FORCE_STREAM") != nullptr &&
                               std::strcmp(std::getenv("SDP0_CUDA_FORCE_STREAM"), "0") != 0);
    const size_t reserve_bytes = std::min<size_t>(4ULL << 30, total_vram / 4);
    resident_ = !force_stream && (total_bytes + reserve_bytes <= free_vram);

    // Helper: pack a slice [r_begin, r_end) of a PackedMatrix into row-SoA destination.
    auto pack_slice_to_soa = [&](const PackedMatrix& pm, size_t r_begin, size_t r_end,
                                 uint64_t* dst_base) {
      const size_t count = r_end - r_begin;
      const int pm_L = static_cast<int>(pm.num_limbs());
      const int copy_L = std::min(pm_L, stored_L_);
      parallel_for_chunks(count, num_threads_, [&](int, size_t off0, size_t off1) {
        for (size_t off = off0; off < off1; ++off) {
          const size_t r = r_begin + off;
          uint64_t* dst = dst_base + off * row_words_;
          std::memset(dst, 0, row_words_ * sizeof(uint64_t));
          for (size_t c = 0; c < N_; ++c) {
            const uint64_t* ep = pm.entry_ptr(r, c);
            dst[c] = ep[0];
            for (int l = 0; l < copy_L; ++l) {
              dst[static_cast<size_t>(1 + l) * N_ + c] = ep[1 + l];
            }
          }
        }
      });
    };

    if (total_words > 0) {
      if (resident_) {
        // Chunked <= 64 MiB pinned staging for H2D upload (zero full-matrix pinned host spike!).
        d_B_soa_.ensure(total_words);
        const size_t row_bytes = row_words_ * sizeof(uint64_t);
        constexpr size_t kStageBytes = 64ULL << 20;
        const size_t chunk_rows =
            std::max<size_t>(1, std::min(total_rows_, kStageBytes / std::max<size_t>(1, row_bytes)));
        PinnedBuffer<uint64_t> stage;
        stage.ensure(chunk_rows * row_words_);

        auto upload_matrix = [&](const PackedMatrix& pm, size_t dst_row_base) {
          const size_t nr = pm.rows();
          for (size_t r0 = 0; r0 < nr; r0 += chunk_rows) {
            const size_t r1 = std::min(nr, r0 + chunk_rows);
            const size_t cnt = r1 - r0;
            pack_slice_to_soa(pm, r0, r1, stage.data());
            SDP0_CUDA_CHECK(cudaMemcpy(d_B_soa_.data() + (dst_row_base + r0) * row_words_,
                                       stage.data(), cnt * row_bytes, cudaMemcpyHostToDevice));
          }
        };
        if (num_lp_ > 0) upload_matrix(problem.lp_B_packed, 0);
        for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
          if (problem.psd_blocks[j].compressed_rows > 0) {
            upload_matrix(problem.psd_blocks[j].B_packed, psd_row_offsets_[j]);
          }
        }
      } else {
        // Streaming mode: keep SoA copy in pinned host memory + double-buffered GPU tile staging.
        h_B_soa_pinned_.ensure(total_words);
        if (num_lp_ > 0) pack_slice_to_soa(problem.lp_B_packed, 0, num_lp_, h_B_soa_pinned_.data());
        for (size_t j = 0; j < problem.psd_blocks.size(); ++j) {
          const size_t rc = problem.psd_blocks[j].compressed_rows;
          if (rc > 0) {
            pack_slice_to_soa(problem.psd_blocks[j].B_packed, 0, rc,
                              h_B_soa_pinned_.data() + psd_row_offsets_[j] * row_words_);
          }
        }
        const size_t tile_words = kCrtTileRows * row_words_;
        d_B_stream_[0].ensure(tile_words);
        d_B_stream_[1].ensure(tile_words);
      }
    }

    tri_n_ = N_ * (N_ + 1) / 2;
    if (tri_n_ > 0) {
      std::vector<uint32_t> hr(tri_n_), hc(tri_n_);
      size_t idx = 0;
      for (size_t c = 0; c < N_; ++c) {
        for (size_t r = c; r < N_; ++r, ++idx) {
          hr[idx] = static_cast<uint32_t>(r);
          hc[idx] = static_cast<uint32_t>(c);
        }
      }
      d_tri_row_.ensure(tri_n_);
      d_tri_col_.ensure(tri_n_);
      SDP0_CUDA_CHECK(cudaMemcpy(d_tri_row_.data(), hr.data(), tri_n_ * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice));
      SDP0_CUDA_CHECK(cudaMemcpy(d_tri_col_.data(), hc.data(), tri_n_ * sizeof(uint32_t),
                                 cudaMemcpyHostToDevice));
    }
  }

  RowRange full_row_range() const override { return RowRange::full(*prob_); }

  void assemble_schur_range(const RowRange& range, const BigVec& lp_inv_s,
                            const std::vector<PsdBlockFactor>& psd_factors, BigMat& Q_out,
                            long work_prec) override {
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    ++stats_.assemble_calls;
    const size_t N = N_;
    Q_out.resize(N, N, work_prec);
    Q_out.set_zero();
    if (N == 0) return;

    const size_t lp_begin = std::min(range.lp_begin, num_lp_);
    const size_t lp_end = std::min(range.lp_end, num_lp_);
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;

    size_t range_rows = num_lp;
    for (size_t j = psd_begin; j < psd_end; ++j) range_rows += prob_->psd_blocks[j].compressed_rows;
    if (range_rows == 0) return;

    const int L_work = static_cast<int>((work_prec + 63) / 64);
    const int L_acc = L_work + 1;
    if (L_acc > kDevMaxLimbs) {
      throw std::runtime_error("CudaBackend::assemble_schur_range: work_prec exceeds kDevMaxLimbs");
    }

    // Build tile schedule (each tile <= kCrtTileRows = 256 rows).
    struct TileWork {
      bool is_lp = true;
      size_t row_start = 0;
      size_t num_rows = 0;
      size_t lp_start = 0;
      std::vector<size_t> psd_blocks;
      size_t psd_blk_desc_offset = 0;
    };
    std::vector<TileWork> tiles;
    for (size_t k = lp_begin; k < lp_end; k += kCrtTileRows) {
      TileWork tw;
      tw.is_lp = true;
      tw.lp_start = k;
      tw.row_start = k;
      tw.num_rows = std::min(kCrtTileRows, lp_end - k);
      tiles.push_back(std::move(tw));
    }
    {
      TileWork cur;
      cur.is_lp = false;
      for (size_t j = psd_begin; j < psd_end; ++j) {
        const size_t r_cnt = prob_->psd_blocks[j].compressed_rows;
        if (r_cnt == 0) continue;
        if (r_cnt > kCrtTileRows) {
          const auto& blk = prob_->psd_blocks[j];
          throw std::runtime_error(
              "the CUDA backend supports at most " + std::to_string(kCrtTileRows) +
              " coefficient rows per block, but input block " +
              std::to_string(blk.orig_block_index) + " (zero-based, " + std::to_string(blk.dim) +
              "x" + std::to_string(blk.dim) + ") has " + std::to_string(r_cnt) +
              ". Solve the unchanged problem with --backend crt, or retry from the JSON with "
              "--compressMode strict and check the result with sdp0-verify on the original "
              "input");
        }
        if (cur.num_rows + r_cnt > kCrtTileRows && cur.num_rows > 0) {
          tiles.push_back(std::move(cur));
          cur = TileWork{};
          cur.is_lp = false;
        }
        if (cur.num_rows == 0) cur.row_start = psd_row_offsets_[j];
        cur.psd_blocks.push_back(j);
        cur.num_rows += r_cnt;
      }
      if (cur.num_rows > 0) tiles.push_back(std::move(cur));
    }

    constexpr long kGuardLo = 32;
    constexpr long kGuardHi = 32;
    const long max_int_bits = work_prec + kGuardLo + kGuardHi;
    if ((max_int_bits + 63) / 64 > kDevMaxLimbs + 1) {
      throw std::runtime_error("CudaBackend::assemble_schur_range: max_int_bits exceeds limit");
    }
    const long req_bits = CrtContext::required_bits_for_dot(max_int_bits, range_rows);
    // Cap the grouped residue buffer (K x group_rows x N doubles) at ~2 GiB so it stays inside the
    // 4 GiB scratch reserve used by the residency decision (K estimated at 22 bits per prime).
    size_t group_rows = schur_group_rows();
    {
      const size_t k_est = static_cast<size_t>(req_bits / 22 + 2);
      while (group_rows > kCrtTileRows && k_est * group_rows * N * sizeof(double) > (2ULL << 30)) {
        group_rows -= kCrtTileRows;
      }
    }
    const DeviceCrtData& dcrt = crt_cache_.get(req_bits, group_rows);
    const int K = dcrt.K;
    stats_.last_group_rows = group_rows;
    stats_.last_num_primes = static_cast<uint64_t>(K);

    // Predict column max exponents (same a-priori bound as CpuCrtBackend).
    const bool is_full_range =
        (lp_begin == 0 && lp_end == num_lp_ && psd_begin == 0 &&
         psd_end == prob_->psd_blocks.size());
    std::vector<int64_t> col_exp(N, 0);
    if (has_pred_exp_ && pred_col_exp_.size() == N) {
      col_exp = pred_col_exp_;
    } else {
      std::vector<int64_t> est(N, std::numeric_limits<int64_t>::min());
      for (size_t k = lp_begin; k < lp_end; ++k) {
        if (lp_inv_s[k].is_zero()) continue;
        const int64_t wexp = ceil_div2(static_cast<int64_t>(mpfr_get_exp(lp_inv_s[k].raw())));
        for (size_t a = 0; a < N; ++a) {
          if (prob_->lp_B_packed.is_zero(k, a)) continue;
          const int64_t e = wexp + static_cast<int64_t>(prob_->lp_B_packed.get_exp(k, a));
          if (e > est[a]) est[a] = e;
        }
      }
      for (size_t j = psd_begin; j < psd_end; ++j) {
        const PsdBlock& blk = prob_->psd_blocks[j];
        const size_t r_cnt = blk.compressed_rows;
        if (r_cnt == 0) continue;
        int64_t fac_exp = 0;
        if (blk.is_compressed && psd_factors[j].has_L_tilde) {
          const BigMat& Lt = psd_factors[j].L_tilde;
          int64_t mx = std::numeric_limits<int64_t>::min();
          for (size_t r = 0; r < r_cnt; ++r) {
            for (size_t c = 0; c <= r; ++c) {
              if (!Lt(r, c).is_zero()) {
                int64_t ex = static_cast<int64_t>(mpfr_get_exp(Lt(r, c).raw()));
                if (ex > mx) mx = ex;
              }
            }
          }
          fac_exp = (mx == std::numeric_limits<int64_t>::min()) ? 0 : (mx + 4);
        } else {
          const BigMat& L = psd_factors[j].L;
          int64_t mn = std::numeric_limits<int64_t>::max();
          for (size_t r = 0; r < blk.num_rows; ++r) {
            if (!L(r, r).is_zero()) {
              int64_t ex = static_cast<int64_t>(mpfr_get_exp(L(r, r).raw()));
              if (ex < mn) mn = ex;
            }
          }
          fac_exp = (mn == std::numeric_limits<int64_t>::max()) ? 0 : (-mn + 4);
        }
        for (size_t r = 0; r < r_cnt; ++r) {
          for (size_t a = 0; a < N; ++a) {
            if (blk.B_packed.is_zero(r, a)) continue;
            const int64_t e = fac_exp + static_cast<int64_t>(blk.B_packed.get_exp(r, a));
            if (e > est[a]) est[a] = e;
          }
        }
      }
      for (size_t a = 0; a < N; ++a) {
        col_exp[a] = (est[a] == std::numeric_limits<int64_t>::min()) ? 0 : est[a];
      }
    }

    // Prepare per-iteration LP sqrt(w) and PSD factors on host (zero per-entry mpfr_init2).
    const size_t fac_entry_words = static_cast<size_t>(1 + L_acc);
    std::vector<uint64_t> h_sqw(num_lp * fac_entry_words, 0ULL);
    if (num_lp > 0) {
      parallel_for_chunks(num_lp, num_threads_, [&](int, size_t o0, size_t o1) {
        BigFloat sqw(static_cast<long>(L_acc) * 64);
        for (size_t off = o0; off < o1; ++off) {
          const BigFloat& w = lp_inv_s[lp_begin + off];
          if (!w.is_zero()) {
            mpfr_sqrt(sqw.raw(), w.raw(), MPFR_RNDN);
            pack_mpfr_to_aos(sqw.raw(), h_sqw.data() + off * fac_entry_words, L_acc, sqw.raw());
          }
        }
      });
    }

    std::vector<uint64_t> h_psd_facs;
    std::vector<uint64_t> h_psd_invd;
    std::vector<uint32_t> psd_fac_off(prob_->psd_blocks.size(), 0);
    std::vector<uint32_t> psd_invd_off(prob_->psd_blocks.size(), 0);
    {
      size_t total_fac_entries = 0, total_invd_entries = 0;
      for (size_t j = psd_begin; j < psd_end; ++j) {
        const PsdBlock& blk = prob_->psd_blocks[j];
        const size_t r_cnt = blk.compressed_rows;
        psd_fac_off[j] = static_cast<uint32_t>(total_fac_entries);
        psd_invd_off[j] = static_cast<uint32_t>(total_invd_entries);
        total_fac_entries += r_cnt * r_cnt;
        if (!(blk.is_compressed && psd_factors[j].has_L_tilde)) total_invd_entries += r_cnt;
      }
      h_psd_facs.assign(total_fac_entries * fac_entry_words, 0ULL);
      h_psd_invd.assign(total_invd_entries * fac_entry_words, 0ULL);
      const size_t num_psd = psd_end - psd_begin;
      parallel_for_chunks(num_psd, num_threads_, [&](int, size_t p0, size_t p1) {
        BigFloat tmp(static_cast<long>(L_acc) * 64);
        BigFloat inv_d(static_cast<long>(L_acc) * 64);
        for (size_t off = p0; off < p1; ++off) {
          const size_t j = psd_begin + off;
          const PsdBlock& blk = prob_->psd_blocks[j];
          const size_t r_cnt = blk.compressed_rows;
          if (r_cnt == 0) continue;
          if (blk.is_compressed && psd_factors[j].has_L_tilde) {
            const BigMat& Lt = psd_factors[j].L_tilde;
            for (size_t r = 0; r < r_cnt; ++r) {
              for (size_t c = 0; c <= r; ++c) {
                const size_t idx = psd_fac_off[j] + r * r_cnt + c;
                pack_mpfr_to_aos(Lt(r, c).raw(), h_psd_facs.data() + idx * fac_entry_words, L_acc,
                                 tmp.raw());
              }
            }
          } else {
            const BigMat& L = psd_factors[j].L;
            for (size_t r = 0; r < r_cnt; ++r) {
              for (size_t c = 0; c < r; ++c) {
                const size_t idx = psd_fac_off[j] + r * r_cnt + c;
                pack_mpfr_to_aos(L(r, c).raw(), h_psd_facs.data() + idx * fac_entry_words, L_acc,
                                 tmp.raw());
              }
              mpfr_ui_div(inv_d.raw(), 1UL, L(r, r).raw(), MPFR_RNDN);
              pack_mpfr_to_aos(inv_d.raw(),
                               h_psd_invd.data() + (psd_invd_off[j] + r) * fac_entry_words, L_acc,
                               tmp.raw());
            }
          }
        }
      });
    }

    // Pre-build all PSD tile descriptors once (fixes async host-stack UAF & cuts H2D launches!).
    std::vector<GpuPsdTileBlock> h_all_tile_blks;
    for (auto& tw : tiles) {
      if (tw.is_lp) continue;
      tw.psd_blk_desc_offset = h_all_tile_blks.size();
      uint32_t row_off = 0;
      for (size_t j : tw.psd_blocks) {
        const PsdBlock& blk = prob_->psd_blocks[j];
        GpuPsdTileBlock gb;
        gb.tile_row_offset = row_off;
        gb.b_row_offset = static_cast<uint32_t>(psd_row_offsets_[j] - tw.row_start);
        gb.num_rows = static_cast<uint32_t>(blk.compressed_rows);
        gb.is_compressed = (blk.is_compressed && psd_factors[j].has_L_tilde) ? 1U : 0U;
        gb.factor_offset = psd_fac_off[j];
        gb.inv_diag_offset = psd_invd_off[j];
        h_all_tile_blks.push_back(gb);
        row_off += gb.num_rows;
      }
    }

    // Ensure persistent GPU scratch arena (0 cudaMalloc/cudaFree per iter after warmup!).
    constexpr size_t kBn = 256;
    const size_t bn_max = std::min(N, kBn);
    if (!h_sqw.empty()) d_sqw_.ensure(h_sqw.size());
    if (!h_psd_facs.empty()) d_psd_facs_.ensure(h_psd_facs.size());
    if (!h_psd_invd.empty()) d_psd_invd_.ensure(h_psd_invd.size());
    if (!h_all_tile_blks.empty()) d_all_tile_blks_.ensure(h_all_tile_blks.size());

    d_U_tile_.ensure(kCrtTileRows * static_cast<size_t>(1 + L_acc) * N);
    d_A_res_.ensure(static_cast<size_t>(K) * group_rows * N);
    d_C_tri_.ensure(static_cast<size_t>(K) * tri_n_);
    d_C_blk_.ensure(static_cast<size_t>(K) * bn_max * bn_max);
    d_col_shift_.ensure(N);
    d_actual_max_exp_.ensure(N);
    d_overflow_flag_.ensure(1);
    d_Q_aos_.ensure(tri_n_ * static_cast<size_t>(1 + L_work));

    StreamSyncGuard sync_guard{stream_comp_.get(), stream_xfer_.get()};

    if (!h_sqw.empty()) {
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_sqw_.data(), h_sqw.data(), h_sqw.size() * sizeof(uint64_t),
                                      cudaMemcpyHostToDevice, stream_comp_.get()));
    }
    if (!h_psd_facs.empty()) {
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_psd_facs_.data(), h_psd_facs.data(),
                                      h_psd_facs.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                      stream_comp_.get()));
    }
    if (!h_psd_invd.empty()) {
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_psd_invd_.data(), h_psd_invd.data(),
                                      h_psd_invd.size() * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                      stream_comp_.get()));
    }
    if (!h_all_tile_blks.empty()) {
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_all_tile_blks_.data(), h_all_tile_blks.data(),
                                      h_all_tile_blks.size() * sizeof(GpuPsdTileBlock),
                                      cudaMemcpyHostToDevice, stream_comp_.get()));
    }

    std::vector<int64_t> col_shift(N, 0);
    std::vector<int32_t> actual_max_exp(N, INT32_MIN);

    for (int attempt = 0; attempt < 2; ++attempt) {
      for (size_t a = 0; a < N; ++a) col_shift[a] = (work_prec + kGuardLo) - col_exp[a];
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_col_shift_.data(), col_shift.data(), N * sizeof(int64_t),
                                      cudaMemcpyHostToDevice, stream_comp_.get()));
      std::fill(actual_max_exp.begin(), actual_max_exp.end(), INT32_MIN);
      SDP0_CUDA_CHECK(cudaMemcpyAsync(d_actual_max_exp_.data(), actual_max_exp.data(),
                                      N * sizeof(int32_t), cudaMemcpyHostToDevice,
                                      stream_comp_.get()));
      SDP0_CUDA_CHECK(cudaMemsetAsync(d_overflow_flag_.data(), 0, sizeof(int), stream_comp_.get()));
      SDP0_CUDA_CHECK(cudaMemsetAsync(d_C_tri_.data(), 0,
                                      static_cast<size_t>(K) * tri_n_ * sizeof(double),
                                      stream_comp_.get()));

      auto stage_tile_h2d = [&](size_t ti, int slot) {
        const TileWork& tw = tiles[ti];
        const size_t bytes = tw.num_rows * row_words_ * sizeof(uint64_t);
        SDP0_CUDA_CHECK(cudaMemcpyAsync(d_B_stream_[slot].data(),
                                        h_B_soa_pinned_.data() + tw.row_start * row_words_, bytes,
                                        cudaMemcpyHostToDevice, stream_xfer_.get()));
        SDP0_CUDA_CHECK(cudaEventRecord(ev_xfer_[slot].get(), stream_xfer_.get()));
      };
      if (!resident_ && !tiles.empty()) {
        stage_tile_h2d(0, 0);
      }

      const double one = 1.0;
      // Per accumulation group: column-blocked packed-lower-triangle exact FP64 cuBLAS GEMM
      // across all K primes over the g_rows residue rows collected since the last reduction.
      size_t g_rows = 0;
      auto flush_group = [&]() {
        if (g_rows == 0) return;
        // Column-blocked packed-lower-triangle exact FP64 cuBLAS GEMM across all K primes.
        const dim3 pblk(16, 16);
        const long long strideA = static_cast<long long>(group_rows * N);
        for (size_t c0 = 0; c0 < N; c0 += kBn) {
          const size_t nc = std::min(kBn, N - c0);
          {
            const dim3 pgrd(static_cast<unsigned int>((nc + 15) / 16),
                            static_cast<unsigned int>((nc + 15) / 16),
                            static_cast<unsigned int>(K));
            k_unpack_tri_panel<<<pgrd, pblk, 0, stream_comp_.get()>>>(
                d_C_tri_.data(), N, tri_n_, c0, c0, nc, nc, true, K, d_C_blk_.data());
            SDP0_CUBLAS_CHECK(cublasDgemmStridedBatched(
                cublas_.get(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nc), static_cast<int>(nc),
                static_cast<int>(g_rows), &one, d_A_res_.data() + c0, static_cast<int>(N), strideA,
                d_A_res_.data() + c0, static_cast<int>(N), strideA, &one, d_C_blk_.data(),
                static_cast<int>(nc), static_cast<long long>(nc * nc), K));
            k_pack_reduce_tri_panel<<<pgrd, pblk, 0, stream_comp_.get()>>>(
                d_C_blk_.data(), N, tri_n_, c0, c0, nc, nc, true, dcrt.d_p.data(),
                dcrt.d_half_p.data(), dcrt.d_mu.data(), K, d_C_tri_.data());
            SDP0_CUDA_CHECK(cudaGetLastError());
          }
          for (size_t r0 = c0 + kBn; r0 < N; r0 += kBn) {
            const size_t nr = std::min(kBn, N - r0);
            const dim3 pgrd(static_cast<unsigned int>((nr + 15) / 16),
                            static_cast<unsigned int>((nc + 15) / 16),
                            static_cast<unsigned int>(K));
            k_unpack_tri_panel<<<pgrd, pblk, 0, stream_comp_.get()>>>(
                d_C_tri_.data(), N, tri_n_, r0, c0, nr, nc, false, K, d_C_blk_.data());
            SDP0_CUBLAS_CHECK(cublasDgemmStridedBatched(
                cublas_.get(), CUBLAS_OP_N, CUBLAS_OP_T, static_cast<int>(nr), static_cast<int>(nc),
                static_cast<int>(g_rows), &one, d_A_res_.data() + r0, static_cast<int>(N), strideA,
                d_A_res_.data() + c0, static_cast<int>(N), strideA, &one, d_C_blk_.data(),
                static_cast<int>(nr), static_cast<long long>(nr * nc), K));
            k_pack_reduce_tri_panel<<<pgrd, pblk, 0, stream_comp_.get()>>>(
                d_C_blk_.data(), N, tri_n_, r0, c0, nr, nc, false, dcrt.d_p.data(),
                dcrt.d_half_p.data(), dcrt.d_mu.data(), K, d_C_tri_.data());
            SDP0_CUDA_CHECK(cudaGetLastError());
          }
        }
        g_rows = 0;
      };

      for (size_t ti = 0; ti < tiles.size(); ++ti) {
        const TileWork& tw = tiles[ti];
        const size_t t = tw.num_rows;
        if (g_rows + t > group_rows) flush_group();
        const int cur_slot = static_cast<int>(ti & 1);
        const uint64_t* d_B_tile = nullptr;

        if (resident_) {
          d_B_tile = d_B_soa_.data() + tw.row_start * row_words_;
        } else {
          SDP0_CUDA_CHECK(cudaStreamWaitEvent(stream_comp_.get(), ev_xfer_[cur_slot].get(), 0));
          d_B_tile = d_B_stream_[cur_slot].data();
          if (ti + 1 < tiles.size()) {
            const int next_slot = static_cast<int>((ti + 1) & 1);
            if (ti >= 1) {
              SDP0_CUDA_CHECK(cudaStreamWaitEvent(stream_xfer_.get(), ev_comp_[next_slot].get(), 0));
            }
            stage_tile_h2d(ti + 1, next_slot);
          }
        }

        // Compute U_tile on GPU.
        const dim3 blk1(128);
        if (tw.is_lp) {
          const dim3 grd1(static_cast<unsigned int>((N + 127) / 128),
                          static_cast<unsigned int>(t));
          const uint64_t* d_sqw_tile = d_sqw_.data() + (tw.lp_start - lp_begin) * fac_entry_words;
          with_lacc_cap(L_acc, [&](auto cap_tag) {
            constexpr int C = decltype(cap_tag)::value;
            k_tile_lp_scale<C><<<grd1, blk1, 0, stream_comp_.get()>>>(
                d_B_tile, d_sqw_tile, t, N, stored_L_, L_work, L_acc, d_U_tile_.data());
          });
          SDP0_CUDA_CHECK(cudaGetLastError());
        } else {
          const dim3 grd1(static_cast<unsigned int>((N + 127) / 128),
                          static_cast<unsigned int>(tw.psd_blocks.size()));
          with_lacc_cap(L_acc, [&](auto cap_tag) {
            constexpr int C = decltype(cap_tag)::value;
            k_tile_psd_apply<C><<<grd1, blk1, 0, stream_comp_.get()>>>(
                d_B_tile, d_all_tile_blks_.data() + tw.psd_blk_desc_offset,
                static_cast<int>(tw.psd_blocks.size()), d_psd_facs_.data(), d_psd_invd_.data(), N,
                stored_L_, L_work, L_acc, d_U_tile_.data());
          });
          SDP0_CUDA_CHECK(cudaGetLastError());
        }

        if (!resident_) {
          SDP0_CUDA_CHECK(cudaEventRecord(ev_comp_[cur_slot].get(), stream_comp_.get()));
        }

        // Extract CRT residues + track actual max exponents + overflow flag.
        {
          const dim3 grd3(static_cast<unsigned int>((N + 127) / 128),
                          static_cast<unsigned int>(t));
          with_lacc_cap(L_acc, [&](auto cap_tag) {
            constexpr int C = decltype(cap_tag)::value;
            k_extract_residues_crt<C><<<grd3, blk1, 0, stream_comp_.get()>>>(
                d_U_tile_.data(), t, N, L_acc, d_col_shift_.data(), static_cast<int>(max_int_bits),
                dcrt.d_p.data(), dcrt.d_half_p.data(), dcrt.d_mu.data(), dcrt.d_pow32.data(), K,
                d_actual_max_exp_.data(), d_overflow_flag_.data(), d_A_res_.data(),
                group_rows * N, g_rows);
          });
          SDP0_CUDA_CHECK(cudaGetLastError());
        }
        g_rows += t;
      }
      flush_group();

      int h_overflow = 0;
      SDP0_CUDA_CHECK(cudaMemcpyAsync(&h_overflow, d_overflow_flag_.data(), sizeof(int),
                                      cudaMemcpyDeviceToHost, stream_comp_.get()));
      SDP0_CUDA_CHECK(cudaMemcpyAsync(actual_max_exp.data(), d_actual_max_exp_.data(),
                                      N * sizeof(int32_t), cudaMemcpyDeviceToHost,
                                      stream_comp_.get()));
      SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
      if (!resident_) SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_xfer_.get()));

      bool need_redo = (h_overflow != 0);
      if (!need_redo) {
        for (size_t a = 0; a < N; ++a) {
          if (actual_max_exp[a] != INT32_MIN &&
              static_cast<int64_t>(actual_max_exp[a]) < col_exp[a] - kGuardLo) {
            need_redo = true;
            break;
          }
        }
      }

      if (!need_redo) break;
      if (attempt == 1) {
        throw std::runtime_error("CudaBackend::assemble_schur_range: CRT overflow on retry");
      }
      ++stats_.assemble_redos;
      for (size_t a = 0; a < N; ++a) {
        col_exp[a] =
            (actual_max_exp[a] == INT32_MIN) ? 0 : static_cast<int64_t>(actual_max_exp[a]);
      }
    }

    // Exact GPU CRT reconstruction of packed lower-triangle Q.
    const int L_out = L_work;
    const unsigned int rblocks = static_cast<unsigned int>((tri_n_ + 127) / 128);
    k_crt_reconstruct_tri<<<rblocks, 128, 0, stream_comp_.get()>>>(
        d_C_tri_.data(), tri_n_, d_tri_row_.data(), d_tri_col_.data(), d_col_shift_.data(),
        d_actual_max_exp_.data(), K, dcrt.L_M, dcrt.d_p.data(), dcrt.d_mu.data(), dcrt.d_w.data(),
        dcrt.d_M.data(), dcrt.d_half_M.data(), dcrt.d_M_ell.data(), L_out, d_Q_aos_.data());
    SDP0_CUDA_CHECK(cudaGetLastError());

    h_Q_aos_.resize(tri_n_ * static_cast<size_t>(1 + L_out));
    SDP0_CUDA_CHECK(cudaMemcpyAsync(h_Q_aos_.data(), d_Q_aos_.data(),
                                    h_Q_aos_.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                    stream_comp_.get()));
    SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
    sync_guard.s1 = sync_guard.s2 = nullptr;

    parallel_for_chunks(N, num_threads_, [&](int, size_t c0, size_t c1) {
      for (size_t c = c0; c < c1; ++c) {
        const size_t base = c * N - (c * (c - 1)) / 2;
        for (size_t r = c; r < N; ++r) {
          const size_t idx = base + (r - c);
          unpack_aos_to_mpfr(h_Q_aos_.data() + idx * static_cast<size_t>(1 + L_out), L_out,
                             Q_out(r, c).raw());
        }
      }
    });
    for (size_t c = 0; c < N; ++c) {
      for (size_t r = c + 1; r < N; ++r) {
        mpfr_set(Q_out(c, r).raw(), Q_out(r, c).raw(), MPFR_RNDN);
      }
    }

    if (is_full_range) {
      pred_col_exp_.resize(N);
      for (size_t a = 0; a < N; ++a) {
        if (!Q_out(a, a).is_zero() && !Q_out(a, a).is_nan() && !Q_out(a, a).is_inf()) {
          pred_col_exp_[a] = ceil_div2(static_cast<int64_t>(mpfr_get_exp(Q_out(a, a).raw())));
        } else {
          pred_col_exp_[a] = 0;
        }
      }
      has_pred_exp_ = true;
    }
  }

  bool cholesky_factor(const BigMat& Q, BigMat& L_out, double& cond_est_out,
                       long work_prec) override {
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    return gpu_chol_recursive_impl(Q, L_out, &cond_est_out, work_prec, num_threads_, cublas_.get(),
                                   stream_comp_.get(), crt_cache_, chol_scratch_, 64);
  }

  void cholesky_solve(const BigMat& L, BigVec& rhs_in_out, long work_prec) override {
    // Bit-identical to the scalar forward/backward sweeps; forward sweep parallel over rows.
    chol_solve_blocked(L, rhs_in_out, work_prec, num_threads_);
  }


  // Full-device apply_B_range (persistent GPU scratch, zero per-call cudaMalloc).
  void apply_B_range(const RowRange& range, const BigVec& y, BigVec& out_lp,
                     std::vector<BigVec>& out_psd, long work_prec) override {
    const bool prof = dir_profiling_;
    const double t_setup0 = prof ? wall_seconds() : 0.0;
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    const size_t lp_begin = std::min(range.lp_begin, num_lp_);
    const size_t lp_end = std::min(range.lp_end, num_lp_);
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;
    const size_t num_psd = (psd_end > psd_begin) ? (psd_end - psd_begin) : 0;

    out_lp.resize(num_lp, work_prec);
    out_psd.resize(num_psd);
    for (size_t off = 0; off < num_psd; ++off) {
      out_psd[off].resize(prob_->psd_blocks[psd_begin + off].num_rows, work_prec);
    }
    if (prof) dir_prof_.host_blk_sec += wall_seconds() - t_setup0;
    if (N_ == 0 || (num_lp == 0 && num_psd == 0)) return;

    const int L_work = static_cast<int>((work_prec + 63) / 64);
    const int L_acc = L_work + 1;
    if (L_acc > kDevMaxLimbs) {
      throw std::runtime_error("CudaBackend::apply_B_range: work_prec exceeds kDevMaxLimbs");
    }
    const size_t entry_words = static_cast<size_t>(1 + L_acc);

    const double t_py0 = prof ? wall_seconds() : 0.0;
    std::vector<uint64_t> h_y(N_ * entry_words, 0ULL);
    {
      BigFloat tmp(static_cast<long>(L_acc) * 64);
      for (size_t c = 0; c < N_; ++c) {
        pack_mpfr_to_aos(y[c].raw(), h_y.data() + c * entry_words, L_acc, tmp.raw());
      }
    }
    if (prof) dir_prof_.xfer_sec += wall_seconds() - t_py0;

    auto event_sec = [](cudaEvent_t a, cudaEvent_t b) -> double {
      float ms = 0.0f;
      SDP0_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      return std::max(0.0, static_cast<double>(ms) * 1e-3);
    };

    bool y_uploaded = false;

    // Note on RAII ordering: both `h_y` (outer) and `h_out` (caller-owned) strictly outlive
    // `run_range_rows`, so `sync_guard` declared inside this lambda ALWAYS synchronizes
    // `stream_comp_` before any host DMA source/destination buffer is destroyed.
    auto run_range_rows = [&](size_t flat_begin, size_t count, std::vector<uint64_t>& h_out) {
      const double t_alloc0 = prof ? wall_seconds() : 0.0;
      h_out.assign(count * entry_words, 0ULL);
      if (count == 0) {
        if (prof) dir_prof_.xfer_sec += wall_seconds() - t_alloc0;
        return;
      }
      const bool copy_y = !y_uploaded;
      if (copy_y) {
        d_vec_y_.ensure(h_y.size());
        y_uploaded = true;
      }
      d_vec_out_.ensure(count * entry_words);
      if (prof) dir_prof_.xfer_sec += wall_seconds() - t_alloc0;

      const double t_run0 = prof ? wall_seconds() : 0.0;
      StreamSyncGuard sync_guard{stream_comp_.get(), nullptr};

      if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[0].get(), stream_comp_.get()));
      if (copy_y) {
        SDP0_CUDA_CHECK(cudaMemcpyAsync(d_vec_y_.data(), h_y.data(), h_y.size() * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_comp_.get()));
      }
      if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[1].get(), stream_comp_.get()));

      if (resident_) {
        with_lacc_cap(L_acc, [&](auto cap_tag) {
          constexpr int C = decltype(cap_tag)::value;
          k_apply_B_rows<C><<<static_cast<unsigned int>(count), 64, 0, stream_comp_.get()>>>(
              d_B_soa_.data() + flat_begin * row_words_, d_vec_y_.data(), count, N_, stored_L_,
              L_work, L_acc, d_vec_out_.data());
        });
        SDP0_CUDA_CHECK(cudaGetLastError());
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[2].get(), stream_comp_.get()));
        SDP0_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_vec_out_.data(),
                                        h_out.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                        stream_comp_.get()));
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[3].get(), stream_comp_.get()));
        SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
        sync_guard.s1 = nullptr;
        if (prof) {
          const double wall_run = wall_seconds() - t_run0;
          const double t_h2d = event_sec(ev_dir_[0].get(), ev_dir_[1].get());
          const double t_kern = event_sec(ev_dir_[1].get(), ev_dir_[2].get());
          const double t_d2h = event_sec(ev_dir_[2].get(), ev_dir_[3].get());
          dir_prof_.xfer_sec += t_h2d + t_d2h;
          dir_prof_.b_bt_sec += t_kern;
          dir_prof_.sync_sec += std::max(0.0, wall_run - (t_h2d + t_kern + t_d2h));
        }
      } else {
        const size_t n_tiles = (count + kCrtTileRows - 1) / kCrtTileRows;
        if (prof) {
          const size_t need_ev = 2 * n_tiles + 1;
          if (tile_ev_dir_.size() < need_ev) {
            const size_t old_sz = tile_ev_dir_.size();
            tile_ev_dir_.resize(need_ev);
            for (size_t k = old_sz; k < need_ev; ++k) tile_ev_dir_[k].create(cudaEventDefault);
          }
          SDP0_CUDA_CHECK(cudaEventRecord(tile_ev_dir_[0].get(), stream_comp_.get()));
        }
        size_t ti = 0;
        for (size_t off = 0; off < count; off += kCrtTileRows, ++ti) {
          const size_t t = std::min(kCrtTileRows, count - off);
          SDP0_CUDA_CHECK(cudaMemcpyAsync(d_B_stream_[0].data(),
                                          h_B_soa_pinned_.data() + (flat_begin + off) * row_words_,
                                          t * row_words_ * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                          stream_comp_.get()));
          if (prof) {
            SDP0_CUDA_CHECK(cudaEventRecord(tile_ev_dir_[2 * ti + 1].get(), stream_comp_.get()));
          }
          with_lacc_cap(L_acc, [&](auto cap_tag) {
            constexpr int C = decltype(cap_tag)::value;
            k_apply_B_rows<C><<<static_cast<unsigned int>(t), 64, 0, stream_comp_.get()>>>(
                d_B_stream_[0].data(), d_vec_y_.data(), t, N_, stored_L_, L_work, L_acc,
                d_vec_out_.data() + off * entry_words);
          });
          SDP0_CUDA_CHECK(cudaGetLastError());
          if (prof) {
            SDP0_CUDA_CHECK(cudaEventRecord(tile_ev_dir_[2 * ti + 2].get(), stream_comp_.get()));
          }
        }
        SDP0_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_vec_out_.data(),
                                        h_out.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                        stream_comp_.get()));
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[3].get(), stream_comp_.get()));
        SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
        sync_guard.s1 = nullptr;
        if (prof) {
          const double wall_run = wall_seconds() - t_run0;
          double t_h2d = event_sec(ev_dir_[0].get(), ev_dir_[1].get());
          double t_kern = 0.0;
          for (size_t k = 0; k < n_tiles; ++k) {
            t_h2d += event_sec(tile_ev_dir_[2 * k].get(), tile_ev_dir_[2 * k + 1].get());
            t_kern += event_sec(tile_ev_dir_[2 * k + 1].get(), tile_ev_dir_[2 * k + 2].get());
          }
          const double t_d2h = event_sec(tile_ev_dir_[2 * n_tiles].get(), ev_dir_[3].get());
          dir_prof_.xfer_sec += t_h2d + t_d2h;
          dir_prof_.b_bt_sec += t_kern;
          dir_prof_.sync_sec += std::max(0.0, wall_run - (t_h2d + t_kern + t_d2h));
        }
      }
    };

    if (num_lp > 0) {
      std::vector<uint64_t> h_lp_out;
      run_range_rows(lp_begin, num_lp, h_lp_out);
      const double t_ulp0 = prof ? wall_seconds() : 0.0;
      parallel_for_chunks(num_lp, num_threads_, [&](int, size_t o0, size_t o1) {
        for (size_t off = o0; off < o1; ++off) {
          unpack_aos_to_mpfr(h_lp_out.data() + off * entry_words, L_acc, out_lp[off].raw());
        }
      });
      if (prof) dir_prof_.xfer_sec += wall_seconds() - t_ulp0;
    }

    if (num_psd > 0) {
      const size_t psd_flat_begin = psd_row_offsets_[psd_begin];
      size_t psd_flat_count = 0;
      std::vector<size_t> comp_offs(num_psd, 0);
      for (size_t off = 0; off < num_psd; ++off) {
        comp_offs[off] = psd_flat_count;
        psd_flat_count += prob_->psd_blocks[psd_begin + off].compressed_rows;
      }
      std::vector<uint64_t> h_psd_comp;
      run_range_rows(psd_flat_begin, psd_flat_count, h_psd_comp);

      const double t_psd0 = prof ? wall_seconds() : 0.0;
      const int nt = std::max(1, std::min<int>(num_threads_, static_cast<int>(num_psd)));
      std::vector<double> thr_unpack(prof ? static_cast<size_t>(nt) : 0, 0.0);
      std::vector<double> thr_emul(prof ? static_cast<size_t>(nt) : 0, 0.0);
      parallel_for_chunks(num_psd, nt, [&](int tid, size_t p0, size_t p1) {
        double loc_u = 0.0, loc_e = 0.0;
        for (size_t off = p0; off < p1; ++off) {
          const size_t j = psd_begin + off;
          const PsdBlock& blk = prob_->psd_blocks[j];
          BigVec& dst = out_psd[off];
          const size_t cur = comp_offs[off];
          const size_t r_cnt = blk.compressed_rows;
          if (!blk.is_compressed) {
            const double t0 = prof ? wall_seconds() : 0.0;
            for (size_t p = 0; p < blk.num_rows; ++p) {
              unpack_aos_to_mpfr(h_psd_comp.data() + (cur + p) * entry_words, L_acc, dst[p].raw());
            }
            if (prof) loc_u += wall_seconds() - t0;
          } else {
            const double t0 = prof ? wall_seconds() : 0.0;
            BigVec by_tilde(r_cnt, work_prec);
            for (size_t r = 0; r < r_cnt; ++r) {
              unpack_aos_to_mpfr(h_psd_comp.data() + (cur + r) * entry_words, L_acc,
                                 by_tilde[r].raw());
            }
            const double t1 = prof ? wall_seconds() : 0.0;
            for (size_t p = 0; p < blk.num_rows; ++p) {
              const int32_t rep = blk.E_rep[p];
              if (rep >= 0) {
                mpfr_mul(dst[p].raw(), blk.E_lambda[p].raw(),
                         by_tilde[static_cast<size_t>(rep)].raw(), MPFR_RNDN);
              } else {
                dst[p].set_zero();
              }
            }
            if (prof) {
              const double t2 = wall_seconds();
              loc_u += (t1 - t0);
              loc_e += (t2 - t1);
            }
          }
        }
        if (prof) {
          thr_unpack[static_cast<size_t>(tid)] = loc_u;
          thr_emul[static_cast<size_t>(tid)] = loc_e;
        }
      });
      if (prof) {
        const double wall_psd = wall_seconds() - t_psd0;
        double sum_u = 0.0, sum_e = 0.0;
        for (int t = 0; t < nt; ++t) {
          sum_u += thr_unpack[static_cast<size_t>(t)];
          sum_e += thr_emul[static_cast<size_t>(t)];
        }
        const double sum_tot = sum_u + sum_e;
        if (sum_tot > 0.0 && sum_e > 0.0) {
          const double emul_wall = wall_psd * (sum_e / sum_tot);
          dir_prof_.host_blk_sec += emul_wall;
          dir_prof_.xfer_sec += wall_psd - emul_wall;
        } else {
          dir_prof_.xfer_sec += wall_psd;
        }
      }
    }
  }

  // Full-device apply_BT_range (persistent GPU scratch, zero per-call cudaMalloc).
  void apply_BT_range(const RowRange& range, const BigVec& x_lp_part,
                      const std::vector<BigVec>& x_psd_part, BigVec& out_partial,
                      long work_prec) override {
    const bool prof = dir_profiling_;
    const double t_setup0 = prof ? wall_seconds() : 0.0;
    SDP0_CUDA_CHECK(cudaSetDevice(device_id_));
    const size_t lp_begin = std::min(range.lp_begin, num_lp_);
    const size_t lp_end = std::min(range.lp_end, num_lp_);
    const size_t psd_begin = std::min(range.psd_begin, prob_->psd_blocks.size());
    const size_t psd_end = std::min(range.psd_end, prob_->psd_blocks.size());
    const size_t num_lp = (lp_end > lp_begin) ? (lp_end - lp_begin) : 0;
    const size_t num_psd = (psd_end > psd_begin) ? (psd_end - psd_begin) : 0;

    out_partial.resize(N_, work_prec);
    out_partial.set_zero();
    if (N_ == 0 || (num_lp == 0 && num_psd == 0)) {
      if (prof) dir_prof_.host_blk_sec += wall_seconds() - t_setup0;
      return;
    }

    const int L_work = static_cast<int>((work_prec + 63) / 64);
    const int L_acc = L_work + 1;
    if (L_acc > kDevMaxLimbs) {
      throw std::runtime_error("CudaBackend::apply_BT_range: work_prec exceeds kDevMaxLimbs");
    }
    const size_t entry_words = static_cast<size_t>(1 + L_acc);

    BigVec accum(N_, work_prec);
    accum.set_zero();
    BigVec tmp_unpacked(N_, work_prec);
    if (prof) dir_prof_.host_blk_sec += wall_seconds() - t_setup0;

    auto event_sec = [](cudaEvent_t a, cudaEvent_t b) -> double {
      float ms = 0.0f;
      SDP0_CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
      return std::max(0.0, static_cast<double>(ms) * 1e-3);
    };

    // Note on RAII ordering: `h_x` (caller-owned) and `h_out` (declared before `sync_guard`)
    // strictly outlive `sync_guard`, so `stream_comp_` always synchronizes before any host DMA
    // buffer unwinds on error.
    auto run_bt_contiguous = [&](size_t flat_begin, const std::vector<uint64_t>& h_x, size_t count) {
      if (count == 0) return;
      const double t_alloc0 = prof ? wall_seconds() : 0.0;
      std::vector<uint64_t> h_out(N_ * entry_words);

      const int num_chunks =
          resident_ ? std::min<int>(32, std::max<int>(1, static_cast<int>((count + 63) / 64))) : 1;
      const unsigned int col_blocks = static_cast<unsigned int>((N_ + 63) / 64);

      d_vec_x_.ensure(count * entry_words);
      d_bt_partial_.ensure(static_cast<size_t>(num_chunks) * N_ * entry_words);
      d_bt_out_.ensure(N_ * entry_words);
      if (prof) dir_prof_.xfer_sec += wall_seconds() - t_alloc0;

      if (resident_) {
        const double t_run0 = prof ? wall_seconds() : 0.0;
        StreamSyncGuard sync_guard{stream_comp_.get(), nullptr};

        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[0].get(), stream_comp_.get()));
        SDP0_CUDA_CHECK(cudaMemcpyAsync(d_vec_x_.data(), h_x.data(),
                                        count * entry_words * sizeof(uint64_t),
                                        cudaMemcpyHostToDevice, stream_comp_.get()));
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[1].get(), stream_comp_.get()));

        const dim3 grd(col_blocks, static_cast<unsigned int>(num_chunks));
        with_lacc_cap(L_acc, [&](auto cap_tag) {
          constexpr int C = decltype(cap_tag)::value;
          k_apply_BT_chunk<C><<<grd, 64, 0, stream_comp_.get()>>>(
              d_B_soa_.data() + flat_begin * row_words_, d_vec_x_.data(), count, N_, stored_L_,
              L_work, L_acc, num_chunks, d_bt_partial_.data());
        });
        SDP0_CUDA_CHECK(cudaGetLastError());
        with_lacc_cap(L_acc, [&](auto cap_tag) {
          constexpr int C = decltype(cap_tag)::value;
          k_reduce_BT_chunks<C><<<col_blocks, 64, 0, stream_comp_.get()>>>(
              d_bt_partial_.data(), num_chunks, N_, L_acc, d_bt_out_.data());
        });
        SDP0_CUDA_CHECK(cudaGetLastError());
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[2].get(), stream_comp_.get()));

        SDP0_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_bt_out_.data(),
                                        h_out.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                        stream_comp_.get()));
        if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[3].get(), stream_comp_.get()));
        SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
        sync_guard.s1 = nullptr;
        if (prof) {
          const double wall_run = wall_seconds() - t_run0;
          const double t_h2d = event_sec(ev_dir_[0].get(), ev_dir_[1].get());
          const double t_kern = event_sec(ev_dir_[1].get(), ev_dir_[2].get());
          const double t_d2h = event_sec(ev_dir_[2].get(), ev_dir_[3].get());
          dir_prof_.xfer_sec += t_h2d + t_d2h;
          dir_prof_.b_bt_sec += t_kern;
          dir_prof_.sync_sec += std::max(0.0, wall_run - (t_h2d + t_kern + t_d2h));
        }

        const double t_u0 = prof ? wall_seconds() : 0.0;
        for (size_t c = 0; c < N_; ++c) {
          unpack_aos_to_mpfr(h_out.data() + c * entry_words, L_acc, tmp_unpacked[c].raw());
        }
        const double t_u1 = prof ? wall_seconds() : 0.0;
        for (size_t c = 0; c < N_; ++c) {
          mpfr_add(accum[c].raw(), accum[c].raw(), tmp_unpacked[c].raw(), MPFR_RNDN);
        }
        if (prof) {
          dir_prof_.xfer_sec += (t_u1 - t_u0);
          dir_prof_.host_blk_sec += wall_seconds() - t_u1;
        }
      } else {
        for (size_t off = 0; off < count; off += kCrtTileRows) {
          const size_t t = std::min(kCrtTileRows, count - off);
          const double t_run0 = prof ? wall_seconds() : 0.0;
          StreamSyncGuard sync_guard{stream_comp_.get(), nullptr};

          if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[0].get(), stream_comp_.get()));
          if (off == 0) {
            SDP0_CUDA_CHECK(cudaMemcpyAsync(d_vec_x_.data(), h_x.data(),
                                            count * entry_words * sizeof(uint64_t),
                                            cudaMemcpyHostToDevice, stream_comp_.get()));
          }
          SDP0_CUDA_CHECK(cudaMemcpyAsync(d_B_stream_[0].data(),
                                          h_B_soa_pinned_.data() + (flat_begin + off) * row_words_,
                                          t * row_words_ * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                          stream_comp_.get()));
          if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[1].get(), stream_comp_.get()));
          const dim3 grd(col_blocks, 1);
          with_lacc_cap(L_acc, [&](auto cap_tag) {
            constexpr int C = decltype(cap_tag)::value;
            k_apply_BT_chunk<C><<<grd, 64, 0, stream_comp_.get()>>>(
                d_B_stream_[0].data(), d_vec_x_.data() + off * entry_words, t, N_, stored_L_, L_work,
                L_acc, 1, d_bt_out_.data());
          });
          SDP0_CUDA_CHECK(cudaGetLastError());
          if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[2].get(), stream_comp_.get()));
          SDP0_CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_bt_out_.data(),
                                          h_out.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                          stream_comp_.get()));
          if (prof) SDP0_CUDA_CHECK(cudaEventRecord(ev_dir_[3].get(), stream_comp_.get()));
          SDP0_CUDA_CHECK(cudaStreamSynchronize(stream_comp_.get()));
          sync_guard.s1 = nullptr;
          if (prof) {
            const double wall_run = wall_seconds() - t_run0;
            const double t_h2d = event_sec(ev_dir_[0].get(), ev_dir_[1].get());
            const double t_kern = event_sec(ev_dir_[1].get(), ev_dir_[2].get());
            const double t_d2h = event_sec(ev_dir_[2].get(), ev_dir_[3].get());
            dir_prof_.xfer_sec += t_h2d + t_d2h;
            dir_prof_.b_bt_sec += t_kern;
            dir_prof_.sync_sec += std::max(0.0, wall_run - (t_h2d + t_kern + t_d2h));
          }

          const double t_u0 = prof ? wall_seconds() : 0.0;
          for (size_t c = 0; c < N_; ++c) {
            unpack_aos_to_mpfr(h_out.data() + c * entry_words, L_acc, tmp_unpacked[c].raw());
          }
          const double t_u1 = prof ? wall_seconds() : 0.0;
          for (size_t c = 0; c < N_; ++c) {
            mpfr_add(accum[c].raw(), accum[c].raw(), tmp_unpacked[c].raw(), MPFR_RNDN);
          }
          if (prof) {
            dir_prof_.xfer_sec += (t_u1 - t_u0);
            dir_prof_.host_blk_sec += wall_seconds() - t_u1;
          }
        }
      }
    };

    if (num_lp > 0) {
      const double t_plp0 = prof ? wall_seconds() : 0.0;
      std::vector<uint64_t> h_xlp(num_lp * entry_words, 0ULL);
      parallel_for_chunks(num_lp, num_threads_, [&](int, size_t o0, size_t o1) {
        BigFloat tmp(static_cast<long>(L_acc) * 64);
        for (size_t off = o0; off < o1; ++off) {
          pack_mpfr_to_aos(x_lp_part[off].raw(), h_xlp.data() + off * entry_words, L_acc,
                           tmp.raw());
        }
      });
      if (prof) dir_prof_.xfer_sec += wall_seconds() - t_plp0;
      run_bt_contiguous(lp_begin, h_xlp, num_lp);
    }

    if (num_psd > 0) {
      const double t_psd0 = prof ? wall_seconds() : 0.0;
      const size_t psd_flat_begin = psd_row_offsets_[psd_begin];
      size_t psd_flat_count = 0;
      std::vector<size_t> comp_offs(num_psd, 0);
      for (size_t off = 0; off < num_psd; ++off) {
        comp_offs[off] = psd_flat_count;
        psd_flat_count += prob_->psd_blocks[psd_begin + off].compressed_rows;
      }
      std::vector<uint64_t> h_xpsd(psd_flat_count * entry_words, 0ULL);
      const int nt = std::max(1, std::min<int>(num_threads_, static_cast<int>(num_psd)));
      std::vector<double> thr_pack(prof ? static_cast<size_t>(nt) : 0, 0.0);
      std::vector<double> thr_emul(prof ? static_cast<size_t>(nt) : 0, 0.0);
      parallel_for_chunks(num_psd, nt, [&](int tid, size_t p0, size_t p1) {
        BigFloat tmp(static_cast<long>(L_acc) * 64);
        double loc_p = 0.0, loc_e = 0.0;
        for (size_t off = p0; off < p1; ++off) {
          const size_t j = psd_begin + off;
          const PsdBlock& blk = prob_->psd_blocks[j];
          const BigVec& xj = x_psd_part[off];
          const size_t cur = comp_offs[off];
          const size_t r_cnt = blk.compressed_rows;
          if (!blk.is_compressed) {
            const double t0 = prof ? wall_seconds() : 0.0;
            for (size_t p = 0; p < blk.num_rows; ++p) {
              pack_mpfr_to_aos(xj[p].raw(), h_xpsd.data() + (cur + p) * entry_words, L_acc,
                               tmp.raw());
            }
            if (prof) loc_p += wall_seconds() - t0;
          } else {
            const double t0 = prof ? wall_seconds() : 0.0;
            BigVec x_tilde(r_cnt, work_prec);
            x_tilde.set_zero();
            for (size_t p = 0; p < blk.num_rows; ++p) {
              const int32_t rep = blk.E_rep[p];
              if (rep >= 0 && !xj[p].is_zero()) {
                mpfr_fma(x_tilde[static_cast<size_t>(rep)].raw(), blk.E_lambda[p].raw(),
                         xj[p].raw(), x_tilde[static_cast<size_t>(rep)].raw(), MPFR_RNDN);
              }
            }
            const double t1 = prof ? wall_seconds() : 0.0;
            for (size_t r = 0; r < r_cnt; ++r) {
              pack_mpfr_to_aos(x_tilde[r].raw(), h_xpsd.data() + (cur + r) * entry_words, L_acc,
                               tmp.raw());
            }
            if (prof) {
              const double t2 = wall_seconds();
              loc_e += (t1 - t0);
              loc_p += (t2 - t1);
            }
          }
        }
        if (prof) {
          thr_pack[static_cast<size_t>(tid)] = loc_p;
          thr_emul[static_cast<size_t>(tid)] = loc_e;
        }
      });
      if (prof) {
        const double wall_psd = wall_seconds() - t_psd0;
        double sum_p = 0.0, sum_e = 0.0;
        for (int t = 0; t < nt; ++t) {
          sum_p += thr_pack[static_cast<size_t>(t)];
          sum_e += thr_emul[static_cast<size_t>(t)];
        }
        const double sum_tot = sum_p + sum_e;
        if (sum_tot > 0.0 && sum_e > 0.0) {
          const double emul_wall = wall_psd * (sum_e / sum_tot);
          dir_prof_.host_blk_sec += emul_wall;
          dir_prof_.xfer_sec += wall_psd - emul_wall;
        } else {
          dir_prof_.xfer_sec += wall_psd;
        }
      }
      run_bt_contiguous(psd_flat_begin, h_xpsd, psd_flat_count);
    }

    const double t_cp0 = prof ? wall_seconds() : 0.0;
    for (size_t c = 0; c < N_; ++c) mpfr_set(out_partial[c].raw(), accum[c].raw(), MPFR_RNDN);
    if (prof) dir_prof_.host_blk_sec += wall_seconds() - t_cp0;
  }

  CrtBackendStats stats() const noexcept { return stats_; }
  void set_pred_exps(const std::vector<int64_t>& exps) {
    pred_col_exp_ = exps;
    has_pred_exp_ = true;
  }

 private:
  void free_problem_buffers() noexcept {
    d_B_soa_.reset();
    d_B_stream_[0].reset();
    d_B_stream_[1].reset();
    h_B_soa_pinned_.reset();
    d_tri_row_.reset();
    d_tri_col_.reset();
  }

  int num_threads_ = 1;
  int device_id_ = 0;

  // Declared FIRST so destroyed LAST (after all buffers, events, and caches).
  CublasHandleGuard cublas_;
  CudaStreamGuard stream_comp_;
  CudaStreamGuard stream_xfer_;
  CudaEventGuard ev_xfer_[2];
  CudaEventGuard ev_comp_[2];
  CudaEventGuard ev_dir_[4];
  std::vector<CudaEventGuard> tile_ev_dir_;

  const SdpProblem* prob_ = nullptr;
  size_t N_ = 0;
  size_t num_lp_ = 0;
  size_t total_rows_ = 0;
  size_t row_words_ = 0;
  size_t tri_n_ = 0;
  int stored_L_ = 8;
  bool resident_ = true;

  std::vector<size_t> psd_row_offsets_;
  DeviceBuffer<uint64_t> d_B_soa_;
  DeviceBuffer<uint64_t> d_B_stream_[2];
  PinnedBuffer<uint64_t> h_B_soa_pinned_;
  DeviceBuffer<uint32_t> d_tri_row_;
  DeviceBuffer<uint32_t> d_tri_col_;

  // Persistent GPU scratch arena (0 cudaMalloc/cudaFree per iteration).
  CudaCrtCache crt_cache_;
  CholScratch chol_scratch_;
  DeviceBuffer<uint64_t> d_sqw_;
  DeviceBuffer<uint64_t> d_psd_facs_;
  DeviceBuffer<uint64_t> d_psd_invd_;
  DeviceBuffer<GpuPsdTileBlock> d_all_tile_blks_;
  DeviceBuffer<uint64_t> d_U_tile_;
  DeviceBuffer<double> d_A_res_;
  DeviceBuffer<double> d_C_tri_;
  DeviceBuffer<double> d_C_blk_;
  DeviceBuffer<int64_t> d_col_shift_;
  DeviceBuffer<int32_t> d_actual_max_exp_;
  DeviceBuffer<int> d_overflow_flag_;
  DeviceBuffer<uint64_t> d_Q_aos_;
  std::vector<uint64_t> h_Q_aos_;

  DeviceBuffer<uint64_t> d_vec_y_;
  DeviceBuffer<uint64_t> d_vec_out_;
  DeviceBuffer<uint64_t> d_vec_x_;
  DeviceBuffer<uint64_t> d_bt_partial_;
  DeviceBuffer<uint64_t> d_bt_out_;

  bool has_pred_exp_ = false;
  std::vector<int64_t> pred_col_exp_;
  CrtBackendStats stats_{};
  bool dir_profiling_ = false;
  BackendDirProfile dir_prof_{};
};

}  // namespace

std::unique_ptr<LinearAlgebraBackend> create_cuda_backend(int num_threads, int device_id) {
  return std::make_unique<CudaBackend>(num_threads, device_id);
}

bool has_cuda_backend() { return true; }

bool get_cuda_backend_stats(const LinearAlgebraBackend& backend, CrtBackendStats& stats_out) {
  if (const auto* cb = dynamic_cast<const CudaBackend*>(&backend)) {
    stats_out = cb->stats();
    return true;
  }
  return false;
}

bool set_cuda_backend_pred_exps(LinearAlgebraBackend& backend, const std::vector<int64_t>& exps) {
  if (auto* cb = dynamic_cast<CudaBackend*>(&backend)) {
    cb->set_pred_exps(exps);
    return true;
  }
  return false;
}

bool cuda_cholesky_recursive(const BigMat& Q, BigMat& L_out, double& cond_est_out, long work_prec,
                             int device_id, size_t base_size) {
  SDP0_CUDA_CHECK(cudaSetDevice(device_id));
  CublasHandleGuard handle;
  handle.create();
  CudaStreamGuard stream;
  stream.create();
  SDP0_CUBLAS_CHECK(cublasSetStream(handle.get(), stream.get()));
  verify_cublas_exactness_once(handle.get(), device_id);
  CudaCrtCache crt_cache;
  CholScratch sc;
  const int nt = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  return gpu_chol_recursive_impl(Q, L_out, &cond_est_out, work_prec, std::min(nt, 8), handle.get(),
                                 stream.get(), crt_cache, sc, base_size);
}

}  // namespace sdp0
