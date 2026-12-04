#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                       \
  do {                                                                         \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
      std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,     \
                   cudaGetErrorString(err));                                   \
      std::exit(EXIT_FAILURE);                                                 \
    }                                                                          \
  } while (0)

__device__ __forceinline__ void cp_async_16b(uint32_t smem_addr,
                                             const void *gmem_ptr) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
               :
               : "r"(smem_addr), "l"(gmem_ptr)
               : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
  asm volatile("cp.async.commit_group;\n" : : : "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
  asm volatile("cp.async.wait_group 0;\n" : : : "memory");
}

__device__ __forceinline__ uint64_t read_clock64() {
  uint64_t t = 0;
  asm volatile("mov.u64 %0, %%clock64;\n" : "=l"(t) : : "memory");
  return t;
}

template <int Mode>
__global__ void bench_single_cp_async(const int4 *__restrict__ src_base,
                                      size_t max_elems, size_t stride_int4,
                                      int iters,
                                      uint64_t *__restrict__ out_cycles,
                                      int4 *__restrict__ sink) {
  extern __shared__ __align__(16) uint8_t smem[];
  if (threadIdx.x != 0)
    return;

  uint32_t smem_u32 = __cvta_generic_to_shared(smem);
  uint64_t total_cycles = 0;
  int4 acc = make_int4(0, 0, 0, 0);

  for (int i = 0; i < iters; ++i) {
    size_t idx = ((static_cast<size_t>(i) * stride_int4) & 0xFFFFFULL) % max_elems;
    const int4 *gmem_ptr = src_base + idx;

    uint64_t t0 = read_clock64();
    cp_async_16b(smem_u32, gmem_ptr);
    cp_async_commit();
    cp_async_wait_all();

    if constexpr (Mode == 1) {
      int4 loaded;
      asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(loaded.x), "=r"(loaded.y), "=r"(loaded.z),
                     "=r"(loaded.w)
                   : "r"(smem_u32)
                   : "memory");
      acc.x ^= loaded.x;
      acc.y ^= loaded.y;
      acc.z ^= loaded.z;
      acc.w ^= loaded.w;
    }

    uint64_t t1 = read_clock64();
    total_cycles += (t1 - t0);
  }

  out_cycles[0] = total_cycles / static_cast<uint64_t>(iters);
  if constexpr (Mode == 1) {
    sink[0] = acc;
  }
}

template <int Burst>
__global__ void bench_burst_cp_async(const int4 *__restrict__ src_base,
                                     size_t max_elems, size_t stride_int4,
                                     int iters,
                                     uint64_t *__restrict__ out_avg_cycles) {
  extern __shared__ __align__(16) uint8_t smem[];
  if (threadIdx.x != 0)
    return;

  uint32_t smem_base = __cvta_generic_to_shared(smem);
  uint64_t total_cycles = 0;

  for (int i = 0; i < iters; ++i) {
    size_t base_idx =
        ((static_cast<size_t>(i) * stride_int4 * Burst) & 0xFFFFFULL) % max_elems;

    uint64_t t0 = read_clock64();
#pragma unroll
    for (int b = 0; b < Burst; ++b) {
      uint32_t dst = smem_base + static_cast<uint32_t>(b * 16);
      size_t elem_idx = (base_idx + static_cast<size_t>(b) * stride_int4) % max_elems;
      const int4 *src = src_base + elem_idx;
      cp_async_16b(dst, src);
    }
    cp_async_commit();
    cp_async_wait_all();
    uint64_t t1 = read_clock64();

    total_cycles += (t1 - t0);
  }

  out_avg_cycles[0] = total_cycles / static_cast<uint64_t>(iters * Burst);
}

__global__ void flush_l2_kernel(const int4 *__restrict__ buf, size_t num_int4,
                                int *sink) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
  int sum = 0;
  for (size_t i = idx; i < num_int4; i += stride) {
    int4 v = buf[i];
    sum ^= (v.x + v.y + v.z + v.w);
  }
  if (sum == 0x7fffffff)
    sink[0] = sum;
}

int main() {
  int dev = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  cudaDeviceProp prop{};
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  std::printf("Device: %s (sm_%d%d) | L2: %.2f MB\n", prop.name, prop.major,
              prop.minor, prop.l2CacheSize / (1024.0 * 1024.0));

  const size_t l2_bytes = 1 * 1024 * 1024;
  const size_t l2_int4 = l2_bytes / sizeof(int4);
  const size_t dram_bytes = 256ULL * 1024 * 1024;
  const size_t dram_int4 = dram_bytes / sizeof(int4);
  const size_t smem_bytes = 256;

  int4 *d_l2 = nullptr;
  int4 *d_dram = nullptr;
  int4 *d_sink = nullptr;
  int *d_flush_sink = nullptr;
  uint64_t *d_cycles = nullptr;

  CUDA_CHECK(cudaMalloc(&d_l2, l2_bytes));
  CUDA_CHECK(cudaMalloc(&d_dram, dram_bytes));
  CUDA_CHECK(cudaMalloc(&d_sink, sizeof(int4)));
  CUDA_CHECK(cudaMalloc(&d_flush_sink, sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_cycles, sizeof(uint64_t)));

  CUDA_CHECK(cudaMemset(d_l2, 0x11, l2_bytes));
  CUDA_CHECK(cudaMemset(d_dram, 0x22, dram_bytes));

  uint64_t c_l2_wait = 0, c_l2_ld = 0, c_l2_burst8 = 0;

  flush_l2_kernel<<<256, 256>>>(d_l2, l2_int4, d_flush_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  bench_single_cp_async<0><<<1, 32, smem_bytes>>>(d_l2, l2_int4, 8, 1024,
                                                  d_cycles, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&c_l2_wait, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  bench_single_cp_async<1><<<1, 32, smem_bytes>>>(d_l2, l2_int4, 8, 1024,
                                                  d_cycles, d_sink);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&c_l2_ld, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  bench_burst_cp_async<8><<<1, 32, smem_bytes>>>(d_l2, l2_int4, 8, 1024,
                                                 d_cycles);
  CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaMemcpy(&c_l2_burst8, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));

  uint64_t dram_wait_sum = 0, dram_ld_sum = 0, dram_burst8_sum = 0;
  const int samples = 64;
  const size_t safe_span = 0x100000ULL + 65536ULL;
  const size_t max_off = (dram_int4 > safe_span) ? (dram_int4 - safe_span) : 1;

  for (int s = 0; s < samples; ++s) {
    size_t off = ((static_cast<size_t>(s) * (max_off / samples)) + 131072ULL) % max_off;
    size_t avail = dram_int4 - off;
    uint64_t v = 0;

    flush_l2_kernel<<<512, 256>>>(d_dram, dram_int4, d_flush_sink);
    bench_single_cp_async<0><<<1, 32, smem_bytes>>>(d_dram + off, avail, 4096,
                                                    8, d_cycles, d_sink);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&v, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    dram_wait_sum += v;

    flush_l2_kernel<<<512, 256>>>(d_dram, dram_int4, d_flush_sink);
    bench_single_cp_async<1><<<1, 32, smem_bytes>>>(d_dram + off, avail, 4096,
                                                    8, d_cycles, d_sink);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&v, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    dram_ld_sum += v;

    flush_l2_kernel<<<512, 256>>>(d_dram, dram_int4, d_flush_sink);
    bench_burst_cp_async<8><<<1, 32, smem_bytes>>>(d_dram + off, avail, 4096,
                                                   8, d_cycles);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(&v, d_cycles, sizeof(uint64_t), cudaMemcpyDeviceToHost));
    dram_burst8_sum += v;
  }

  std::printf("[L2   -> SMEM] wait_group 0 only : %llu cycles\n",
              static_cast<unsigned long long>(c_l2_wait));
  std::printf("[L2   -> Reg ] wait + ld.shared  : %llu cycles\n",
              static_cast<unsigned long long>(c_l2_ld));
  std::printf("[L2   Burst8] avg per 16B        : %llu cycles\n",
              static_cast<unsigned long long>(c_l2_burst8));
  std::printf("[GMEM -> SMEM] wait_group 0 only : %llu cycles\n",
              static_cast<unsigned long long>(dram_wait_sum / samples));
  std::printf("[GMEM -> Reg ] wait + ld.shared  : %llu cycles\n",
              static_cast<unsigned long long>(dram_ld_sum / samples));
  std::printf("[GMEM Burst8] avg per 16B        : %llu cycles\n",
              static_cast<unsigned long long>(dram_burst8_sum / samples));

  CUDA_CHECK(cudaFree(d_l2));
  CUDA_CHECK(cudaFree(d_dram));
  CUDA_CHECK(cudaFree(d_sink));
  CUDA_CHECK(cudaFree(d_flush_sink));
  CUDA_CHECK(cudaFree(d_cycles));
  return 0;
}