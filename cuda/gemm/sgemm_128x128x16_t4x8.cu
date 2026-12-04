#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cmath>

/*
 * Experimental SGEMM layout (user proposal):
 *   block tile:  m128 n128 k16
 *   warp  tile:  m32  n32  (4x4 warps = 16 warps = 512 threads)
 *   thread tile: m4   n8
 *
 * Compared to sgemm.cu (128x128x8, 256 thr, thread 8x8):
 *   - larger K tile for higher AI / better gmem latency hiding
 *   - smaller per-thread C_frag, more warps per CTA
 *   - 512 threads may limit to 1 CTA/SM (measure MIO / occupancy)
 */

void random_init(float *data, size_t size) {
    for (size_t i = 0; i < size; ++i) {
        data[i] = float(rand()) / RAND_MAX;
    }
}

bool check(const float *A, const float *B, const float *C, int m, int n, int k) {
    const int cm = m < 256 ? m : 256;
    const int cn = n < 256 ? n : 256;

    auto verify = [&](int i, int j) -> bool {
        float sum = 0.f;
        for (int p = 0; p < k; ++p) {
            sum += A[i * k + p] * B[j + p * n];
        }
        if (std::fabs(sum - C[i * n + j]) / std::fabs(sum) > 1e-5f) {
            printf("C[%d][%d] not match, %f vs %f\n", i, j, sum, C[i * n + j]);
            return false;
        }
        return true;
    };

    for (int i = 0; i < cm; ++i) {
        for (int j = 0; j < cn; ++j) {
            if (!verify(i, j)) return false;
        }
    }
    if (m > cm) {
        for (int j = 0; j < cn; ++j) {
            if (!verify(m - 1, j)) return false;
        }
    }
    if (n > cn) {
        for (int i = 0; i < cm; ++i) {
            if (!verify(i, n - 1)) return false;
        }
    }
    if (m > cm && n > cn) {
        if (!verify(m - 1, n - 1)) return false;
    }
    return true;
}

__device__ __forceinline__
uint32_t smem_u32addr(const void *smem_ptr) {
    uint32_t addr;
    asm ("{.reg .u64 u64addr;\n"
         " cvta.to.shared.u64 u64addr, %1;\n"
         " cvt.u32.u64 %0, u64addr;}\n"
         : "=r"(addr)
         : "l"(smem_ptr)
    );
    return addr;
}

__device__ __forceinline__
void ldg32_nc(float &reg, const void *ptr, bool guard) {
    asm volatile (
        "{.reg .pred p;\n"
        " setp.ne.b32 p, %2, 0;\n"
#if __CUDACC_VER_MAJOR__ >= 11 && __CUDACC_VER_MINOR__ >= 4 && \
    __CUDA_ARCH__ >= 750
        " @p ld.global.nc.L2::128B.f32 %0, [%1];}\n"
#else
        " @p ld.global.nc.f32 %0, [%1];}\n"
#endif
        : "=f"(reg)
        : "l"(ptr), "r"((int)guard)
    );
}

__device__ __forceinline__
void ldg32_nc_0(float &reg, const void *ptr, bool guard) {
    asm volatile (
        "{.reg .pred p;\n"
        " setp.ne.b32 p, %2, 0;\n"
        " @!p mov.b32 %0, 0;\n"
#if __CUDACC_VER_MAJOR__ >= 11 && __CUDACC_VER_MINOR__ >= 4 && \
    __CUDA_ARCH__ >= 750
        " @p ld.global.nc.L2::128B.f32 %0, [%1];}\n"
#else
        " @p ld.global.nc.f32 %0, [%1];}\n"
#endif
        : "=f"(reg)
        : "l"(ptr), "r"((int)guard)
    );
}

__device__ __forceinline__
void stg32(const float &reg, void *ptr, bool guard) {
    asm volatile (
        "{.reg .pred p;\n"
        " setp.ne.b32 p, %2, 0;\n"
        " @p st.global.f32 [%0], %1;}\n"
        : : "l"(ptr), "f"(reg), "r"((int)guard)
    );
}

__device__ __forceinline__
void lds128(float &reg0, float &reg1,
            float &reg2, float &reg3,
            const uint32_t &addr) {
    asm volatile (
        "ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n"
        : "=f"(reg0), "=f"(reg1), "=f"(reg2), "=f"(reg3)
        : "r"(addr)
    );
}

__device__ __forceinline__
void sts32(const float &reg, const uint32_t &addr) {
    asm volatile (
        "st.shared.f32 [%0], %1;\n"
        : : "r"(addr), "f"(reg)
    );
}

__device__ __forceinline__
void sts128(const float &reg0, const float &reg1,
            const float &reg2, const float &reg3,
            const uint32_t &addr) {
    asm volatile (
        "st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n"
        : : "r"(addr), "f"(reg0), "f"(reg1), "f"(reg2), "f"(reg3)
    );
}

__global__ __launch_bounds__(512, 1)
void sgemm_128x128x16_t4x8_kernel(const float *A,
                                  const float *B,
                                  float *C,
                                  uint32_t m,
                                  uint32_t n,
                                  uint32_t k,
                                  uint32_t A_ldg_step,    // k * sizeof(float)
                                  uint32_t B_ldg_step) {  // n * sizeof(float) * 16
    /*
     * smem double buffer (K=16):
     *   A: 132*16*4 = 8448B/buf → 16KB aligned, switch ^= 0x4000
     *   B: 128*16*4 = 8192B/buf →  8KB aligned, switch ^= 0x2000
     *   layout: A @ 0..32KB, B @ 32KB..48KB
     */
    __shared__ __align__(16 * 1024) char smem[48 * 1024];
    float *A_smem = reinterpret_cast<float *>(smem);
    float *B_smem = reinterpret_cast<float *>(smem + 32 * 1024);

    float A_frag[2][4];
    float B_frag[2][8];
    float C_frag[4][8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            C_frag[i][j] = 0;
        }
    }

    const uint32_t lane_id = threadIdx.x % 32;
    const uint32_t warp_id = threadIdx.x / 32;       // 0..15
    const uint32_t warp_m = warp_id / 4;             // 0..3
    const uint32_t warp_n = warp_id % 4;             // 0..3

    // thread 4x8 inside warp 32x32: 8 along M, 4 along N
    const uint32_t thr_m = lane_id % 8;              // 0..7 → 4 rows each
    const uint32_t thr_n = lane_id / 8;              // 0..3 → 8 cols each

    // A: 512 thr, k=tid%16, each loads 4 M at (tid/16)*4
    const char *A_ldg_ptr = (const char *)(
        A + (blockIdx.y * 128 + (threadIdx.x / 16) * 4) * k + (threadIdx.x % 16));
    // B: k=tid/32 (0..15), n=tid%32, each loads n + {0,32,64,96}
    const char *B_ldg_ptr = (const char *)(
        B + (threadIdx.x / 32) * n + blockIdx.x * 128 + (threadIdx.x % 32));

    uint32_t A_sts_addr = smem_u32addr(
        A_smem + (threadIdx.x % 16) * 132 + (threadIdx.x / 16) * 4);
    uint32_t B_sts_addr = smem_u32addr(
        B_smem + (threadIdx.x / 32) * 128 + (threadIdx.x % 32));

    uint32_t A_lds_addr = smem_u32addr(
        A_smem + warp_m * 32 + thr_m * 4);
    uint32_t B_lds_addr = smem_u32addr(
        B_smem + warp_n * 32 + thr_n * 8);

    uint32_t A_ldg_guard = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int m_idx = blockIdx.y * 128 + (threadIdx.x / 16) * 4 + i;
        if (m_idx < m) {
            A_ldg_guard |= (1u << i);
        }
    }

    uint32_t B_ldg_guard = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int n_idx = blockIdx.x * 128 + (threadIdx.x % 32) + i * 32;
        if (n_idx < n) {
            B_ldg_guard |= (1u << i);
        }
    }

    float A_ldg_reg[4];
    float B_ldg_reg[4];

    const uint32_t k_tiles = (k + 15) / 16 - 1;

    // ---- prologue: first (possibly partial) K tile ----
    {
        const uint32_t first_k = k - k_tiles * 16;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bool guard = (A_ldg_guard & (1u << i)) != 0 &&
                         (threadIdx.x % 16) < first_k;
            ldg32_nc_0(A_ldg_reg[i], A_ldg_ptr + i * A_ldg_step, guard);
        }
        sts128(A_ldg_reg[0], A_ldg_reg[1], A_ldg_reg[2], A_ldg_reg[3],
               A_sts_addr);

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            bool guard = (B_ldg_guard & (1u << i)) != 0 &&
                         (threadIdx.x / 32) < first_k;
            ldg32_nc_0(B_ldg_reg[i],
                       B_ldg_ptr + i * 32 * sizeof(float),
                       guard);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            sts32(B_ldg_reg[i], B_sts_addr + i * 32 * sizeof(float));
        }

        __syncthreads();

        A_sts_addr ^= 0x4000;
        B_sts_addr ^= 0x2000;

        A_ldg_ptr += first_k * sizeof(float);
        B_ldg_ptr += n * first_k * sizeof(float);
    }

    lds128(A_frag[0][0], A_frag[0][1], A_frag[0][2], A_frag[0][3], A_lds_addr);
    lds128(B_frag[0][0], B_frag[0][1], B_frag[0][2], B_frag[0][3], B_lds_addr);
    lds128(B_frag[0][4], B_frag[0][5], B_frag[0][6], B_frag[0][7],
           B_lds_addr + 4 * sizeof(float));

    // ---- main K tiles ----
    for (uint32_t kt = k_tiles; kt > 0; --kt) {
        #pragma unroll 8
        for (int k_frag = 0; k_frag < 16; ++k_frag) {
            if (k_frag == 15) {
                sts128(A_ldg_reg[0], A_ldg_reg[1], A_ldg_reg[2], A_ldg_reg[3],
                       A_sts_addr);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sts32(B_ldg_reg[i], B_sts_addr + i * 32 * sizeof(float));
                }

                __syncthreads();

                A_lds_addr ^= 0x4000;
                B_lds_addr ^= 0x2000;
                A_sts_addr ^= 0x4000;
                B_sts_addr ^= 0x2000;

                A_ldg_ptr += 16 * sizeof(float);
                B_ldg_ptr += B_ldg_step;
            }

            // prefetch next k_frag into the other frag buffer
            lds128(A_frag[(k_frag + 1) % 2][0],
                   A_frag[(k_frag + 1) % 2][1],
                   A_frag[(k_frag + 1) % 2][2],
                   A_frag[(k_frag + 1) % 2][3],
                   A_lds_addr + (k_frag + 1) % 16 * 132 * sizeof(float));
            lds128(B_frag[(k_frag + 1) % 2][0],
                   B_frag[(k_frag + 1) % 2][1],
                   B_frag[(k_frag + 1) % 2][2],
                   B_frag[(k_frag + 1) % 2][3],
                   B_lds_addr + (k_frag + 1) % 16 * 128 * sizeof(float));
            lds128(B_frag[(k_frag + 1) % 2][4],
                   B_frag[(k_frag + 1) % 2][5],
                   B_frag[(k_frag + 1) % 2][6],
                   B_frag[(k_frag + 1) % 2][7],
                   B_lds_addr + ((k_frag + 1) % 16 * 128 + 4) * sizeof(float));

            // gmem prefetch next tile into regs (STS at end of tile)
            if (k_frag == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ldg32_nc(A_ldg_reg[i],
                             A_ldg_ptr + i * A_ldg_step,
                             (A_ldg_guard & (1u << i)) != 0);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    ldg32_nc(B_ldg_reg[i],
                             B_ldg_ptr + i * 32 * sizeof(float),
                             (B_ldg_guard & (1u << i)) != 0);
                }
            }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    C_frag[i][j] += A_frag[k_frag % 2][i] *
                                    B_frag[k_frag % 2][j];
                }
            }
        }
    }

    // ---- last K tile FFMA ----
    #pragma unroll 8
    for (int k_frag = 0; k_frag < 16; ++k_frag) {
        if (k_frag < 15) {
            lds128(A_frag[(k_frag + 1) % 2][0],
                   A_frag[(k_frag + 1) % 2][1],
                   A_frag[(k_frag + 1) % 2][2],
                   A_frag[(k_frag + 1) % 2][3],
                   A_lds_addr + (k_frag + 1) % 16 * 132 * sizeof(float));
            lds128(B_frag[(k_frag + 1) % 2][0],
                   B_frag[(k_frag + 1) % 2][1],
                   B_frag[(k_frag + 1) % 2][2],
                   B_frag[(k_frag + 1) % 2][3],
                   B_lds_addr + (k_frag + 1) % 16 * 128 * sizeof(float));
            lds128(B_frag[(k_frag + 1) % 2][4],
                   B_frag[(k_frag + 1) % 2][5],
                   B_frag[(k_frag + 1) % 2][6],
                   B_frag[(k_frag + 1) % 2][7],
                   B_lds_addr + ((k_frag + 1) % 16 * 128 + 4) * sizeof(float));
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                C_frag[i][j] += A_frag[k_frag % 2][i] *
                                B_frag[k_frag % 2][j];
            }
        }
    }

    // ---- C write-back (direct STG; simple, not heavily tuned) ----
    const uint32_t m0 = blockIdx.y * 128 + warp_m * 32 + thr_m * 4;
    const uint32_t n0 = blockIdx.x * 128 + warp_n * 32 + thr_n * 8;

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t mi = m0 + i;
            uint32_t nj = n0 + j;
            stg32(C_frag[i][j],
                  C + mi * n + nj,
                  mi < m && nj < n);
        }
    }
}

int main() {
    int m = 5120;
    int n = 4096;
    int k = 4096;
    int n_iter = 10;

    float *h_A, *h_B, *h_C;
    cudaMallocHost(&h_A, m * k * sizeof(float));
    cudaMallocHost(&h_B, k * n * sizeof(float));
    cudaMallocHost(&h_C, m * n * sizeof(float));
    random_init(h_A, m * k);
    random_init(h_B, k * n);

    float *d_A, *d_B, *d_C;
    cudaMalloc(&d_A, m * k * sizeof(float));
    cudaMalloc(&d_B, k * n * sizeof(float));
    cudaMalloc(&d_C, m * n * sizeof(float));

    cudaMemcpy(d_A, h_A, m * k * sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(d_B, h_B, k * n * sizeof(float), cudaMemcpyDefault);

    cudaEvent_t start, end;
    cudaEventCreate(&start);
    cudaEventCreate(&end);

    dim3 grid((n + 127) / 128, (m + 127) / 128);

    sgemm_128x128x16_t4x8_kernel<<<grid, 512>>>(
        d_A, d_B, d_C, m, n, k,
        k * sizeof(float), n * sizeof(float) * 16);

    cudaEventRecord(start);
    for (int i = 0; i < n_iter; ++i) {
        sgemm_128x128x16_t4x8_kernel<<<grid, 512>>>(
            d_A, d_B, d_C, m, n, k,
            k * sizeof(float), n * sizeof(float) * 16);
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);

    float ms;
    cudaEventElapsedTime(&ms, start, end);
    cudaEventDestroy(start);
    cudaEventDestroy(end);

    long workload = n_iter * long(m) * n * k * 2;
    printf("Performance: %fGFLOPS\n",
           (double(workload) / 1e9) / (double(ms) / 1e3));

    cudaMemcpy(h_C, d_C, m * n * sizeof(float), cudaMemcpyDefault);
    bool chk = check(h_A, h_B, h_C, m, n, k);
    printf("Matrix_C check: %s\n", chk ? "OK" : "Failed");

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);
    cudaFreeHost(h_A);
    cudaFreeHost(h_B);
    cudaFreeHost(h_C);
}
