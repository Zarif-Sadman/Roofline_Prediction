================================================================================
PROGRAM: bitpermute-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernels.h
// RELATIVE PATH: bitpermute-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

// Copyright Supranational LLC
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#ifndef __NTT_KERNELS_CU__
#define __NTT_KERNELS_CU__

#define WARP_SZ 32
#define MAX_LG_DOMAIN_SIZE 28

#if MAX_LG_DOMAIN_SIZE <= 32
typedef unsigned int index_t;
#else
typedef size_t index_t;
#endif

#define LG_WINDOW_SIZE ((MAX_LG_DOMAIN_SIZE + 1) / 2)
#define WINDOW_SIZE (1 << LG_WINDOW_SIZE)

//typedef int fr_t;
typedef long fr_t;

template<typename T>
__device__ __forceinline__
T bit_rev(T i, unsigned int nbits)
{
    if (sizeof(i) == 4 || nbits <= 32)
        return __brev(i) >> (8*sizeof(unsigned int) - nbits);
    else
        return __brevll(i) >> (8*sizeof(unsigned long long) - nbits);
}

// Permutes the data in an array such that data[i] = data[bit_reverse(i)]
// and data[bit_reverse(i)] = data[i]
//__launch_bounds__(1024) 
__global__
void bit_rev_permutation(fr_t* d_out, const fr_t *d_in, uint32_t lg_domain_size)
{
    if (gridDim.x == 1 && blockDim.x == (1 << lg_domain_size)) {
        uint32_t idx = threadIdx.x;
        uint32_t rev = bit_rev(idx, lg_domain_size);

        fr_t t = d_in[idx];
        if (d_out == d_in)
            __syncthreads();
        d_out[rev] = t;
    } else {
        index_t idx = threadIdx.x + blockDim.x * (index_t)blockIdx.x;
        index_t rev = bit_rev(idx, lg_domain_size);
        bool copy = d_out != d_in && idx == rev;

        if (idx < rev || copy) {
            fr_t t0 = d_in[idx];
            if (!copy) {
                fr_t t1 = d_in[rev];
                d_out[idx] = t1;
            }
            d_out[rev] = t0;
        }
    }
}

constexpr int BLOCK_SIZE = 192;

template<typename T>
static __device__ __host__ constexpr uint32_t lg2(T n)
{   uint32_t ret=0; while (n>>=1) ret++; return ret;   }

//__launch_bounds__(BLOCK_SIZE, 2) 
__global__
void bit_rev_permutation_z(fr_t* out, const fr_t* in, uint32_t lg_domain_size)
{
    const uint32_t Z_COUNT = 256 / sizeof(fr_t);
    const uint32_t LG_Z_COUNT = lg2(Z_COUNT);

    extern __shared__ fr_t exchange[];
    fr_t (*xchg)[Z_COUNT][Z_COUNT] = reinterpret_cast<decltype(xchg)>(exchange);

    uint32_t gid = threadIdx.x / Z_COUNT;
    uint32_t idx = threadIdx.x % Z_COUNT;
    uint32_t rev = bit_rev(idx, LG_Z_COUNT);

    index_t step = (index_t)1 << (lg_domain_size - LG_Z_COUNT);
    index_t tid = threadIdx.x + blockDim.x * (index_t)blockIdx.x;

    #pragma unroll 1
    do {
        index_t group_idx = tid >> LG_Z_COUNT;
        index_t group_rev = bit_rev(group_idx, lg_domain_size - 2*LG_Z_COUNT);

        if (group_idx > group_rev)
            continue;

        index_t base_idx = group_idx * Z_COUNT + idx;
        index_t base_rev = group_rev * Z_COUNT + idx;

        fr_t regs[Z_COUNT];

        #pragma unroll
        for (uint32_t i = 0; i < Z_COUNT; i++) {
            xchg[gid][i][rev] = (regs[i] = in[i * step + base_idx]);
            if (group_idx != group_rev)
                regs[i] = in[i * step + base_rev];
        }

        (Z_COUNT > WARP_SZ) ? __syncthreads() : __syncwarp();

        #pragma unroll
        for (uint32_t i = 0; i < Z_COUNT; i++)
            out[i * step + base_rev] = xchg[gid][rev][i];

        if (group_idx == group_rev)
            continue;

        (Z_COUNT > WARP_SZ) ? __syncthreads() : __syncwarp();

        #pragma unroll
        for (uint32_t i = 0; i < Z_COUNT; i++)
            xchg[gid][i][rev] = regs[i];

        (Z_COUNT > WARP_SZ) ? __syncthreads() : __syncwarp();

        #pragma unroll
        for (uint32_t i = 0; i < Z_COUNT; i++)
            out[i * step + base_idx] = xchg[gid][rev][i];

    } while (Z_COUNT <= WARP_SZ && (tid += blockDim.x*gridDim.x) < step);
    // without "Z_COUNT <= WARP_SZ" compiler spills 128 bytes to stack :-(
}

#endif /* __NTT_KERNELS_CU__ */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: bitpermute-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// Copyright Supranational LLC
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cuda.h>
#include "kernels.h"
#include "reference.h"

void cuda_check(cudaError_t error, const char *file, int line) {
    if (error != cudaSuccess) {
        printf("[CUDA ERROR] at file %s:%d:\n%s\n", file, line,
               cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
};
#define cudaCheck(err) (cuda_check(err, __FILE__, __LINE__))

static void bit_rev(fr_t* d_out, const fr_t* d_inp, uint32_t lg_domain_size)
{
  size_t domain_size = (size_t)1 << lg_domain_size;
  const uint32_t Z_COUNT = 256 / sizeof(fr_t); // 4: 64, 8: 32
  const uint32_t bsize = Z_COUNT>WARP_SZ ? Z_COUNT : WARP_SZ;

  if (domain_size <= 1024)
    bit_rev_permutation<<<1, domain_size>>>
      (d_out, d_inp, lg_domain_size);

  else if (domain_size < bsize * Z_COUNT)
    bit_rev_permutation<<<domain_size / WARP_SZ, WARP_SZ>>>
      (d_out, d_inp, lg_domain_size);

  else if (Z_COUNT > WARP_SZ || lg_domain_size <= 32)
    bit_rev_permutation_z<<<domain_size / Z_COUNT / bsize, bsize,
      bsize * Z_COUNT * sizeof(fr_t)>>>
        (d_out, d_inp, lg_domain_size);
  else {
    // Those GPUs that can reserve 96KB of shared memory can
    // schedule 2 blocks to each SM...
    int numProcs;
    cudaDeviceGetAttribute(&numProcs, cudaDevAttrMultiProcessorCount, 0);
    bit_rev_permutation_z<<<numProcs*2, BLOCK_SIZE, BLOCK_SIZE * Z_COUNT * sizeof(fr_t)>>>
        (d_out, d_inp, lg_domain_size);
  }
}

void bit_permute(const int lg_domain_size, const int repeat)
{
  assert(lg_domain_size <= MAX_LG_DOMAIN_SIZE);
  size_t domain_size = (size_t)1 << lg_domain_size;
  size_t domain_size_bytes = sizeof(fr_t) *  domain_size;

  printf("Domain size is %zu\n", domain_size);

  fr_t *d_inout;
  cudaCheck(cudaMalloc(&d_inout, domain_size_bytes));
  fr_t *inout = (fr_t*) malloc (domain_size_bytes);
  fr_t *out = (fr_t*) malloc (domain_size_bytes);
  #pragma omp parallel for
  for (size_t i = 0; i < domain_size; i++) {
    out[i] = inout[i] = i;
  }

  // warmup and verify
  cudaCheck(cudaMemcpy(d_inout, inout, domain_size_bytes, cudaMemcpyHostToDevice));
  bit_rev(d_inout, d_inout, lg_domain_size);
  bit_rev_cpu(out, inout, lg_domain_size);
  cudaCheck(cudaMemcpy(inout, d_inout, domain_size_bytes, cudaMemcpyDeviceToHost));
  int error = memcmp(out, inout, domain_size_bytes);
  printf("%s\n", error ? "FAIL" : "PASS");

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    bit_rev(d_inout, d_inout, lg_domain_size);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of the kernel: %f (us)\n\n", (time * 1e-3f) / repeat);

  cudaCheck(cudaFree(d_inout));
  free(inout);
  free(out);
}

int main(int argc, char **argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  bit_permute(10, repeat);
  bit_permute(11, repeat);
  bit_permute(15, repeat);
  bit_permute(27, repeat);
  bit_permute(28, repeat);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: reference.h
// RELATIVE PATH: bitpermute-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

// https://www.geeksforgeeks.org/write-an-efficient-c-program-to-reverse-bits-of-a-number/
template <typename T>
T reverseBits(T num)
{
    unsigned int NO_OF_BITS = sizeof(T) * 8;
    T reverse_num = 0;
    unsigned int i;
    for (i = 0; i < NO_OF_BITS; i++) {
        if ((num & ((T)1 << i)))
            reverse_num |= (T)1 << ((NO_OF_BITS - 1) - i);
    }
    return reverse_num;
}

template <typename T>
T rev(T i, unsigned int nbits)
{
    if (sizeof(T) == 4 || nbits <= 32)
        return reverseBits(i) >> (8*sizeof(unsigned int) - nbits);
    else
        return reverseBits(i) >> (8*sizeof(unsigned long long) - nbits);
}

void bit_rev_cpu(fr_t* out, const fr_t *in, uint32_t lg_domain_size)
{
  uint32_t domain_size = 1 << lg_domain_size;
  #pragma omp parallel for
  for (uint32_t i = 0; i < domain_size; i++) {
    index_t r = rev(i, lg_domain_size);
    // assert(i == rev(r, lg_domain_size));
    if (i < r) {
      out[r] = in[i];
      out[i] = in[r];
    }
  }
}


