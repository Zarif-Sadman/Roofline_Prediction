================================================================================
PROGRAM: merkle-cuda
SOURCE FILES: 9
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/9: bench_merkle_tree.cu
// RELATIVE PATH: merkle-cuda/bench_merkle_tree.cu
////////////////////////////////////////////////////////////////////////////////

#include <random>
#include <chrono>
#include "bench_merkle_tree.hpp"
#include "merkle_tree.hpp"

uint64_t
benchmark_merklize_approach_1(const size_t leaf_count,
                              const size_t wg_size)
{
  const size_t leaves_size = sizeof(ulong) * leaf_count * DIGEST_SIZE;
  const size_t mds_size = sizeof(ulong4) * STATE_WIDTH * 3;
  const size_t ark_size = sizeof(ulong4) * NUM_ROUNDS * 3;

  ulong* leaves_h;
  cudaMallocHost((void**)&leaves_h, leaves_size);

  ulong* leaves_d;
  cudaMalloc((void**)&leaves_d, leaves_size);

  ulong* intermediates_d;
  cudaMalloc((void**)&intermediates_d, leaves_size);

  ulong4* mds_h;
  cudaMallocHost((void**)&mds_h, mds_size);

  ulong4* mds_d;
  cudaMalloc((void**)&mds_d, mds_size);

  ulong4* ark1_h;
  cudaMallocHost((void**)&ark1_h, ark_size);

  ulong4* ark1_d;
  cudaMalloc((void**)&ark1_d, ark_size);

  ulong4* ark2_h;
  cudaMallocHost((void**)&ark2_h, ark_size);

  ulong4* ark2_d;
  cudaMalloc((void**)&ark2_d, ark_size);

  {
    std::mt19937 gen(19937);
    std::uniform_int_distribution<uint64_t> dis(1ul, MOD);

    for (uint64_t i = 0; i < leaf_count * DIGEST_SIZE; i++) {
      *(leaves_h + i) = static_cast<ulong>(dis(gen));
    }
  }

  prepare_mds(mds_h);
  prepare_ark1(ark1_h);
  prepare_ark2(ark2_h);

  cudaMemcpy(leaves_d, leaves_h, leaves_size, cudaMemcpyHostToDevice);
  cudaMemcpy(mds_d, mds_h, mds_size, cudaMemcpyHostToDevice);
  cudaMemcpy(ark1_d, ark1_h, ark_size, cudaMemcpyHostToDevice);
  cudaMemcpy(ark2_d, ark2_h, ark_size, cudaMemcpyHostToDevice);

  // this itself does host synchronization
  auto start_time = std::chrono::high_resolution_clock::now();
  merklize_approach_1(
    leaves_d, intermediates_d, leaf_count, wg_size, mds_d, ark1_d, ark2_d);
  auto end_time = std::chrono::high_resolution_clock::now();
  uint64_t ts = std::chrono::duration_cast<std::chrono::nanoseconds>(
                end_time - start_time).count();

#ifdef DEBUG
  ulong *intermediates_h = (ulong*) malloc (leaves_size);
  cudaMemcpy(intermediates_h, intermediates_d, leaves_size, cudaMemcpyDeviceToHost);
  for (int i = 0; i < leaf_count * DIGEST_SIZE; i++) {
    printf("%d %lu\n", i, intermediates_h[i]);
  }
  free(intermediates_h);
#endif

  cudaFreeHost(leaves_h);
  cudaFreeHost(mds_h);
  cudaFreeHost(ark1_h);
  cudaFreeHost(ark2_h);

  cudaFree(leaves_d);
  cudaFree(intermediates_d);
  cudaFree(mds_d);
  cudaFree(ark1_d);
  cudaFree(ark2_d);

  return ts;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/9: bench_merkle_tree.hpp
// RELATIVE PATH: merkle-cuda/bench_merkle_tree.hpp
////////////////////////////////////////////////////////////////////////////////

#pragma once
#include <cuda.h>

// Returns elapased time of the function in nanosecond
uint64_t
benchmark_merklize_approach_1(const size_t leaf_count,
                              const size_t wg_size);



////////////////////////////////////////////////////////////////////////////////
// FILE 3/9: ff_p.cu
// RELATIVE PATH: merkle-cuda/ff_p.cu
////////////////////////////////////////////////////////////////////////////////

#include "ff_p.hpp"
#include <climits>

__device__
uint64_t
ff_p_add(uint64_t a, uint64_t b)
{
  if (b >= MOD) {
    b -= MOD;
  }

  uint64_t res_0 = a + b;
  bool over_0 = a > UINT64_MAX - b;

  uint32_t zero = 0;
  uint64_t tmp_0 = (uint64_t)(zero - (uint32_t)(over_0 ? 1 : 0));

  uint64_t res_1 = res_0 + tmp_0;
  bool over_1 = res_0 > UINT64_MAX - tmp_0;

  uint64_t tmp_1 = (uint64_t)(zero - (uint32_t)(over_1 ? 1 : 0));
  uint64_t res = res_1 + tmp_1;

  return res;
}

__device__
uint64_t
ff_p_sub(uint64_t a, uint64_t b)
{
  if (b >= MOD) {
    b -= MOD;
  }

  uint64_t res_0 = a - b;
  bool under_0 = a < b;

  uint32_t zero = 0;
  uint64_t tmp_0 = (uint64_t)(zero - (uint32_t)(under_0 ? 1 : 0));

  uint64_t res_1 = res_0 - tmp_0;
  bool under_1 = res_0 < tmp_0;

  uint64_t tmp_1 = (uint64_t)(zero - (uint32_t)(under_1 ? 1 : 0));
  uint64_t res = res_1 + tmp_1;

  return res;
}

__device__
uint64_t
ff_p_mult(uint64_t a, uint64_t b)
{
  if (b >= MOD) {
    b -= MOD;
  }

  uint64_t ab = a * b;
  uint64_t cd = __umul64hi(a, b);
  uint64_t c = cd & 0x00000000ffffffff;
  uint64_t d = cd >> 32;

  uint64_t res_0 = ab - d;
  bool under_0 = ab < d;

  uint32_t zero = 0;
  uint64_t tmp_0 = (uint64_t)(zero - (uint32_t)(under_0 ? 1 : 0));
  res_0 -= tmp_0;

  uint64_t tmp_1 = (c << 32) - c;

  uint64_t res_1 = res_0 + tmp_1;
  bool over_0 = res_0 > UINT64_MAX - tmp_1;

  uint64_t tmp_2 = (uint64_t)(zero - (uint32_t)(over_0 ? 1 : 0));
  uint64_t res = res_1 + tmp_2;

  return res;
}

__device__
uint64_t
ff_p_pow(uint64_t a, const uint64_t b)
{
  if (b == 0) {
    return 1;
  }

  if (b == 1) {
    return a;
  }

  if (a == 0) {
    return 0;
  }

  uint64_t r = b & 0b1 ? a : 1;
  for (uint8_t i = 1; i < 64 - __clzll(b); i++) {
    a = ff_p_mult(a, a);
    if ((b >> i) & 0b1) {
      r = ff_p_mult(r, a);
    }
  }
  return r;
}

__device__
uint64_t
ff_p_inv(uint64_t a)
{
  if (a >= MOD) {
    a -= MOD;
  }

  if (a == 0) {
    // ** no multiplicative inverse of additive identity **
    //
    // I'm not throwing an exception from here, because
    // this function is supposed to be invoked from
    // kernel body, where exception throwing is not (yet) allowed !
    return 0;
  }

  const uint64_t exp = MOD - 2;
  return ff_p_pow(a, exp);
}

__device__
uint64_t
ff_p_div(uint64_t a, uint64_t b)
{
  if (b == 0) {
    // ** no multiplicative inverse of additive identity **
    //
    // I'm not throwing an exception from here, because
    // this function is supposed to be invoked from
    // kernel body, where exception throwing is not (yet) allowed !
    return 0;
  }

  if (a == 0) {
    return 0;
  }

  uint64_t b_inv = ff_p_inv(b);
  return ff_p_mult(a, b_inv);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/9: ff_p.hpp
// RELATIVE PATH: merkle-cuda/ff_p.hpp
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <cuda.h>

typedef unsigned long ulong;

// ulong4 is defined in vector_types.h included in NVHPC SDK

// Prime modulas of selected field, F_p,
// where p = 2 ** 64 - 2 ** 32 + 1
inline constexpr uint64_t MOD =
  ((((uint64_t)1 << 63) - ((uint64_t)1 << 31)) << 1) + 1;

// modular addition of two prime field elements
//
// note: operands doesn't necessarily need to ∈ F_p
// but second operand will be made `b % MOD`
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_add(uint64_t a, uint64_t b);

// modular subtraction of two prime field elements
//
// note: operands doesn't necessarily need to ∈ F_p
// but second operand will be made `b % MOD`
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_sub(uint64_t a, uint64_t b);

// modular mulitiplication of two prime field elements
//
// note: operands doesn't necessarily need to ∈ F_p
// but second operand will be made `b % MOD`
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_mult(uint64_t a, uint64_t b);

// modular exponentiation of prime field element by unsigned integer
//
// note: operands doesn't necessarily need to ∈ F_p
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_pow(uint64_t a, const uint64_t b);

// finds multiplicative inverse of field element, given that it's
// not additive identity
//
// note: if operand is not ∈ F_p, it's made so by performing
// modulo operation
//
// this function uses the fact a ** -1 = 1 / a = a ** (p - 2) ( mod p )
// where p = prime field modulas
//
// it raises operand to (p - 2)-th power, which is multiplicative
// inverse of operand
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_inv(uint64_t a);

// modular division of one prime field element by another one
//
// note: operands doesn't necessarily need to ∈ F_p
//
// it computes a * (b ** -1), uses already defined multiplicative
// inverse finder function
//
// return value may ∉ F_p, it's function invoker's
// responsibility to perform ret % MOD
__device__ uint64_t
ff_p_div(uint64_t a, uint64_t b);



////////////////////////////////////////////////////////////////////////////////
// FILE 5/9: main.cu
// RELATIVE PATH: merkle-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <iomanip>
#include "bench_merkle_tree.hpp"

#ifdef DEBUG
const size_t BENCH_ROUND = 1;
#else
const size_t BENCH_ROUND = 4;
#endif

int main(int argc, char** argv)
{
  std::cout << "\nMerklize ( approach 1 ) using Rescue Prime on F(2**64 - "
               "2**32 + 1) elements\n\n";

  std::cout << std::setw(11) << "leaves"
            << "\t\t" << std::setw(15) << "total" << std::endl;

#ifdef DEBUG
  for (uint dim = 256; dim <= 256; dim <<= 1) {
#else
  for (uint dim = (1ul << 20); dim <= (1ul << 24); dim <<= 1) {
#endif
    double tm = 0;
    for (size_t i = 0; i < BENCH_ROUND; i++) {
      tm +=
        static_cast<double>(benchmark_merklize_approach_1(dim, 1ul << 5));
    }
    tm /= static_cast<double>(BENCH_ROUND);

    // time in nanoseconds
    std::cout << std::setw(11) << std::right << dim << "\t\t" << std::setw(15)
              << std::right << tm * 1e-6 << " ms" << std::endl;
  }

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/9: merkle_tree.cu
// RELATIVE PATH: merkle-cuda/merkle_tree.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include "merkle_tree.hpp"

__global__ void MerklizeRescuePrimeApproach1Phase0 (
  const size_t output_offset,
  const ulong* __restrict__ leaves,
        ulong* __restrict__ intermediates,
  const ulong4* __restrict__ mds,
  const ulong4* __restrict__ ark1,
  const ulong4* __restrict__ ark2)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  merge(leaves + idx * (DIGEST_SIZE >> 1),
        intermediates + (output_offset + idx) * DIGEST_SIZE,
        mds,
        ark1,
        ark2);
}

__global__ void MerklizeRescuePrimeApproach1Phase1(
  const size_t offset,
        ulong* __restrict__ intermediates,
  const ulong4* __restrict__ mds,
  const ulong4* __restrict__ ark1,
  const ulong4* __restrict__ ark2)
{
  const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  merge(intermediates + (offset << 1) * DIGEST_SIZE +
          idx * (DIGEST_SIZE >> 1),
        intermediates + (offset + idx) * DIGEST_SIZE,
        mds,
        ark1,
        ark2);
}
  
void merklize_approach_1(
  const ulong* leaves,
  ulong* const intermediates,
  const size_t leaf_count,
  const size_t wg_size,
  const ulong4* mds,
  const ulong4* ark1,
  const ulong4* ark2)
{
  // ensure only working with powers of 2 -many leaves
  assert((leaf_count & (leaf_count - 1)) == 0);
  // checking that requested work group size for first
  // phase of kernel dispatch is valid
  //
  // for next rounds of kernel dispatches, work group
  // size will be adapted when required !
  assert(wg_size <= (leaf_count >> 1));

  const size_t output_offset = leaf_count >> 1;

  dim3 grid0 (output_offset / wg_size);
  dim3 block0 (wg_size);

  // this is first phase of kernel dispatch, where I compute
  // ( in parallel ) all intermediate nodes just above leaves of tree
  MerklizeRescuePrimeApproach1Phase0 <<<grid0, block0>>> (
    output_offset, leaves, intermediates, mds, ark1, ark2);

  // for computing all remaining intermediate nodes, we'll need to
  // dispatch `rounds` -many kernels, where each round is data dependent
  // on just previous one
  const size_t rounds =
    static_cast<size_t>(log2(static_cast<double>(leaf_count >> 1)));

  for (size_t r = 0; r < rounds; r++) {
    const size_t offset = leaf_count >> (r + 2);
    int block_size = offset < wg_size ? offset : wg_size;
    dim3 grid1 (offset / block_size);
    dim3 block1 (block_size);

    cudaDeviceSynchronize();

    MerklizeRescuePrimeApproach1Phase1 <<<grid1, block1>>> (
        offset, intermediates, mds, ark1, ark2);
  }

  cudaDeviceSynchronize();
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/9: merkle_tree.hpp
// RELATIVE PATH: merkle-cuda/merkle_tree.hpp
////////////////////////////////////////////////////////////////////////////////

#pragma once
#include <cassert>
#include "rescue_prime.hpp"

// Given N -many leaves of Binary Merkle Tree computes all (N - 1) -many
// intermediate nodes by using Rescue Prime `merge` function, which
// merges two Rescue Prime digests into single of width 256 -bit
//
// N needs to be power of two
//
// Returns sum of all kernel execution times with nanosecond
// level granularity
//
// Have taken major motivation from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/c48b8555e07eb9557a20383cc9f3a4aeec834317/rescue_prime.c#L153-L164
// where I wrote similar routine using OpenCL
void
merklize_approach_1(const ulong* leaves,
                    ulong* const intermediates,
                    const size_t leaf_count,
                    const size_t wg_size,
                    const ulong4* mds,
                    const ulong4* ark1,
                    const ulong4* ark2);




////////////////////////////////////////////////////////////////////////////////
// FILE 8/9: rescue_prime.cu
// RELATIVE PATH: merkle-cuda/rescue_prime.cu
////////////////////////////////////////////////////////////////////////////////

#include "rescue_prime.hpp"

inline __device__ ulong4 mul_hi (const ulong4 &a, const ulong4 &b)
{
  return { __umul64hi(a.x , b.x), __umul64hi(a.y , b.y), 
           __umul64hi(a.z , b.z), __umul64hi(a.w , b.w) };
}

inline __device__ ulong4 operator*(const ulong4 &a, const ulong4 &b)
{
  return {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
}

inline __device__ ulong4 operator+(const ulong4 &a, const ulong4 &b)
{
  return {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
}

inline __device__ ulong4 operator-(const ulong4 &a, const ulong4 &b)
{
  return {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
}

inline __device__ ulong4 operator-(const ulong &a, const ulong4 &b)
{
  return {a - b.x, a - b.y, a - b.z, a - b.w};
}

inline __device__ ulong4 operator&(const ulong4 &a, const ulong b)
{
  return {a.x & b, a.y & b, a.z & b, a.w & b};
}

inline __device__ ulong4 operator>>(const ulong4 &a, const int b)
{
  return {a.x >> b, a.y >> b, a.z >> b, a.w >> b};
}

inline __device__ ulong4 operator<<(const ulong4 &a, const int b)
{
  return {a.x << b, a.y << b, a.z << b, a.w << b};
}

inline __device__ ulong4 operator<(const ulong4 &a, const ulong4 &b)
{
  return {(a.x < b.x) ? ULONG_MAX : 0, 
          (a.y < b.y) ? ULONG_MAX : 0,
          (a.z < b.z) ? ULONG_MAX : 0,
          (a.w < b.w) ? ULONG_MAX : 0};
}

inline __device__ ulong4 operator>(const ulong4 &a, const ulong4 &b)
{
  return {(a.x > b.x) ? ULONG_MAX : 0, 
          (a.y > b.y) ? ULONG_MAX : 0,
          (a.z > b.z) ? ULONG_MAX : 0,
          (a.w > b.w) ? ULONG_MAX : 0};
}

inline __device__ ulong4 operator>=(const ulong4 &a, const ulong4 &b)
{
  return {(a.x >= b.x) ? ULONG_MAX : 0, 
          (a.y >= b.y) ? ULONG_MAX : 0,
          (a.z >= b.z) ? ULONG_MAX : 0,
          (a.w >= b.w) ? ULONG_MAX : 0};
}

__device__
ulong4
ff_p_vec_mul_(ulong4 a, ulong4 b)
{
  ulong4 ab = a * b;
  ulong4 cd = mul_hi(a, b);
  ulong4 c = cd & MAX_UINT;
  ulong4 d = cd >> 32;

  ulong4 tmp_0 = ab - d;

  ulong4 und_0 = ab < d; // check if underflowed
  ulong4 tmp_2 = und_0 & MAX_UINT;

  ulong4 tmp_3 = tmp_0 - tmp_2;

  ulong4 tmp_4 = (c << 32) - c;

  ulong4 tmp_5 = tmp_3 + tmp_4;
  ulong4 ovr_0 = tmp_3 > (std::numeric_limits<uint64_t>::max() - tmp_4);
  ulong4 tmp_7 = ovr_0 & MAX_UINT;

  return tmp_5 + tmp_7;
}

__device__
void
ff_p_vec_mul(const ulong4* a,
             const ulong4* b,
             ulong4* const c)
{
  *(c + 0) = ff_p_vec_mul_(*(a + 0), *(b + 0));
  *(c + 1) = ff_p_vec_mul_(*(a + 1), *(b + 1));
  *(c + 2) = ff_p_vec_mul_(*(a + 2), *(b + 2));
}

__device__
ulong4
ff_p_vec_add_(const ulong4 &a, const ulong4 &b)
{
  // Following four lines are equivalent of writing
  // b % FIELD_MOD, which converts all lanes of `b` vector
  // into canonical representation
  const ulong4 mod_vec = make_ulong4(MOD, MOD, MOD, MOD);
  ulong4 over_0 = b >= mod_vec;
  ulong4 tmp_0 = (over_0 >> 63) * mod_vec;
  ulong4 b_ok = b - tmp_0;

  ulong4 tmp_1 = a + b_ok;
  ulong4 over_1 = a > (std::numeric_limits<uint64_t>::max() - b_ok);
  ulong4 tmp_2 = over_1 & MAX_UINT;

  ulong4 tmp_3 = tmp_1 + tmp_2;
  ulong4 over_2 = tmp_1 > (std::numeric_limits<uint64_t>::max() - tmp_2);
  ulong4 tmp_4 = over_2 & MAX_UINT;

  return tmp_3 + tmp_4;
}

__device__
void
ff_p_vec_add(const ulong4* a,
             const ulong4* b,
             ulong4* const c)
{
  *(c + 0) = ff_p_vec_add_(*(a + 0), *(b + 0));
  *(c + 1) = ff_p_vec_add_(*(a + 1), *(b + 1));
  *(c + 2) = ff_p_vec_add_(*(a + 2), *(b + 2));
}

__device__
void
apply_sbox(const ulong4* state_in, ulong4* const state_out)
{
  ulong4 state_in_2[3] = {};
  ff_p_vec_mul(state_in, state_in, state_in_2);

  ulong4 state_in_4[3] = {};
  ff_p_vec_mul(state_in_2, state_in_2, state_in_4);

  ulong4 state_in_6[3] = {};
  ff_p_vec_mul(state_in_2, state_in_4, state_in_6);

  ff_p_vec_mul(state_in, state_in_6, state_out);
}

__device__
void
apply_constants(const ulong4* state_in,
                const ulong4* cnst,
                ulong4* const state_out)
{
  ff_p_vec_add(state_in, cnst, state_out);
}

__device__
ulong
accumulate_vec4(ulong4 a)
{
  uint64_t v0 = ff_p_add(a.x, a.y);
  uint64_t v1 = ff_p_add(a.z, a.w);

  return static_cast<ulong>(ff_p_add(v0, v1));
}

__device__
ulong
accumulate_state(const ulong4* state)
{
  ulong v0 = accumulate_vec4(*(state + 0));
  ulong v1 = accumulate_vec4(*(state + 1));
  ulong v2 = accumulate_vec4(*(state + 2));

  return static_cast<ulong>(ff_p_add(v2, ff_p_add(v0, v1)));
}

__device__
void
apply_mds(const ulong4* state_in,
          const ulong4* mds,
          ulong4* const state_out)
{
  ulong4 scratch[3] = {};

  ff_p_vec_mul(state_in, mds + 0, scratch);
  ulong v0 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 3, scratch);
  ulong v1 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 6, scratch);
  ulong v2 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 9, scratch);
  ulong v3 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 12, scratch);
  ulong v4 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 15, scratch);
  ulong v5 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 18, scratch);
  ulong v6 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 21, scratch);
  ulong v7 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 24, scratch);
  ulong v8 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 27, scratch);
  ulong v9 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 30, scratch);
  ulong v10 = accumulate_state(scratch);

  ff_p_vec_mul(state_in, mds + 33, scratch);
  ulong v11 = accumulate_state(scratch);

  *(state_out + 0) = make_ulong4(v0, v1, v2, v3);
  *(state_out + 1) = make_ulong4(v4, v5, v6, v7);
  *(state_out + 2) = make_ulong4(v8, v9, v10, v11);
}

__device__
void
exp_acc(const ulong m,
        const ulong4* base,
        const ulong4* tail,
        ulong4* const out)
{
  ulong4 scratch[3] = {};

  *(out + 0) = *(base + 0);
  *(out + 1) = *(base + 1);
  *(out + 2) = *(base + 2);

  for (ulong i = 0; i < m; i++) {
    ff_p_vec_mul(out, out, scratch);

    *(out + 0) = *(scratch + 0);
    *(out + 1) = *(scratch + 1);
    *(out + 2) = *(scratch + 2);
  }

  ff_p_vec_mul(out, tail, scratch);

  *(out + 0) = *(scratch + 0);
  *(out + 1) = *(scratch + 1);
  *(out + 2) = *(scratch + 2);
}

__device__
void
apply_inv_sbox(const ulong4* state_in, ulong4* const state_out)
{
  ulong4 t1[3] = {};
  ff_p_vec_mul(state_in, state_in, t1);

  ulong4 t2[3] = {};
  ff_p_vec_mul(t1, t1, t2);

  ulong4 t3[3] = {};
  exp_acc(3, t2, t2, t3);

  ulong4 t4[3] = {};
  exp_acc(6, t3, t3, t4);

  ulong4 t5[3] = {};
  exp_acc(12, t4, t4, t5);

  ulong4 t6[3] = {};
  exp_acc(6, t5, t3, t6);

  ulong4 t7[3] = {};
  exp_acc(31, t6, t6, t7);

  ulong4 a[3] = {};
  ulong4 b[3] = {};
  ulong4 scratch[3] = {};

  ff_p_vec_mul(t7, t7, scratch);
  ff_p_vec_mul(t6, scratch, a);
  ff_p_vec_mul(a, a, scratch);
  ff_p_vec_mul(scratch, scratch, a);

  ff_p_vec_mul(t1, t2, scratch);
  ff_p_vec_mul(scratch, state_in, b);

  ff_p_vec_mul(a, b, state_out);
}

__device__
void
apply_permutation_round(const ulong4* state_in,
                        const ulong4* mds,
                        const ulong4* ark1,
                        const ulong4* ark2,
                        ulong4* const state_out)
{
  ulong4 scratch_0[3] = {};
  ulong4 scratch_1[3] = {};
  ulong4 scratch_2[3] = {};

  apply_sbox(state_in, scratch_0);
  apply_mds(scratch_0, mds, scratch_1);
  apply_constants(scratch_1, ark1, scratch_2);

  apply_inv_sbox(scratch_2, scratch_0);
  apply_mds(scratch_0, mds, scratch_1);
  apply_constants(scratch_1, ark2, state_out);
}

__device__
void
apply_rescue_permutation(const ulong4* state_in,
                         const ulong4* mds,
                         const ulong4* ark1,
                         const ulong4* ark2,
                         ulong4* const state_out)
{
  ulong4 scratch_0[3] = {};
  ulong4 scratch_1[3] = {};
  ulong4 scratch_2[3] = {};

  apply_permutation_round(state_in, mds, ark1 + 0, ark2 + 0, scratch_0);
  apply_permutation_round(scratch_0, mds, ark1 + 3, ark2 + 3, scratch_1);
  apply_permutation_round(scratch_1, mds, ark1 + 6, ark2 + 6, scratch_2);
  apply_permutation_round(scratch_2, mds, ark1 + 9, ark2 + 9, scratch_0);
  apply_permutation_round(scratch_0, mds, ark1 + 12, ark2 + 12, scratch_1);
  apply_permutation_round(scratch_1, mds, ark1 + 15, ark2 + 15, scratch_2);
  apply_permutation_round(scratch_2, mds, ark1 + 18, ark2 + 18, state_out);
}

__device__
void
hash_elements(const ulong* input_elements,
              const ulong count,
              ulong* const hash,
              const ulong4* mds,
              const ulong4* ark1,
              const ulong4* ark2)
{
  ulong4 state[3] = { make_ulong4(0, 0, 0, 0),
                      make_ulong4(0, 0, 0, 0),
                      make_ulong4(0, 0, 0, count % MOD) };
  ulong4 scratch[3] = {};

  ulong i = 0;
  for (ulong j = 0; j < count; j++) {
    switch (i) {
      case 0:
        state[0].x = ff_p_add(state[0].x, *(input_elements + j));
        break;
      case 1:
        state[0].y = ff_p_add(state[0].y, *(input_elements + j));
        break;
      case 2:
        state[0].z = ff_p_add(state[0].z, *(input_elements + j));
        break;
      case 3:
        state[0].w = ff_p_add(state[0].w, *(input_elements + j));
        break;
      case 4:
        state[1].x = ff_p_add(state[1].x, *(input_elements + j));
        break;
      case 5:
        state[1].y = ff_p_add(state[1].y, *(input_elements + j));
        break;
      case 6:
        state[1].z = ff_p_add(state[1].z, *(input_elements + j));
        break;
      case 7:
        state[1].w = ff_p_add(state[1].w, *(input_elements + j));
        break;
    }

    if ((++i) % RATE_WIDTH == 0) {
      apply_rescue_permutation(state, mds, ark1, ark2, scratch);
      i = 0;

      *(state + 0) = *(scratch + 0);
      *(state + 1) = *(scratch + 1);
      *(state + 2) = *(scratch + 2);
    }
  }

  if (i > 0) {
    apply_rescue_permutation(state, mds, ark1, ark2, scratch);

    *(state + 0) = *(scratch + 0);
    *(state + 1) = *(scratch + 1);
    *(state + 2) = *(scratch + 2);
  }

  *(hash + 0) = state[0].x;
  *(hash + 1) = state[0].y;
  *(hash + 2) = state[0].z;
  *(hash + 3) = state[0].w;
}

__device__
void
merge(const ulong* input_hashes,
      ulong* const merged_hash,
      const ulong4* mds,
      const ulong4* ark1,
      const ulong4* ark2)
{
  ulong4 state[3] = { make_ulong4(*(input_hashes + 0),
                                  *(input_hashes + 1),
                                  *(input_hashes + 2),
                                  *(input_hashes + 3)),
                      make_ulong4(*(input_hashes + 4),
                                  *(input_hashes + 5),
                                  *(input_hashes + 6),
                                  *(input_hashes + 7)),
                      make_ulong4(0, 0, 0, RATE_WIDTH) };
  ulong4 scratch[3] = {};

  apply_rescue_permutation(state, mds, ark1, ark2, scratch);

  *(merged_hash + 0) = scratch[0].x;
  *(merged_hash + 1) = scratch[0].y;
  *(merged_hash + 2) = scratch[0].z;
  *(merged_hash + 3) = scratch[0].w;
}

void
prepare_mds(ulong4* const mds)
{
  for (size_t i = 0; i < STATE_WIDTH * 3; i++) {
    *(mds + i) = make_ulong4(
      MDS[i * 4 + 0], MDS[i * 4 + 1], MDS[i * 4 + 2], MDS[i * 4 + 3]);
  }
}

void
prepare_ark1(ulong4* const ark1)
{
  for (size_t i = 0; i < NUM_ROUNDS * 3; i++) {
    *(ark1 + i) = make_ulong4(
      ARK1[i * 4 + 0], ARK1[i * 4 + 1], ARK1[i * 4 + 2], ARK1[i * 4 + 3]);
  }
}

void
prepare_ark2(ulong4* const ark2)
{
  for (size_t i = 0; i < NUM_ROUNDS * 3; i++) {
    *(ark2 + i) = make_ulong4(
      ARK2[i * 4 + 0], ARK2[i * 4 + 1], ARK2[i * 4 + 2], ARK2[i * 4 + 3]);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/9: rescue_prime.hpp
// RELATIVE PATH: merkle-cuda/rescue_prime.hpp
////////////////////////////////////////////////////////////////////////////////

#pragma once
#include <limits>
#include "ff_p.hpp"

inline constexpr uint64_t STATE_WIDTH = 12;
inline constexpr uint64_t RATE_WIDTH = 8;
inline constexpr uint64_t DIGEST_SIZE = 4;
inline constexpr uint64_t NUM_ROUNDS = 7;
inline constexpr uint64_t MAX_UINT = 0xFFFFFFFFULL;

/*
  Note : Actually I wanted to use `marray` instead of `vec`, but seems that
  `mul_hi` is not yet able to take `marray` as input in SYCL/ DPCPP

  I will come and take a look later !
*/

// Performs element wise modular multiplication on two operand vectors
//
// Returned vector may not have all elements in canonical representation
// so consider running `res % MOD` before consumption !
//
// Takes quite some motivation from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L9-L36
__device__ ulong4
ff_p_vec_mul_(ulong4 a, ulong4 b);

__device__ void
ff_p_vec_mul(const ulong4* a,
             const ulong4* b,
             ulong4* const c);

// Performs element wise modular addition ( on aforementioned 64-bit prime field
// ) on two supplied operands
//
// Before consumption consider performing `res % MOD` so that all
// lanes are in canonical form
//
// Collects quite some motivation from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L38-L66
__device__ ulong4
ff_p_vec_add_(const ulong4 &a, const ulong4 &b);

__device__ void
ff_p_vec_add(const ulong4* a,
             const ulong4* b,
             ulong4* const c);

// Updates each element of rescue prime hash state ( total 12 lane wide = 3 x 4
// -lane vectors ) by exponentiating to their 7-th power
//
// Note this implementation doesn't use modular exponentiation routine, instead
// it uses multiple multiplications ( actually squaring )
//
// Collects huge motivation from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L68-L88
__device__ void
apply_sbox(const ulong4* state_in, ulong4* const state_out);

// Applies rescue round key constants on hash state
//
// actually simple vectorized modular addition --- that's all this routine does
//
// inline it ?
//
// Taken from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L97-L106
__device__ void
apply_constants(const ulong4* state_in,
                const ulong4* cnst,
                ulong4* const state_out);

// Reduces four prime field element vector into single accumulated prime
// field element, by performing modular addition
//
// Adapted from here
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L143-L166
__device__ ulong
accumulate_vec4(ulong4 a);

// Accumulates state of rescue prime hash into single prime field element
//
// Takes some inspiration from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L168-L199
__device__ ulong
accumulate_state(const ulong4* state);

// Performs matrix vector multiplication; updates state of rescue prime
// hash by applying MDS matrix
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L201-L231
__device__ void
apply_mds(const ulong4* state_in,
          const ulong4* mds,
          ulong4* const state_out);

// Instead of exponentiating hash state by some large number, this function
// helps in computing exponentiation by performing multiple modular
// multiplications
//
// This is invoked from following `apply_inv_sbox` function ( multiple times )
// See
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L242-L258
// for source of inspiration
__device__ void
exp_acc(const ulong m,
        const ulong4* base,
        const ulong4* tail,
        ulong4* const out);

// Applies inverse sbox on rescue prime hash state --- this function
// actually exponentiates rescue prime hash state by [large
// number](https://github.com/itzmeanjan/ff-gpu/blob/a1d99fd84c221f90eafd050df57315b77cb425d7/include/test_rescue_prime.hpp#L7),
// but as an optimization step, instead of performing all these expensive
// modular exponentiations, 72 multiplications are performed
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L260-L287
__device__ void
apply_inv_sbox(const ulong4* state_in, ulong4* const state_out);

// Apply a round of rescue permutation, which mixes/ consumes input into hash
// state
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L296-L313
__device__ void
apply_permutation_round(const ulong4* state_in,
                        const ulong4* mds,
                        const ulong4* ark1,
                        const ulong4* ark2,
                        ulong4* const state_out);

// Applies all rounds ( = 7 ) of rescue permutation, updating hash state
//
// Once RATE_WIDTH -many field elements are consumed from input stream
// permutation is applied on hash state for mixing them well into state
//
// After all input is consumed, if there're some input which were
// not mixed well ( i.e. some input were read after last rescue
// permutation call ) this function will be required to be invoked again
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L315-L332
__device__ void
apply_rescue_permutation(const ulong4* state_in,
                         const ulong4* mds,
                         const ulong4* ark1,
                         const ulong4* ark2,
                         ulong4* const state_out);

// Computes rescue prime hash of input prime field elements, by consuming
// all input elements into 12 elements wide hash state
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/614500dd1f271e4f8badf1305c8077e2532eb510/kernel.cl#L345-L422
__device__ void
hash_elements(const ulong* input_elements,
              const ulong count,
              ulong* const hash,
              const ulong4* mds,
              const ulong4* ark1,
              const ulong4* ark2);


// Merges two rescue prime digests into single digest of width 256 -bit
//
// `input_hashes` parameter should be pointer to memory location, where 8
// consequtive prime field elements can be found, 8 because two rescue prime
// hashes contiguously stored
//
// `merged_hash` parameter should be pointing to 256-bit wide memory allocation
// where four field elements to be written
//
// Adapted from
// https://github.com/itzmeanjan/vectorized-rescue-prime/blob/77e371ef2fb11ba7d7369005a60a0888393729f0/kernel.cl#L424-L474
__device__ void
merge(const ulong* input_hashes,
      ulong* const merged_hash,
      const ulong4* mds,
      const ulong4* ark1,
      const ulong4* ark2);

// Stores MDS matrix in kernel expected form i.e. each row of matrix inside
// vector with 16 lanes
void
prepare_mds(ulong4* const mds);

// Stores round key constants matrix in kernel expected form i.e. each row of
// matrix inside vector with 16 lanes
void
prepare_ark1(ulong4* const ark1);

// Stores round key constants matrix in kernel expected form i.e. each row of
// matrix inside vector with 16 lanes
void
prepare_ark2(ulong4* const ark2);

inline constexpr ulong MDS[144] = {
  2108866337646019936ull,  11223275256334781131ull, 2318414738826783588ull,
  11240468238955543594ull, 8007389560317667115ull,  11080831380224887131ull,
  3922954383102346493ull,  17194066286743901609ull, 152620255842323114ull,
  7203302445933022224ull,  17781531460838764471ull, 2306881200ull,

  3368836954250922620ull,  5531382716338105518ull,  7747104620279034727ull,
  14164487169476525880ull, 4653455932372793639ul,   5504123103633670518ull,
  3376629427948045767ull,  1687083899297674997ull,  8324288417826065247ull,
  17651364087632826504ull, 15568475755679636039ull, 4656488262337620150ull,

  2560535215714666606ull,  10793518538122219186ull, 408467828146985886ull,
  13894393744319723897ull, 17856013635663093677ull, 14510101432365346218ull,
  12175743201430386993ull, 12012700097100374591ull, 976880602086740182ull,
  3187015135043748111ull,  4630899319883688283ull,  17674195666610532297ull,

  10940635879119829731ull, 9126204055164541072ull,  13441880452578323624ull,
  13828699194559433302ull, 6245685172712904082ull,  3117562785727957263ull,
  17389107632996288753ull, 3643151412418457029ull,  10484080975961167028ull,
  4066673631745731889ull,  8847974898748751041ull,  9548808324754121113ull,

  15656099696515372126ull, 309741777966979967ull,   16075523529922094036ull,
  5384192144218250710ull,  15171244241641106028ull, 6660319859038124593ull,
  6595450094003204814ull,  15330207556174961057ull, 2687301105226976975ull,
  15907414358067140389ull, 2767130804164179683ull,  8135839249549115549ull,

  14687393836444508153ull, 8122848807512458890ull,  16998154830503301252ull,
  2904046703764323264ull,  11170142989407566484ull, 5448553946207765015ull,
  9766047029091333225ull,  3852354853341479440ull,  14577128274897891003ull,
  11994931371916133447ull, 8299269445020599466ull,  2859592328380146288ull,

  4920761474064525703ull,  13379538658122003618ull, 3169184545474588182ull,
  15753261541491539618ull, 622292315133191494ull,   14052907820095169428ull,
  5159844729950547044ull,  17439978194716087321ull, 9945483003842285313ull,
  13647273880020281344ull, 14750994260825376ull,    12575187259316461486ull,

  3371852905554824605ull,  8886257005679683950ull,  15677115160380392279ull,
  13242906482047961505ull, 12149996307978507817ull, 1427861135554592284ull,
  4033726302273030373ull,  14761176804905342155ull, 11465247508084706095ull,
  12112647677590318112ull, 17343938135425110721ull, 14654483060427620352ull,

  5421794552262605237ull,  14201164512563303484ull, 5290621264363227639ull,
  1020180205893205576ull,  14311345105258400438ull, 7828111500457301560ull,
  9436759291445548340ull,  5716067521736967068ull,  15357555109169671716ull,
  4131452666376493252ull,  16785275933585465720ull, 11180136753375315897ull,

  10451661389735482801ull, 12128852772276583847ull, 10630876800354432923ull,
  6884824371838330777ull,  16413552665026570512ull, 13637837753341196082ull,
  2558124068257217718ull,  4327919242598628564ull,  4236040195908057312ull,
  2081029262044280559ull,  2047510589162918469ull,  6835491236529222042ull,

  5675273097893923172ull,  8120839782755215647ull,  9856415804450870143ull,
  1960632704307471239ull,  15279057263127523057ull, 17999325337309257121ull,
  72970456904683065ull,    8899624805082057509ull,  16980481565524365258ull,
  6412696708929498357ull,  13917768671775544479ull, 5505378218427096880ull,

  10318314766641004576ull, 17320192463105632563ull, 11540812969169097044ull,
  7270556942018024148ull,  4755326086930560682ull,  2193604418377108959ull,
  11681945506511803967ull, 8000243866012209465ull,  6746478642521594042ull,
  12096331252283646217ull, 13208137848575217268ull, 5548519654341606996ull,
};

inline constexpr ulong ARK1[84] = {
  13917550007135091859ull, 16002276252647722320ull, 4729924423368391595ull,
  10059693067827680263ull, 9804807372516189948ull,  15666751576116384237ull,
  10150587679474953119ull, 13627942357577414247ull, 2323786301545403792ull,
  615170742765998613ull,   8870655212817778103ull,  10534167191270683080ull,

  14572151513649018290ull, 9445470642301863087ull,  6565801926598404534ull,
  12667566692985038975ull, 7193782419267459720ull,  11874811971940314298ull,
  17906868010477466257ull, 1237247437760523561ull,  6829882458376718831ull,
  2140011966759485221ull,  1624379354686052121ull,  50954653459374206ull,

  16288075653722020941ull, 13294924199301620952ull, 13370596140726871456ull,
  611533288599636281ull,   12865221627554828747ull, 12269498015480242943ull,
  8230863118714645896ull,  13466591048726906480ull, 10176988631229240256ull,
  14951460136371189405ull, 5882405912332577353ull,  18125144098115032453ull,

  6076976409066920174ull,  7466617867456719866ull,  5509452692963105675ull,
  14692460717212261752ull, 12980373618703329746ull, 1361187191725412610ull,
  6093955025012408881ull,  5110883082899748359ull,  8578179704817414083ull,
  9311749071195681469ull,  16965242536774914613ull, 5747454353875601040ull,

  13684212076160345083ull, 19445754899749561ull,    16618768069125744845ull,
  278225951958825090ull,   4997246680116830377ull,  782614868534172852ull,
  16423767594935000044ull, 9990984633405879434ull,  16757120847103156641ull,
  2103861168279461168ull,  16018697163142305052ull, 6479823382130993799ull,

  13957683526597936825ull, 9702819874074407511ull,  18357323897135139931ull,
  3029452444431245019ull,  1809322684009991117ull,  12459356450895788575ull,
  11985094908667810946ull, 12868806590346066108ull, 7872185587893926881ull,
  10694372443883124306ull, 8644995046789277522ull,  1422920069067375692ull,

  17619517835351328008ull, 6173683530634627901ull,  15061027706054897896ull,
  4503753322633415655ull,  11538516425871008333ull, 12777459872202073891ull,
  17842814708228807409ull, 13441695826912633916ull, 5950710620243434509ull,
  17040450522225825296ull, 8787650312632423701ull,  7431110942091427450ull,
};

inline constexpr ulong ARK2[84] = {
  7989257206380839449ull,  8639509123020237648ull,  6488561830509603695ull,
  5519169995467998761ull,  2972173318556248829ull,  14899875358187389787ull,
  14160104549881494022ull, 5969738169680657501ull,  5116050734813646528ull,
  12120002089437618419ull, 17404470791907152876ull, 2718166276419445724ull,
  2485377440770793394ull,  14358936485713564605ull, 3327012975585973824ull,
  6001912612374303716ull,  17419159457659073951ull, 11810720562576658327ull,
  14802512641816370470ull, 751963320628219432ull,   9410455736958787393ull,
  16405548341306967018ull, 6867376949398252373ull,  13982182448213113532ull,
  10436926105997283389ull, 13237521312283579132ull, 668335841375552722ull,
  2385521647573044240ull,  3874694023045931809ull,  12952434030222726182ull,
  1972984540857058687ull,  14000313505684510403ull, 976377933822676506ull,
  8407002393718726702ull,  338785660775650958ull,   4208211193539481671ull,
  2284392243703840734ull,  4500504737691218932ull,  3976085877224857941ull,
  2603294837319327956ull,  5760259105023371034ull,  2911579958858769248ull,
  18415938932239013434ull, 7063156700464743997ull,  16626114991069403630ull,
  163485390956217960ull,   11596043559919659130ull, 2976841507452846995ull,
  15090073748392700862ull, 3496786927732034743ull,  8646735362535504000ull,
  2460088694130347125ull,  3944675034557577794ull,  14781700518249159275ull,
  2857749437648203959ull,  8505429584078195973ull,  18008150643764164736ull,
  720176627102578275ull,   7038653538629322181ull,  8849746187975356582ull,
  17427790390280348710ull, 1159544160012040055ull,  17946663256456930598ull,
  6338793524502945410ull,  17715539080731926288ull, 4208940652334891422ull,
  12386490721239135719ull, 10010817080957769535ull, 5566101162185411405ull,
  12520146553271266365ull, 4972547404153988943ull,  5597076522138709717ull,
  18338863478027005376ull, 115128380230345639ull,   4427489889653730058ull,
  10890727269603281956ull, 7094492770210294530ull,  7345573238864544283ull,
  6834103517673002336ull,  14002814950696095900ull, 15939230865809555943ull,
  12717309295554119359ull, 4130723396860574906ull,  7706153020203677238ull,
};


