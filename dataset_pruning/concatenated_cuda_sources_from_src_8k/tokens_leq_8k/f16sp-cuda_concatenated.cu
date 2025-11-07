================================================================================
PROGRAM: f16sp-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: kernels.h
// RELATIVE PATH: f16sp-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

#define NUM_OF_BLOCKS (1024 * 1024)
#define NUM_OF_THREADS 128

// fp16 reduction
__forceinline__ __device__
void reduceInShared_intrinsics(half2 * const v)
{
  int lid = threadIdx.x;
  #pragma unroll
  for (int i = NUM_OF_THREADS/2; i >= 1; i = i / 2) {
    if(lid<i) v[lid] = __hadd2(v[lid], v[lid+i]);
    __syncthreads();
  }
}

// fp32 reduction
__forceinline__ __device__
void reduceInShared_native(float2 * const v)
{
  int lid = threadIdx.x;
  #pragma unroll
  for (int i = NUM_OF_THREADS/2; i >= 1; i = i / 2) {
    if(lid<i) {
      v[lid].x += v[lid+i].x;
      v[lid].y += v[lid+i].y;
    }
    __syncthreads();
  }
}


__global__
void scalarProductKernel_intrinsics(
    half2 const *__restrict__ const a,
    half2 const *__restrict__ const b,
    float *__restrict__ const results,
    size_t const size)
{
  const int stride = gridDim.x*blockDim.x;
  __shared__ half2 shArray[NUM_OF_THREADS];

  half2 value = __float2half2_rn(0.f);

  for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < size; i+=stride)
  {
    value = __hfma2(a[i], b[i], value);
  }

  shArray[threadIdx.x] = value;
  __syncthreads();
  reduceInShared_intrinsics(shArray);

  if (threadIdx.x == 0)
  {
    half2 result = shArray[0];
    float f_result = __low2float(result) + __high2float(result);
    atomicAdd(results, f_result);
  }
}

// compute type is float for high precision
__global__
void scalarProductKernel_native_fp32(
    half2 const *__restrict__ const a,
    half2 const *__restrict__ const b,
    float *__restrict__ const results,
    size_t const size)
{
  const int stride = gridDim.x*blockDim.x;
  __shared__ float2 shArray[NUM_OF_THREADS];

  float2 value = {0.f, 0.f};

  for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < size; i+=stride)
  {
    value.x += (float)a[i].x * (float)b[i].x;
    value.y += (float)a[i].y * (float)b[i].y;
  }

  shArray[threadIdx.x] = value;
  __syncthreads();
  reduceInShared_native(shArray);

  if (threadIdx.x == 0)
  {
    float2 result = shArray[0];
    atomicAdd(results, result.x + result.y);
  }
}


// CUB reduction with float2 seems unsupported 
__global__
void scalarProductKernel_native2_fp32(
    half2 const *__restrict__ const a,
    half2 const *__restrict__ const b,
    float *__restrict__ const results,
    size_t const size)
{
  const int stride = gridDim.x*blockDim.x;

  typedef cub::BlockReduce<float, NUM_OF_THREADS> BlockReduce;
  __shared__ typename BlockReduce::TempStorage temp_storage;

  float2 value = {0.f, 0.f};

  for (int i = threadIdx.x + blockDim.x * blockIdx.x; i < size; i+=stride)
  {
    value.x += (float)a[i].x * (float)b[i].x;
    value.y += (float)a[i].y * (float)b[i].y;
  }

  value.x = BlockReduce(temp_storage).Sum(value.x + value.y);

  if (threadIdx.x == 0)
  {
    atomicAdd(results, value.x);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: main.cu
// RELATIVE PATH: f16sp-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/**
 * Copyright 2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <chrono>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cub/cub.cuh>
#include <cublas_v2.h>
#include "kernels.h"

// The analytical result of dot product is 65504
void generateInput(half2 * a, size_t size)
{
  for (size_t i = 0; i < size; ++i)
  {
    half2 temp;
    temp.x = (half)(sqrt(32752.0/size));
    temp.y = (half)(sqrt(32752.0/size));
    a[i] = temp;
  }
}

int main(int argc, char *argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  const size_t size = NUM_OF_BLOCKS*NUM_OF_THREADS;
  const size_t size_bytes = size * sizeof(half2);
  const size_t result_bytes = sizeof(float);
  const size_t result2_bytes = sizeof(half);

  half2 *a, *b;
  half2 *d_a, *d_b;

  float r, *d_r;
  half r2, *d_r2;

  a = (half2*) malloc (size_bytes);
  b = (half2*) malloc (size_bytes);
  cudaMalloc((void**)&d_a, size_bytes);
  cudaMalloc((void**)&d_b, size_bytes);

  cudaMalloc((void**)&d_r, result_bytes);
  cudaMalloc((void**)&d_r2, result2_bytes);

  srand(123);
  generateInput(a, size);
  cudaMemcpy(d_a, a, size_bytes, cudaMemcpyHostToDevice);

  generateInput(b, size);
  cudaMemcpy(d_b, b, size_bytes, cudaMemcpyHostToDevice);

  printf("\nNumber of elements in the vectors is %zu\n", size * 2);

  // evaluate the impact of grid sizes on performance
  for (int grid = NUM_OF_BLOCKS; grid >= NUM_OF_BLOCKS / 16; grid = grid / 2) {

    printf("\nGPU grid size is %d\n", grid);

    // warmup
    for (int i = 0; i < 1000; i++)
      scalarProductKernel_intrinsics<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      cudaMemset(d_r, 0, result_bytes);
      scalarProductKernel_intrinsics<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel1 execution time %f (us)\n", (time * 1e-3f) / repeat);

    cudaMemcpy(&r, d_r, result_bytes, cudaMemcpyDeviceToHost);
    printf("Error rate: %e\n", fabsf(r - 65504.f)/65504.f);

    // warmup
    for (int i = 0; i < 1000; i++)
      scalarProductKernel_native_fp32<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);

    cudaDeviceSynchronize();
    start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      cudaMemset(d_r, 0, result_bytes);
      scalarProductKernel_native_fp32<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);
    }

    cudaDeviceSynchronize();
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel2 execution time %f (us)\n", (time * 1e-3f) / repeat);

    cudaMemcpy(&r, d_r, result_bytes, cudaMemcpyDeviceToHost);
    printf("Error rate: %e\n", fabsf(r - 65504.f)/65504.f);

    // warmup
    for (int i = 0; i < 1000; i++)
      scalarProductKernel_native2_fp32<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);

    cudaDeviceSynchronize();
    start = std::chrono::steady_clock::now();

    for (int i = 0; i < repeat; i++) {
      cudaMemset(d_r, 0, result_bytes);
      scalarProductKernel_native2_fp32<<<grid, NUM_OF_THREADS>>>(d_a, d_b, d_r, size);
    }

    cudaDeviceSynchronize();
    end = std::chrono::steady_clock::now();
    time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Average kernel3 execution time %f (us)\n", (time * 1e-3f) / repeat);

    cudaMemcpy(&r, d_r, result_bytes, cudaMemcpyDeviceToHost);
    printf("Error rate: %e\n", fabsf(r - 65504.f)/65504.f);
  }

  printf("\n");
  // library-based dot product
  cublasHandle_t h;
  cublasCreate(&h);
  cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE);

  cudaDataType xType, yType, rType, eType;
  xType = yType = rType = CUDA_R_16F;
  eType = CUDA_R_32F;

  // warmup
  for (int i = 0; i < 1000; i++) {
    cublasDotEx(h, size*2, (half*)d_a, xType, 1, (half*)d_b,
                yType, 1, d_r2, rType, eType);
  }
  cudaDeviceSynchronize();

  auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < repeat; i++) {
    cublasDotEx(h, size*2, (half*)d_a, xType, 1, (half*)d_b,
                yType, 1, d_r2, rType, eType);
  }
  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel (cublasDot) execution time %f (us)\n", (time * 1e-3f) / repeat);
  cudaMemcpy(&r2, d_r2, result2_bytes, cudaMemcpyDeviceToHost);
  printf("Error rate: %e\n", fabsf((float)r2 - 65504.f)/65504.f);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_r);
  cudaFree(d_r2);
  cublasDestroy(h);
  free(a);
  free(b);

  return EXIT_SUCCESS;
}


