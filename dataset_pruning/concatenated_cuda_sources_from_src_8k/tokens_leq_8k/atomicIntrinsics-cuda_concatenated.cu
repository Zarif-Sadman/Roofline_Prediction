================================================================================
PROGRAM: atomicIntrinsics-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernel.h
// RELATIVE PATH: atomicIntrinsics-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

/* Simple kernel demonstrating atomic functions in device code. */

#ifndef _SIMPLEATOMICS_KERNEL_H_
#define _SIMPLEATOMICS_KERNEL_H_

template <class T>
__global__ void testKernel(T *g_odata)
{
    // access thread id
    const int tid = blockDim.x * blockIdx.x + threadIdx.x;

    // Atomic addition
    atomicAdd(&g_odata[0], (T)10);

    // Atomic subtraction (final should be 0)
    atomicSub(&g_odata[1], (T)10);

    // Atomic maximum
    atomicMax(&g_odata[2], (T)tid);

    // Atomic minimum
    atomicMin(&g_odata[3], (T)tid);

    // Atomic AND
    atomicAnd(&g_odata[4], (T)(2*tid+7));

    // Atomic OR
    atomicOr(&g_odata[5], (T)(1 << tid));

    // Atomic XOR
    atomicXor(&g_odata[6], (T)tid);

    // Atomic increment (modulo 17+1)
    atomicInc((unsigned int*)&g_odata[7], 17);

    // Atomic decrement
    atomicDec((unsigned int*)&g_odata[8], 137);
}

#endif // #ifndef _SIMPLEATOMICS_KERNEL_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main-um.cu
// RELATIVE PATH: atomicIntrinsics-cuda/main-um.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

/* A simple program demonstrating trivial use of global memory atomic
 * device functions (atomic*() functions).
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "kernel.h"
#include "reference.h"

template <class T>
void testcase(const int repeat)
{
  unsigned int len = 1 << 27;
  unsigned int numThreads = 256;
  unsigned int numBlocks = (len + numThreads - 1) / numThreads;
  T gpuData[] = {0, 0, (T)-256, 256, 255, 0, 255, 0, 0};
  unsigned int memSize = sizeof(gpuData);

  // allocate managed memory for result
  T *dOData;
  cudaMallocManaged((void **) &dOData, memSize);

  for (int i = 0; i < repeat; i++) {
    // copy host memory to device for result verification
    cudaMemcpy(dOData, gpuData, memSize, cudaMemcpyHostToDevice);

    // execute the kernel
    testKernel<T><<<numBlocks, numThreads>>>(dOData);
  }
  cudaDeviceSynchronize();

  computeGold<T>(dOData, numThreads * numBlocks);

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    // ignore result verification
    testKernel<T><<<numBlocks, numThreads>>>(dOData);
  }
  cudaDeviceSynchronize();

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  cudaFree(dOData);
}

int main(int argc, char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = atoi(argv[1]);
  testcase<int>(repeat);
  testcase<unsigned int>(repeat);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: main.cu
// RELATIVE PATH: atomicIntrinsics-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2015 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

/* A simple program demonstrating trivial use of global memory atomic
 * device functions (atomic*() functions).
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "kernel.h"
#include "reference.h"

template <class T>
void testcase(const int repeat)
{
  unsigned int len = 1 << 27;
  unsigned int numThreads = 256;
  unsigned int numBlocks = (len + numThreads - 1) / numThreads;
  T gpuData[] = {0, 0, (T)-256, 256, 255, 0, 255, 0, 0};
  unsigned int memSize = sizeof(gpuData);

  // allocate device memory for result
  T *dOData;
  cudaMalloc((void **) &dOData, memSize);

  for (int i = 0; i < repeat; i++) {
    // copy host memory to device for result verification
    cudaMemcpy(dOData, gpuData, memSize, cudaMemcpyHostToDevice);

    // execute the kernel
    testKernel<T><<<numBlocks, numThreads>>>(dOData);
  }

  //Copy result from device to host
  cudaMemcpy(gpuData, dOData, memSize, cudaMemcpyDeviceToHost);

  computeGold<T>(gpuData, numThreads * numBlocks);

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    // ignore result verification
    testKernel<T><<<numBlocks, numThreads>>>(dOData);
  }
  cudaDeviceSynchronize();

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  cudaFree(dOData);
}

int main(int argc, char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  const int repeat = atoi(argv[1]);
  testcase<int>(repeat);
  testcase<unsigned int>(repeat);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: reference.h
// RELATIVE PATH: atomicIntrinsics-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

#define min(a,b) (a) < (b) ? (a) : (b)
#define max(a,b) (a) > (b) ? (a) : (b)

////////////////////////////////////////////////////////////////////////////////
//! Compute reference data set
//! Each element is multiplied with the number of threads / array length
//! @param reference  reference data, computed but preallocated
//! @param idata      input data as provided to device
//! @param len        number of elements in reference / idata
////////////////////////////////////////////////////////////////////////////////
template <class T>
void computeGold(T *gpuData, const int len)
{
  T val = 0;
  bool ok = true;

  for (int i = 0; i < len; ++i)
  {
    val += (T)10;
  }

  if (val != gpuData[0])
  {
    printf("Add failed: %d != %d\n", val, gpuData[0]);
    ok = false;
  }

  val = 0;

  for (int i = 0; i < len; ++i)
  {
    val -= (T)10;
  }

  if (val != gpuData[1])
  {
    printf("Sub failed: %d != %d\n", val, gpuData[1]);
    ok = false;
  }

  val = (T)(-256);

  for (int i = 0; i < len; ++i)
  {
    val = max(val, (T)i);
  }

  if (val != gpuData[2])
  {
    printf("Max failed: %d != %d\n", val, gpuData[2]);
    ok = false;
  }

  val = (T)256;

  for (int i = 0; i < len; ++i)
  {
    val = min(val, (T)i);
  }

  if (val != gpuData[3])
  {
    printf("Min failed: %d != %d\n", val, gpuData[3]);
    ok = false;
  }

  val = 0xff;

  for (int i = 0; i < len; ++i)
  {
    val &= (T)(2 * i + 7);
  }

  if (val != gpuData[4])
  {
    printf("And failed: %d != %d\n", val, gpuData[4]);
    ok = false;
  }

  val = 0;

  for (int i = 0; i < len; ++i)
  {
    val |= (T)(1 << i);
  }

  if (val != gpuData[5])
  {
    printf("Or failed: %d != %d\n", val, gpuData[5]);
    ok = false;
  }

  val = 0xff;

  for (int i = 0; i < len; ++i)
  {
    val ^= (T)i;
  }

  if (val != gpuData[6])
  {
    printf("Xor failed: %d != %d\n", val, gpuData[6]);
    ok = false;
  }

  T limit = 17;
  val = 0;

  for (int i = 0; i < len; ++i) {
    val = (val >= limit) ? 0 : val + 1;
  }

  if (val != gpuData[7]) {
    printf("atomicInc failed: %d != %d\n", val, gpuData[7]);
    ok = false;
  }

  limit = 137;
  val = 0;

  for (int i = 0; i < len; ++i) {
    val = ((val == 0) || (val > limit)) ? limit : val - 1;
  }

  if (val != gpuData[8]) {
    printf("atomicDec failed: %d != %d\n", val, gpuData[8]);
    ok = false;
  }

  printf("%s\n", ok ? "PASS" : "FAIL");
}


