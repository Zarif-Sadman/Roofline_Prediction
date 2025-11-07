================================================================================
PROGRAM: radixsort-cuda
SOURCE FILES: 7
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/7: RadixSort.cu
// RELATIVE PATH: radixsort-cuda/RadixSort.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include "RadixSort.h"
#include "RadixSort_kernels.cu"

//----------------------------------------------------------------------------
// Wrapper for the kernels of the four steps
//----------------------------------------------------------------------------
void radixSortBlocksKeysOnly(
    unsigned int* d_keys, 
    unsigned int* d_tempKeys, 
    const unsigned int nbits, 
    const unsigned int startbit, 
    const unsigned int numElements)
{
  unsigned int totalBlocks = numElements/4/CTA_SIZE;
  dim3 gws (totalBlocks);
  dim3 lws (CTA_SIZE);

#ifdef DEBUG
  printf("nbits: %d startbit: %d\n", nbits, startbit);
#endif

  radixSortBlocksKeysK <<< gws, lws >>> (d_keys, d_tempKeys, nbits, startbit);
}

void findRadixOffsets(
  unsigned int* d_tempKeys, 
  unsigned int* d_counters, 
  unsigned int* d_blockOffsets, 
  const unsigned int startbit, 
  const unsigned int numElements)
{
  unsigned int totalBlocks = numElements/2/CTA_SIZE;

  dim3 gws (totalBlocks);
  dim3 lws (CTA_SIZE);

  findRadixOffsetsK <<< gws, lws >>> (d_tempKeys, d_counters, d_blockOffsets, startbit, totalBlocks);
}

void reorderDataKeysOnly(
   unsigned int* d_keys, 
   unsigned int* d_tempKeys, 
   unsigned int* d_blockOffsets, 
   unsigned int* d_countersSum, 
   const unsigned int startbit, 
   const unsigned int numElements)
{
  unsigned int totalBlocks = numElements/2/CTA_SIZE;
  dim3 gws (totalBlocks);
  dim3 lws (CTA_SIZE);

  reorderDataKeysOnlyK <<< gws, lws >>> (
                        d_keys,
                        d_tempKeys,
                        d_blockOffsets,
                        d_countersSum,
                        startbit,
                        numElements,
                        totalBlocks);
}

//----------------------------------------------------------------------------
// Perform one step of the radix sort.  Sorts by "nbits" key bits per step, 
// starting at startbit.
//----------------------------------------------------------------------------
void radixSortStepKeysOnly(unsigned int* d_keys, 
                           unsigned int* d_tempKeys, 
                           unsigned int* d_counters, 
                           unsigned int* d_blockOffsets, 
                           unsigned int* d_countersSum, 
                           unsigned int* d_buffer, 
                           const unsigned int nbits, 
                           const unsigned int startbit, 
                           const unsigned int numElements, 
                           const unsigned int batchSize )
{
  // Four step algorithms from Satish, Harris & Garland 
  radixSortBlocksKeysOnly(d_keys, d_tempKeys, nbits, startbit, numElements);

#ifdef DEBUG
  unsigned int *h_tempKeys = (unsigned int*) malloc (numElements*sizeof(unsigned int));
  cudaMemcpy(h_tempKeys, d_tempKeys, numElements*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < numElements; i++) printf("temp key %d: %x\n", i, h_tempKeys[i]);
  free(h_tempKeys);
#endif

  findRadixOffsets(d_tempKeys, d_counters, d_blockOffsets, startbit, numElements);

#ifdef DEBUG
  unsigned int numBlocks = (numElements / (CTA_SIZE * 4));
  unsigned int *h_counters = (unsigned int*) malloc (WARP_SIZE*numBlocks*sizeof(unsigned int));
  cudaMemcpy(h_counters, d_counters, WARP_SIZE*numBlocks*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < WARP_SIZE*numBlocks; i++) printf("counters %d: %x\n", i, h_counters[i]);
  free(h_counters);
#endif

  scanExclusiveLarge(d_countersSum, d_counters, d_buffer,
                     batchSize, numElements/2/CTA_SIZE*16, numElements);

#ifdef DEBUG
  unsigned int *h_countersSum = (unsigned int*) malloc (WARP_SIZE*numBlocks*sizeof(unsigned int));
  cudaMemcpy(h_countersSum, d_countersSum, WARP_SIZE*numBlocks*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < WARP_SIZE*numBlocks; i++) printf("countersSum %d: %x\n", i, h_countersSum[i]);
  free(h_countersSum);
#endif

  reorderDataKeysOnly(d_keys, d_tempKeys, d_blockOffsets, d_countersSum, startbit, numElements);

}


//----------------------------------------------------------------------------
// Main key-only radix sort function.  Sorts in place in the keys and values 
// arrays, but uses the other device arrays as temporary storage.  All pointer 
// parameters are device pointers.  Uses cudppScan() for the prefix sum of
// radix counters.
//----------------------------------------------------------------------------
void radixSortKeys(unsigned int* d_keys, 
                   unsigned int* d_tempKeys, 
                   unsigned int* d_counters, 
                   unsigned int* d_blockOffsets, 
                   unsigned int* d_countersSum, 
                   unsigned int* d_buffer, 
                   const unsigned int numElements, 
                   const unsigned int keyBits,
                   const unsigned int batchSize)
{
  int i = 0;
  while (keyBits > i*bitStep) 
  {
    radixSortStepKeysOnly(d_keys, d_tempKeys, d_counters, d_blockOffsets, d_countersSum,
                          d_buffer, bitStep, i*bitStep, numElements, batchSize);
    i++;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/7: RadixSort.h
// RELATIVE PATH: radixsort-cuda/RadixSort.h
////////////////////////////////////////////////////////////////////////////////

/*
* Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
*
* Please refer to the NVIDIA end user license agreement (EULA) associated
* with this source code for terms and conditions that govern your use of
* this software. Any use, reproduction, disclosure, or distribution of
* this software and related documentation outside the terms of the EULA
* is strictly prohibited.
*
*/
#ifndef _RADIXSORT_H_
#define _RADIXSORT_H_

#include <stdio.h>
#include <stdlib.h>
#include <cuda.h>
#include "Scan.h"

static const unsigned int WARP_SIZE = 32;
static const unsigned int bitStep = 4;
static const unsigned int CTA_SIZE = 128;

void radixSortKeys(unsigned int* d_keys, 
                   unsigned int* d_tempKeys, 
                   unsigned int* d_counters, 
                   unsigned int* d_blockOffsets, 
                   unsigned int* d_countersSum, 
                   unsigned int* d_buffer, 
                   const unsigned int numElements, 
                   const unsigned int keyBits, 
                   const unsigned int batchSize 
);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/7: RadixSort_kernels.cu
// RELATIVE PATH: radixsort-cuda/RadixSort_kernels.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

//----------------------------------------------------------------------------
// Scans each warp in parallel ("warp-scan"), one element per thread.
// uses 2 numElements of shared memory per thread (64 = elements per warp)
//----------------------------------------------------------------------------
#define WARP_SIZE 32
__device__
unsigned int scanwarp(unsigned int val, volatile unsigned int* sData, const int maxlevel)
{
  // The following is the same as 2 * RadixSort::WARP_SIZE * warpId + threadInWarp = 
  // 64*(threadIdx.x >> 5) + (threadIdx.x & (RadixSort::WARP_SIZE - 1))
  int localId = threadIdx.x;
  int idx = 2 * localId - (localId & (WARP_SIZE - 1));
  sData[idx] = 0;
  idx += WARP_SIZE;
  sData[idx] = val;     

  if (0 <= maxlevel) { sData[idx] += sData[idx - 1]; }
  if (1 <= maxlevel) { sData[idx] += sData[idx - 2]; }
  if (2 <= maxlevel) { sData[idx] += sData[idx - 4]; }
  if (3 <= maxlevel) { sData[idx] += sData[idx - 8]; }
  if (4 <= maxlevel) { sData[idx] += sData[idx -16]; }

  return sData[idx] - val;  // convert inclusive -> exclusive
}

//----------------------------------------------------------------------------
// scan4 scans 4*RadixSort::CTA_SIZE numElements in a block (4 per thread), using 
// a warp-scan algorithm
//----------------------------------------------------------------------------
__device__
uint4 scan4(const uint4 idata, unsigned int* ptr)
{    

  unsigned int idx = threadIdx.x;

  uint4 val4 = idata;
  unsigned int sum[3];
  sum[0] = val4.x;
  sum[1] = val4.y + sum[0];
  sum[2] = val4.z + sum[1];

  unsigned int val = val4.w + sum[2];

  val = scanwarp(val, ptr, 4);
  __syncthreads();

  if ((idx & (WARP_SIZE - 1)) == WARP_SIZE - 1)
  {
    ptr[idx >> 5] = val + val4.w + sum[2];
  }
  __syncthreads();

  if (idx < WARP_SIZE)
    ptr[idx] = scanwarp(ptr[idx], ptr, 2);

  __syncthreads();

  val += ptr[idx >> 5];

  val4.x = val;
  val4.y = val + sum[0];
  val4.z = val + sum[1];
  val4.w = val + sum[2];

  return val4;
}

__device__
uint4 rank4(const uint4 preds, unsigned int* sMem, unsigned int* numtrue)
{
  int localId = threadIdx.x;
  int localSize = blockDim.x;

  uint4 address = scan4(preds, sMem);

  if (localId == localSize - 1) 
  {
    numtrue[0] = address.w + preds.w;
  }
  __syncthreads();

  uint4 rank;
  int idx = localId*4;
  rank.x = (preds.x) ? address.x : numtrue[0] + idx - address.x;
  rank.y = (preds.y) ? address.y : numtrue[0] + idx + 1 - address.y;
  rank.z = (preds.z) ? address.z : numtrue[0] + idx + 2 - address.z;
  rank.w = (preds.w) ? address.w : numtrue[0] + idx + 3 - address.w;

  return rank;
}


__global__ void radixSortBlocksKeysK(
   const unsigned int*__restrict__ keysIn,
         unsigned int*__restrict__ keysOut,
   const unsigned int nbits,
   const unsigned int startbit)
{
  int globalId = blockIdx.x * blockDim.x + threadIdx.x;
  __shared__ unsigned int numtrue[1];
  __shared__ unsigned int sMem[4*CTA_SIZE];

  uint4 key = reinterpret_cast<const uint4*>(keysIn)[globalId];

  __syncthreads();

  // radixSortBlockKeysOnly(&key, nbits, startbit, sMem, numtrue);
  int localId = threadIdx.x;
  int localSize = blockDim.x;

  for(unsigned int shift = startbit; shift < (startbit + nbits); ++shift)
  {
    uint4 lsb;
    lsb.x = !((key.x >> shift) & 0x1);
    lsb.y = !((key.y >> shift) & 0x1);
    lsb.z = !((key.z >> shift) & 0x1);
    lsb.w = !((key.w >> shift) & 0x1);

    uint4 r;

    r = rank4(lsb, sMem, numtrue);

    // This arithmetic strides the ranks across 4 CTA_SIZE regions
    sMem[(r.x & 3) * localSize + (r.x >> 2)] = key.x;
    sMem[(r.y & 3) * localSize + (r.y >> 2)] = key.y;
    sMem[(r.z & 3) * localSize + (r.z >> 2)] = key.z;
    sMem[(r.w & 3) * localSize + (r.w >> 2)] = key.w;
    __syncthreads();

    // The above allows us to read without 4-way bank conflicts:
    key.x = sMem[localId];
    key.y = sMem[localId +     localSize];
    key.z = sMem[localId + 2 * localSize];
    key.w = sMem[localId + 3 * localSize];

    __syncthreads();
  }

  //keysOut[globalId] = key;
  reinterpret_cast<uint4*>(keysOut)[globalId] = key;  
}

//----------------------------------------------------------------------------
// Given an array with blocks sorted according to a 4-bit radix group, each 
// block counts the number of keys that fall into each radix in the group, and 
// finds the starting offset of each radix in the block.  It then writes the radix 
// counts to the counters array, and the starting offsets to the blockOffsets array.
//
// Template parameters are used to generate efficient code for various special cases
// For example, we have to handle arrays that are a multiple of the block size 
// (fullBlocks) differently than arrays that are not. "loop" is used when persistent 
// CTAs are used. 
//
// By persistent CTAs we mean that we launch only as many thread blocks as can 
// be resident in the GPU and no more, rather than launching as many threads as
// we have elements. Persistent CTAs loop over blocks of elements until all work
// is complete.  This can be faster in some cases.  In our tests it is faster
// for large sorts (and the threshold is higher on compute version 1.1 and earlier
// GPUs than it is on compute version 1.2 GPUs.
//                                
//----------------------------------------------------------------------------
__global__ void findRadixOffsetsK(
    const unsigned int*__restrict__ keys,
          unsigned int*__restrict__ counters,
          unsigned int*__restrict__ blockOffsets,
    const unsigned int startbit,
    const unsigned int totalBlocks)
{
  __shared__ unsigned int  sStartPointers[16];
  __shared__ unsigned int  sRadix1[2*CTA_SIZE];

  unsigned int groupId = blockIdx.x;
  unsigned int localId = threadIdx.x;
  unsigned int groupSize = blockDim.x;
  unsigned int globalId = groupId * groupSize + localId;

  uint2 radix2 = reinterpret_cast<const uint2*>(keys)[globalId];

  sRadix1[2 * localId]     = (radix2.x >> startbit) & 0xF;
  sRadix1[2 * localId + 1] = (radix2.y >> startbit) & 0xF;

  // Finds the position where the sRadix1 entries differ and stores start 
  // index for each radix.
  if(localId < 16) 
  {
    sStartPointers[localId] = 0; 
  }
  __syncthreads();

  if((localId > 0) && (sRadix1[localId] != sRadix1[localId - 1]) ) 
  {
    sStartPointers[sRadix1[localId]] = localId;
  }
  if(sRadix1[localId + groupSize] != sRadix1[localId + groupSize - 1]) 
  {
    sStartPointers[sRadix1[localId + groupSize]] = localId + groupSize;
  }
  __syncthreads();

  if(localId < 16) 
  {
    blockOffsets[groupId*16 + localId] = sStartPointers[localId];
  }
  __syncthreads();

  // Compute the sizes of each block.
  if((localId > 0) && (sRadix1[localId] != sRadix1[localId - 1]) ) 
  {
    sStartPointers[sRadix1[localId - 1]] = 
      localId - sStartPointers[sRadix1[localId - 1]];
  }
  if(sRadix1[localId + groupSize] != sRadix1[localId + groupSize - 1] ) 
  {
    sStartPointers[sRadix1[localId + groupSize - 1]] = 
      localId + groupSize - sStartPointers[sRadix1[localId + groupSize - 1]];
  }

  if(localId == groupSize - 1) 
  {
    sStartPointers[sRadix1[2 * groupSize - 1]] = 
      2 * groupSize - sStartPointers[sRadix1[2 * groupSize - 1]];
  }
  __syncthreads();

  if(localId < 16) 
  {
    counters[localId * totalBlocks + groupId] = sStartPointers[localId];
  }
}

//----------------------------------------------------------------------------
// reorderData shuffles data in the array globally after the radix offsets 
// have been found. On compute version 1.1 and earlier GPUs, this code depends 
// on RadixSort::CTA_SIZE being 16 * number of radices (i.e. 16 * 2^nbits).
// 
// On compute version 1.1 GPUs ("manualCoalesce=true") this function ensures
// that all writes are coalesced using extra work in the kernel.  On later
// GPUs coalescing rules have been relaxed, so this extra overhead hurts 
// performance.  On these GPUs we set manualCoalesce=false and directly store
// the results.
//
// Template parameters are used to generate efficient code for various special cases
// For example, we have to handle arrays that are a multiple of the block size 
// (fullBlocks) differently than arrays that are not.  "loop" is used when persistent 
// CTAs are used. 
//
// By persistent CTAs we mean that we launch only as many thread blocks as can 
// be resident in the GPU and no more, rather than launching as many threads as
// we have elements. Persistent CTAs loop over blocks of elements until all work
// is complete.  This can be faster in some cases.  In our tests it is faster
// for large sorts (and the threshold is higher on compute version 1.1 and earlier
// GPUs than it is on compute version 1.2 GPUs.
//----------------------------------------------------------------------------
__global__ void reorderDataKeysOnlyK(
          unsigned int*__restrict__ outKeys,
    const unsigned int*__restrict__ keys,
          unsigned int*__restrict__ blockOffsets,
    const unsigned int*__restrict__ offsets,
    const unsigned int startbit,
    const unsigned int numElements,
    const unsigned int totalBlocks)
{
  __shared__ unsigned int sOffsets[16];
  __shared__ unsigned int sBlockOffsets[16];
  __shared__ uint2 sKeys2[CTA_SIZE];

  unsigned int *sKeys1 = (unsigned int*)sKeys2;

  unsigned int groupId = blockIdx.x;
  unsigned int localId = threadIdx.x;
  unsigned int groupSize = blockDim.x;
  unsigned int globalId = groupId * groupSize + localId;
 
  sKeys2[localId] = reinterpret_cast<const uint2*>(keys)[globalId];

  if(localId < 16)
  {
    sOffsets[localId]      = offsets[localId * totalBlocks + groupId];
    sBlockOffsets[localId] = blockOffsets[groupId * 16 + localId];
  }
  __syncthreads();

  unsigned int radix = (sKeys1[localId] >> startbit) & 0xF;
  unsigned int globalOffset = sOffsets[radix] + localId - sBlockOffsets[radix];

  if (globalOffset < numElements)
  {
    outKeys[globalOffset]   = sKeys1[localId];
  }

  radix = (sKeys1[localId + groupSize] >> startbit) & 0xF;
  globalOffset = sOffsets[radix] + localId + groupSize - sBlockOffsets[radix];

  if (globalOffset < numElements)
  {
    outKeys[globalOffset]   = sKeys1[localId + groupSize];
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/7: Scan.cu
// RELATIVE PATH: radixsort-cuda/Scan.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include "Scan.h"
#include "Scan_kernels.cu"


void scanExclusiveLocal1(
    unsigned int* d_Dst,
    unsigned int* d_Src,
    const unsigned int n,
    const unsigned int size)
{
  size_t localWorkSize = WORKGROUP_SIZE;
  size_t globalWorkSize = (n * size) / 4;
  dim3 gws (globalWorkSize/localWorkSize);
  dim3 lws (localWorkSize);

  scanExclusiveLocal1K <<< gws, lws >>> (d_Dst, d_Src, size);
}

void scanExclusiveLocal2(
    unsigned int* d_Buffer,
    unsigned int* d_Dst,
    unsigned int* d_Src,
    const unsigned int n,
    const unsigned int size)
{
  const unsigned int elements = n * size;
  size_t localWorkSize = WORKGROUP_SIZE;
  size_t globalWorkSize = iSnapUp(elements, WORKGROUP_SIZE);
  dim3 gws (globalWorkSize/localWorkSize);
  dim3 lws (localWorkSize);

  scanExclusiveLocal2K <<< gws, lws >>> (d_Buffer, d_Dst, d_Src, elements, size);
}

void uniformUpdate(
    unsigned int* d_Dst,
    unsigned int* d_Buf,
    const unsigned int n)
{
  dim3 gws (n);
  dim3 lws (WORKGROUP_SIZE);

  uniformUpdateK <<< gws, lws >>> (d_Dst, d_Buf);
}

// main exclusive scan routine
void scanExclusiveLarge(
    unsigned int* d_Dst,
    unsigned int* d_Src,
    unsigned int* d_Buf,
    const unsigned int batchSize,
    const unsigned int arrayLength,
    const unsigned int numElements)
{

#ifdef DEBUG
  unsigned int CTA_SIZE = 128;
  unsigned int WARP_SIZE = 32;
  assert(numElements == arrayLength / 16 * CTA_SIZE * 2);
  unsigned int numBlocks = (numElements / (CTA_SIZE * 4));
#endif


  scanExclusiveLocal1(
      d_Dst,
      d_Src,
      (batchSize * arrayLength) / (4 * WORKGROUP_SIZE),
      4 * WORKGROUP_SIZE
      );

#ifdef DEBUG
  unsigned int *h_countersSum = (unsigned int*) malloc (WARP_SIZE*numBlocks*sizeof(unsigned int));
  cudaMemcpy(h_countersSum, d_Dst, WARP_SIZE*numBlocks*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < WARP_SIZE*numBlocks; i++) printf("local1 %d: %x\n", i, h_countersSum[i]);
#endif

  scanExclusiveLocal2(
      d_Buf,
      d_Dst,
      d_Src,
      batchSize,
      arrayLength / (4 * WORKGROUP_SIZE)
      );

#ifdef DEBUG
  unsigned int *h_buffer = (unsigned int*) malloc (sizeof(unsigned int) * (arrayLength / MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE));
  cudaMemcpy(h_buffer, d_Buf, (arrayLength / MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE)*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < arrayLength / MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE; i++) printf("local2 %d: %x\n", i, h_buffer[i]);
  free(h_buffer);
#endif

  uniformUpdate(
      d_Dst,
      d_Buf,
      (batchSize * arrayLength) / (4 * WORKGROUP_SIZE)
         );

#ifdef DEBUG
  cudaMemcpy(h_countersSum, d_Dst, WARP_SIZE*numBlocks*sizeof(unsigned int), cudaMemcpyDeviceToHost);
  for (int i = 0; i < WARP_SIZE*numBlocks; i++) printf("uniform %d: %x\n", i, h_countersSum[i]);
  free(h_countersSum);
#endif

}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/7: Scan.h
// RELATIVE PATH: radixsort-cuda/Scan.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */
#ifndef _SCAN_H_
#define _SCAN_H_

#include <assert.h>
#include <stdio.h>
#include <cuda.h>

#define MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE 1024
#define MAX_LOCAL_GROUP_SIZE 256
static const int WORKGROUP_SIZE = 256;
static const unsigned int   MAX_BATCH_ELEMENTS = 64 * 1048576;
static const unsigned int MIN_SHORT_ARRAY_SIZE = 4;
static const unsigned int MAX_SHORT_ARRAY_SIZE = 4 * WORKGROUP_SIZE;
static const unsigned int MIN_LARGE_ARRAY_SIZE = 8 * WORKGROUP_SIZE;
static const unsigned int MAX_LARGE_ARRAY_SIZE = 4 * WORKGROUP_SIZE * WORKGROUP_SIZE;

unsigned int factorRadix2(unsigned int& log2L, unsigned int L);

void scanExclusiveLarge(
    unsigned int* d_Dst,
    unsigned int* d_Src,
    unsigned int* d_Buf,
    const unsigned int batchSize,
    const unsigned int arrayLength,
    const unsigned int numElements);

inline __device__ uint4 make_uint4(uint s)
{
    return make_uint4(s, s, s, s);
}

inline __device__ uint4 operator+(uint4 a, uint4 b)
{
    return make_uint4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}
inline __device__ void operator+=(uint4 &a, uint4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

inline __device__ uint4 operator-(uint4 a, uint4 b)
{
    return make_uint4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/7: Scan_kernels.cu
// RELATIVE PATH: radixsort-cuda/Scan_kernels.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

static unsigned int iSnapUp(const unsigned int dividend, const unsigned int divisor)
{
  return ((dividend % divisor) == 0) ? dividend : (dividend - dividend % divisor + divisor);
}
unsigned int factorRadix2(unsigned int& log2L, unsigned int L)
{
  if(!L)
  {
    log2L = 0;
    return 0;
  } else {
    for(log2L = 0; (L & 1) == 0; L >>= 1, log2L++);
    return L;
  }
}


////////////////////////////////////////////////////////////////////////////////
// Scan codelets
////////////////////////////////////////////////////////////////////////////////
#if(1)
//Naive inclusive scan: O(N * log2(N)) operations
//Allocate 2 * 'size' local memory, initialize the first half
//with 'size' zeros avoiding if(pos >= offset) condition evaluation
//and saving instructions
__device__
inline unsigned int scan1Inclusive(const unsigned int idata, 
                           unsigned int* l_Data, const unsigned int size)
{
  unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (size - 1));
  l_Data[pos] = 0;
  pos += size;
  l_Data[pos] = idata;

  for(unsigned int offset = 1; offset < size; offset <<= 1){
    __syncthreads();
    unsigned int t = l_Data[pos] + l_Data[pos - offset];
    __syncthreads();
    l_Data[pos] = t;
  }

  return l_Data[pos];
}

__device__
inline unsigned int scan1Exclusive(const unsigned int idata, 
                                   unsigned int* l_Data, const unsigned int size)
{
  return scan1Inclusive(idata, l_Data, size) - idata;
}

#else
#define LOG2_WARP_SIZE 5U
#define      WARP_SIZE (1U << LOG2_WARP_SIZE)

//Almost the same as naiveScan1 but doesn't need barriers
//assuming size <= WARP_SIZE
inline unsigned int warpScanInclusive(const unsigned int idata, 
                                      unsigned int* l_Data, const unsigned int size)
{
  unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (size - 1));
  l_Data[pos] = 0;
  pos += size;
  l_Data[pos] = idata;

  for(unsigned int offset = 1; offset < size; offset <<= 1)
    l_Data[pos] += l_Data[pos - offset];

  return l_Data[pos];
}

inline unsigned int warpScanExclusive(const unsigned int idata, 
                                      unsigned int* l_Data, const unsigned int size)
{
  return warpScanInclusive(idata, l_Data, size) - idata;
}

__device__
inline unsigned int scan1Inclusive(const unsigned int idata, 
                                   unsigned int* l_Data, const unsigned int size)
{
  if(size > WARP_SIZE){
    //Bottom-level inclusive warp scan
    unsigned int warpResult = warpScanInclusive(idata, l_Data, WARP_SIZE);

    //Save top elements of each warp for exclusive warp scan
    //sync to wait for warp scans to complete (because l_Data is being overwritten)
    __syncthreads();

    int lid = threadIdx.x;
    if( (lid & (WARP_SIZE - 1)) == (WARP_SIZE - 1) )
      l_Data[lid >> LOG2_WARP_SIZE] = warpResult;

    //wait for warp scans to complete
    __syncthreads();
    if( lid < (WORKGROUP_SIZE / WARP_SIZE) ){
      //grab top warp elements
      unsigned int val = l_Data[lid] ;
      //calculate exclsive scan and write back to shared memory
      l_Data[lid] = warpScanExclusive(val, l_Data, size >> LOG2_WARP_SIZE);
    }

    //return updated warp scans with exclusive scan results
    __syncthreads();
    return warpResult + l_Data[lid >> LOG2_WARP_SIZE];
  }else{
    return warpScanInclusive(idata, l_Data, size);
  }
}

__device__
inline unsigned int scan1Exclusive(const unsigned int idata, 
                                   unsigned int* l_Data, const unsigned int size){
  return scan1Inclusive(idata, l_Data, size) - idata;
}
#endif


//Vector scan: the array to be scanned is stored
//in work-item private memory as uint4
__device__
inline uint4 scan4Inclusive(uint4 data4, 
                            unsigned int* l_Data, const unsigned int size){
  //Level-0 inclusive scan
  data4.y += data4.x;
  data4.z += data4.y;
  data4.w += data4.z;

  //Level-1 exclusive scan
  unsigned int val = scan1Inclusive(data4.w, l_Data, size / 4) - data4.w;

  return (data4 + make_uint4(val));
}

__device__
inline uint4 scan4Exclusive(uint4 data4, 
                            unsigned int* l_Data, const unsigned int size)
{
  return scan4Inclusive(data4, l_Data, size) - data4;
}


////////////////////////////////////////////////////////////////////////////////
// Scan kernels
////////////////////////////////////////////////////////////////////////////////
__global__  void scanExclusiveLocal1K(
            unsigned int*__restrict__ d_Dst,
      const unsigned int*__restrict__ d_Src,
      const unsigned int size)
{
    __shared__ unsigned int l_Data[2 * WORKGROUP_SIZE];
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    //Load data
    uint4 idata4 = reinterpret_cast<const uint4*>(d_Src)[i];

    //Calculate exclusive scan
    uint4 odata4 = scan4Exclusive(idata4, l_Data, size);

    //Write back
    reinterpret_cast<uint4*>(d_Dst)[i] = odata4;
}

//Exclusive scan of top elements of bottom-level scans (4 * THREADBLOCK_SIZE)
__global__ void scanExclusiveLocal2K(
            unsigned int*__restrict__ d_Buf,
            unsigned int*__restrict__ d_Dst,
      const unsigned int*__restrict__ d_Src,
      const unsigned int N,
      const unsigned int arrayLength)
{
    //Load top elements
    //Convert results of bottom-level scan back to inclusive
    //Skip loads and stores for inactive work-items of the work-group with highest index(pos >= N)

    __shared__ unsigned int l_Data[2 * WORKGROUP_SIZE];
    unsigned int data = 0;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < N)
      data = d_Dst[(4 * WORKGROUP_SIZE - 1) + (4 * WORKGROUP_SIZE) * i] + 
             d_Src[(4 * WORKGROUP_SIZE - 1) + (4 * WORKGROUP_SIZE) * i];

    //Compute
    unsigned int odata = scan1Exclusive(data, l_Data, arrayLength);

    //Avoid out-of-bound access
    if(i < N) d_Buf[i] = odata;
}

//Final step of large-array scan: combine basic inclusive scan with exclusive scan of top elements of input arrays
__global__ void uniformUpdateK(
      unsigned int*__restrict__ d_Data,
      unsigned int*__restrict__ d_Buf)
{
    __shared__ unsigned int buf[1];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 data4 = reinterpret_cast<uint4*>(d_Data)[i];
    if(threadIdx.x == 0)
      buf[0] = d_Buf[blockIdx.x];

    __syncthreads();
    data4 += make_uint4(buf[0]);

    reinterpret_cast<uint4*>(d_Data)[i] = data4;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/7: main.cu
// RELATIVE PATH: radixsort-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <chrono>
#include "RadixSort.h"
#include "Scan.h"

void makeRandomUintVector(unsigned int *a, unsigned int numElements, unsigned int keybits);
bool verifySortUint(unsigned int *keysSorted, 
    unsigned int *valuesSorted, 
    unsigned int *keysUnsorted, 
    unsigned int len);

int main(int argc, const char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int numIterations = atoi(argv[1]);

  const unsigned int numElements = 128*128*128*2;
  const int keybits = 32;  // bit size of uint 
  const int batchSize = 1; // only support a batch size of 1
  const unsigned int numBlocks = ((numElements % (CTA_SIZE * 4)) == 0) ? 
    (numElements / (CTA_SIZE * 4)) : (numElements / (CTA_SIZE * 4) + 1);

  // Check power-of-two factorization before the scan operations start
  unsigned int arrayLength = numElements/2/CTA_SIZE*16;
  unsigned int log2L;
  unsigned int factorizationRemainder = factorRadix2(log2L, arrayLength);
  assert(factorizationRemainder == 1);

  //Check supported size range
  assert((arrayLength >= MIN_LARGE_ARRAY_SIZE) && (arrayLength <= MAX_LARGE_ARRAY_SIZE));
  assert(arrayLength > MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE);

  //Check total batch size limit
  assert((batchSize * arrayLength) <= MAX_BATCH_ELEMENTS);

  // Alloc and init some data on the host, then alloc and init GPU buffer  
  unsigned int* h_keys       = (unsigned int*)malloc(numElements * sizeof(unsigned int));
  unsigned int* h_keysSorted = (unsigned int*)malloc(numElements * sizeof(unsigned int));
  makeRandomUintVector(h_keys, numElements, keybits);

#ifdef DEBUG
  printf("#elements: %u  #blocks: %u\n", numElements, numBlocks);
  for (int i = 0; i < numElements; i++) printf("init key %d: %x\n", i, h_keys[i]);
#endif

  unsigned int* d_keys;
  cudaMalloc((void**)&d_keys, numElements*sizeof(unsigned int));
  cudaMemcpy(d_keys, h_keys, numElements*sizeof(unsigned int), cudaMemcpyHostToDevice);
  
  unsigned int* d_tempKeys;
  cudaMalloc((void**)&d_tempKeys, numElements*sizeof(unsigned int));

  unsigned int* d_counters;
  cudaMalloc((void**)&d_counters, WARP_SIZE*numBlocks*sizeof(unsigned int));

  unsigned int* d_countersSum;
  cudaMalloc((void**)&d_countersSum, WARP_SIZE*numBlocks*sizeof(unsigned int));

  unsigned int* d_blockOffsets;
  cudaMalloc((void**)&d_blockOffsets, WARP_SIZE*numBlocks*sizeof(unsigned int));

  // Allocate the buffer once though it is internally used by the scan operations
  unsigned int* d_buffer;  
  cudaMalloc((void**)&d_buffer, sizeof(unsigned int) * 
             (arrayLength / MAX_WORKGROUP_INCLUSIVE_SCAN_SIZE));

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < numIterations; i++)
  {
    radixSortKeys(d_keys, d_tempKeys, d_counters, d_blockOffsets, d_countersSum, 
                  d_buffer, numElements, keybits, batchSize);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of radixsort: %f (s)\n", (time * 1e-9f) / numIterations);

  // copy sorted keys to CPU 
  cudaMemcpy(h_keysSorted, d_keys, numElements*sizeof(unsigned int), cudaMemcpyDeviceToHost);

#ifdef DEBUG
  for (int i = 0; i < numElements; i++) printf("sorted key %d: %x\n", i, h_keysSorted[i]);
#endif

  // Check results
  bool passed = true;
  passed &= verifySortUint(h_keysSorted, NULL, h_keys, numElements);

  free(h_keys);
  free(h_keysSorted);
  cudaFree(d_keys);
  cudaFree(d_tempKeys);
  cudaFree(d_counters);
  cudaFree(d_countersSum);
  cudaFree(d_blockOffsets);
  cudaFree(d_buffer);

  // finish
  if (passed)
    printf("PASS\n");
  else 
    printf("FAIL\n");

  return 0;
}

void makeRandomUintVector(unsigned int *a, unsigned int numElements, unsigned int keybits)
{
  // Fill up with some random data
  int keyshiftmask = 0;
  if (keybits > 16) keyshiftmask = (1 << (keybits - 16)) - 1;
  int keymask = 0xffff;
  if (keybits < 16) keymask = (1 << keybits) - 1;

  srand(95123);
  for(unsigned int i=0; i < numElements; ++i)   
  { 
    a[i] = ((rand() & keyshiftmask)<<16) | (rand() & keymask); 
  }
}

// assumes the values were initially indices into the array, for simplicity of 
// checking correct order of values
bool verifySortUint(unsigned int *keysSorted, 
    unsigned int *valuesSorted, 
    unsigned int *keysUnsorted, 
    unsigned int len)
{
  bool passed = true;
  for(unsigned int i=0; i<len-1; ++i)
  {
    if( (keysSorted[i])>(keysSorted[i+1]) )
    {
      printf("Unordered key[%d]: %d > key[%d]: %d\n", i, keysSorted[i], i+1, keysSorted[i+1]);
      passed = false;
      break;
    }
  }

  if (valuesSorted)
  {
    for(unsigned int i=0; i<len; ++i)
    {
      if( keysUnsorted[valuesSorted[i]] != keysSorted[i] )
      {
        printf("Incorrectly sorted value[%u] (%u): %u != %u\n", 
            i, valuesSorted[i], keysUnsorted[valuesSorted[i]], keysSorted[i]);
        passed = false;
        break;
      }
    }
  }

  return passed;
}


