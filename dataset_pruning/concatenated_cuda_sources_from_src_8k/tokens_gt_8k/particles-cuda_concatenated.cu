================================================================================
PROGRAM: particles-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: bitonicSort.cu
// RELATIVE PATH: particles-cuda/bitonicSort.cu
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

#include <cstdio>
#include <cassert>
#include <cuda.h>

#define LOCAL_SIZE_LIMIT 512U

#include "bitonicSort_kernels.cu"

static unsigned int factorRadix2(unsigned int& log2L, unsigned int L){
  if(!L){
    log2L = 0;
    return 0;
  }else{
    for(log2L = 0; (L & 1) == 0; L >>= 1, log2L++);
    return L;
  }
}

void bitonicSort(
    unsigned int *d_dstKey,
    unsigned int *d_dstVal,
    unsigned int *d_srcKey,
    unsigned int *d_srcVal,
    unsigned int batch,
    unsigned int arrayLength,
    unsigned int dir)
{
  if(arrayLength < 2) return;

  //Only power-of-two array lengths are supported so far
  unsigned int log2L;
  unsigned int factorizationRemainder = factorRadix2(log2L, arrayLength);
  assert(factorizationRemainder == 1);

  dir = (dir != 0);

  size_t localWorkSize, globalWorkSize;

  if(arrayLength <= LOCAL_SIZE_LIMIT)
  {
    assert( (batch * arrayLength) % LOCAL_SIZE_LIMIT == 0 );

    //Launch bitonicSortLocal
    localWorkSize  = LOCAL_SIZE_LIMIT / 2;
    globalWorkSize = batch * arrayLength / 2;
    dim3 bs_gws (globalWorkSize/localWorkSize);
    dim3 bs_lws (localWorkSize);

    bitonicSortLocal<<<bs_gws, bs_lws>>>(
        d_dstKey,  
        d_dstVal,  
        d_srcKey,  
        d_srcVal,  
        arrayLength,
        dir);
  }
  else
  {
    //Launch bitonicSortLocal1
    localWorkSize  = LOCAL_SIZE_LIMIT / 2;
    globalWorkSize = batch * arrayLength / 2;
    dim3 bs1_gws (globalWorkSize/localWorkSize);
    dim3 bs1_lws (localWorkSize);
    bitonicSortLocal1<<<bs1_gws, bs1_lws>>>(
        d_dstKey,
        d_dstVal,
        d_srcKey,
        d_srcVal);

    for(unsigned int size = 2 * LOCAL_SIZE_LIMIT; size <= arrayLength; size <<= 1)
    {
      for(unsigned stride = size / 2; stride > 0; stride >>= 1)
      {
        if(stride >= LOCAL_SIZE_LIMIT)
        {
          //Launch bitonicMergeGlobal
          localWorkSize  = LOCAL_SIZE_LIMIT / 4;
          globalWorkSize = batch * arrayLength / 2;
          dim3 bmg_gws (globalWorkSize/localWorkSize);
          dim3 bmg_lws (localWorkSize);

          bitonicMergeGlobal<<<bmg_gws, bmg_lws>>>(
              d_dstKey,
              d_dstVal,
              d_dstKey,
              d_dstVal,
              arrayLength,
              size,
              stride,
              dir);
        }
        else
        {
          //Launch bitonicMergeLocal
          localWorkSize  = LOCAL_SIZE_LIMIT / 2;
          globalWorkSize = batch * arrayLength / 2;

          dim3 bml_gws (globalWorkSize/localWorkSize);
          dim3 bml_lws (localWorkSize);

          assert(stride < LOCAL_SIZE_LIMIT);
          bitonicMergeLocal<<<bml_gws, bml_lws>>>(
              d_dstKey,
              d_dstVal,
              d_dstKey,
              d_dstVal,
              arrayLength,
              size,
              stride,
              dir);
          break;
        }
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: bitonicSort_kernels.cu
// RELATIVE PATH: particles-cuda/bitonicSort_kernels.cu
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

__device__
inline void ComparatorPrivate(
    unsigned int *keyA,
    unsigned int *valA,
    unsigned int *keyB,
    unsigned int *valB,
    unsigned int dir)
{
  if( (*keyA > *keyB) == dir ){
    unsigned int t;
    t = *keyA; *keyA = *keyB; *keyB = t;
    t = *valA; *valA = *valB; *valB = t;
  }
}

__device__
inline void ComparatorLocal(
    unsigned int* keyA,
    unsigned int* valA,
    unsigned int* keyB,
    unsigned int* valB,
    const unsigned int dir)
{
  if( (*keyA > *keyB) == dir ){
    unsigned int t;
    t = *keyA; *keyA = *keyB; *keyB = t;
    t = *valA; *valA = *valB; *valB = t;
  }
}

////////////////////////////////////////////////////////////////////////////////
// Monolithic bitonic sort kernel for short arrays fitting into local memory
////////////////////////////////////////////////////////////////////////////////
__global__ void bitonicSortLocal(
    unsigned int*__restrict__ d_DstKey,
    unsigned int*__restrict__ d_DstVal,
    const unsigned int*__restrict__ d_SrcKey,
    const unsigned int*__restrict__ d_SrcVal,
    const unsigned int arrayLength,
    const unsigned int dir)
{
  __shared__  unsigned int l_key[LOCAL_SIZE_LIMIT];
  __shared__  unsigned int l_val[LOCAL_SIZE_LIMIT];

  //Offset to the beginning of subbatch and load data
  d_SrcKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_SrcVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  l_key[threadIdx.x +                      0] = d_SrcKey[                     0];
  l_val[threadIdx.x +                      0] = d_SrcVal[                     0];
  l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcKey[(LOCAL_SIZE_LIMIT / 2)];
  l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcVal[(LOCAL_SIZE_LIMIT / 2)];

  for(unsigned int size = 2; size < arrayLength; size <<= 1){
    //Bitonic merge
    unsigned int ddd = dir ^ ( (threadIdx.x & (size / 2)) != 0 );
    for(unsigned int stride = size / 2; stride > 0; stride >>= 1){
      __syncthreads();
      unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
      ComparatorLocal(
          &l_key[pos +      0], &l_val[pos +      0],
          &l_key[pos + stride], &l_val[pos + stride],
          ddd);
    }
  }

  //ddd == dir for the last bitonic merge step
  {
    for(unsigned int stride = arrayLength / 2; stride > 0; stride >>= 1){
      __syncthreads();
      unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
      ComparatorLocal(
          &l_key[pos +      0], &l_val[pos +      0],
          &l_key[pos + stride], &l_val[pos + stride],
          dir);
    }
  }

  __syncthreads();
  d_DstKey[                     0] = l_key[threadIdx.x +                      0];
  d_DstVal[                     0] = l_val[threadIdx.x +                      0];
  d_DstKey[(LOCAL_SIZE_LIMIT / 2)] = l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
  d_DstVal[(LOCAL_SIZE_LIMIT / 2)] = l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
}

////////////////////////////////////////////////////////////////////////////////
// Bitonic sort kernel for large arrays (not fitting into local memory)
////////////////////////////////////////////////////////////////////////////////
//Bottom-level bitonic sort
//Almost the same as bitonicSortLocal with the only exception
//of even / odd subarrays (of LOCAL_SIZE_LIMIT points) being
//sorted in opposite directions
__global__ void bitonicSortLocal1(
    unsigned int*__restrict__ d_DstKey,
    unsigned int*__restrict__ d_DstVal,
    const unsigned int*__restrict__ d_SrcKey,
    const unsigned int*__restrict__ d_SrcVal)
{
  __shared__ unsigned int l_key[LOCAL_SIZE_LIMIT];
  __shared__ unsigned int l_val[LOCAL_SIZE_LIMIT];

  //Offset to the beginning of subarray and load data
  d_SrcKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_SrcVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  l_key[threadIdx.x +                      0] = d_SrcKey[                     0];
  l_val[threadIdx.x +                      0] = d_SrcVal[                     0];
  l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcKey[(LOCAL_SIZE_LIMIT / 2)];
  l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcVal[(LOCAL_SIZE_LIMIT / 2)];

  unsigned int comparatorI = (blockIdx.x * blockDim.x + threadIdx.x) & ((LOCAL_SIZE_LIMIT / 2) - 1);

  for(unsigned int size = 2; size < LOCAL_SIZE_LIMIT; size <<= 1){
    //Bitonic merge
    unsigned int ddd = (comparatorI & (size / 2)) != 0;
    for(unsigned int stride = size / 2; stride > 0; stride >>= 1){
      __syncthreads();
      unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
      ComparatorLocal(
          &l_key[pos +      0], &l_val[pos +      0],
          &l_key[pos + stride], &l_val[pos + stride],
          ddd
               );
    }
  }

  //Odd / even arrays of LOCAL_SIZE_LIMIT elements
  //sorted in opposite directions
  {
    unsigned int ddd = (blockIdx.x & 1);
    for(unsigned int stride = LOCAL_SIZE_LIMIT / 2; stride > 0; stride >>= 1){
      __syncthreads();
      unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
      ComparatorLocal(
          &l_key[pos +      0], &l_val[pos +      0],
          &l_key[pos + stride], &l_val[pos + stride],
          ddd
               );
    }
  }

  __syncthreads();
  d_DstKey[                     0] = l_key[threadIdx.x +                      0];
  d_DstVal[                     0] = l_val[threadIdx.x +                      0];
  d_DstKey[(LOCAL_SIZE_LIMIT / 2)] = l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
  d_DstVal[(LOCAL_SIZE_LIMIT / 2)] = l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
}

//Bitonic merge iteration for 'stride' >= LOCAL_SIZE_LIMIT
__global__ void bitonicMergeGlobal(
    unsigned int*__restrict__ d_DstKey,
    unsigned int*__restrict__ d_DstVal,
    const unsigned int*__restrict__ d_SrcKey,
    const unsigned int*__restrict__ d_SrcVal,
    const unsigned int arrayLength,
    const unsigned int size,
    const unsigned int stride,
    const unsigned int dir)
{
  unsigned int global_comparatorI = blockIdx.x * blockDim.x + threadIdx.x;
  unsigned int        comparatorI = global_comparatorI & (arrayLength / 2 - 1);

  //Bitonic merge
  unsigned int ddd = dir ^ ( (comparatorI & (size / 2)) != 0 );
  unsigned int pos = 2 * global_comparatorI - (global_comparatorI & (stride - 1));

  unsigned int keyA = d_SrcKey[pos +      0];
  unsigned int valA = d_SrcVal[pos +      0];
  unsigned int keyB = d_SrcKey[pos + stride];
  unsigned int valB = d_SrcVal[pos + stride];

  ComparatorPrivate(
      &keyA, &valA,
      &keyB, &valB,
      ddd);

  d_DstKey[pos +      0] = keyA;
  d_DstVal[pos +      0] = valA;
  d_DstKey[pos + stride] = keyB;
  d_DstVal[pos + stride] = valB;
}

//Combined bitonic merge steps for
//'size' > LOCAL_SIZE_LIMIT and 'stride' = [1 .. LOCAL_SIZE_LIMIT / 2]
__global__ void bitonicMergeLocal(
    unsigned int*__restrict__ d_DstKey,
    unsigned int*__restrict__ d_DstVal,
    const unsigned int*__restrict__ d_SrcKey,
    const unsigned int*__restrict__ d_SrcVal,
    const unsigned int arrayLength,
    const unsigned int size,
    unsigned int stride,
    const unsigned int dir)
{
  __shared__ unsigned int l_key[LOCAL_SIZE_LIMIT];
  __shared__ unsigned int l_val[LOCAL_SIZE_LIMIT];

  d_SrcKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_SrcVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstKey += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  d_DstVal += blockIdx.x * LOCAL_SIZE_LIMIT + threadIdx.x;
  l_key[threadIdx.x +                      0] = d_SrcKey[                     0];
  l_val[threadIdx.x +                      0] = d_SrcVal[                     0];
  l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcKey[(LOCAL_SIZE_LIMIT / 2)];
  l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)] = d_SrcVal[(LOCAL_SIZE_LIMIT / 2)];

  //Bitonic merge
  unsigned int comparatorI = (blockIdx.x * blockDim.x + threadIdx.x) & ((arrayLength / 2) - 1);
  unsigned int         ddd = dir ^ ( (comparatorI & (size / 2)) != 0 );
  for(; stride > 0; stride >>= 1){
    __syncthreads();
    unsigned int pos = 2 * threadIdx.x - (threadIdx.x & (stride - 1));
    ComparatorLocal(
        &l_key[pos +      0], &l_val[pos +      0],
        &l_key[pos + stride], &l_val[pos + stride],
        ddd);
  }

  __syncthreads();
  d_DstKey[                     0] = l_key[threadIdx.x +                      0];
  d_DstVal[                     0] = l_val[threadIdx.x +                      0];
  d_DstKey[(LOCAL_SIZE_LIMIT / 2)] = l_key[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
  d_DstVal[(LOCAL_SIZE_LIMIT / 2)] = l_val[threadIdx.x + (LOCAL_SIZE_LIMIT / 2)];
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: main.cu
// RELATIVE PATH: particles-cuda/main.cu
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

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "particles.h"

#define MAX_EPSILON_ERROR 5.00f
#define THRESHOLD         0.30f
#define GRID_SIZE         64
#define NUM_PARTICLES     16384

// Simulation parameters
const float timestep = 0.5f;              // Time slice for re-computation iteration
//const float gravity = 0.0005f;            // Strength of gravity
//const float damping = 1.0f;
const float fParticleRadius = 0.023f;     // Radius of individual particles
const float fColliderRadius = 0.17f;      // Radius of collider for interacting with particles in 'm' mode
//const float collideSpring = 0.4f;         // Elastic spring constant for impact between particles
//const float collideDamping = 0.025f;      // Inelastic loss component for impact between particles
//const float collideShear = 0.12f;         // Friction constant for particles in contact
//const float collideAttraction = 0.0012f;  // Attraction between particles (~static or Van der Waals) 


inline float frand(void){
  return (float)rand() / (float)RAND_MAX;
}

void initGrid(float *hPos, float *hVel, float particleRadius, float spacing, 
    unsigned int numParticles)
{
  float jitter = particleRadius * 0.01f;
  unsigned int s = (int) ceilf(powf((float) numParticles, 1.0f / 3.0f));
  unsigned int gridSize[3];
  gridSize[0] = gridSize[1] = gridSize[2] = s;

  srand(1973);
  for(unsigned int z=0; z<gridSize[2]; z++) 
  {
    for(unsigned int y=0; y<gridSize[1]; y++) 
    {
      for(unsigned int x=0; x<gridSize[0]; x++) 
      {
        unsigned int i = (z * gridSize[0] * gridSize[1]) + (y * gridSize[1]) + x;
        if (i < numParticles) 
        {
          hPos[i * 4] = (spacing * x) + particleRadius - 1.0f + (frand() * 2.0f - 1.0f) * jitter;
          hPos[i * 4 + 1] = (spacing * y) + particleRadius - 1.0f + (frand() * 2.0f - 1.0f) * jitter;
          hPos[i * 4 + 2] = (spacing * z) + particleRadius - 1.0f + (frand() * 2.0f - 1.0f) * jitter;
          hPos[i * 4 + 3] = 1.0f;
          hVel[i * 4] = 0.0f;
          hVel[i * 4 + 1] = 0.0f;
          hVel[i * 4 + 2] = 0.0f;
          hVel[i * 4 + 3] = 0.0f;
        }
      }
    }
  }
}

// Main program
int main(int argc, char** argv) 
{
  if (argc != 2) {
    printf("Usage: %s <iterations>\n", argv[0]);
    return 1;
  }
  const int iterations = atoi(argv[1]);               // Number of iterations
  unsigned int numParticles = NUM_PARTICLES;
  unsigned int gridDim = GRID_SIZE;

  // Set and log grid size and particle count, after checking optional command-line inputs
  uint3 gridSize;
  gridSize.x = gridSize.y = gridSize.z = gridDim;
  unsigned int numGridCells = gridSize.x * gridSize.y * gridSize.z;

  // set simulation parameters
  simParams_t params;
  params.gridSize = gridSize;
  params.numCells = numGridCells;
  params.numBodies = numParticles;
  params.particleRadius = fParticleRadius; 
  params.colliderPos = {1.2f, -0.8f, 0.8f};
  params.colliderRadius = fColliderRadius;

  params.worldOrigin = {1.0f, -1.0f, -1.0f};
  float cellSize = params.particleRadius * 2.0f;  // cell size equal to particle diameter
  params.cellSize = {cellSize, cellSize, cellSize};

  params.spring = 0.5f;
  params.damping = 0.02f;
  params.shear = 0.1f;
  params.attraction = 0.0f;
  params.boundaryDamping = -0.5f;

  params.gravity = {0.0f, -0.0003f, 0.0f};
  params.globalDamping = 1.0f;

  printf(" grid: %d x %d x %d = %d cells\n", gridSize.x, gridSize.y, gridSize.z, numGridCells);
  printf(" particles: %d\n\n", numParticles);

  float* hPos          = (float*)malloc(numParticles * 4 * sizeof(float));
  float* hVel          = (float*)malloc(numParticles * 4 * sizeof(float));
  float* hReorderedPos = (float*)malloc(numParticles * 4 * sizeof(float));
  float* hReorderedVel = (float*)malloc(numParticles * 4 * sizeof(float));
  unsigned int* hHash      = (unsigned int*)malloc(numParticles * sizeof(unsigned int));
  unsigned int* hIndex     = (unsigned int*)malloc(numParticles * sizeof(unsigned int));
  unsigned int* hCellStart = (unsigned int*)malloc(numGridCells * sizeof(unsigned int));
  unsigned int* hCellEnd   = (unsigned int*)malloc(numGridCells * sizeof(unsigned int));

  // configure grid 
  initGrid(hPos, hVel, params.particleRadius, params.particleRadius * 2.0f, numParticles);

  float4* dPos;
  cudaMalloc((void**)&dPos, numParticles * sizeof(float4));
  cudaMemcpy(dPos, (float4*)hPos, numParticles * sizeof(float4), cudaMemcpyHostToDevice);

  float4* dVel;
  cudaMalloc((void**)&dVel, numParticles * sizeof(float4));
  cudaMemcpy(dVel, (float4*)hVel, numParticles * sizeof(float4), cudaMemcpyHostToDevice);

  float4* dReorderedPos; 
  cudaMalloc((void**)&dReorderedPos, numParticles * sizeof(float4));
  cudaMemcpy(dReorderedPos, (float4*)hReorderedPos, 
      numParticles * sizeof(float4), cudaMemcpyHostToDevice);

  float4* dReorderedVel;
  cudaMalloc((void**)&dReorderedVel, numParticles * sizeof(float4));
  cudaMemcpy(dReorderedVel, (float4*)hReorderedVel, 
      numParticles * sizeof(float4), cudaMemcpyHostToDevice);

  unsigned int* dHash;
  cudaMalloc((void**)&dHash, numParticles * sizeof(unsigned int));
  unsigned int* dIndex;
  cudaMalloc((void**)&dIndex, numParticles * sizeof(unsigned int));

  unsigned int* dCellStart;
  cudaMalloc((void**)&dCellStart, numGridCells * sizeof(unsigned int));

  unsigned int* dCellEnd;
  cudaMalloc((void**)&dCellEnd, numGridCells * sizeof(unsigned int));

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < iterations; i++)
  {
    integrateSystem(
        dPos,
        dVel,
        params,
        timestep,
        numParticles);

    calcHash(
        dHash,
        dIndex,
        dPos,
        params,
        numParticles);

    bitonicSort(dHash, dIndex, dHash, dIndex, 1, numParticles, 0);

    //Find start and end of each cell and
    //Reorder particle data for better cache coherency
    findCellBoundsAndReorder(
        dCellStart,
        dCellEnd,
        dReorderedPos,
        dReorderedVel,
        dHash,
        dIndex,
        dPos,
        dVel,
        numParticles,
        numGridCells);

    collide(
        dVel,
        dReorderedPos,
        dReorderedVel,
        dIndex,
        dCellStart,
        dCellEnd,
        params,
        numParticles,
        numGridCells);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Total execution time of %d loop iterations: %f (s)\n", iterations, time * 1e-9f);
  printf("Average execution time of a loop iteration: %f (us)\n", (time * 1e-3f) / iterations);

#ifdef DEBUG
  // results should not differ much from those in CUDA SDK 5_Simulation/particles
  // Note the values of certain simulation parameters must be the same
  cudaMemcpy((float4*)hVel, dVel, numParticles * sizeof(float4), cudaMemcpyDeviceToHost);
  cudaMemcpy((float4*)hPos, dPos, numParticles * sizeof(float4), cudaMemcpyDeviceToHost);
  for (unsigned int i = 0; i < numParticles; i++) {
    printf("%d: ", i);
    printf("pos: (%.4f, %.4f, %.4f, %.4f)\n",
        hPos[4*i], hPos[4*i+1], hPos[4*i+2], hPos[4*i+3]);
    printf("vel: (%.4f, %.4f, %.4f, %.4f)\n",
        hVel[4*i], hVel[4*i+1], hVel[4*i+2], hVel[4*i+3]);
  }
#endif

  free(hPos         );
  free(hVel         );
  free(hReorderedPos);
  free(hReorderedVel);
  free(hHash        );
  free(hIndex       );
  free(hCellStart   );
  free(hCellEnd     );
  cudaFree(dPos);
  cudaFree(dVel);
  cudaFree(dReorderedPos); 
  cudaFree(dReorderedVel);
  cudaFree(dHash);
  cudaFree(dIndex);
  cudaFree(dCellStart);
  cudaFree(dCellEnd);

  return EXIT_SUCCESS;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: particles.cu
// RELATIVE PATH: particles-cuda/particles.cu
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

//Standard utilities and systems includes
#include <stdio.h>
#include <cuda.h>
#include "particles.h"
#include "particles_kernels.cu"

//Simulation parameters

static const size_t wgSize = 64;

static size_t uSnap(size_t a, size_t b){
  return ((a % b) == 0) ? a : (a - (a % b) + b);
}

void integrateSystem(
    float4* d_Pos,
    float4* d_Vel,
    const simParams_t &params,
    const float deltaTime,
    const unsigned int numParticles)
{
  size_t globalWorkSize = uSnap(numParticles, wgSize);
  dim3 gws (globalWorkSize/wgSize);
  dim3 lws (wgSize);

  integrateSystemK<<<gws, lws>>>(d_Pos, d_Vel, params, deltaTime, numParticles);
}

void calcHash(
    unsigned int *d_Hash,
    unsigned int *d_Index,
    float4 *d_Pos,
    const simParams_t &params,
    const int numParticles)
{
  size_t globalWorkSize = uSnap(numParticles, wgSize);
  dim3 gws (globalWorkSize/wgSize);
  dim3 lws (wgSize);

  calcHashK<<<gws, lws>>>(d_Hash, d_Index, d_Pos, params, numParticles);
}

void memSet(
    unsigned int* d_Data,
    unsigned int val,
    unsigned int N)
{
  size_t globalWorkSize = uSnap(N, wgSize);

  dim3 gws (globalWorkSize/wgSize);
  dim3 lws (wgSize);

  memSetK<<<gws, lws>>>(d_Data, val, N);
}

void findCellBoundsAndReorder(
    unsigned int* d_CellStart,
    unsigned int* d_CellEnd,
    float4 *d_ReorderedPos,
    float4 *d_ReorderedVel,
    unsigned int *d_Hash,
    unsigned int *d_Index,
    float4 *d_Pos,
    float4 *d_Vel,
    const unsigned int numParticles,
    const unsigned int numCells)
{
  memSet(d_CellStart, 0xFFFFFFFFU, numCells);

  size_t globalWorkSize = uSnap(numParticles, wgSize);
  dim3 gws (globalWorkSize/wgSize);
  dim3 lws (wgSize);

  findCellBoundsAndReorderK<<<gws, lws, (wgSize+1)*sizeof(unsigned int)>>>(
      d_CellStart,
      d_CellEnd, 
      d_ReorderedPos,
      d_ReorderedVel, 
      d_Hash, 
      d_Index, 
      d_Pos, 
      d_Vel,
      numParticles);
}

void collide(
    float4 *d_Vel,
    float4 *d_ReorderedPos,
    float4 *d_ReorderedVel,
    unsigned int *d_Index,
    unsigned int *d_CellStart,
    unsigned int *d_CellEnd,
    const simParams_t &params,
    const unsigned int   numParticles,
    const unsigned int   numCells)
{
  size_t globalWorkSize = uSnap(numParticles, wgSize);

  dim3 gws (globalWorkSize/wgSize);
  dim3 lws (wgSize);

  collideK<<<gws, lws>>>(d_Vel, d_ReorderedPos, d_ReorderedVel, 
      d_Index, d_CellStart, d_CellEnd, 
      params, numParticles);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: particles.h
// RELATIVE PATH: particles-cuda/particles.h
////////////////////////////////////////////////////////////////////////////////

#ifndef PARTICLES_H
#define PARTICLES_H

#define UMAD(a, b, c)  ( (a) * (b) + (c) )

//Simulation parameters
typedef struct{
    float3 colliderPos;
    float  colliderRadius;

    float3 gravity;
    float globalDamping;
    float particleRadius;

    uint3 gridSize;
    unsigned int numCells;
    float3 worldOrigin;
    float3 cellSize;

    unsigned int numBodies;
    unsigned int maxParticlesPerCell;

    float spring;
    float damping;
    float shear;
    float attraction;
    float boundaryDamping;
} simParams_t;

void integrateSystem(
    float4* d_Pos,
    float4* d_Vel,
    const simParams_t &params,
    const float deltaTime,
    const unsigned int numParticles);

void calcHash(
    unsigned int* d_Hash,
    unsigned int* d_Index,
    float4* d_Pos,
    const simParams_t &params,
    const int numParticles);

void memSet(
    unsigned int* d_Data,
    unsigned int val,
    unsigned int N);

void findCellBoundsAndReorder(
    unsigned int* d_CellStart,
    unsigned int* d_CellEnd,
    float4* d_ReorderedPos,
    float4* d_ReorderedVel,
    unsigned int* d_Hash,
    unsigned int* d_Index,
    float4* d_Pos,
    float4* d_Vel,
    const unsigned int numParticles,
    const unsigned int numCells);

void collide(
    float4* d_Vel,
    float4* d_ReorderedPos,
    float4* d_ReorderedVel,
    unsigned int* d_Index,
    unsigned int* d_CellStart,
    unsigned int* d_CellEnd,
    const simParams_t &params,
    const unsigned int   numParticles,
    const unsigned int   numCells);

void bitonicSort(
    unsigned int* d_DstKey,
    unsigned int* d_DstVal,
    unsigned int* d_SrcKey,
    unsigned int* d_SrcVal,
    unsigned int batch,
    unsigned int arrayLength,
    unsigned int dir);
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: particles_kernels.cu
// RELATIVE PATH: particles-cuda/particles_kernels.cu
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
inline __device__ void operator+=(float4 &a, float4 b)
{
  a.x += b.x;
  a.y += b.y;
  a.z += b.z;
  a.w += b.w;
}

inline __device__ float4 operator+(float4 a, float4 b)
{
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}

inline __device__ int4 operator+(int4 a, int4 b)
{
  return make_int4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}

inline __device__ float4 operator*(float4 a, float4 b)
{
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w);
}

inline __device__ float4 operator-(float4 a, float4 b)
{
  return make_float4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}

inline __device__ float4 operator*(float4 a, float b)
{
  return make_float4(a.x * b, a.y * b, a.z * b,  a.w * b);
}

inline __device__ float4 operator*(float b, float4 a)
{
  return make_float4(b * a.x, b * a.y, b * a.z, b * a.w);
}

inline __device__ void operator*=(float4 &a, const float b)
{
  a.x *= b;
  a.y *= b;
  a.z *= b;
  a.w *= b;
}

////////////////////////////////////////////////////////////////////////////////
// Euler integration
////////////////////////////////////////////////////////////////////////////////
__global__ void integrateSystemK(
    float4*__restrict__ d_Pos,  //input/output
    float4*__restrict__ d_Vel,  //input/output
    const simParams_t params,
    const float deltaTime,
    const unsigned int numParticles)
{
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if(index >= numParticles) return;

  float4 pos = d_Pos[index];
  float4 vel = d_Vel[index];

  pos.w = 1.0f;
  vel.w = 0.0f;

  //Gravity
  float4 g = {params.gravity.x, params.gravity.y, params.gravity.z, 0};
  vel += g * deltaTime;
  vel *= params.globalDamping;

  //Advance pos
  pos += vel * deltaTime;

  //printf("before %d %3.f %3.f %3.f\n", index, pos.x, pos.y, pos.z);

  //Collide with cube
  if(pos.x < -1.0f + params.particleRadius){
    pos.x = -1.0f + params.particleRadius;
    vel.x *= params.boundaryDamping;
  }
  if(pos.x > 1.0f - params.particleRadius){
    pos.x = 1.0f - params.particleRadius;
    vel.x *= params.boundaryDamping;
  }

  if(pos.y < -1.0f + params.particleRadius){
    pos.y = -1.0f + params.particleRadius;
    vel.y *= params.boundaryDamping;
  }
  if(pos.y > 1.0f - params.particleRadius){
    pos.y = 1.0f - params.particleRadius;
    vel.y *= params.boundaryDamping;
  }

  if(pos.z < -1.0f + params.particleRadius){
    pos.z = -1.0f + params.particleRadius;
    vel.z *= params.boundaryDamping;
  }
  if(pos.z > 1.0f - params.particleRadius){
    pos.z = 1.0f - params.particleRadius;
    vel.z *= params.boundaryDamping;
  }

  //Store new position and velocity
  d_Pos[index] = pos;
  d_Vel[index] = vel;
  //printf("after %d %3.f %3.f %3.f\n", index, pos.x, pos.y, pos.z);
}

////////////////////////////////////////////////////////////////////////////////
// Save particle grid cell hashes and indices
////////////////////////////////////////////////////////////////////////////////
__device__
int4 getGridPos(const float4 p, const simParams_t &params)
{
  int4 gridPos;
  gridPos.x = (int)floor((p.x - params.worldOrigin.x) / params.cellSize.x);
  gridPos.y = (int)floor((p.y - params.worldOrigin.y) / params.cellSize.y);
  gridPos.z = (int)floor((p.z - params.worldOrigin.z) / params.cellSize.z);
  gridPos.w = 0;
  return gridPos;
}

//Calculate address in grid from position (clamping to edges)
__device__
unsigned int getGridHash(int4 gridPos, const simParams_t &params)
{
  //Wrap addressing, assume power-of-two grid dimensions
  gridPos.x = gridPos.x & (params.gridSize.x - 1);
  gridPos.y = gridPos.y & (params.gridSize.y - 1);
  gridPos.z = gridPos.z & (params.gridSize.z - 1);
  return UMAD( UMAD(gridPos.z, params.gridSize.y, gridPos.y), params.gridSize.x, gridPos.x );
}

//Calculate grid hash value for each particle
__global__ void calcHashK(
    unsigned int*__restrict__ d_Hash, //output
    unsigned int*__restrict__ d_Index, //output
    const float4*__restrict__ d_Pos, //input: positions
    const simParams_t params,
    unsigned int numParticles)
{
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if(index >= numParticles) return;

  float4 p = d_Pos[index];

  //Get address in grid
  int4  gridPos = getGridPos(p, params);
  unsigned int gridHash = getGridHash(gridPos, params);

  //Store grid hash and particle index
  d_Hash[index] = gridHash;
  d_Index[index] = index;
}

////////////////////////////////////////////////////////////////////////////////
// Find cell bounds and reorder positions+velocities by sorted indices
////////////////////////////////////////////////////////////////////////////////
__global__ void memSetK(
    unsigned int* d_Data,
    const unsigned int val,
    const unsigned int N)
{
  unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
  if(i < N) d_Data[i] = val;
}

__global__ void findCellBoundsAndReorderK(
    unsigned int*__restrict__ d_CellStart,     //output: cell start index
    unsigned int*__restrict__ d_CellEnd,       //output: cell end index
    float4*__restrict__ d_ReorderedPos,  //output: reordered by cell hash positions
    float4*__restrict__ d_ReorderedVel,  //output: reordered by cell hash velocities
    const unsigned int*__restrict__ d_Hash,    //input: sorted grid hashes
    const unsigned int*__restrict__ d_Index,   //input: particle indices sorted by hash
    const float4*__restrict__ d_Pos,     //input: positions array sorted by hash
    const float4*__restrict__ d_Vel,     //input: velocity array sorted by hash
    const unsigned int numParticles)
{
  unsigned int hash;
  const unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  const unsigned int lid = threadIdx.x;

  extern __shared__ unsigned int localHash[];

  //Handle case when no. of particles not multiple of block size
  if(index < numParticles){
    hash = d_Hash[index];

    //Load hash data into local memory so that we can look 
    //at neighboring particle's hash value without loading
    //two hash values per thread
    localHash[lid + 1] = hash;

    //First thread in block must load neighbor particle hash
    if(index > 0 && lid == 0)
      localHash[0] = d_Hash[index - 1];
  }

  __syncthreads();

  if(index < numParticles){
    //Border case
    if(index == 0)
      d_CellStart[hash] = 0;

    //Main case
    else{
      if(hash != localHash[lid])
        d_CellEnd[localHash[lid]]  = d_CellStart[hash] = index;
    };

    //Another border case
    if(index == numParticles - 1)
      d_CellEnd[hash] = numParticles;


    //Now use the sorted index to reorder the pos and vel arrays
    unsigned int sortedIndex = d_Index[index];
    float4 pos = d_Pos[sortedIndex];
    float4 vel = d_Vel[sortedIndex];

    d_ReorderedPos[index] = pos;
    d_ReorderedVel[index] = vel;
  }
}

////////////////////////////////////////////////////////////////////////////////
// Process collisions (calculate accelerations)
////////////////////////////////////////////////////////////////////////////////
__device__
float4 collideSpheres(
    float4 posA,
    float4 posB,
    float4 velA,
    float4 velB,
    float radiusA,
    float radiusB,
    float spring,
    float damping,
    float shear,
    float attraction)
{
  //Calculate relative position
  float4     relPos = {posB.x - posA.x, posB.y - posA.y, posB.z - posA.z, 0};
  float        dist = sqrt(relPos.x * relPos.x + relPos.y * relPos.y + relPos.z * relPos.z);
  float collideDist = radiusA + radiusB;

  float4 force = {0, 0, 0, 0};
  if(dist < collideDist){
    float4 norm = {relPos.x / dist, relPos.y / dist, relPos.z / dist, 0};

    //Relative velocity
    float4 relVel = {velB.x - velA.x, velB.y - velA.y, velB.z - velA.z, 0};

    //Relative tangential velocity
    float relVelDotNorm = relVel.x * norm.x + relVel.y * norm.y + relVel.z * norm.z;
    float4 tanVel = {relVel.x - relVelDotNorm * norm.x, relVel.y - relVelDotNorm * norm.y, 
      relVel.z - relVelDotNorm * norm.z, 0};

    //Spring force (potential)
    float springFactor = -spring * (collideDist - dist);
    force = {
      springFactor * norm.x + damping * relVel.x + shear * tanVel.x + attraction * relPos.x,
      springFactor * norm.y + damping * relVel.y + shear * tanVel.y + attraction * relPos.y,
      springFactor * norm.z + damping * relVel.z + shear * tanVel.z + attraction * relPos.z,
      0
    };
  }

  return force;
}

__global__ void collideK(
    float4*__restrict__ d_Vel,          //output: new velocity
    const float4*__restrict__ d_ReorderedPos, //input: reordered positions
    const float4*__restrict__ d_ReorderedVel, //input: reordered velocities
    const unsigned int*__restrict__ d_Index,        //input: reordered particle indices
    const unsigned int*__restrict__ d_CellStart,    //input: cell boundaries
    const unsigned int*__restrict__ d_CellEnd,
    const simParams_t params,
    const unsigned int numParticles)
{
  unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
  if(index >= numParticles) return;

  float4   pos = d_ReorderedPos[index];
  float4   vel = d_ReorderedVel[index];
  float4 force = {0, 0, 0, 0};

  //Get address in grid
  int4 gridPos = getGridPos(pos, params);

  //Accumulate surrounding cells
  for(int z = -1; z <= 1; z++)
    for(int y = -1; y <= 1; y++)
      for(int x = -1; x <= 1; x++){
        //Get start particle index for this cell
        int4 t = {x, y, z, 0};
        unsigned int   hash = getGridHash(gridPos + t, params);
        unsigned int startI = d_CellStart[hash];

        //Skip empty cell
        if(startI == 0xFFFFFFFFU) continue;

        //Iterate over particles in this cell
        unsigned int endI = d_CellEnd[hash];
        for(unsigned int j = startI; j < endI; j++){
          if(j == index) continue;

          float4 pos2 = d_ReorderedPos[j];
          float4 vel2 = d_ReorderedVel[j];

          //Collide two spheres
          force += collideSpheres(
              pos, pos2,
              vel, vel2,
              params.particleRadius, params.particleRadius, 
              params.spring, params.damping, params.shear, params.attraction);
        }
      }

  //Collide with cursor sphere
  force += collideSpheres(
      pos, {params.colliderPos.x, params.colliderPos.y, params.colliderPos.z, 0},
      vel, {0, 0, 0, 0},
      params.particleRadius, params.colliderRadius,
      params.spring, params.damping, params.shear, params.attraction);

  //Write new velocity back to original unsorted location
  d_Vel[d_Index[index]] = vel + force;
}


