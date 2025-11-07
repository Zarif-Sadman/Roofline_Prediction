================================================================================
PROGRAM: mt-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: MT.cu
// RELATIVE PATH: mt-cuda/MT.cu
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

///////////////////////////////////////////////////////////////////////////////
// This sample implements Mersenne Twister random number generator
// and Cartesian Box-Muller transformation on the GPU
///////////////////////////////////////////////////////////////////////////////

// standard utilities and systems includes
#include <stdio.h>
#include "MT.h"
#include <cuda.h>

// comment the below line if not doing Box-Muller transformation
#define DO_BOXMULLER

// Reference CPU MT and Box-Muller transformation 
extern "C" void initMTRef(const char *fname);
extern "C" void RandomRef(float *h_Rand, int nPerRng, unsigned int seed);
#ifdef DO_BOXMULLER
extern "C" void BoxMullerRef(float *h_Rand, int nPerRng);
#endif

#include <chrono>
using namespace std::chrono;

///////////////////////////////////////////////////////////////////////////////
//Load twister configurations
///////////////////////////////////////////////////////////////////////////////
void loadMTGPU(const char *fname, 
               const unsigned int seed, 
               mt_struct_stripped *h_MT,
               const size_t size)
{
  // open the file for binary read
  FILE* fd = fopen(fname, "rb");
  if (fd == NULL) 
  {
    printf("Failed to open file %s\n", fname);
    exit(-1);
  }

  for (unsigned int i = 0; i < size; i++)
    fread(&h_MT[i], sizeof(mt_struct_stripped), 1, fd);
  fclose(fd);

  for(unsigned int i = 0; i < size; i++)
    h_MT[i].seed = seed;
}

__device__
void BoxMullerTrans(float *u1, float *u2)
{
  const float   r = sqrtf(-2.0f * logf(*u1));
  const float phi = 2 * PI * (*u2);
  *u1 = r * cosf(phi);
  *u2 = r * sinf(phi);
}

__global__ void boxmuller (float* Rand, const int nPerRng) 
{
  int globalID = blockDim.x * blockIdx.x + threadIdx.x;
  for (int iOut = 0; iOut < nPerRng; iOut += 2) {
    BoxMullerTrans(&Rand[globalID + (iOut + 0) * MT_RNG_COUNT],
        &Rand[globalID + (iOut + 1) * MT_RNG_COUNT]);
  }
}

__global__ void mt (const mt_struct_stripped* MT, float* Rand, const int nPerRng) 
{
  int globalID = blockDim.x * blockIdx.x + threadIdx.x;

  int iState, iState1, iStateM, iOut;
  unsigned int mti, mti1, mtiM, x;
  unsigned int mt[MT_NN], matrix_a, mask_b, mask_c; 

  //Load bit-vector Mersenne Twister parameters
  matrix_a = MT[globalID].matrix_a;
  mask_b   = MT[globalID].mask_b;
  mask_c   = MT[globalID].mask_c;

  //Initialize current state
  mt[0] = MT[globalID].seed;
  for (iState = 1; iState < MT_NN; iState++)
    mt[iState] = (1812433253U * (mt[iState - 1] ^ (mt[iState - 1] >> 30)) + iState) & MT_WMASK;

  iState = 0;
  mti1 = mt[0];
  for (iOut = 0; iOut < nPerRng; iOut++) {
    iState1 = iState + 1;
    iStateM = iState + MT_MM;
    if(iState1 >= MT_NN) iState1 -= MT_NN;
    if(iStateM >= MT_NN) iStateM -= MT_NN;
    mti  = mti1;
    mti1 = mt[iState1];
    mtiM = mt[iStateM];

    // MT recurrence
    x = (mti & MT_UMASK) | (mti1 & MT_LMASK);
    x = mtiM ^ (x >> 1) ^ ((x & 1) ? matrix_a : 0);

    mt[iState] = x;
    iState = iState1;

    //Tempering transformation
    x ^= (x >> MT_SHIFT0);
    x ^= (x << MT_SHIFTB) & mask_b;
    x ^= (x << MT_SHIFTC) & mask_c;
    x ^= (x >> MT_SHIFT1);

    //Convert to (0, 1] float and write to global memory
    Rand[globalID + iOut * MT_RNG_COUNT] = ((float)x + 1.0f) / 4294967296.0f;
  }
}

///////////////////////////////////////////////////////////////////////////////
// Main function 
///////////////////////////////////////////////////////////////////////////////
int main(int argc, const char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  int numIterations = atoi(argv[1]);
  
  size_t globalWorkSize = {MT_RNG_COUNT};  // 1D var for Total # of work items
  size_t localWorkSize = {128};            // 1D var for # of work items in the work group  
  dim3 gridBlocks (globalWorkSize/localWorkSize);
  dim3 threadBlocks (localWorkSize);

  const int seed = 777;
  const int nPerRng = 5860;                // # of recurrence steps, must be even if do Box-Muller transformation
  const int nRand = MT_RNG_COUNT * nPerRng;// Output size

  printf("Initialization: load MT parameters and init host buffers...\n");
  mt_struct_stripped *h_MT = (mt_struct_stripped*) malloc (
      sizeof(mt_struct_stripped) * MT_RNG_COUNT); // MT para

  const char *cDatPath = "./data/MersenneTwister.dat";
  loadMTGPU(cDatPath, seed, h_MT, MT_RNG_COUNT);

  const char *cRawPath = "./data/MersenneTwister.raw";
  initMTRef(cRawPath);

  float *h_RandGPU = (float*)malloc(sizeof(float)*nRand); // Host buffers for GPU output
  float *h_RandCPU = (float*)malloc(sizeof(float)*nRand); // Host buffers for CPU test

  printf("Allocate memory...\n"); 

  mt_struct_stripped* d_MT;
  cudaMalloc((void**)&d_MT, sizeof(mt_struct_stripped)*MT_RNG_COUNT);
  cudaMemcpy(d_MT, h_MT, sizeof(mt_struct_stripped)*MT_RNG_COUNT, cudaMemcpyHostToDevice);

  float* d_Rand;
  cudaMalloc((void**)&d_Rand, sizeof(float)*nRand);

  printf("Call Mersenne Twister kernel... (%d iterations)\n\n", numIterations); 

  high_resolution_clock::time_point t1 = high_resolution_clock::now();

  for (int i = 0; i < numIterations; i++)
  {
    mt<<<gridBlocks, threadBlocks>>>(d_MT, d_Rand, nPerRng);

#ifdef DO_BOXMULLER 
    boxmuller<<<gridBlocks, threadBlocks>>>(d_Rand, nPerRng);
#endif
  }

  cudaDeviceSynchronize();
  high_resolution_clock::time_point t2 = high_resolution_clock::now();
  duration<double> time_span = duration_cast<duration<double>>(t2 - t1);
  double gpuTime = time_span.count() / (double)numIterations;
  printf("MersenneTwister, Throughput = %.4f GNumbers/s, "
         "Time = %.5f s, Size = %u Numbers, Workgroup = %lu\n", 
         ((double)nRand * 1.0E-9 / gpuTime), gpuTime, nRand, localWorkSize);    

  printf("\nRead back results...\n"); 
  cudaMemcpy(h_RandGPU, d_Rand, sizeof(float)*nRand, cudaMemcpyDeviceToHost);

  printf("Compute CPU reference solution...\n");
  RandomRef(h_RandCPU, nPerRng, seed);
#ifdef DO_BOXMULLER
  BoxMullerRef(h_RandCPU, nPerRng);
#endif

  printf("Compare CPU and GPU results...\n");
  double sum_delta = 0;
  double sum_ref   = 0;
  for(int i = 0; i < MT_RNG_COUNT; i++) {
    for(int j = 0; j < nPerRng; j++) {
      double rCPU = h_RandCPU[i * nPerRng + j];
      double rGPU = h_RandGPU[i + j * MT_RNG_COUNT];
      double delta = std::fabs(rCPU - rGPU);
      sum_delta += delta;
      sum_ref   += std::fabs(rCPU);
    }
  }
  double L1norm = sum_delta / sum_ref;
  printf("L1 norm: %E\n\n", L1norm);

  free(h_MT);
  free(h_RandGPU);
  free(h_RandCPU);
  cudaFree(d_MT);
  cudaFree(d_Rand);

  // finish
  printf("%s\n", (L1norm < 1e-6) ? "PASS" : "FAIL");

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: MT.h
// RELATIVE PATH: mt-cuda/MT.h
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

#ifndef MERSENNETWISTER_H
#define MERSENNETWISTER_H
#ifndef mersennetwister_h
#define mersennetwister_h



#define      DCMT_SEED 4172



typedef struct{
  unsigned int matrix_a;
  unsigned int mask_b;
  unsigned int mask_c;
  unsigned int seed;
} mt_struct_stripped;


#define   MT_RNG_COUNT 4096     // DO NOT CHANGE
#define          MT_MM 9
#define          MT_NN 19
#define       MT_WMASK 0xFFFFFFFFU
#define       MT_UMASK 0xFFFFFFFEU
#define       MT_LMASK 0x1U
#define      MT_SHIFT0 12
#define      MT_SHIFTB 7
#define      MT_SHIFTC 15
#define      MT_SHIFT1 18
#define PI 3.14159265358979f


#endif
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: MT_gold.cu
// RELATIVE PATH: mt-cuda/MT_gold.cu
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
#include <math.h>
#include "MT.h"
#include "dci.h"

static mt_struct MT[MT_RNG_COUNT];
static uint32_t state[MT_NN];

extern "C" void initMTRef(const char *fname){
    
    // open the file for binary read
    FILE* fd = fopen(fname, "rb");
    if (fd == NULL) 
    {
      printf("Failed to open file %s\n", fname);
      exit(-1);
    }

    for (int i = 0; i < MT_RNG_COUNT; i++)
    {
        //Inline structure size for compatibility,
        //since pointer types are 8-byte on 64-bit systems (unused *state variable)
        fread(MT + i, 16 /* sizeof(mt_struct) */ * sizeof(int), 1, fd);
    }

    fclose(fd);
}

extern "C" void RandomRef(
    float *h_Rand,
    int NPerRng,
    unsigned int seed
){
    int iRng, iOut;

    for(iRng = 0; iRng < MT_RNG_COUNT; iRng++){
        MT[iRng].state = state;
        sgenrand_mt(seed, &MT[iRng]);

        for(iOut = 0; iOut < NPerRng; iOut++)
           h_Rand[iRng * NPerRng + iOut] = 
             ((float)genrand_mt(&MT[iRng]) + 1.0f) / 4294967296.0f;
    }
}

void BoxMuller(float& u1, float& u2) {
    float   r = ::sqrtf(-2.0f * ::logf(u1));
    float phi = 2 * PI * u2;
    u1 = r * ::cosf(phi);
    u2 = r * ::sinf(phi);
}

extern "C" void BoxMullerRef(float *h_Random, int NPerRng) {
    int i;

    for(i = 0; i < MT_RNG_COUNT * NPerRng; i += 2)
        BoxMuller(h_Random[i + 0], h_Random[i + 1]);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: dci.h
// RELATIVE PATH: mt-cuda/dci.h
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
 
 /* dci.h */

/* Copyright (C) 2001-2006 Makoto Matsumoto and Takuji Nishimura.  */
/* This library is free software; you can redistribute it and/or   */
/* modify it under the terms of the GNU Library General Public     */
/* License as published by the Free Software Foundation; either    */
/* version 2 of the License, or (at your option) any later         */
/* version.                                                        */
/* This library is distributed in the hope that it will be useful, */
/* but WITHOUT ANY WARRANTY; without even the implied warranty of  */
/* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.            */
/* See the GNU Library General Public License for more details.    */
/* You should have received a copy of the GNU Library General      */
/* Public License along with this library; if not, write to the    */
/* Free Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA   */ 
/* 02111-1307  USA                                                 */



/*
 * Victor Podlozhnyuk @ 05/13/2007:
 * Introduced typedef for uint32_t instead of C99-only #include<inttypes.h>
 */



#ifndef DC_IMPLEMENT
#define DC_IMPLEMENT

typedef unsigned int uint32_t;
#define UINT32_C(a) ((uint32_t)a)

typedef struct {
    uint32_t aaa;
    int mm,nn,rr,ww;
    uint32_t wmask,umask,lmask;
    int shift0, shift1, shiftB, shiftC;
    uint32_t maskB, maskC;
    int i;
    uint32_t *state;
}mt_struct;


////////////////////////////////////////////////////////////////////////////////
// Prototypes for original Matsumoto & Nishimura code
////////////////////////////////////////////////////////////////////////////////
#if defined(__cplusplus)
extern "C" 
#endif
void sgenrand_mt(uint32_t seed, mt_struct *mts);
#if defined(__cplusplus)
extern "C" 
#endif
uint32_t genrand_mt(mt_struct *mts);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: genmtrand.cu
// RELATIVE PATH: mt-cuda/genmtrand.cu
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
 
 /* genmtrand.c */


/* Copyright (C) 2001-2006 Makoto Matsumoto and Takuji Nishimura.  */
/* This library is free software; you can redistribute it and/or   */
/* modify it under the terms of the GNU Library General Public     */
/* License as published by the Free Software Foundation; either    */
/* version 2 of the License, or (at your option) any later         */
/* version.                                                        */
/* This library is distributed in the hope that it will be useful, */
/* but WITHOUT ANY WARRANTY; without even the implied warranty of  */
/* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.            */
/* See the GNU Library General Public License for more details.    */
/* You should have received a copy of the GNU Library General      */
/* Public License along with this library; if not, write to the    */
/* Free Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA   */ 
/* 02111-1307  USA                                                 */



/*
 * Victor Podlozhnyuk @ 05/13/2007:
 * 1) Fixed sgenrand_mt():
 *    - Fixed loop indexing: 'i' variable was off by one.
 *    - apply wmask right on the state element initialization instead
 *      of separate loop, which could produce machine-dependent results(wrong).
 * 2) Slightly reformatted sources to be included into CUDA SDK.
 */



#include <stdio.h>
#include <stdlib.h>
#include "dci.h"

#define SHIFT1 18

void sgenrand_mt(uint32_t seed, mt_struct *mts){
    int i;

    mts->state[0] = seed & mts->wmask;

    for(i = 1; i < mts->nn; i++){
        mts->state[i] = (UINT32_C(1812433253) * (mts->state[i - 1] ^ (mts->state[i - 1] >> 30)) + i) & mts->wmask;
        /* See Knuth TAOCP Vol2. 3rd Ed. P.106 for multiplier. */
        /* In the previous versions, MSBs of the seed affect   */
        /* only MSBs of the array mt[].                        */
    }
    mts->i = mts->nn;
}

uint32_t genrand_mt(mt_struct *mts){
    uint32_t *st, uuu, lll, aa, x;
    int k,n,m,lim;

    if(mts->i >= mts->nn ){
        n = mts->nn; m = mts->mm;
        aa = mts->aaa;
        st = mts->state;
        uuu = mts->umask; lll = mts->lmask;

        lim = n - m;
        for(k = 0; k < lim; k++){
            x = (st[k]&uuu)|(st[k+1]&lll);
            st[k] = st[k + m] ^ (x >> 1) ^ (x&1U ? aa : 0U);
        }

        lim = n - 1;
        for(; k < lim; k++){
            x = (st[k] & uuu)|(st[k + 1] & lll);
            st[k] = st[k + m - n] ^ (x >> 1) ^ (x & 1U ? aa : 0U);
        }

        x = (st[n - 1] & uuu)|(st[0] & lll);
        st[n - 1] = st[m - 1] ^ (x >> 1) ^ (x&1U ? aa : 0U);
        mts->i=0;
    }

    x = mts->state[mts->i];
    mts->i += 1;
    x ^= x >> mts->shift0;
    x ^= (x << mts->shiftB) & mts->maskB;
    x ^= (x << mts->shiftC) & mts->maskC;
    x ^= x >> mts->shift1;

    return x;
}


