================================================================================
PROGRAM: pns-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: main.cu
// RELATIVE PATH: pns-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/***************************************************************************
 *
 *            (C) Copyright 2007 The Board of Trustees of the
 *                        University of Illinois
 *                         All Rights Reserved
 *
 ***************************************************************************/
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>
#include <cuda.h>

/*
#define CUDA_ERRCK \
  { cudaError_t err = cudaGetLastError(); \
    if (err) fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err)); \
  }
*/

/*
// Place and Transition are implicitly included in the code
// as the grid is a fixed one
typedef struct {
        float mark;
} Place;

typedef struct {
        int from1, from2;
        int to1, to2;
} Transition;

// this starts from row 0 and col 0
P(r,c)    -> T(r,c)   -> P(r,c+1)  ->
  |            |            |
 \/           \/           \/
T(r+1,c-1)-> P(r+1,c) -> T(r+1,c)  ->
  |            |            |
 \/           \/           \/
P(r+2,c)  -> T(r+2,c) -> P(r+2,c+1)->
  |            |            |
 \/           \/           \/
T(r+3,c-1)-> P(r+3,c) -> T(r+3,c)->
  |            |            |
 \/           \/           \/

*/

#include "rand_gen.cu"
#include "petri_kernel.cu"

static int N, S, T, NSQUARE2;
uint32 host_mt[MERS_N];


void* AllocateDeviceMemory(int size);
void CopyFromDeviceMemory(void* h_p, void* d_p, int size);
void CopyFromHostMemory(void* d_p, void* h_p, int size);
void FreeDeviceMemory(void* mem);
void PetrinetOnDevice(long long &ktime);
void compute_statistics();

float results[4];
float* h_vars;
int* h_maxs;

long long get_time() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (tv.tv_sec * 1000000) + tv.tv_usec;
}

int main(int argc, char** argv) 
{
  if (argc<4) 
    {
      printf("Usage: %s N S T\n", argv[0]);
      printf("N: the place-transition grid is 2nX2n\n"
             "S: the maximum steps in a trajectory\n"
             "T: number of trajectories\n");
      return -1;
    }

  N = atoi(argv[1]);
  if (N<1)
    return -1;
  S = atoi(argv[2]);
  if (S<1)
    return -1;

  T = atoi(argv[3]);
  if (T<1)
    return -1;

  NSQUARE2 = N*(N+N);
  
  h_vars = (float*)malloc(T*sizeof(float));
  h_maxs = (int*)malloc(T*sizeof(int));
  
  // compute the simulation on the GPU
  long long ktime = 0;

  auto start = get_time();
  
  PetrinetOnDevice(ktime);

  auto end = get_time();

  printf("Total kernel execution time: %.2f s\n", ktime / 1e6f);
  printf("Total device execution time: %.2f s\n", (end - start) / 1e6f);

  compute_statistics();

  free(h_vars);
  free(h_maxs);
    
  printf("petri N=%d S=%d T=%d\n", N, S, T);
  printf("mean_vars: %f    var_vars: %f\n", results[0], results[1]);
  printf("mean_maxs: %f    var_maxs: %f\n", results[2], results[3]);

  return 0;
}

void compute_statistics() 
{
  float sum = 0;
  float sum_vars = 0;
  float sum_max = 0;
  float sum_max_vars = 0;
  int i;
  for (i=0; i<T; i++)
    {
      sum += h_vars[i];
      sum_vars += h_vars[i]*h_vars[i];
      sum_max += h_maxs[i];
      sum_max_vars += h_maxs[i]*h_maxs[i];
    }
  results[0] = sum/T;
  results[1] = sum_vars/T - results[0]*results[0];
  results[2] = sum_max/T;
  results[3] = sum_max_vars/T - results[2]*results[2];
}

void PetrinetOnDevice(long long &time)
{
  // Allocate memory
  int i;
  int unit_size = NSQUARE2*(sizeof(int)+sizeof(char))+
    sizeof(float)+sizeof(int);
  int block_num = MAX_DEVICE_MEM/unit_size;

  printf("Number of thread blocks: %d\n", block_num);

  int *p_hmaxs;
  float *p_hvars;
  int* g_places;
  float* g_vars;
  int* g_maxs;
  
  g_places = (int*)AllocateDeviceMemory((unit_size- sizeof(float) - sizeof(int))*block_num);
  g_vars = (float*)AllocateDeviceMemory(block_num*sizeof(float));
  g_maxs = (int*)AllocateDeviceMemory(block_num*sizeof(int));

  // Setup the execution configuration
  dim3  grid(block_num);  // number of blocks
  dim3  threads(256);  // each block has 256 threads

  p_hmaxs = h_maxs;
  p_hvars = h_vars;

  for (i = 0; i < T-block_num; i += block_num)
  {
    cudaDeviceSynchronize();
    auto start = get_time();

    PetrinetKernel<<<grid, threads>>>
      (g_places, g_vars, g_maxs, N, S, 5489*(i+1));

    cudaDeviceSynchronize();
    auto end = get_time();
    time += end - start;

    CopyFromDeviceMemory(p_hmaxs, g_maxs, block_num*sizeof(int));
    CopyFromDeviceMemory(p_hvars, g_vars, block_num*sizeof(float));

    p_hmaxs += block_num;
    p_hvars += block_num;
  }

  dim3 grid1(T-i);

  cudaDeviceSynchronize();
  auto start = get_time();

  PetrinetKernel<<<grid1, threads>>>
    (g_places, g_vars, g_maxs, N, S, 5489*(i+1));

  cudaDeviceSynchronize();
  auto end = get_time();
  time += end - start;

  // Read result from the device
  CopyFromDeviceMemory(p_hmaxs, g_maxs, (T-i)*sizeof(int));
  CopyFromDeviceMemory(p_hvars, g_vars, (T-i)*sizeof(float));

  // Free device matrices
  FreeDeviceMemory(g_places);
  FreeDeviceMemory(g_vars);
  FreeDeviceMemory(g_maxs);
}

// Allocate a device matrix of same size as M.
void* AllocateDeviceMemory(int size)
{
  int* mem;
  cudaMalloc((void**)&mem, size);
  return mem;
}

// Copy device memory to host memory
void CopyFromDeviceMemory(void* h_p, void* d_p, int size)
{
  cudaMemcpy(h_p, d_p, size, cudaMemcpyDeviceToHost);
  //CUDA_ERRCK
}

// Copy device memory from host memory
void CopyFromHostMemory(void* d_p, void* h_p, int size)
{
  cudaMemcpy(d_p, h_p, size, cudaMemcpyHostToDevice);
  //CUDA_ERRCK
}

// Free a device matrix.
void FreeDeviceMemory(void* mem)
{
  if (mem!=NULL)
    cudaFree(mem);
  //CUDA_ERRCK
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: petri.h
// RELATIVE PATH: pns-cuda/petri.h
////////////////////////////////////////////////////////////////////////////////

/***************************************************************************
 *cr
 *cr            (C) Copyright 2007 The Board of Trustees of the
 *cr                        University of Illinois
 *cr                         All Rights Reserved
 *cr
 ***************************************************************************/
#ifndef _PETRI_H_
#define _PETRI_H_

#define MAX_DEVICE_MEM 750000000

__global__ void PetrinetKernel(int* g_places, int n, int s, int t);


#endif // _PETRI_H_




////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: petri_kernel.cu
// RELATIVE PATH: pns-cuda/petri_kernel.cu
////////////////////////////////////////////////////////////////////////////////

/***************************************************************************
 *cr
 *cr            (C) Copyright 2007 The Board of Trustees of the
 *cr                        University of Illinois
 *cr                         All Rights Reserved
 *cr
 ***************************************************************************/
#ifndef _PETRINET_KERNEL_H_
#define _PETRINET_KERNEL_H_

#include <stdio.h>
#include "petri.h"

#define BLOCK_SIZE 256
#define BLOCK_SIZE_BITS 8

__device__ 
void fire_transition(char* g_places, int* conflict_array, int tr, 
		     int tc, int step, int N, int thd_thrd) 
{
  int val1, val2, val3, to_update;
  int mark1, mark2;
	
  to_update = 0;
  if (threadIdx.x<thd_thrd) 
    {
      // check if the transition is enabled and conflict-free
      val1 = (tr==0)? (N+N)-1: tr-1;
      val2 = (tr & 0x1)? (tc==N-1? 0: tc+1): tc;
      val3 = (tr==(N+N)-1)? 0: tr+1;
      mark1 = g_places[val1*N+val2];
      mark2 = g_places[tr*N+tc];
      if ( (mark1>0) && (mark2>0) ) 
	{
	  to_update = 1;
	  conflict_array[tr*N+tc] = step;
	}
    }
  __syncthreads();

  if (to_update) 
    {
      // If there are conflicts, transitions on even/odd rows are 
      // kept when the step is even/odd
      to_update = ((step & 0x01) == (tr & 0x01) ) || 
	( (conflict_array[val1*N+val2]!=step) && 
	  (conflict_array[val3*N+((val2==0)? N-1: val2-1)]!=step) );
    }

  // now update state
  // 6 kernel memory accesses 
  if (to_update) 
    {
      g_places[val1*N+val2] = mark1-1;  // the place above
      g_places[tr*N+tc] = mark2-1; // the place on the left
    }
  __syncthreads();
  if (to_update) 
    {
      g_places[val3*N+val2]++;  // the place below
      g_places[tr*N+(tc==N-1? 0: tc+1)]++; // the place on the right
    }
  __syncthreads();
}


__device__ 
void initialize_grid(int* g_places, int NSQUARE2, int seed) 
{
  // N is an even number
  int i;
  int loop_num = NSQUARE2 >> (BLOCK_SIZE_BITS+2);
	
  for (i=0; i<loop_num; i++) 
    {
      g_places[threadIdx.x+(i<<BLOCK_SIZE_BITS)] = 0x01010101;
    }
    
  if (threadIdx.x < (NSQUARE2>>2)-(loop_num<<BLOCK_SIZE_BITS)) 
    {
      g_places[threadIdx.x+(loop_num<<BLOCK_SIZE_BITS)] = 0x01010101;
    }
	
  RandomInit(blockIdx.x+seed);
}

__device__ 
void run_trajectory(int* g_places, int N, int max_steps) 
{
  int step, NSQUARE2, val;

  step = 0;
  NSQUARE2 = (N+N)*N;
	
  while (step<max_steps) 
    {
      BRandom(); // select the next MERS_N (624) transitions

      // process 256 transitions
      val = mt[threadIdx.x]%NSQUARE2;
      fire_transition((char*)g_places, g_places+(NSQUARE2>>2), 
		      val/N, val%N, step+7, N, BLOCK_SIZE);
      
      // process 256 transitions
      val = mt[threadIdx.x+BLOCK_SIZE]%NSQUARE2;
      fire_transition((char*)g_places, g_places+(NSQUARE2>>2), 
		      val/N, val%N, step+11, N, BLOCK_SIZE);
		                
      // process 112 transitions
      if (  threadIdx.x < MERS_N-(BLOCK_SIZE<<1)  ) 
	{
	  val = mt[threadIdx.x+(BLOCK_SIZE<<1)]%NSQUARE2;
	}
      fire_transition((char*)g_places, g_places+(NSQUARE2>>2), 
		      val/N, val%N, step+13, N, MERS_N-(BLOCK_SIZE<<1));

      step += MERS_N>>1; 
      // experiments show that for N>2000 and max_step<20000, 
      // the step increase is larger than 320
    }
}


__device__ 
void compute_reward_stat(int *__restrict__ g_places,
                         float* __restrict__ g_vars,
                         int* __restrict__ g_maxs, 
			 int NSQUARE2) 
{
  float sum = 0;
  int i;
  int max = 0;
  int temp, data; 
  int loop_num = NSQUARE2 >> (BLOCK_SIZE_BITS+2);
  for (i=0; i<=loop_num-1; i++) 
    {  // a bug. i<loop_num should be changed to i<=loop_num-1
      data = g_places[threadIdx.x+(i<<BLOCK_SIZE_BITS)];
	    
      temp = data & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>8) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>16) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>24) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
    }

  i = NSQUARE2>>2;
  i &= 0x0FF;
  loop_num *= BLOCK_SIZE; 
  // I do not know why loop_num<<=BLOCK_SIZE_BITS does not work
  if (threadIdx.x <= i-1) 
    {
      data = g_places[threadIdx.x+loop_num];
	    
      temp = data & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>8) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>16) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
      temp = (data>>24) & 0x0FF;
      sum += temp*temp;
      max = max<temp? temp: max;
    }
	
  ((float*)mt)[threadIdx.x] = (float)sum;
  mt[threadIdx.x+BLOCK_SIZE] = (uint32)max;
  __syncthreads();
		
  for (i=(BLOCK_SIZE>>1); i>0; i = (i>>1) ) 
    {
      if (threadIdx.x<i) 
	{
	  ((float*)mt)[threadIdx.x] += ((float*)mt)[threadIdx.x+i];
	  if (mt[threadIdx.x+BLOCK_SIZE]<mt[threadIdx.x+i+BLOCK_SIZE])
	    mt[threadIdx.x+BLOCK_SIZE] = mt[threadIdx.x+i+BLOCK_SIZE];
	}
      __syncthreads();
    }
		
  if (threadIdx.x==0) 
    {
      g_vars[blockIdx.x] = (((float*)mt)[0])/NSQUARE2-1; 
      // D(X)=E(X^2)-E(X)^2, E(X)=1
      g_maxs[blockIdx.x] = (int)mt[BLOCK_SIZE];
    }
}

// Kernel function for simulating Petri Net for a defined grid
// n: the grid has 2nX2n places and transitions together
// s: steps in each trajectory
// t: number of trajectories
__global__ 
void PetrinetKernel(int* __restrict__ g_s,
                    float* __restrict__ g_v,
                    int*__restrict__ g_m,
                    int n, int s, int seed) 
{
  // block size must be 256
  // n is an even number
  int NSQUARE2 = n*n*2;
  int* g_places = g_s+blockIdx.x*((NSQUARE2>>2)+NSQUARE2);   
  // place numbers, conflict_array
  initialize_grid(g_places, NSQUARE2, seed);
  
  run_trajectory(g_places, n, s);
  compute_reward_stat(g_places, g_v, g_m, NSQUARE2);
}

#endif // #ifndef _PETRINET_KERNEL_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: rand_gen.cu
// RELATIVE PATH: pns-cuda/rand_gen.cu
////////////////////////////////////////////////////////////////////////////////

/***************************************************************************
 *cr
 *cr            (C) Copyright 2007 The Board of Trustees of the
 *cr                        University of Illinois
 *cr                         All Rights Reserved
 *cr
 ***************************************************************************/
#include "randomc.h"

#define LOWER_MASK ((1LU << MERS_R) - 1)         
#define UPPER_MASK (0xFFFFFFFF << MERS_R)        

/* 
   The following two functions implement the Mersenne Twister random 
   number generator.  The copyright notice/disclaimer, etc are related
   to this code.

   Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura,
   All rights reserved.                          

   Redistribution and use in source and binary forms, with or without
   modification, are permitted provided that the following conditions
   are met:

     1. Redistributions of source code must retain the above copyright
        notice, this list of conditions and the following disclaimer.

     2. Redistributions in binary form must reproduce the above copyright
        notice, this list of conditions and the following disclaimer in the
        documentation and/or other materials provided with the distribution.

     3. The names of its contributors may not be used to endorse or promote 
        products derived from this software without specific prior written 
        permission.

   THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
   "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
   LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
   A PARTICULAR PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
   CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
   EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
   PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
   PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
   LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
   NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
   SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

*/
__device__
void RandomInit(uint32 seed) 
{
  int i;
  // re-seed generator
  if(threadIdx.x == 0)
    {
      mt[0]= seed & 0xffffffffUL;
      for (i=1; i < MERS_N; i++) 
	{
	  mt[i] = (1812433253UL * (mt[i-1] ^ (mt[i-1] >> 30)) + i);
  	}
    }
  __syncthreads();
}

__device__ 
void BRandom() 
{
  // generate 32 random bits
  uint32 y;
  int thdx;

  // block size is 256
  // step 1: 0-226, MERS_N-MERS_M=227
  if (threadIdx.x<MERS_N-MERS_M) 
    {
      y = (mt[threadIdx.x] & UPPER_MASK) | (mt[threadIdx.x+1] & LOWER_MASK);
      y = mt[threadIdx.x+MERS_M] ^ (y >> 1) ^ ( (y & 1)? MERS_A: 0);
    }
  __syncthreads();
  if (threadIdx.x<MERS_N-MERS_M) 
    {
      mt[threadIdx.x] = y;
    }
  __syncthreads();
  
  // step 2: 227-453
  thdx = threadIdx.x + (MERS_N-MERS_M);
  if (threadIdx.x<MERS_N-MERS_M) 
    {
      y = (mt[thdx] & UPPER_MASK) | (mt[thdx+1] & LOWER_MASK);
      y = mt[threadIdx.x] ^ (y >> 1) ^ ( (y & 1)? MERS_A: 0);
    }
  __syncthreads();
  if (threadIdx.x<MERS_N-MERS_M) 
    {
      mt[thdx] = y;
    }
  __syncthreads();
  
  // step 3: 454-622
  thdx += (MERS_N-MERS_M);
  if (thdx < MERS_N-1) 
    {
      y = (mt[thdx] & UPPER_MASK) | (mt[thdx+1] & LOWER_MASK);
      y = mt[threadIdx.x+(MERS_N-MERS_M)] ^ (y >> 1) ^ ( (y & 1)? MERS_A: 0);
    }
  __syncthreads();
  if (thdx < MERS_N-1) 
    {
      mt[thdx] = y;
    }
  __syncthreads();

  // step 4: 623
  if (threadIdx.x == 0) 
    {
      y = (mt[MERS_N-1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
      mt[MERS_N-1] = mt[MERS_M-1] ^ (y >> 1) ^ ( (y & 1)? MERS_A: 0);
    }
  __syncthreads();

  // Tempering (May be omitted):
  y ^=  y >> MERS_U;
  y ^= (y << MERS_S) & MERS_B;
  y ^= (y << MERS_T) & MERS_C;
  y ^=  y >> MERS_L;

}


// return a random in [0, max]
// #define Random(max_plus_1)  (BRandom()% (max_plus_1))




////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: randomc.h
// RELATIVE PATH: pns-cuda/randomc.h
////////////////////////////////////////////////////////////////////////////////

/***************************************************************************
 *cr
 *cr            (C) Copyright 2007 The Board of Trustees of the
 *cr                        University of Illinois
 *cr                         All Rights Reserved
 *cr
 ***************************************************************************/
#ifndef RANDOMC_H
#define RANDOMC_H

#include <math.h>          // default math function linrary

#include <assert.h>
#include <stdio.h>

// Define 32 bit signed and unsigned integers.
// Change these definitions, if necessary, on 64 bit computers
typedef   signed int int32; 
typedef unsigned int uint32; 

// constants for MT19937:
#define MERS_N   624
#define MERS_M   397
#define MERS_R   31
#define MERS_U   11
#define MERS_S   7
#define MERS_T   15
#define MERS_L   18
#define MERS_A   0x9908B0DF
#define MERS_B   0x9D2C5680
#define MERS_C   0xEFC60000

__device__ void RandomInit(uint32 seed); // re-seed
__device__ void BRandom();               // output random bits
__device__ __shared__ uint32 mt[MERS_N]; // state vector

#endif




