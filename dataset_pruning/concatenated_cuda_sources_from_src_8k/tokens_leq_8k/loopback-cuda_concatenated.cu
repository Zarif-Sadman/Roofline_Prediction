================================================================================
PROGRAM: loopback-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernels.cu
// RELATIVE PATH: loopback-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

__device__ unsigned TausStep(unsigned &z, int S1, int S2, int S3, unsigned M)
{
  unsigned b = (((z << S1) ^ z) >> S2);
  return z = (((z & M) << S3) ^ b);
}

__device__ unsigned LCGStep(unsigned &z)
{
  return z = (1664525 * z + 1013904223);
}

// Uniform, need to do box muller on this
__device__ float getRandomValueTauswortheUniform(unsigned &z1, unsigned &z2, unsigned &z3, unsigned &z4)
{
  unsigned taus = TausStep(z1, 13, 19, 12, 4294967294U) ^ 
                  TausStep(z2, 2, 25, 4, 4294967288U) ^ TausStep(z3, 3, 11, 17, 4294967280U);
  unsigned lcg = LCGStep(z4);

  return 2.3283064365387e-10f * (taus ^ lcg);  // taus+
}

__device__ void boxMuller(float u1, float u2, float &uo1, float &uo2)
{
  float z1 = sqrtf(-2.0f * logf(u1));
  float s1 = sinf(2.0f * PI * u2);
  float s2 = cosf(2.0f * PI * u2);
  uo1 = z1 * s1;
  uo2 = z1 * s2;
}

__device__ float getRandomValueTausworthe(unsigned &z1, unsigned &z2, unsigned &z3, 
                                          unsigned &z4, float &temporary, unsigned phase)
{
  if (phase & 1)
  {
    // Return second value of pair
    return temporary;
  }
  else
  {
    float t1, t2, t3;
    // Phase is even, generate pair, return first of values, store second
    t1 = getRandomValueTauswortheUniform(z1, z2, z3, z4);
    t2 = getRandomValueTauswortheUniform(z1, z2, z3, z4);
    boxMuller(t1, t2, t3, temporary);
    return t3;
  }
}

__device__ float tausworthe_lookback_sim(
    unsigned T, float VOL_0, float EPS_0, 
    float A_0, float A_1, float A_2, float S_0,
    float MU, unsigned &z1, unsigned &z2,
    unsigned &z3, unsigned &z4, float* path)
{
  float temp_random_value;
  float vol = VOL_0, eps = EPS_0;
  float s = S_0;
  int base = threadIdx.x;

  for (unsigned t = 0; t < T; t++)
  {
    // store the current asset price
    path[base] = s;
    base += LOOKBACK_TAUSWORTHE_NUM_THREADS;

    // time-varying volatility in the GARCH model
    vol = sqrtf(A_0 + A_1 * vol * vol + A_2 * eps * eps);

    // size of next asset movement depends in part on the size of the most recent movement
    eps = getRandomValueTausworthe(z1, z2, z3, z4, temp_random_value, t) * vol;
    // s may become infinite
    eps = fmaxf(fminf(eps, 1.f), -1.f);

    // next price
    s *= expf(MU + eps);
  }

  // Look back at path to find payoff
  float sum = 0;
  for (unsigned t = 0; t < T; t++)
  {
    base -= LOOKBACK_TAUSWORTHE_NUM_THREADS;
    sum += fmaxf(path[base] - s, 0.f);
  }
  return sum;
}

__global__ void tausworthe_lookback(
    unsigned num_cycles,
    const unsigned int *__restrict__ seedValues,
    float *__restrict__ simulationResultsMean,
    float *__restrict__ simulationResultsVariance,
    const float *__restrict__ g_VOL_0,
    const float *__restrict__ g_EPS_0,
    const float *__restrict__ g_A_0,
    const float *__restrict__ g_A_1,
    const float *__restrict__ g_A_2,
    const float *__restrict__ g_S_0,
    const float *__restrict__ g_MU)
{
  __shared__ float path[LOOKBACK_TAUSWORTHE_NUM_THREADS*LOOKBACK_MAX_T];

  unsigned address = blockIdx.x * blockDim.x + threadIdx.x;

  // Initialise tausworth with seeds
  unsigned z1 = seedValues[address];
  unsigned z2 = seedValues[address +     TAUSWORTHE_TOTAL_NUM_THREADS];
  unsigned z3 = seedValues[address + 2 * TAUSWORTHE_TOTAL_NUM_THREADS];
  unsigned z4 = seedValues[address + 3 * TAUSWORTHE_TOTAL_NUM_THREADS];

  float VOL_0, EPS_0, A_0, A_1, A_2, S_0, MU;
  VOL_0 = g_VOL_0[address];
  EPS_0 = g_EPS_0[address];
  A_0 = g_A_0[address];
  A_1 = g_A_1[address];
  A_2 = g_A_2[address];
  S_0 = g_S_0[address];
  MU = g_MU[address];

  float mean = 0, variance = 0;
  for (unsigned i = 1; i <= LOOKBACK_PATHS_PER_SIM; i++)
  {
    // simulate a path for num_cyles cyles 
    float res = tausworthe_lookback_sim(num_cycles, VOL_0, EPS_0,
        A_0, A_1, A_2, S_0,
        MU,
        z1, z2, z3, z4,  // rng state variables
        path);

    // update mean and variance in a numerically stable way
    float delta = res - mean;
    mean += delta / i;
    variance += delta * (res - mean);
  }

  simulationResultsMean[address] = mean;
  simulationResultsVariance[address] = variance / (LOOKBACK_PATHS_PER_SIM - 1);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: loopback.h
// RELATIVE PATH: loopback-cuda/loopback.h
////////////////////////////////////////////////////////////////////////////////

#define TAUSWORTHE_NUM_THREADS 256
#define TAUSWORTHE_NUM_BLOCKS 4096
#define TAUSWORTHE_TOTAL_NUM_THREADS  (TAUSWORTHE_NUM_THREADS * TAUSWORTHE_NUM_BLOCKS)
#define TAUSWORTHE_NUM_SEEDS_PER_GENERATOR 4
#define TAUSWORTHE_NUM_SEEDS (TAUSWORTHE_TOTAL_NUM_THREADS * TAUSWORTHE_NUM_SEEDS_PER_GENERATOR)
#define TAUSWORTHE_NUM_OUTPUTS_PER_RUN 2048

#define LOOKBACK_MAX_T  ((4096-256)/TAUSWORTHE_NUM_THREADS)
#define LOOKBACK_NUM_PARAMETER_VALUES  TAUSWORTHE_TOTAL_NUM_THREADS
#define LOOKBACK_TAUSWORTHE_NUM_BLOCKS TAUSWORTHE_NUM_BLOCKS
#define LOOKBACK_TAUSWORTHE_NUM_THREADS TAUSWORTHE_NUM_THREADS
#define LOOKBACK_PATHS_PER_SIM 512
#define PI 3.14159265f

unsigned Kiss()
{
  static unsigned z=362436069, w=521288629, jsr=123456789, jcong=380116160;

  z=36969*(z&65535)+(z>>16);
  w=18000*(w&65535)+(w>>16);
  unsigned mwc=(z<<16)+w;
  jsr^=(jsr<<17);
  jsr^=(jsr>>13);
  jsr^=(jsr<<5);
  jcong=69069*jcong+1234567;
  return (mwc^jcong)+jsr;
}

double Rand()
{
  unsigned long long x=Kiss();
  x=(x<<32)|Kiss();
  return x*5.4210108624275221703311375920553e-20;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: loopback-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// ************************************************
// original authors: Lee Howes and David B. Thomas
// ************************************************

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "loopback.h"
#include "kernels.cu"

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage: %s <dump> <repeat>\n", argv[0]);
    return 1;
  }
  // display device results when enabled
  const int dump = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  const size_t loopback_size = sizeof(float) * LOOKBACK_NUM_PARAMETER_VALUES;
  const size_t seed_size = sizeof(unsigned int) * TAUSWORTHE_NUM_SEEDS;

  float *lookback_VOL_0 = (float *) malloc(loopback_size);
  float *lookback_A_0 = (float *) malloc(loopback_size);
  float *lookback_A_1 = (float *) malloc(loopback_size);
  float *lookback_A_2 = (float *) malloc(loopback_size);
  float *lookback_S_0 = (float *) malloc(loopback_size);
  float *lookback_EPS_0 = (float *) malloc(loopback_size);
  float *lookback_MU = (float *) malloc(loopback_size);
  float *lookbackSimulationResultsMean = (float *) malloc(loopback_size);
  float *lookbackSimulationResultsVariance = (float *) malloc(loopback_size);

  for (unsigned i = 0; i < LOOKBACK_NUM_PARAMETER_VALUES; i++)
  {
    lookback_VOL_0[i] = Rand();
    lookback_A_0[i] = Rand();
    lookback_A_1[i] = Rand();
    lookback_A_2[i] = Rand();
    lookback_S_0[i] = Rand();
    lookback_EPS_0[i] = Rand();
    lookback_MU[i] = Rand();
  }

  unsigned int *tauswortheSeeds = (unsigned int *) malloc(seed_size);
  for (unsigned i = 0; i < TAUSWORTHE_NUM_SEEDS; i++)
    tauswortheSeeds[i] = (uint)rand() + 16;

  float *d_lookback_VOL_0, *d_lookback_A_0, *d_lookback_A_1,
        *d_lookback_A_2, *d_lookback_S_0, *d_lookback_EPS_0, *d_lookback_MU;
  float *d_lookbackSimulationResultsMean, *d_lookbackSimulationResultsVariance;
  unsigned int *d_tauswortheSeeds;

  cudaMalloc((void**) &d_tauswortheSeeds, seed_size);
  cudaMalloc((void**) &d_lookback_VOL_0, loopback_size);
  cudaMalloc((void**) &d_lookback_A_0, loopback_size);
  cudaMalloc((void**) &d_lookback_A_1, loopback_size);
  cudaMalloc((void**) &d_lookback_A_2, loopback_size);
  cudaMalloc((void**) &d_lookback_S_0, loopback_size);
  cudaMalloc((void**) &d_lookback_EPS_0, loopback_size);
  cudaMalloc((void**) &d_lookback_MU, loopback_size);
  cudaMalloc((void**) &d_lookbackSimulationResultsMean, loopback_size);
  cudaMalloc((void**) &d_lookbackSimulationResultsVariance, loopback_size);

  cudaMemcpy(d_tauswortheSeeds, tauswortheSeeds, seed_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_VOL_0, lookback_VOL_0, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_A_0, lookback_A_0, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_A_1, lookback_A_1, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_A_2, lookback_A_2, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_S_0, lookback_S_0, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_EPS_0, lookback_EPS_0, loopback_size, cudaMemcpyHostToDevice);
  cudaMemcpy(d_lookback_MU, lookback_MU, loopback_size, cudaMemcpyHostToDevice);

  // Execute the Tausworthe version of the lookback option
  dim3 grid (LOOKBACK_TAUSWORTHE_NUM_BLOCKS, 1, 1);
  dim3 threads (LOOKBACK_TAUSWORTHE_NUM_THREADS, 1, 1);
  const unsigned num_cycles = LOOKBACK_MAX_T;

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    tausworthe_lookback <<< grid, threads >>> (
       num_cycles,
       d_tauswortheSeeds,
       d_lookbackSimulationResultsMean,
       d_lookbackSimulationResultsVariance,
       d_lookback_VOL_0,
       d_lookback_EPS_0,
       d_lookback_A_0,
       d_lookback_A_1,
       d_lookback_A_2,
       d_lookback_S_0,
       d_lookback_MU);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);

  cudaMemcpy(lookbackSimulationResultsMean, d_lookbackSimulationResultsMean,
             loopback_size, cudaMemcpyDeviceToHost);
  cudaMemcpy(lookbackSimulationResultsVariance, d_lookbackSimulationResultsVariance,
             loopback_size, cudaMemcpyDeviceToHost);

  if (dump) {
    for (unsigned i = 0; i < LOOKBACK_NUM_PARAMETER_VALUES; i++)
      printf("%d %.3f %.3f\n", i, lookbackSimulationResultsMean[i], 
                              lookbackSimulationResultsVariance[i]);
  }

  free(lookback_VOL_0);
  free(lookback_A_0);
  free(lookback_A_1);
  free(lookback_A_2);
  free(lookback_S_0);
  free(lookback_EPS_0);
  free(lookback_MU);
  free(lookbackSimulationResultsMean);
  free(lookbackSimulationResultsVariance);
  free(tauswortheSeeds);

  cudaFree(d_tauswortheSeeds);
  cudaFree(d_lookback_VOL_0);
  cudaFree(d_lookback_A_0);
  cudaFree(d_lookback_A_1);
  cudaFree(d_lookback_A_2);
  cudaFree(d_lookback_S_0);
  cudaFree(d_lookback_EPS_0);
  cudaFree(d_lookback_MU);
  cudaFree(d_lookbackSimulationResultsMean);
  cudaFree(d_lookbackSimulationResultsVariance);

  return 0;
}


