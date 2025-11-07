================================================================================
PROGRAM: pso-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernel.h
// RELATIVE PATH: pso-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#ifndef KERNEL_H_
#define KERNEL_H_

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define F(x) (1.f + ((x) - 1.f) / 4.f)

const   int DIM = 30;  // number of dimensions
const float START_RANGE_MIN = -5.12f;
const float START_RANGE_MAX = 5.12f;
const float OMEGA = 0.5f;
const float c1 = 1.5f;
const float c2 = 1.5f;
const float phi = 3.1415f;

float getRandom(float low,float high);
float getRandomClamped(int seed);
float host_fitness_function(float x[]);

void pso(int p,int r,float *positions,float *velocities,float *pBests,float *gBest);
extern "C" void gpu_pso(int p,int r,float *positions,float *velocities,float *pBests,float *gBest);

#endif /* KERNEL_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: kernel_cpu.cpp
// RELATIVE PATH: pso-cuda/kernel_cpu.cpp
////////////////////////////////////////////////////////////////////////////////

#include "kernel.h"

float host_fitness_function(float x[])
{
  float res = 0.f;
  float y1 = F(x[0]);
  float yn = F(x[DIM-1]);

  res += powf(sinf(phi*y1), 2.f) + powf(yn-1, 2.f);

  for(int i = 0; i < DIM-1; i++)
  {
    float y = F(x[i]);
    float yp = F(x[i+1]);
    res += powf(y-1.f, 2.f) * (1.f + 10.f * powf(sinf(phi*yp), 2.f));
  }

  return res;
}

float getRandom(float low,float high)
{
  return low+float(((high-low)+1.f)*rand()/((float)RAND_MAX+1.f));
}

float getRandomClamped(int seed)
{
  srand(seed);
  return (float)rand()/(float)RAND_MAX;
}

void pso(int p,int r,float *positions,float *velocities,float *pBests,float *gBest)
{
  float tempParticle1[DIM];
  float tempParticle2[DIM];

  for(int iter=0;iter<r;iter++)
  {
    float rp=getRandomClamped(iter);
    float rg=getRandomClamped(r-iter);

    for(int i=0;i<p*DIM;i++)
    {
      velocities[i]=OMEGA*velocities[i]+
                    c1*rp*(pBests[i]-positions[i])+
                    c2*rg*(gBest[i%DIM]-positions[i]);

      positions[i]+=velocities[i];
    }

    for(int i=0;i<p*DIM;i+=DIM)
    {
      for(int j=0;j<DIM;j++)
      {
        tempParticle1[j]=positions[i+j];
        tempParticle2[j]=pBests[i+j];
      }
      if(host_fitness_function(tempParticle1)<host_fitness_function(tempParticle2))
      {
        for(int j=0;j<DIM;j++)
          pBests[i+j]=tempParticle1[j];

        if(host_fitness_function(tempParticle1)< 130.f) //host_fitness_function(gBest))
        {
          for(int j=0;j<DIM;j++) {
            gBest[j] += tempParticle1[j];
          }
        }
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: kernel_gpu.cu
// RELATIVE PATH: pso-cuda/kernel_gpu.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cuda.h>
#include "kernel.h"

__device__ float fitness_function(float x[])
{
  float y1 = F(x[0]);
  float yn = F(x[DIM-1]);
  float res = powf(sinf(phi*y1), 2.f) + powf(yn-1, 2.f);

  for(int i = 0; i < DIM-1; i++)
  {
    float y = F(x[i]);
    float yp = F(x[i+1]);
    res += powf(y-1.f, 2.f) * (1.f + 10.f * powf(sinf(phi*yp), 2.f));
  }

  return res;
}

__global__
void kernelUpdateParticle(float *__restrict__ positions,
                          float *__restrict__ velocities,
                          const float *__restrict__ pBests,
                          const float *__restrict__ gBest,
                          const int p,
                          const float rp,
                          const float rg)
{
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= p*DIM) return;

  velocities[i]=OMEGA*velocities[i]+
                c1*rp*(pBests[i]-positions[i])+
                c2*rg*(gBest[i%DIM]-positions[i]);
  positions[i]+=velocities[i];
}

__global__
void kernelUpdatePBest(const float *__restrict__ positions,
                             float *__restrict__ pBests,
                             float *__restrict__ gBest,
                       const int p)
{
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i >= p) return;
  i = i*DIM;

  float tempParticle1[DIM];
  float tempParticle2[DIM];

  for(int j=0;j<DIM;j++)
  {
    tempParticle1[j]=positions[i+j];
    tempParticle2[j]=pBests[i+j];
  }

  if(fitness_function(tempParticle1)<fitness_function(tempParticle2))
  {
    for(int j=0;j<DIM;j++)
      pBests[i+j]=tempParticle1[j];

    if(fitness_function(tempParticle1)<130.f) //fitness_function(gBest))
    {
      for(int j=0;j<DIM;j++) {
        atomicAdd(gBest+j,tempParticle1[j]);
      }
    }
  }
}

extern "C" void gpu_pso(int p, int r,
                        float *positions,float *velocities,float *pBests,float *gBest)
{
  int size = p*DIM;
  size_t size_byte = sizeof(float) * size;
  size_t res_size_byte = sizeof(float) * DIM;

  float *devPos;
  float *devVel;
  float *devPBest;
  float *devGBest;

  cudaMalloc((void**)&devPos,size_byte);
  cudaMalloc((void**)&devVel,size_byte);
  cudaMalloc((void**)&devPBest,size_byte);
  cudaMalloc((void**)&devGBest,res_size_byte);

  int threadNum=256;
  int blocksNum1=(size+threadNum-1)/threadNum;
  int blocksNum2=(p+threadNum-1)/threadNum;

  cudaMemcpy(devPos,positions,size_byte,cudaMemcpyHostToDevice);
  cudaMemcpy(devVel,velocities,size_byte,cudaMemcpyHostToDevice);
  cudaMemcpy(devPBest,pBests,size_byte,cudaMemcpyHostToDevice);
  cudaMemcpy(devGBest,gBest,res_size_byte,cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for(int iter=0;iter<r;iter++)
  {
    float rp=getRandomClamped(iter);
    float rg=getRandomClamped(r-iter);
    kernelUpdateParticle<<<blocksNum1,threadNum>>>(
      devPos,devVel,devPBest,devGBest,
      p,rp,rg);

    kernelUpdatePBest<<<blocksNum2,threadNum>>>(devPos,devPBest,devGBest,p);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", time * 1e-3f / r);
  
  cudaMemcpy(gBest,devGBest,res_size_byte,cudaMemcpyDeviceToHost);
  cudaMemcpy(pBests,devPBest,size_byte,cudaMemcpyDeviceToHost);

  cudaFree(devPos);
  cudaFree(devVel);
  cudaFree(devPBest);
  cudaFree(devGBest);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: main.cpp
// RELATIVE PATH: pso-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include "kernel.h"

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <number of particles> <repeat>\n", argv[0]);
    return 1;
  }
  const int p = atoi(argv[1]);
  const int r = atoi(argv[2]);

  printf("Number of particles is %d\n", p);
  printf("Number of dimensions is %d\n", DIM);

  size_t size = p * DIM;
  size_t size_byte = sizeof(float) * size;

  float *positions = (float*) malloc (size_byte);
  float *velocities = (float*) malloc (size_byte);
  float *pBests = (float*) malloc (size_byte);
  float *pBests_ref = (float*) malloc (size_byte);
  float *gBest = (float*) malloc (sizeof(float) * DIM);

  srand(123);

  for(size_t i=0;i<size;i++)
  {
    positions[i]=getRandom(START_RANGE_MIN,START_RANGE_MAX);
    pBests[i]=pBests_ref[i]=positions[i];
    velocities[i]=0;
  }

  for(int i=0;i<DIM;i++) gBest[i]=pBests[i];

  printf("\nExecute PSO on a device\n");
  gpu_pso(p,r,positions,velocities,pBests,gBest);

  // The result of floating-point atomic adds
  printf("Result=%f\n",host_fitness_function(gBest));

  printf("\nExecute PSO on a host. This may take a while for large problem size..\n");

  for(int i=0;i<DIM;i++) gBest[i]=pBests_ref[i];

  pso(p,r,positions,velocities,pBests_ref,gBest);

  // The result of sequential floating-point adds
  printf("Result=%f\n",host_fitness_function(gBest));

  bool ok = true;
  for(int i=0;i<DIM;i++) {
    if (fabsf(pBests_ref[i] - pBests[i]) > 1e-3f) {
      printf("@%d %f %f\n", i, pBests_ref[i], pBests[i]);
      ok = false;
      break;
    }
  }

  printf("%s\n", ok ? "PASS" : "FAIL");

  free(positions);
  free(velocities);
  free(pBests);
  free(pBests_ref);
  free(gBest);
  return 0;
}


