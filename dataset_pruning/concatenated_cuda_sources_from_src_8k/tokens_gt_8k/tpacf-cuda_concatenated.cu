================================================================================
PROGRAM: tpacf-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: ACF_kernel.cu
// RELATIVE PATH: tpacf-cuda/ACF_kernel.cu
////////////////////////////////////////////////////////////////////////////////

/*
   Illinois Open Source License

   University of Illinois/NCSA
   Open Source License

   Copyright © 2009,    University of Illinois.  All rights reserved.

   Developed by: 
   Innovative Systems Lab
   National Center for Supercomputing Applications
http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.

 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.

 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.

 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */


// Angular correlation function kernel
// Takes two sets of cartesians in g_idata1, g_idata2,
// computes dot products for all pairs, uses waterfall search
// to determine the appropriate bin for each dot product,
// and outputs bins in g_odata (packed 4 bins to 1 unsigned int)

// The problem is treated as a grid of dot products.
// Each thread block has 128 threads, and calculates the dot
// products for a 128x128 sub-grid.

#ifndef _ACF_KERNEL_H_
#define _ACF_KERNEL_H_

#define LOG2_GRID_SIZE 14

__device__ __constant__ double binbounds[NUMBINS-1];

// Similar to ACF kernel, but takes advantage of symmetry to cut computations down by half.
// Obviously, due to symmetry, it needs only one input set.
__global__ void ACFKernelSymm(cartesian g_idata1, unsigned int* g_odata)
{
  extern __shared__ double3 sdata[];
  int tx = (blockIdx.x<<7) + threadIdx.x;
  int by = (blockIdx.y<<7);
  if(blockIdx.x < blockIdx.y) {    // All elements computed by block are above the main diagonal
    by <<= (LOG2_GRID_SIZE - 2);
    by += tx;
#pragma unroll
    for(int i=0; i<128; i+=4) {
      g_odata[by+(i<<(LOG2_GRID_SIZE - 2))] = 2088533116; //  (124<<24) + (124<<16) + (124<<8) + (124);
    }
  }
  else if(blockIdx.x > blockIdx.y) {  // All elements computed by block are below the main diagonal
    double temp;
    unsigned int temp2;
    double3 vec1, vec2;

    vec1.x = g_idata1.x[tx];
    vec1.y = g_idata1.y[tx];
    vec1.z = g_idata1.z[tx];
    sdata[threadIdx.x].x = g_idata1.x[by+threadIdx.x];
    sdata[threadIdx.x].y = g_idata1.y[by+threadIdx.x];
    sdata[threadIdx.x].z = g_idata1.z[by+threadIdx.x];

    __syncthreads();

    by <<= (LOG2_GRID_SIZE - 2);
    by += tx;

#pragma unroll
    for(int i=0; i<128; i+=4) {
      temp2 = 0;
#pragma unroll
      for(int j=0; j<4; j++) {
        vec2 = sdata[i+j];
        temp = vec1.x*vec2.x + vec1.y*vec2.y + vec1.z*vec2.z;
        if(temp < binbounds[30]) temp2 += (124<<(j<<3));
        else if(temp < binbounds[29]) temp2 += (120<<(j<<3));
        else if(temp < binbounds[28]) temp2 += (116<<(j<<3));
        else if(temp < binbounds[27]) temp2 += (112<<(j<<3));
        else if(temp < binbounds[26]) temp2 += (108<<(j<<3));
        else if(temp < binbounds[25]) temp2 += (104<<(j<<3));
        else if(temp < binbounds[24]) temp2 += (100<<(j<<3));
        else if(temp < binbounds[23]) temp2 += (96<<(j<<3));
        else if(temp < binbounds[22]) temp2 += (92<<(j<<3));
        else if(temp < binbounds[21]) temp2 += (88<<(j<<3));
        else if(temp < binbounds[20]) temp2 += (84<<(j<<3));
        else if(temp < binbounds[19]) temp2 += (80<<(j<<3));
        else if(temp < binbounds[18]) temp2 += (76<<(j<<3));
        else if(temp < binbounds[17]) temp2 += (72<<(j<<3));
        else if(temp < binbounds[16]) temp2 += (68<<(j<<3));
        else if(temp < binbounds[15]) temp2 += (64<<(j<<3));
        else if(temp < binbounds[14]) temp2 += (60<<(j<<3));
        else if(temp < binbounds[13]) temp2 += (56<<(j<<3));
        else if(temp < binbounds[12]) temp2 += (52<<(j<<3));
        else if(temp < binbounds[11]) temp2 += (48<<(j<<3));
        else if(temp < binbounds[10]) temp2 += (44<<(j<<3));
        else if(temp < binbounds[9]) temp2 += (40<<(j<<3));
        else if(temp < binbounds[8]) temp2 += (36<<(j<<3));
        else if(temp < binbounds[7]) temp2 += (32<<(j<<3));
        else if(temp < binbounds[6]) temp2 += (28<<(j<<3));
        else if(temp < binbounds[5]) temp2 += (24<<(j<<3));
        else if(temp < binbounds[4]) temp2 += (20<<(j<<3));
        else if(temp < binbounds[3]) temp2 += (16<<(j<<3));
        else if(temp < binbounds[2]) temp2 += (12<<(j<<3));
        else if(temp < binbounds[1]) temp2 += (8<<(j<<3));
        else if(temp < binbounds[0]) temp2 += (4<<(j<<3));
        else temp2 += (0<<(j<<3));
      }
      g_odata[by+(i<<(LOG2_GRID_SIZE - 2))] = temp2;
    }
  }
  else {  // blockIdx.x = blockIdx.y, so half the block will be ignorable..
    double temp;
    unsigned int temp2;
    double3 vec1, vec2;

    vec1.x = g_idata1.x[tx];
    vec1.y = g_idata1.y[tx];
    vec1.z = g_idata1.z[tx];
    sdata[threadIdx.x].x = g_idata1.x[by+threadIdx.x];
    sdata[threadIdx.x].y = g_idata1.y[by+threadIdx.x];
    sdata[threadIdx.x].z = g_idata1.z[by+threadIdx.x];

    __syncthreads();

    by <<= (LOG2_GRID_SIZE - 2);
    by += tx;

#pragma unroll
    for(int i=0; i<128; i+=4) {
      temp2 = 0;
#pragma unroll
      for(int j=0; j<4; j++) {
        if(threadIdx.x <= i+j) temp2 += (124<<(j<<3));
        else { 
          vec2 = sdata[i+j];
          temp = vec1.x*vec2.x + vec1.y*vec2.y + vec1.z*vec2.z;
          if(temp < binbounds[30]) temp2 += (124<<(j<<3));
          else if(temp < binbounds[29]) temp2 += (120<<(j<<3));
          else if(temp < binbounds[28]) temp2 += (116<<(j<<3));
          else if(temp < binbounds[27]) temp2 += (112<<(j<<3));
          else if(temp < binbounds[26]) temp2 += (108<<(j<<3));
          else if(temp < binbounds[25]) temp2 += (104<<(j<<3));
          else if(temp < binbounds[24]) temp2 += (100<<(j<<3));
          else if(temp < binbounds[23]) temp2 += (96<<(j<<3));
          else if(temp < binbounds[22]) temp2 += (92<<(j<<3));
          else if(temp < binbounds[21]) temp2 += (88<<(j<<3));
          else if(temp < binbounds[20]) temp2 += (84<<(j<<3));
          else if(temp < binbounds[19]) temp2 += (80<<(j<<3));
          else if(temp < binbounds[18]) temp2 += (76<<(j<<3));
          else if(temp < binbounds[17]) temp2 += (72<<(j<<3));
          else if(temp < binbounds[16]) temp2 += (68<<(j<<3));
          else if(temp < binbounds[15]) temp2 += (64<<(j<<3));
          else if(temp < binbounds[14]) temp2 += (60<<(j<<3));
          else if(temp < binbounds[13]) temp2 += (56<<(j<<3));
          else if(temp < binbounds[12]) temp2 += (52<<(j<<3));
          else if(temp < binbounds[11]) temp2 += (48<<(j<<3));
          else if(temp < binbounds[10]) temp2 += (44<<(j<<3));
          else if(temp < binbounds[9]) temp2 += (40<<(j<<3));
          else if(temp < binbounds[8]) temp2 += (36<<(j<<3));
          else if(temp < binbounds[7]) temp2 += (32<<(j<<3));
          else if(temp < binbounds[6]) temp2 += (28<<(j<<3));
          else if(temp < binbounds[5]) temp2 += (24<<(j<<3));
          else if(temp < binbounds[4]) temp2 += (20<<(j<<3));
          else if(temp < binbounds[3]) temp2 += (16<<(j<<3));
          else if(temp < binbounds[2]) temp2 += (12<<(j<<3));
          else if(temp < binbounds[1]) temp2 += (8<<(j<<3));
          else if(temp < binbounds[0]) temp2 += (4<<(j<<3));
          else temp2 += (0<<(j<<3));
        }
      }
      g_odata[by+(i<<(LOG2_GRID_SIZE - 2))] = temp2;
    }
  }
}


__global__ void ACFKernel(cartesian g_idata1, cartesian g_idata2, unsigned int* g_odata) 
{
  // Shared memory used to store vectors from g_idata2
  extern __shared__ double3 sdata[];
  double temp;
  unsigned int temp2;
  double3 vec1, vec2;
  // tx is the "x position" in the grid
  int tx = (blockIdx.x<<7) + threadIdx.x;
  // "y position" depends on i (see below), this is just y block
  int by = (blockIdx.y<<7);

  // Is coalesced, as cartesians are aligned properly and there are no conflicts.
  vec1.x = g_idata2.x[tx];
  vec1.y = g_idata2.y[tx];
  vec1.z = g_idata2.z[tx];
  // Then reads one unique vector from global to shared per thread, the "shared vectors".
  // Is coalesced for the same reason.
  sdata[threadIdx.x].x = g_idata1.x[by+threadIdx.x];
  sdata[threadIdx.x].y = g_idata1.y[by+threadIdx.x];
  sdata[threadIdx.x].z = g_idata1.z[by+threadIdx.x];
  // Each thread will compute the dot product of its assigned vector with every shared vector.

  // Ensure all reads are finished before using them for any calculations
  __syncthreads();

  // Simplify some notation later on.
  by <<= (LOG2_GRID_SIZE - 2);
  by += tx;

  // Unrolling offers significant speed-up
#pragma unroll
  for(int i=0; i<128; i+=4) {   // Iterate through 128 vectors in sdata
    temp2 = 0;
#pragma unroll
    for(int j=0; j<4; j++) {    // 4 vectors per 1 int output
      // sdata broadcasts sdata[i+j] to all threads in a block; so unnecessary bank conflicts are avoided.
      vec2 = sdata[i+j];
      temp = vec1.x*vec2.x + vec1.y*vec2.y + vec1.z*vec2.z;
      // This follows the form (binNum << (elementNum << 3)).
      // binNum is the bin we are assigning, elementNum is j, and by summing we pack four bin assignments to one int.
      if(temp < binbounds[30]) temp2 += (124<<(j<<3));
      else if(temp < binbounds[29]) temp2 += (120<<(j<<3));
      else if(temp < binbounds[28]) temp2 += (116<<(j<<3));
      else if(temp < binbounds[27]) temp2 += (112<<(j<<3));
      else if(temp < binbounds[26]) temp2 += (108<<(j<<3));
      else if(temp < binbounds[25]) temp2 += (104<<(j<<3));
      else if(temp < binbounds[24]) temp2 += (100<<(j<<3));
      else if(temp < binbounds[23]) temp2 += (96<<(j<<3));
      else if(temp < binbounds[22]) temp2 += (92<<(j<<3));
      else if(temp < binbounds[21]) temp2 += (88<<(j<<3));
      else if(temp < binbounds[20]) temp2 += (84<<(j<<3));
      else if(temp < binbounds[19]) temp2 += (80<<(j<<3));
      else if(temp < binbounds[18]) temp2 += (76<<(j<<3));
      else if(temp < binbounds[17]) temp2 += (72<<(j<<3));
      else if(temp < binbounds[16]) temp2 += (68<<(j<<3));
      else if(temp < binbounds[15]) temp2 += (64<<(j<<3));
      else if(temp < binbounds[14]) temp2 += (60<<(j<<3));
      else if(temp < binbounds[13]) temp2 += (56<<(j<<3));
      else if(temp < binbounds[12]) temp2 += (52<<(j<<3));
      else if(temp < binbounds[11]) temp2 += (48<<(j<<3));
      else if(temp < binbounds[10]) temp2 += (44<<(j<<3));
      else if(temp < binbounds[9]) temp2 += (40<<(j<<3));
      else if(temp < binbounds[8]) temp2 += (36<<(j<<3));
      else if(temp < binbounds[7]) temp2 += (32<<(j<<3));
      else if(temp < binbounds[6]) temp2 += (28<<(j<<3));
      else if(temp < binbounds[5]) temp2 += (24<<(j<<3));
      else if(temp < binbounds[4]) temp2 += (20<<(j<<3));
      else if(temp < binbounds[3]) temp2 += (16<<(j<<3));
      else if(temp < binbounds[2]) temp2 += (12<<(j<<3));
      else if(temp < binbounds[1]) temp2 += (8<<(j<<3));
      else if(temp < binbounds[0]) temp2 += (4<<(j<<3));
      else temp2 += (0<<(j<<3));
    }
    g_odata[by+(i<<(LOG2_GRID_SIZE - 2))] = temp2;
  }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: args.c
// RELATIVE PATH: tpacf-cuda/args.c
////////////////////////////////////////////////////////////////////////////////

/*
   Illinois Open Source License

   University of Illinois/NCSA
   Open Source License

   Copyright © 2009,    University of Illinois.  All rights reserved.

   Developed by: 
   Innovative Systems Lab
   National Center for Supercomputing Applications
http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.

 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.

 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.

 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include "args.h"

extern char *optarg;

void usage(char *name)
{
  printf("Options: <-d data_file_name> <-p data points count> \n");
  printf("         <-r rnd_file_name> <-n rnd_count> <-q random points count> \n");
  printf("         <-o file_name>\n");
  printf("         <-b bins_per_decade> <-l min_angle (degrees)> <-u max angle> [-a] [-j #]\n");

  exit(0);
}

void parse_args(int argc, char **argv, options* args)
{
  int c;

  args->data_name = NULL;
  args->random_name = NULL;
  args->random_count = 0;
  args->ndpoints = 0;
  args->nrpoints = 0;
  args->output_name = NULL;
  args->bins_per_dec = -1;
  args->min_angle = -1.0f;
  args->max_angle = -1.0f;
  args->angle_units = 0;  // degrees
  args->njk = 0;  // by default; can be either 0, or 2,3,..., but not 1

  while ((c = getopt(argc, argv, "d:n:r:p:q:o:j:b:l:u:a")) != EOF)
  {
    switch (c)
    {
      case 'a':
        args->angle_units = 1;  // arcminutes
        break;
      case 'd':
        args->data_name = optarg;
        break;
      case 'r':
        args->random_name = optarg;
        break;
      case 'n':
        args->random_count = atoi(optarg);
        break;
      case 'j':
        args->njk = atoi(optarg);
        break;
      case 'o':
        args->output_name = optarg;
        break;
      case 'p':
        args->ndpoints = atol(optarg);
        break;
      case 'q':
        args->nrpoints = atol(optarg);
        break;
      case 'b':
        args->bins_per_dec = atoi(optarg);
        break;
      case 'l':
        args->min_angle = atof(optarg);
        break;
      case 'u':
        args->max_angle = atof(optarg);
        break;
      default:
        usage(argv[0]);
    }
  }

  if (args->data_name == NULL || args->random_name == NULL ||
      args->random_count < 0 || args->output_name == NULL ||
      args->ndpoints == 0 || args->nrpoints == 0 ||
      args->bins_per_dec < 0 || args->min_angle < 0 ||
      args->max_angle < 0 || args->max_angle <= args->min_angle ||
      args->njk < 0 || args->njk == 1)
    usage(argv[0]);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: args.h
// RELATIVE PATH: tpacf-cuda/args.h
////////////////////////////////////////////////////////////////////////////////

/*
 Illinois Open Source License
 
 University of Illinois/NCSA
 Open Source License
 
 Copyright © 2009,    University of Illinois.  All rights reserved.
 
 Developed by: 
 Innovative Systems Lab
 National Center for Supercomputing Applications
 http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html
 
 Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
 
 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.
 
 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.
 
 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.
 
 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */


#ifndef __ARGS_H__
#define __ARGS_H__

typedef struct _options_
{
    char *data_name;
    char *random_name;
    int random_count;
    int ndpoints;
    int nrpoints;
    char *output_name;
    int bins_per_dec;
    float min_angle;
    float max_angle;
    int angle_units; // 0 - degrees; 1 - arcminutes
    int njk;  // n of jks; can be 0 (no jk), or 2,3,..., but not 1
} options;

void usage(char *name);
void parse_args(int argc, char **argv, options* args);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: compute.cu
// RELATIVE PATH: tpacf-cuda/compute.cu
////////////////////////////////////////////////////////////////////////////////

/*
   Illinois Open Source License

   University of Illinois/NCSA
   Open Source License

   Copyright © 2009,    University of Illinois.  All rights reserved.

   Developed by: 
   Innovative Systems Lab
   National Center for Supercomputing Applications
http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.

 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.

 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.

 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */

#ifndef _GPU_COMPUTE_H_
#define _GPU_COMPUTE_H_

#include "kernel.h"
#include "ACF_kernel.cu"
#include "histogram_kernel.cu"
#include "model_io.cu"
#include "args.h"
#include <sys/time.h>

#define TDIFF(ts, te) (te.tv_sec - ts.tv_sec + (te.tv_usec - ts.tv_usec) * 1e-6)

#define GRID_SIZE  (1 << LOG2_GRID_SIZE)

const dim3 grid(128, 128, 1);
const dim3 threads(128, 1, 1);

// Device-side data storage
cartesian d_idata1;
cartesian d_idata2;
unsigned int* d_odata1;

// Host-side data storage
cartesian h_idata1;
cartesian h_idata2;

// Performance
struct timeval t1, t0;
float t_Compute = 0.0f;

// Writes bin boundaries to GPU constant memory.
void writeBoundaries(double *binbs) {
  cudaMemcpyToSymbol(binbounds, (void*)binbs, (NUMBINS-1)*sizeof(double));
}

// Used to compute DD or RR, takes advantage of symmetry to reduce number of dot products and waterfall searches
// required by half. Unfortunately, due to the limitations of the histogram kernel, every element of d_odata still
// represents a histogram bin assignment; consequently the histogram kernel does just as much work in tileComputeSymm
// as it does in tileCompute.

// type: type = 0 corresponds to DD, type = 1 corresponds to RR.
// size: Number of elements in data or random set (dependent upon type)
// njk: Number of jackknives
// jkSizes: List of jackknife sizes, in order
// nBins: Number of histogram bins
// histo: The function outputs by adding on to this histogram
// stream: CUDA stream
void tileComputeSymm(int type, int size, int njk, int* jkSizes, int nBins, long long* histo, cudaStream_t &stream) {
  // Storage for GPUHistogram output
  unsigned int* subHistoTemp = (unsigned int*)malloc(njk*nBins*sizeof(unsigned int));

  // Find number of kernels necessary on each 'axis'
  int nkernels = iDivUp(size, GRID_SIZE);

  // Stores location in d_odata; used in GPUHistogram calls
  int index;

  for(int i=0; i<nkernels; i++) {
    if(type == 0) {
      cudaMemcpyAsync(d_idata1.x, &h_idata1.x[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata1.y, &h_idata1.y[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata1.z, &h_idata1.z[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
    }
    else {
      cudaMemcpyAsync(d_idata1.x, &h_idata2.x[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata1.y, &h_idata2.y[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata1.z, &h_idata2.z[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
    }
    ACFKernelSymm<<< grid, threads, 128*sizeof(double3), stream >>>(d_idata1, d_odata1);
    index = 0;
    memset(subHistoTemp, 0, njk*nBins*sizeof(unsigned int));
    for(int k=0; k<njk; k++) {
      if(jkSizes[i*njk + k] != 0) {
        GPUHistogram(&subHistoTemp[nBins*k], &d_odata1[index], jkSizes[i*njk + k]*GRID_SIZE, stream);
        index += jkSizes[i*njk + k] * (GRID_SIZE >> 2);
      }
    }
    for(int k=0; k<njk*nBins; k++) {
      histo[k] += subHistoTemp[k];
    }

    for(int j=i+1; j<nkernels; j++) {
      if(type == 0) {
        cudaMemcpyAsync(d_idata2.x, &h_idata1.x[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_idata2.y, &h_idata1.y[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_idata2.z, &h_idata1.z[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      }
      else {
        cudaMemcpyAsync(d_idata2.x, &h_idata2.x[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_idata2.y, &h_idata2.y[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
        cudaMemcpyAsync(d_idata2.z, &h_idata2.z[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      }
      ACFKernel<<< grid, threads, 128*sizeof(double3), stream >>>(d_idata1, d_idata2, d_odata1);
      index = 0;
      memset(subHistoTemp, 0, njk*nBins*sizeof(unsigned int));
      for(int k=0; k<njk; k++) {
        if(jkSizes[i*njk + k] != 0) {
          GPUHistogram(&subHistoTemp[nBins*k], &d_odata1[index], jkSizes[i*njk + k]*GRID_SIZE, stream);
          index += jkSizes[i*njk + k] * (GRID_SIZE >> 2);
        }
      }
      for(int k=0; k<njk*nBins; k++) {
        histo[k] += subHistoTemp[k];
      }
    }
  }
}

// Used to compute DR. 
// dataSize: Size of data set
// randomSize: Size of random set
// All else: See descriptions in tileComputeSymm
void tileCompute(int dataSize, int randomSize, int njk, int* jkSizes, int nBins, long long* histo, cudaStream_t &stream) {
  unsigned int* subHistoTemp = (unsigned int*)malloc(njk*nBins*sizeof(unsigned int));

  int ndkernels = iDivUp(dataSize, GRID_SIZE);
  int nrkernels = iDivUp(randomSize, GRID_SIZE);

  int index;

  for(int i=0; i<ndkernels; i++) {
    cudaMemcpyAsync(d_idata1.x, &h_idata1.x[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_idata1.y, &h_idata1.y[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_idata1.z, &h_idata1.z[i*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
    for(int j=0; j<nrkernels; j++) {
      cudaMemcpyAsync(d_idata2.x, &h_idata2.x[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata2.y, &h_idata2.y[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      cudaMemcpyAsync(d_idata2.z, &h_idata2.z[j*GRID_SIZE], GRID_SIZE*sizeof(double), cudaMemcpyHostToDevice, stream);
      ACFKernel<<< grid, threads, 128*sizeof(double3), stream >>>(d_idata1, d_idata2, d_odata1);
      index = 0;
      memset(subHistoTemp, 0, njk*nBins*sizeof(unsigned int));
      for(int k=0; k<njk; k++) {
        if(jkSizes[i*njk + k] != 0) {
          GPUHistogram(&subHistoTemp[nBins*k], &d_odata1[index], jkSizes[i*njk + k]*GRID_SIZE, stream);
          index += jkSizes[i*njk + k] * (GRID_SIZE >> 2);
        }
      }
      for(int k=0; k<njk*nBins; k++) {
        histo[k] += subHistoTemp[k];
      }
    }
  }
}


// Computes histograms and writes to DDs, DRs, RRs. These must be compiled by the host program;
// the function outputs njk sub-histograms for each, the sum of which is the full histogram.
// Note that data should be sorted according to jackknife; otherwise results will be meaningless.

// dataName: File name of data points file.
// randomNames: File name stem of random points file.
// nr: Number of random files. Random files are assumed to be of the form randomNames.i where 1 <= i <= nr.
// dataSize: Number of elements to read from data points file.
// randomSize: Number of elements to read from each random points file.
// njk: Number of jackknives.
// jkSizes: Ordered list of jackknife sizes. Each size must be a multiple of 4 currently.
// nBins: Number of histogram bins.
// zeroBin: Index of bin which contains 0.0f: Necessary to correct for padding
// DDs, DRs, RRs: Output subhistogram lists.
void doComputeGPU(char* dataName, char* randomNames, int nr, int dataSize, int randomSize, int njk, int* jkSizes, 
    int nBins, int zeroBin, long long** DDs, long long** DRs, long long** RRs) {
  // DDs, DRs, RRs are not assumed to be allocated or cleared.
  *DDs = (long long*)malloc(nBins*njk*sizeof(long long));
  *DRs = (long long*)malloc(nBins*njk*nr*sizeof(long long));
  *RRs = (long long*)malloc(nBins*nr*sizeof(long long));
  memset(*DDs, 0, nBins*njk*sizeof(long long));
  memset(*DRs, 0, nBins*njk*nr*sizeof(long long));
  memset(*RRs, 0, nBins*nr*sizeof(long long));

  int ndkernels = iDivUp(dataSize, GRID_SIZE);
  int nrkernels = iDivUp(randomSize, GRID_SIZE);
  int* dkerneljkSizes = (int*)malloc(njk*ndkernels*sizeof(int));
  int* rkerneljkSizes = (int*)malloc(njk*nrkernels*sizeof(int));
  memset(dkerneljkSizes, 0, njk*ndkernels*sizeof(int));
  memset(rkerneljkSizes, 0, njk*nrkernels*sizeof(int));

  int currentjk = 0;
  int numwrittencurrentjk = 0;
  for(int i=0; i<ndkernels; i++) {
    int remainder = GRID_SIZE;
    while(remainder > 0 && currentjk < njk) {
      if(remainder < jkSizes[currentjk] - numwrittencurrentjk) {
        dkerneljkSizes[i*njk + currentjk] += remainder;
        numwrittencurrentjk += remainder;
        remainder = 0;
      }
      else {
        remainder = remainder - (jkSizes[currentjk] - numwrittencurrentjk);
        dkerneljkSizes[i*njk + currentjk] += (jkSizes[currentjk] - numwrittencurrentjk);
        currentjk++;
        numwrittencurrentjk = 0;
      }
    }
  }

  for(int i=0; i<nrkernels-1; i++) {
    rkerneljkSizes[i*njk] += GRID_SIZE;
  }
  rkerneljkSizes[(nrkernels-1)*njk] += (randomSize % GRID_SIZE == 0) ? GRID_SIZE : randomSize % GRID_SIZE;

  // Kernel invocations require that the input data have 16384 elements, so pad the data to a multiple of 16384.
  int dataSizePadded = dataSize + ((GRID_SIZE - (dataSize % GRID_SIZE)) % GRID_SIZE);
  int randomSizePadded = randomSize + ((GRID_SIZE - (randomSize % GRID_SIZE)) % GRID_SIZE);

  // Use page-locked host memory; somewhat faster, and host-side memory requirements are rather small.
  cudaMallocHost((void**)&h_idata1.x, dataSizePadded*sizeof(double));
  cudaMallocHost((void**)&h_idata1.y, dataSizePadded*sizeof(double));
  cudaMallocHost((void**)&h_idata1.z, dataSizePadded*sizeof(double));
  h_idata1.jk = (int*)malloc(dataSize*sizeof(int));

  cudaMallocHost((void**)&h_idata2.x, randomSizePadded*sizeof(double));
  cudaMallocHost((void**)&h_idata2.y, randomSizePadded*sizeof(double));
  cudaMallocHost((void**)&h_idata2.z, randomSizePadded*sizeof(double));
  h_idata2.jk = (int*)malloc(randomSize*sizeof(int));

  // Ensure that the dot product of a padding element and any other element gets mapped to the bin containing 0.0f.
  for(int i=dataSize; i<dataSizePadded; i++) {
    h_idata1.x[i] = double(0.0);
    h_idata1.y[i] = double(0.0);
    h_idata1.z[i] = double(0.0);
  }
  for(int i=randomSize; i<randomSizePadded; i++) {
    h_idata2.x[i] = double(0.0);
    h_idata2.y[i] = double(0.0);
    h_idata2.z[i] = double(0.0);
  }

  // Allocate device memory for inputs and output.
  cudaMalloc((void**)&d_idata1.x, GRID_SIZE*sizeof(double));
  cudaMalloc((void**)&d_idata1.y, GRID_SIZE*sizeof(double));
  cudaMalloc((void**)&d_idata1.z, GRID_SIZE*sizeof(double));
  d_idata1.jk = NULL;
  cudaMalloc((void**)&d_idata2.x, GRID_SIZE*sizeof(double));
  cudaMalloc((void**)&d_idata2.y, GRID_SIZE*sizeof(double));
  cudaMalloc((void**)&d_idata2.z, GRID_SIZE*sizeof(double));
  d_idata2.jk = NULL;
  cudaMalloc((void**)&d_odata1, GRID_SIZE*GRID_SIZE*sizeof(unsigned int)/4);

  histoInit();

  cudaStream_t stream;
  cudaStreamCreate(&stream);

  struct timeval t3, t2, t1, t0;
  float t_computeDD=0, t_computeRRS=0, t_computeDRS=0, t_fileIO=0;

  gettimeofday(&t0, NULL);

  char fname[256];
  readdatafile(dataName, h_idata1, dataSize);

  gettimeofday(&t1, NULL);

  // Compute DD
  tileComputeSymm(0, dataSize, njk, dkerneljkSizes, nBins, *DDs, stream);

  gettimeofday(&t2, NULL);

  t_fileIO += TDIFF(t0, t1);
  t_computeDD = TDIFF(t1, t2);

  for(int i=0; i<nr; i++) {
    sprintf(fname, "%s.%i", randomNames, i+1);
    gettimeofday(&t0, NULL);

    readdatafile(fname, h_idata2, randomSize);
    gettimeofday(&t1, NULL);

    // Compute DR_i
    tileCompute(dataSize, randomSize, njk, dkerneljkSizes, nBins, &(*DRs)[njk*nBins*i], stream);
    gettimeofday(&t2, NULL);

    // Compute RR_i
    tileComputeSymm(1, randomSize, njk, rkerneljkSizes, nBins, &(*RRs)[nBins*i], stream);
    gettimeofday(&t3, NULL);

    t_fileIO += TDIFF(t0, t1);  
    t_computeDRS += TDIFF(t1, t2);
    t_computeRRS += TDIFF(t2, t3);
  }

  // Correct for error introduced by padding vectors.
  int padfactor = randomSizePadded - randomSize;
  for(int i=0; i<nr; i++) {
    (*RRs)[nBins*i + zeroBin] -= padfactor*randomSize;
    for(int j=0; j<njk; j++) {
      (*DRs)[nBins*njk*i + nBins*j + zeroBin] -= padfactor*jkSizes[j];
    }
  }
  for(int i=0; i<njk; i++) {
    (*DDs)[nBins*i + zeroBin] -= padfactor*jkSizes[i];
  }

  // Tidy up.
  cudaStreamDestroy(stream);
  histoClose();
  cudaFree(d_idata1.x);
  cudaFree(d_idata1.y);
  cudaFree(d_idata1.z);
  cudaFree(d_idata2.x);
  cudaFree(d_idata2.y);
  cudaFree(d_idata2.z);
  cudaFree(d_odata1);
  cudaFreeHost(h_idata1.x);
  cudaFreeHost(h_idata1.y);
  cudaFreeHost(h_idata1.z);
  free(h_idata1.jk);
  cudaFreeHost(h_idata2.x);
  cudaFreeHost(h_idata2.y);
  cudaFreeHost(h_idata2.z);
  free(h_idata2.jk);

  printf("================================================\n");
  printf("Time to compute DD: %.4f sec\n", t_computeDD);
  printf("Time to compute RRS: %.4f sec\n", t_computeRRS);
  printf("Time to compute DRS: %.4f sec\n", t_computeDRS);
  printf("Time to load data files: %.4f sec\n", t_fileIO);
  printf("Time to compute DD, RRS, & DRS: %.4f sec\n", t_computeDD+t_computeRRS+t_computeDRS);
  printf("TOTAL time (DD+RRS+DRS+IO): %.4f sec\n", t_computeDD+t_computeRRS+t_computeDRS+t_fileIO);
  printf("================================================\n");  
}

void compileHistograms(long long* DDs, long long* DRs, long long* RRs, long long*** DD, long long*** DR, 
    long long*** RR, options *args) {
  *DD = (long long**)malloc(((*args).njk+1)*sizeof(long long*));
  *DR = (long long**)malloc(((*args).njk+1)*sizeof(long long*));
  *RR = (long long**)malloc(1*sizeof(long long*));
  for(int i=0; i<=(*args).njk; i++) {
    (*DD)[i] = (long long*)malloc(NUMBINS*sizeof(long long));
    (*DR)[i] = (long long*)malloc(NUMBINS*sizeof(long long));
    memset((*DD)[i], 0, NUMBINS*sizeof(long long));
    memset((*DR)[i], 0, NUMBINS*sizeof(long long));
  }
  (*RR)[0] = (long long*)malloc(NUMBINS*sizeof(long long));
  memset((*RR)[0], 0, NUMBINS*sizeof(long long));

  for(int i=0; i<NUMBINS; i++) {
    for(int k=0; k<(*args).njk; k++) {
      (*DD)[0][i] += DDs[NUMBINS*k + i];
    }
    for(int j=0; j<(*args).random_count; j++) {
      for(int k=0; k<(*args).njk; k++) {
        (*DR)[0][i] += DRs[(j*(*args).njk + k)*NUMBINS + i];
      }
      (*RR)[0][i] += RRs[j*NUMBINS + i];
    }
  }

  for(int k=1; k<=(*args).njk; k++) {
    for(int i=0; i<NUMBINS; i++) {
      (*DD)[k][i] = (*DD)[0][i] - DDs[(k-1)*NUMBINS + i];
      (*DR)[k][i] = (*DR)[0][i];
      for(int j=0; j<(*args).random_count; j++) {
        (*DR)[k][i] -= DRs[(j*(*args).njk + k - 1)*NUMBINS + i];
      }
    }
  }
}  

#endif






////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: histogram_kernel.cu
// RELATIVE PATH: tpacf-cuda/histogram_kernel.cu
////////////////////////////////////////////////////////////////////////////////

/*
   Illinois Open Source License

   University of Illinois/NCSA
   Open Source License

   Copyright © 2009,    University of Illinois.  All rights reserved.

   Developed by: 
   Innovative Systems Lab
   National Center for Supercomputing Applications
http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.

 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.

 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.

 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */

#ifndef _HISTOGRAM_KERNEL_H_
#define _HISTOGRAM_KERNEL_H_

#include <algorithm>

// 64 bin histogram kernel, based on nVidia whitepaper.

// NUMBINS: Number of bins, should be <= 64 on G8x hardware due to memory.
// NUMTHREADS: Number of threads per block, should be 128-256 and a multiple of 32.
// MAXNUMBLOCKS: Max number of blocks (for memory limitations).
// MAXBLOCKSEND: Merge will reduce the number of blocks to this.
// DATAPERBLOCK: Number of 32 bit words processed by each block.
//         (Note: 63 is to prevent overrun in the 1 byte counters.)
// MEMPERBLOCK: Shared memory used to store per-thread sub-histograms.
// HISTOSIZE: Size of a histogram.
#define   NUMTHREADS    128
#define   MAXNUMBLOCKS  16384
#define   MAXBLOCKSEND  32
#define   DATAPERBLOCK  (NUMTHREADS * 63)
#define   MEMPERBLOCK   (NUMTHREADS * NUMBINS)
#define   HISTOSIZE     (NUMBINS * sizeof(unsigned int))

// Device-side and Host-side memory for output.
unsigned int *d_odata;
unsigned int *h_odata;

// Helper function, integer division with rounding up.
int iDivUp(int a, int b);
// Computes per-block sub-histograms and stores them in g_odata
__global__ void histoKernel(unsigned int*__restrict__ g_odata, unsigned int*__restrict__ g_idata, int size);
// Compiles per-block sub-histograms into MAXBLOCKSEND sub-histograms.
__global__ void mergeKernel(unsigned int* g_iodata, int numBlocks);


// Init and Close are used so that the histogram function can be called many times
// without having to reallocate memory each time.
// Allocate memory
void histoInit(void) {
  cudaMallocHost((void**)&h_odata, HISTOSIZE * MAXBLOCKSEND);
  cudaMalloc((void **)&d_odata, MAXNUMBLOCKS * HISTOSIZE);
}

// Free memory
void histoClose(void) {
  cudaFree(d_odata);
  cudaFreeHost(h_odata);
}

// Host-side function; returns a NUMBINS bin histogram in h_result based off of d_idata
// IMPORTANT: d_idata is assumed to pack four bin assignments in a 32 bit integer, treating
// the 6 upper bits (0xFC) of each byte as a bin assignment. num is the number of bin assignments,
// not the number of integers in d_idata.
void GPUHistogram(unsigned int* h_result, unsigned int* d_idata, int num, cudaStream_t &stream) {
  // Determine necessary number of blocks, return if too many are needed, etc.
  const int numBlocks = iDivUp(num >> 2, DATAPERBLOCK);
  if(numBlocks > MAXNUMBLOCKS) {
    printf("Data set too large for GPU Histogram.");
    return;
  }
  // Create per-block sub-histograms in device global memory.
  dim3 grid(numBlocks, 1, 1);
  dim3 threads(NUMTHREADS, 1, 1);
  histoKernel<<< grid, threads, 0, stream >>>(d_odata, d_idata, num >> 2);

  // If there are fewer blocks than MAXBLOCKSEND+1, we can move on to compiling the sub-histograms.
  const int endNumBlocks = std::min(MAXBLOCKSEND, numBlocks);
  if(MAXBLOCKSEND < numBlocks){
    // Otherwise we used the merge kernel to reduce the number of sub-histograms to MAXBLOCKSEND.
    grid = make_uint3(MAXBLOCKSEND, 1, 1);
    threads = make_uint3(NUMBINS, 1, 1);
    mergeKernel<<< grid, threads, 0, stream >>>(d_odata, numBlocks);
  }
  // Copy at most MAXBLOCKSEND sub-histograms to h_odata.
  cudaMemcpyAsync(h_odata, d_odata, endNumBlocks * HISTOSIZE, cudaMemcpyDeviceToHost, stream);
  cudaStreamSynchronize(stream);
  // Compile the sub-histograms in the beginning of h_odata.
  for(int i = 1; i < endNumBlocks; i++){
    for(int j = 0; j < NUMBINS; j++)
      h_odata[j] += h_odata[i * NUMBINS + j];
  }
  // Fill in data in h_result.
  for(int i = 0; i < NUMBINS; i++) {
    h_result[i] = h_odata[i];
  }
}

int iDivUp(int a, int b){
  return (a%b != 0) ? (a/b + 1) : (a/b);
}

// g_odata are actual unsigned ints; g_idata pack four bin assignments as per above
// size is actually the number of unsigned ints in g_idata now, unlike num above.
__global__ void histoKernel(unsigned int*__restrict__ g_odata, unsigned int*__restrict__ g_idata, int size) {
  // Map [31:6] bits to [31:6], [5:4] bits to [1:0], and [3:0] bits to [5:2]
  // This ensures there are no bank conflicts when accessing s_Hist below.
  // Basically, the location we write to is (threadPos + data*NUMTHREADS)/4.
  // We take this mod 16 to find the bank we write to
  // data*NUMTHREADS / 4 is congruent to 0 mod 16
  // So we write to bank (threadPos / 4) % 16, or the [5:2] bits of threadPos.
  const int threadPos = (threadIdx.x & (~63)) | ((threadIdx.x & 15) << 2) | ((threadIdx.x & 48) >> 4);

  // Stores all per-thread sub-histograms
  __shared__ unsigned char s_Hist[MEMPERBLOCK];

  // Zero them out
  for(int pos = threadIdx.x; pos < (MEMPERBLOCK >> 2); pos += blockDim.x)
    ((unsigned int *)s_Hist)[pos] = 0;

  __syncthreads();

  // Location in g_idata in which this block starts reading
  const int gStart = __mul24(blockIdx.x, DATAPERBLOCK);
  // Amount of data to be processed by this block
  const int blockData = min(size - gStart, DATAPERBLOCK);

  unsigned int dataTemp;
  for(int pos = threadIdx.x; pos < blockData; pos += blockDim.x){
    // Read in integer from global memory, increment appropriate bins in shared memory.
    dataTemp = g_idata[gStart + pos];
    s_Hist[threadPos + __mul24( (dataTemp >>  2) & 63, NUMTHREADS)]++;
    s_Hist[threadPos + __mul24( (dataTemp >> 10) & 63, NUMTHREADS)]++;
    s_Hist[threadPos + __mul24( (dataTemp >> 18) & 63, NUMTHREADS)]++;
    s_Hist[threadPos + __mul24( (dataTemp >> 26) & 63, NUMTHREADS)]++;
  }

  __syncthreads();

  // Use NUMBINS threads to create a per-block sub-histogram from the data in shared memory
  if(threadIdx.x < NUMBINS){
    unsigned int sum = 0;
    // Each thread calculates the total number of elements in bin tid.
    const int tid = threadIdx.x;
    // Starting point in the histogram
    const int hStart = __mul24(tid, NUMTHREADS);
    // Another trick to ensure no bank conflicts. See nVidia whitepaper for more details.
    const int accumStart = (threadIdx.x & 15) * 4;

    // Iterate through thread sub-histograms' tid bins to calculate the sum.
    for(int i = 0, accum = accumStart; i < NUMTHREADS; i++){
      sum += s_Hist[hStart + accum];
      if(++accum == NUMTHREADS) accum = 0;
    }
    // Write to global memory.
    g_odata[blockIdx.x * NUMBINS + tid] = sum;
  }
}

// Merges numBlocks per-block sub-histograms into gridDim.x sub-histograms.
// (gridDim.x should be MAXBLOCKSEND for obvious reasons)
__global__ void mergeKernel(unsigned int* d_iodata, int numBlocks) {
  // Total number of histogram bins.
  const int size = numBlocks * NUMBINS;
  // (Starting) Position in global memory for this thread.
  const int gPos = blockIdx.x * NUMBINS + threadIdx.x;
  // Number of threads
  const int numThreads = gridDim.x * blockDim.x;
  unsigned int sum = 0;

  // Compute bin counts for new sub-histograms
  for(int pos = gPos; pos < size; pos += numThreads)
    sum += d_iodata[pos];

  // Write to memory, overwriting the (now useless) first portion of d_iodata.
  d_iodata[gPos] = sum;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: kernel.h
// RELATIVE PATH: tpacf-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#pragma once

#include <stdio.h>
#include <math.h>

#define NUMBINS 64

struct cartesian {
  double *x;
  double *y;
  double *z;
  int *jk;
};



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: main.c
// RELATIVE PATH: tpacf-cuda/main.c
////////////////////////////////////////////////////////////////////////////////

/*
 Illinois Open Source License
 
 University of Illinois/NCSA
 Open Source License
 
 Copyright © 2009,    University of Illinois.  All rights reserved.
 
 Developed by: 
 Innovative Systems Lab
 National Center for Supercomputing Applications
 http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html
 
 Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
 
 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.
 
 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.
 
 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.
 
 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */

#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "args.h"
#include "kernel.h"

#define TDIFF(ts, te) (te.tv_sec - ts.tv_sec + (te.tv_usec - ts.tv_usec) * 1e-6)

#define d2r M_PI/180.0

double *init_bins(int bins_per_dec, float min_angle, float max_angle, int angle_units, int *nbins);
void calculatejkSizes(int njk, int ndPoints, int** jkSizes);
void write_results(long long **DD, long long **RRS, long long **DRS, int njk, int nbins, int bins_per_dec, float min_angle, int random_count, char *fname);

void writeBoundaries(double *binbs);
void doComputeGPU(char* dataName, char* randomNames, int nr, int dataSize, int randomSize, int njk, int* jkSizes, int nBins,
    int zeroBin, long long** DDs, long long** DRs, long long** RRs);
void compileHistograms(long long* DDs, long long* DRs, long long* RRs, long long*** DD, long long*** DR, long long*** RR, options *args);

int main(int argc, char* argv[])
{
  struct timeval T0, T1;

  gettimeofday(&T0, NULL);

  options args;
  parse_args(argc, argv, &args);

  printf("\ndata file: %s \n", args.data_name);
  printf("number of data points: %d\n", args.ndpoints);
  printf("random data files: %s.1-%i\n", args.random_name, args.random_count);
  printf("number of random points: %d \n", args.nrpoints);
  printf("output file: %s \n", args.output_name);
  printf("njk: %i \n", args.njk);
  printf("Min angular distance: %f %s\n", args.min_angle, (args.angle_units) ? "arcmin" : "degrees");
  printf("Max angular distance: %f %s\n", args.max_angle, (args.angle_units) ? "arcmin" : "degrees");
  printf("Bins per dec: %i\n", args.bins_per_dec);
  int nbins = floor(args.bins_per_dec * (log10(args.max_angle) - log10(args.min_angle)));
  printf("Total bins  : %i\n\n", nbins);

  args.ndpoints -= (args.ndpoints % 4);
  args.nrpoints -= (args.nrpoints % 4);

  int* jksizes = NULL;
  if(args.njk < 1) args.njk = 1;  
  // CPU version uses 0 jackknives to indicate no jackknife resampling; because of the different manner in which jackknife 
  // resampling is handled that would lead to  errors in the GPU version.          
  calculatejkSizes(args.njk, args.ndpoints, &jksizes);

  int tempnbins = 0;
  double* binbs = NULL;
  binbs = init_bins(args.bins_per_dec, args.min_angle, args.max_angle, args.angle_units, &tempnbins);
  writeBoundaries(binbs);

  int zeroBin = 0;
  int i;
  for(i=0; i<NUMBINS-1; i++) {
    if(0.0f > binbs[i]) {
      zeroBin = i;
      break;
    }
  }

  long long* DDs = NULL;
  long long* DRs = NULL;
  long long* RRs = NULL;

  doComputeGPU(args.data_name, args.random_name, args.random_count, args.ndpoints, args.nrpoints, args.njk, jksizes, NUMBINS, zeroBin, &DDs, &DRs, &RRs);

  long long** DD = NULL;
  long long** DR = NULL;
  long long** RR = NULL;

  compileHistograms(DDs, DRs, RRs, &DD, &DR, &RR, &args);

  gettimeofday(&T1, NULL);
  float timetemp = TDIFF(T0, T1);
  printf("DONE! after %f\n", timetemp);

  if(args.njk == 1) args.njk = 0; // # of jackknives should only be 1 if jackknife resampling is not to be used.

  write_results(DD, RR, DR, args.njk, tempnbins, args.bins_per_dec, args.min_angle, args.random_count, args.output_name);

  return 0;
}

void calculatejkSizes(int njk, int ndPoints, int** jkSizes) {
  *jkSizes = (int*)malloc(njk*sizeof(int));
  int pointsperjk = ndPoints / njk;
  pointsperjk -= (pointsperjk % 4);
  int i;
  for(i=0; i<njk-1; i++) {
    (*jkSizes)[i] = pointsperjk;
  }
  (*jkSizes)[njk-1] = ndPoints - (njk - 1)*pointsperjk;
}

double *init_bins(int bins_per_dec, float min_angle, float max_angle, int angle_units, int *nbins)
{
  int k;

  *nbins = floor(bins_per_dec * (log10(max_angle) - log10(min_angle)));

  // memory for bin boundaries
  double *binb = (double *)malloc(31*sizeof(double));
  if (binb == NULL)
  {
    fprintf(stderr, "Unable to allocate memory for bin boundaries.\n");
    exit(0);
  }

  printf("\nBin boundaries:\n");
  printf("#  degrees          arcminutes        dot_product\n");

  int binoffset = 30 - (*nbins);

  for(k = 0; k < (*nbins)+1; k++)
  {
    double bb = pow(10, log10(min_angle) + (k)*1.0/bins_per_dec);
    binb[k + binoffset] = cos(bb / ((angle_units) ? 60.0 : 1.0) * d2r);

    printf("%i %.15f %.15f ", k, (angle_units) ? bb/60.0f : bb, (angle_units) ? bb : bb * 60);
    printf("%.15f\n", binb[k + binoffset]);
  }

  for(k = 0; k<binoffset; k++) {
    binb[k] = -5.0;
  }

  binb[30] = -5.0;

  return binb;
}

void write_results(long long **DD, long long **RRS, long long **DRS, int njk, int nbins, int bins_per_dec, float min_angle, int random_count, char *fname)
{
  // compute and output results
  FILE *outfile;
  int k, l;

  if ((outfile = fopen(fname, "w")) == NULL)
  {
    fprintf(stderr, "Unable to open output file %s for writing, assuming stdout\n", fname);
    outfile = stdout;
  }

  fprintf(outfile, "boundary DD DRS RRS w ");

  for (l = 1; l < njk+1; l++)
    fprintf(outfile, "DD[%i] DRS[%i] RRS w[%i]  ", l, l, l);

  fprintf(outfile, "\n");

  double bb = pow(10, log10(min_angle) + 0*1.0/bins_per_dec);
  fprintf(outfile, "<%f %lld %lld %lld -\n", bb, DD[0][0], DRS[0][0], RRS[0][0]);

  int binoffset = 30 - nbins;

  for (k = 1; k < nbins+1; k++)
  {
    double bb = pow(10, log10(min_angle) + k*1.0/bins_per_dec);
    fprintf(outfile, "%f ", bb);

    for (l = 0; l < njk+1; l++)
    {
      if (RRS[0][k+binoffset] != 0)
      {
        double norm_dd = (double)DD[l][k+binoffset]; // (args.ndpoints * (args.ndpoints - 1) / 2.0);
        double norm_rrs = (double)RRS[0][k+binoffset]; // (args.random_count * args.nrpoints * (args.nrpoints - 1) / 2.0);
        double norm_drs = (double)DRS[l][k+binoffset]; // (args.random_count * args.ndpoints * args.nrpoints);
        double w = (random_count * norm_dd - norm_drs) / norm_rrs + 1.0;

        fprintf(outfile, "%lld %lld %lld %f ", DD[l][k+binoffset], DRS[l][k+binoffset], RRS[0][k+binoffset], w);
      }
      else
        fprintf(outfile, "%lld %lld %lld - ", DD[l][k+binoffset], DRS[l][k+binoffset], RRS[0][k+binoffset]);
    }

    fprintf(outfile, "\n");
  }

  bb = pow(10, log10(min_angle) + nbins*1.0/bins_per_dec);
  fprintf(outfile, ">%f %lld %lld %lld\n", bb, DD[0][nbins+1], DRS[0][nbins+1], RRS[0][nbins+1]);

  fclose(outfile);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: model_io.cu
// RELATIVE PATH: tpacf-cuda/model_io.cu
////////////////////////////////////////////////////////////////////////////////

/*
 Illinois Open Source License
 
 University of Illinois/NCSA
 Open Source License
 
 Copyright © 2009,    University of Illinois.  All rights reserved.
 
 Developed by: 
 Innovative Systems Lab
 National Center for Supercomputing Applications
 http://www.ncsa.uiuc.edu/AboutUs/Directorates/ISL.html
 
 Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal with the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
 
 * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimers.
 
 * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimers in the documentation and/or other materials provided with the distribution.
 
 * Neither the names of Innovative Systems Lab and National Center for Supercomputing Applications, nor the names of its contributors may be used to endorse or promote products derived from this Software without specific prior written permission.
 
 THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH THE SOFTWARE.
 */

#ifndef MODEL_IO_CU
#define MODEL_IO_CU

#define d2r M_PI/180.0 
#define r2d 180.0/M_PI
#define r2am 60.0*180.0/M_PI

int readdatafile(char *fname, cartesian data, int npoints)
{
  FILE *infile;
  int lcount = 0;
  float ra, dec;
  double x, y, z;
  char buf[256];

  if ((infile = fopen(fname, "r")) == NULL)
  {
    fprintf(stderr, "Unable to open data file %s for reading\n", fname);
    return lcount;
  }

  for (lcount = 0; lcount < npoints; lcount++)
  {
    if (fgets(buf, 256, infile) == NULL)
      break;

    if (buf[0] == '#') { --lcount;  continue; } // skip comment line line

    if (sscanf(buf, "%f %f %lf %lf %lf", &ra, &dec, &x, &y, &z) != 5)
    {
      // data conversion
      double rarad = d2r * ra;
      double decrad = d2r * dec;
      double cd = cos(decrad);

      x = cos(rarad) * cd;
      y = sin(rarad) * cd;
      z = sin(decrad);
    }

    data.x[lcount] = x;
    data.y[lcount] = y;
    data.z[lcount] = z;
    data.jk[lcount] = 0;
  }

  fclose(infile);

  return lcount;
}

void assign_jk(struct cartesian data, int npoints, int njk)
{
  int i;

  if (njk < 2) return;

  int nppjk = 1 + npoints / njk; // number of points per jk

  for (i = 0; i < npoints; i++)
  {
    data.jk[i] = 1 + i / nppjk;  // assign it to a particular jackknife
  }
}

#endif


