================================================================================
PROGRAM: heat2d-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: defs.h
// RELATIVE PATH: heat2d-cuda/defs.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _DEFS_H
#define _DEFS_H 1
#define NTX 16
#define NTY 16   
typedef struct {
  float site4[4];
} supersite;
extern int Lx, Ly;
#endif /* _DEFS_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: io.c
// RELATIVE PATH: heat2d-cuda/io.c
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include "defs.h"

void
read_from_file(float *arr, char fname[]) {
  FILE *fp = fopen(fname, "r");
  fread(arr, 4, Lx*Ly, fp);
  fclose(fp);
  return;
}

void
write_to_file(char fname[], float *arr) {
  FILE *fp = fopen(fname, "w");
  fwrite(arr, 4, Lx*Ly, fp);
  fclose(fp);
  return;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: lapl_ss.c
// RELATIVE PATH: heat2d-cuda/lapl_ss.c
////////////////////////////////////////////////////////////////////////////////

#include <xmmintrin.h>
#include "defs.h"

/*
 * Convert to super-site packed format
 */
void
to_supersite(supersite *ssarr, float *arr) {
  for(int y=0; y<Ly; y++)
    for(int x=0; x<Lx/4; x++) {
      int vv = x + (Lx/4)*y;
      int v = x + (Lx)*y;
      ssarr[vv].site4[0] = arr[v+0*Lx/4];
      ssarr[vv].site4[1] = arr[v+1*Lx/4];
      ssarr[vv].site4[2] = arr[v+2*Lx/4];
      ssarr[vv].site4[3] = arr[v+3*Lx/4];
    }
  return;
}

/*
 * Convert from super-site packed format
 */
void
from_supersite(float *arr, supersite *ssarr) {
  for(int y=0; y<Ly; y++)
    for(int x=0; x<Lx/4; x++) {
      int vv = x + (Lx/4)*y;
      int v = x + (Lx)*y;
      arr[v+0*Lx/4] = ssarr[vv].site4[0];
      arr[v+1*Lx/4] = ssarr[vv].site4[1];
      arr[v+2*Lx/4] = ssarr[vv].site4[2];
      arr[v+3*Lx/4] = ssarr[vv].site4[3];
    }
  return;
}

/*
 * Single iteration of lapl equation on super-site packed arrays
 * Super-site packing helps in vectorization
 */
void
lapl_iter_supersite(supersite *out, float sigma, supersite *in)
{
#pragma omp parallel firstprivate(out, in, sigma)
  {
    float delta = sigma / (1+4*sigma);
    float norm = 1./(1+4*sigma);
    __m128 register vnorm = _mm_load1_ps(&norm);
    __m128 register vdelta = _mm_load1_ps(&delta);
    /* Do lapl iteration on volume, ommiting boundaries in x-direction */
#pragma omp for nowait
    for(int y=0; y<Ly; y++)
      for(int x=1; x<Lx/4-1; x++) {
	int lx = Lx/4;
	int v00 = x+y*lx;
	int v0p = v00+1;
	int v0m = v00-1;
	int vp0 = x + ((y+1)%Ly)*lx;
	int vm0 = x + ((Ly+(y-1))%Ly)*lx;
	
	__m128 register in00 = _mm_load_ps(&in[v00].site4[0]);
	__m128 register in0p = _mm_load_ps(&in[v0p].site4[0]);
	__m128 register in0m = _mm_load_ps(&in[v0m].site4[0]);
	__m128 register inp0 = _mm_load_ps(&in[vp0].site4[0]);
	__m128 register inm0 = _mm_load_ps(&in[vm0].site4[0]);
	
	__m128 register hop = _mm_add_ps(inm0, inp0);
	hop = _mm_add_ps(hop, in0p);
	hop = _mm_add_ps(hop, in0m);
	hop = _mm_mul_ps(hop, vdelta);
	__m128 register dia = _mm_mul_ps(vnorm, in00);
	hop = _mm_add_ps(dia, hop);
	_mm_store_ps(&out[v00].site4[0], hop);
      }
    /* Do lapl iteration on x = 0 boundary sites */
#pragma omp for nowait
    for(int y=0; y<Ly; y++) {
      int lx = Lx/4;
      int x = 0;
      int v00 = x+y*lx;
      int v0p = v00+1;
      int v0m = lx-1+y*lx;
      int vp0 = x + ((y+1)%Ly)*lx;
      int vm0 = x + ((Ly+(y-1))%Ly)*lx;    
      
      __m128 register in00 = _mm_load_ps(&in[v00].site4[0]);
      __m128 register in0p = _mm_load_ps(&in[v0p].site4[0]);
      __m128 register in0m = _mm_load_ps(&in[v0m].site4[0]);
      in0m = _mm_shuffle_ps(in0m, in0m, _MM_SHUFFLE(2,1,0,3));
      __m128 register inp0 = _mm_load_ps(&in[vp0].site4[0]);
      __m128 register inm0 = _mm_load_ps(&in[vm0].site4[0]);
      
      __m128 register hop = _mm_add_ps(inm0, inp0);
      hop = _mm_add_ps(hop, in0p);
      hop = _mm_add_ps(hop, in0m);
      hop = _mm_mul_ps(hop, vdelta);
      __m128 register dia = _mm_mul_ps(vnorm, in00);
      hop = _mm_add_ps(dia, hop);
      _mm_store_ps(&out[v00].site4[0], hop);
    }
    /* Do lapl iteration on x = Lx-1 boundary sites */
#pragma omp for nowait
    for(int y=0; y<Ly; y++) {
      int lx = Lx/4;
      int x = lx-1;
      int v00 = x+y*lx;
      int v0p = y*lx;
      int v0m = v00-1;
      int vp0 = x + ((y+1)%Ly)*lx;
      int vm0 = x + ((Ly+(y-1))%Ly)*lx;    
      
      __m128 register in00 = _mm_load_ps(&in[v00].site4[0]);
      __m128 register in0p = _mm_load_ps(&in[v0p].site4[0]);
      in0p = _mm_shuffle_ps(in0p, in0p, _MM_SHUFFLE(0,3,2,1));
      __m128 register in0m = _mm_load_ps(&in[v0m].site4[0]);
      __m128 register inp0 = _mm_load_ps(&in[vp0].site4[0]);
      __m128 register inm0 = _mm_load_ps(&in[vm0].site4[0]);
      
      __m128 register hop = _mm_add_ps(inm0, inp0);
      hop = _mm_add_ps(hop, in0p);
      hop = _mm_add_ps(hop, in0m);
      hop = _mm_mul_ps(hop, vdelta);
      __m128 register dia = _mm_mul_ps(vnorm, in00);
      hop = _mm_add_ps(dia, hop);
      _mm_store_ps(&out[v00].site4[0], hop);
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: main.cu
// RELATIVE PATH: heat2d-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <assert.h>
#include <sys/time.h>
#include <math.h>
#include <cuda.h>
#include "defs.h"
//#include "io.h"
//#include "lapl_ss.h"

/* Choose the optimized gpu kernel */
#define OPT

#include "io.c"
#include "lapl_ss.c"

double
stop_watch(double t0) 
{
  double time;
  struct timeval t;
  gettimeofday(&t, NULL);
  time = t.tv_sec * 1e6 + t.tv_usec;
  return time-t0;
}

void
usage(char *argv[]) {
  fprintf(stderr, " Usage: %s LX LY NITER IN_FILE\nIN_FILE can be generated by python mkinit LX LY IN_FILE\n", 
		  argv[0]);
  return;
}

/*
 * Naive implementation of a single iteration of the lapl
 * equation. Each thread takes one site of the output array
 */
__global__ void
dev_lapl_iter(float *out, const float *in, const float delta, const float norm, const int lx, const int ly)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int x = i % lx;
  int y = i / lx;
  int v00 = y*lx + x;
  int v0p = y*lx + (x + 1)%lx;
  int v0m = y*lx + (lx + x - 1)%lx;
  int vp0 = ((y+1)%ly)*lx + x;
  int vm0 = ((ly+y-1)%ly)*lx + x;
  out[v00] = norm*in[v00]
    + delta*(in[v0p] + in[v0m] + in[vp0] + in[vm0]);
  return;
}


int Lx, Ly;

int
main(int argc, char *argv[]) {
  /* Check the number of command line arguments */
  if(argc != 5) {
    usage(argv);
    exit(1);
  }
  /* The length of the array in x and y is read from the command
     line */
  Lx = atoi(argv[1]);
  Ly = atoi(argv[2]);
  if (Lx % NTX != 0 ||  Ly % NTY != 0) {
    printf("Array length LX and LY must be a multiple of block size %d and %d, respectively\n", 
          NTX, NTY);
    exit(1);
  }
  /* The number of iterations */
  int niter = atoi(argv[3]);
  assert(niter >= 1);

  /* Fixed "sigma" */
  float sigma = 0.01;
  printf(" Ly,Lx = %d,%d\n", Ly, Lx);
  printf(" niter = %d\n", niter);
  printf(" input file = %s\n", argv[4]);
  /* Allocate the buffer for the data */
  float *cpu_arr = (float*) malloc(sizeof(float)*Lx*Ly);
  /* read file to buffer */
  read_from_file(cpu_arr, argv[4]);
  /* allocate super-site buffers */
  supersite *ssarr[2];
  posix_memalign((void**)&ssarr[0], 16, sizeof(supersite)*Lx*Ly/4);
  posix_memalign((void**)&ssarr[1], 16, sizeof(supersite)*Lx*Ly/4);
  /* convert input array to super-site packed */
  to_supersite(ssarr[0], cpu_arr);
  /* do iterations, record time */
  double t0 = stop_watch(0);
  for(int i=0; i<niter; i++) {
    lapl_iter_supersite(ssarr[(i+1)%2], sigma, ssarr[i%2]);
  }
  t0 = stop_watch(t0)/(double)niter;
  from_supersite(cpu_arr, ssarr[niter%2]);

  /* write to file */
  //write_to_file(fname, arr);
  /* write timing info */
  printf(" iters = %8d, (Lx,Ly) = %6d, %6d, t = %8.1f usec/iter, BW = %6.3f GB/s, P = %6.3f Gflop/s\n",
	 niter, Lx, Ly, t0,
	 Lx*Ly*sizeof(float)*2.0/(t0 *1.0e3), 
	 (Lx*Ly*6.0)/(t0*1.0e3));
  /* free super-site buffers */
  for(int i=0; i<2; i++) {
    free(ssarr[i]);
  }
  /*
   * GPU part
   */

  /* read file again for GPU run */
  float *gpu_arr = (float*) malloc(sizeof(float)*Lx*Ly);
  read_from_file(gpu_arr, argv[4]);

  float *in, *out;	/* GPU arrays */

  /* Initialize: allocate GPU arrays and load array to GPU */
  cudaMalloc((void **)&in, sizeof(float)*Lx*Ly);
  cudaMalloc((void **)&out, sizeof(float)*Lx*Ly);
  cudaMemcpy(in, gpu_arr, sizeof(float)*Lx*Ly, cudaMemcpyHostToDevice);
  float xdelta = sigma / (1.0+4.0*sigma);
  float xnorm = 1.0/(1.0+4.0*sigma);

  /* Do iterations on GPU, record time */
  cudaDeviceSynchronize();
  t0 = stop_watch(0);

  /* Fixed number of threads per block (in x- and y-direction), number
     of blocks per direction determined by dimensions Lx, Ly */
  dim3 blk(Lx/NTX * Ly/NTY);
  dim3 thr(NTX*NTY);
  for(int i=0; i<niter; i++) {
    dev_lapl_iter<<< blk, thr >>> (out, in, xdelta, xnorm, Lx, Ly);
    float* tmp = out;
    out = in;
    in = tmp;
  }

  cudaDeviceSynchronize();
  t0 = stop_watch(t0)/(double)niter;

  /* copy GPU array to main memory and free GPU arrays */
  cudaMemcpy(gpu_arr, in, sizeof(float)*Lx*Ly, cudaMemcpyDeviceToHost);
  cudaFree(in);
  cudaFree(out);

  printf("Device: iters = %8d, (Lx,Ly) = %6d, %6d, t = %8.1f usec/iter, BW = %6.3f GB/s, P = %6.3f Gflop/s\n",
  	 niter, Lx, Ly, t0,
  	 Lx*Ly*sizeof(float)*2.0/(t0*1.0e3),
  	 (Lx*Ly*6.0)/(t0*1.0e3));

  // verification
  bool ok = true;
  for (int i = 0; i < Lx*Ly; i++) {
    // choose 1e-2 because the error rate increases with the iteration from 1 to 100000
    if ( fabs(cpu_arr[i] - gpu_arr[i]) > 1e-2 ) {
      printf("Mismatch at %d cpu=%f gpu=%f\n", i, cpu_arr[i], gpu_arr[i]);
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  free(cpu_arr);
  free(gpu_arr);
  return 0;
}


