================================================================================
PROGRAM: degrid-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: degrid.h
// RELATIVE PATH: degrid-cuda/degrid.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __DEGRID_H
#define __DEGRID_H

// NPOINTS is a multiple of 32
#define NPOINTS  40000
#define GCF_DIM  256 
#define IMG_SIZE 8192
#define GCF_GRID 8
#define REPEAT   100

// define PRECISION in Makefile
#define PASTER(x) x ## 2
#define EVALUATOR(x) PASTER(x)
#define PRECISION2 EVALUATOR(PRECISION)


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: kernels.cu
// RELATIVE PATH: degrid-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>

template <typename CmplxType>
__global__ void
degrid_kernel(CmplxType* __restrict out, 
              const CmplxType* __restrict in, 
              const size_t npts,
              const CmplxType* __restrict img, 
              const size_t img_dim,
              const CmplxType* __restrict gcf)
{
  const int blockIdx_x = blockIdx.x; 
  const int blockDim_x = blockDim.x; 
  const int threadIdx_x = threadIdx.x; 
  const int gridDim_x = gridDim.x; 
  const int blockDim_y = blockDim.y; 
  const int threadIdx_y = threadIdx.y;

  for (int n = 32*blockIdx_x; n < npts; n += 32*gridDim_x) {
    for (int q = threadIdx_y; q < 32; q += blockDim_y) {
      CmplxType inn = in[n+q];
      const int sub_x = floorf(GCF_GRID*(inn.x-floorf(inn.x)));
      const int sub_y = floorf(GCF_GRID*(inn.y-floorf(inn.y)));
      const int main_x = floorf(inn.x); 
      const int main_y = floorf(inn.y); 
      CmplxType sum = {0,0};
      for(int a = threadIdx_x-GCF_DIM/2; a < GCF_DIM/2; a += blockDim_x)
        for(int b = -GCF_DIM/2; b < GCF_DIM/2; b++)
        {
          auto r1 = img[main_x+a+img_dim*(main_y+b)].x; 
          auto i1 = img[main_x+a+img_dim*(main_y+b)].y; 
          if (main_x+a < 0 || main_y+b < 0 || 
              main_x+a >= img_dim  || main_y+b >= img_dim) {
            r1 = i1 = 0;
          }
          auto r2 = gcf[GCF_DIM*GCF_DIM*(GCF_GRID*sub_y+sub_x) + GCF_DIM*b+a].x;
          auto i2 = gcf[GCF_DIM*GCF_DIM*(GCF_GRID*sub_y+sub_x) + GCF_DIM*b+a].y;
          sum.x += r1*r2 - i1*i2; 
          sum.y += r1*i2 + r2*i1;
        }

      for(int s = blockDim_x < 16 ? blockDim_x : 16; s>0;s/=2) {
        sum.x += __shfl_down_sync(0xFFFFFFFF,sum.x,s);
        sum.y += __shfl_down_sync(0xFFFFFFFF,sum.y,s);
      }
      if (threadIdx_x == 0) {
        out[n+q] = sum;
      }
    }
  }
}

template <typename CmplxType>
void degridGPU(CmplxType* out, CmplxType* in, CmplxType *img, CmplxType *gcf) {
  //degrid on the GPU
  //  out (out) - the output values for each location
  //  in  (in)  - the locations to be interpolated 
  //  img (in) - the image
  //  gcf (in) - the gridding convolution function

  //img is padded to avoid overruns. Subtract to find the real head
  img -= IMG_SIZE*GCF_DIM+GCF_DIM;

  CmplxType *d_img;
  cudaMalloc((void**)&d_img, sizeof(CmplxType)*
             (IMG_SIZE*IMG_SIZE+2*IMG_SIZE*GCF_DIM+2*GCF_DIM));

  cudaMemcpy(d_img, img, sizeof(CmplxType)*
             (IMG_SIZE*IMG_SIZE+2*IMG_SIZE*GCF_DIM+2*GCF_DIM), cudaMemcpyHostToDevice);

  CmplxType *d_gcf;
  cudaMalloc((void**)&d_gcf, sizeof(CmplxType)*64*GCF_DIM*GCF_DIM);
  cudaMemcpy(d_gcf, gcf, sizeof(CmplxType)*64*GCF_DIM*GCF_DIM, cudaMemcpyHostToDevice);

  CmplxType *d_out;
  cudaMalloc((void**)&d_out, sizeof(CmplxType)*NPOINTS);

  CmplxType *d_in;
  cudaMalloc((void**)&d_in, sizeof(CmplxType)*NPOINTS);
  cudaMemcpy(d_in, in, sizeof(CmplxType)*NPOINTS, cudaMemcpyHostToDevice);

  // NPOINTS is a multiple of 32
  dim3 grid(NPOINTS/32, 1);
  dim3 block(32, 8);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int n = 0; n < REPEAT; n++) {
    // GCF_DIM is at least 32
    degrid_kernel<<<grid, block>>> (d_out, d_in, NPOINTS,
                  d_img + IMG_SIZE*GCF_DIM+GCF_DIM,
                  IMG_SIZE,
                  d_gcf + GCF_DIM*(GCF_DIM+1)/2);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / REPEAT << " (s)\n";

  cudaMemcpy(out, d_out, sizeof(CmplxType)*NPOINTS, cudaMemcpyDeviceToHost);
  cudaFree(d_img);
  cudaFree(d_in);
  cudaFree(d_out);
  cudaFree(d_gcf);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: degrid-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <math.h>
#include <stdlib.h>
#include <cuda.h>
#include "degrid.h"

#include "kernels.cu"

void init_gcf(PRECISION2 *gcf, size_t size) {

  for (size_t sub_x=0; sub_x<GCF_GRID; sub_x++ )
    for (size_t sub_y=0; sub_y<GCF_GRID; sub_y++ )
      for(size_t x=0; x<size; x++)
        for(size_t y=0; y<size; y++) {
          PRECISION tmp = sin(6.28*x/size/GCF_GRID)*exp(-(1.0*x*x+1.0*y*y*sub_y)/size/size/2);
          gcf[size*size*(sub_x+sub_y*GCF_GRID)+x+y*size].x = tmp*sin(1.0*x*sub_x/(y+1));
          gcf[size*size*(sub_x+sub_y*GCF_GRID)+x+y*size].y = tmp*cos(1.0*x*sub_x/(y+1));
        }

}

void degridCPU(PRECISION2 *out, PRECISION2 *in, PRECISION2 *img, PRECISION2 *gcf) {
  //degrid on the CPU
  //  out (out) - the output values for each location
  //  in  (in)  - the locations to be interpolated 
  //  img (in) - the image
  //  gcf (in) - the gridding convolution function

  //offset gcf to point to the middle for cleaner code later
  gcf += GCF_DIM*(GCF_DIM+1)/2;
  for(size_t n=0; n<NPOINTS; n++) {
    int sub_x = floorf(GCF_GRID*(in[n].x-floorf(in[n].x)));
    int sub_y = floorf(GCF_GRID*(in[n].y-floorf(in[n].y)));
    int main_x = floor(in[n].x); 
    int main_y = floor(in[n].y); 
    PRECISION sum_r = 0.0;
    PRECISION sum_i = 0.0;
    for (int a=-GCF_DIM/2; a<GCF_DIM/2 ;a++)
      for (int b=-GCF_DIM/2; b<GCF_DIM/2 ;b++) {
        PRECISION r1 = img[main_x+a+IMG_SIZE*(main_y+b)].x; 
        PRECISION i1 = img[main_x+a+IMG_SIZE*(main_y+b)].y; 
        PRECISION r2 = gcf[GCF_DIM*GCF_DIM*(GCF_GRID*sub_y+sub_x) + GCF_DIM*b+a].x;
        PRECISION i2 = gcf[GCF_DIM*GCF_DIM*(GCF_GRID*sub_y+sub_x) + GCF_DIM*b+a].y;
        if (main_x+a >= 0 && main_y+b >= 0 && 
            main_x+a < IMG_SIZE && main_y+b < IMG_SIZE) {
          sum_r += r1*r2 - i1*i2; 
          sum_i += r1*i2 + r2*i1;
        }
      }
    out[n].x = sum_r;
    out[n].y = sum_i;
  } 
  gcf -= GCF_DIM*(GCF_DIM+1)/2;
}

template <class T,class Thalf>
int w_comp_sub(const void* A, const void* B) {
  Thalf quota, rema, quotb, remb;
  rema = modf((*((T*)A)).x, &quota);
  remb = modf((*((T*)B)).x, &quotb);
  int sub_xa = (int) (GCF_GRID*rema);
  int sub_xb = (int) (GCF_GRID*remb);
  rema = modf((*((T*)A)).y, &quota);
  remb = modf((*((T*)B)).y, &quotb);
  int suba = (int) (GCF_GRID*rema) + GCF_GRID*sub_xa;
  int subb = (int) (GCF_GRID*remb) + GCF_GRID*sub_xb;
  if (suba > subb) return 1;
  if (suba < subb) return -1;
  return 0;
}

int main(void) {

  long img_size = (IMG_SIZE*IMG_SIZE+2*IMG_SIZE*GCF_DIM+2*GCF_DIM)*sizeof(PRECISION2);
  long io_size = sizeof(PRECISION2)*NPOINTS;

  PRECISION2* out = (PRECISION2*) malloc(io_size);
  PRECISION2* in = (PRECISION2*) malloc(io_size);
  PRECISION2 *img = (PRECISION2*) malloc(img_size);
  PRECISION2 *gcf = (PRECISION2*) malloc(64*GCF_DIM*GCF_DIM*sizeof(PRECISION2));

  std::cout << "img size in bytes: " << img_size << std::endl;
  std::cout << "out size in bytes: " << io_size << std::endl;

  //img is padded (above and below) to avoid overruns
  img += IMG_SIZE*GCF_DIM+GCF_DIM;

  init_gcf(gcf, GCF_DIM);
  srand(2541617);
  for(size_t n=0; n<NPOINTS; n++) {
    in[n].x = ((float)rand())/(float)RAND_MAX*8000;
    in[n].y = ((float)rand())/(float)RAND_MAX*8000;
  }
  for(size_t x=0; x<IMG_SIZE;x++)
    for(size_t y=0; y<IMG_SIZE;y++) {
      img[x+IMG_SIZE*y].x = exp(-((x-1400.0)*(x-1400.0)+(y-3800.0)*(y-3800.0))/8000000.0)+1.0;
      img[x+IMG_SIZE*y].y = 0.4;
    }
  //Zero the data in the offset areas
  for (int x=-IMG_SIZE*GCF_DIM-GCF_DIM;x<0;x++) {
    img[x].x = 0.0; img[x].y = 0.0;
  }
  for (int x=0;x<IMG_SIZE*GCF_DIM+GCF_DIM;x++) {
    img[x+IMG_SIZE*IMG_SIZE].x = 0.0; img[x+IMG_SIZE*IMG_SIZE].y = 0.0;
  }

  std::qsort(in, NPOINTS, sizeof(PRECISION2), w_comp_sub<PRECISION2,PRECISION>);

  std::cout << "Computing on GPU..." << std::endl;
  degridGPU(out,in,img,gcf);

  std::cout << "Computing on CPU..." << std::endl;
  PRECISION2 *out_cpu=(PRECISION2*)malloc(sizeof(PRECISION2)*NPOINTS);
  degridCPU(out_cpu,in,img,gcf);

  std::cout << "Checking results against CPU:" << std::endl;
  PRECISION EPS = (sizeof(PRECISION) == sizeof(double)) ? 1e-7 : 1e-1;
  std::cout << "Error bound: " << EPS << std::endl;

  bool ok = true;
  for (size_t n = 0; n < NPOINTS; n++) {
    if (fabs(out[n].x-out_cpu[n].x) > EPS ||
        fabs(out[n].y-out_cpu[n].y) > EPS ) {
      ok = false;
      std::cout << n << ": F(" << in[n].x << ", " << in[n].y << ") = " 
        << out[n].x << ", " << out[n].y 
        << " vs. " << out_cpu[n].x << ", " << out_cpu[n].y 
        << std::endl;
      break;
    }
  }

  if (ok)
    std::cout << "PASS\n";
  else
    std::cout << "FAIL\n";

  img -= GCF_DIM + IMG_SIZE*GCF_DIM;

  free(out);
  free(in);
  free(img);
  free(gcf);

  return 0;
}


