================================================================================
PROGRAM: distort-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: distort.cu
// RELATIVE PATH: distort-cuda/distort.cu
////////////////////////////////////////////////////////////////////////////////

#include <cmath>
#include "distort.h"

float calc_shift(float x1, float x2, float cx, float k, float thresh)
{
  float x3 = x1 + (x2 - x1) * 0.5f;
  float result1 = x1 + ((x1 - cx) * k * ((x1 - cx) * (x1 - cx)));
  float result3 = x3 + ((x3 - cx) * k * ((x3 - cx) * (x3 - cx)));

  if(result1 > -thresh and result1 < thresh)
    return x1;
  if(result3 < 0)
  {
    return calc_shift(x3, x2, cx, k, thresh);
  }
  else
  {
    return calc_shift(x1, x3, cx, k, thresh);
  }
}

__host__ __device__
inline float getRadialX(float x, float y, const struct Properties* prop)
{
  x = (x * prop->xscale + prop->xshift);
  y = (y * prop->yscale + prop->yshift);
  float result = x + ((x - prop->centerX) * prop->K *
    ((x - prop->centerX) * (x - prop->centerX) + (y - prop->centerY) * (y - prop->centerY)));
  return result;
}

__host__ __device__
inline float getRadialY(float x, float y, const struct Properties* prop)
{
  x = (x * prop->xscale + prop->xshift);
  y = (y * prop->yscale + prop->yshift);
  float result = y + ((y - prop->centerY) * prop->K * 
    ((x - prop->centerX) * (x - prop->centerX) + (y - prop->centerY) * (y - prop->centerY)));
  return result;
}

__host__ __device__
inline void sampleImageTest(const uchar3* src, float idx0, float idx1,
                            uchar3& result, const struct Properties* prop)
{
  // out-of-bound check
  if((idx0 < 0) || (idx1 < 0) || (idx0 > prop->height - 1) || (idx1 > prop->width - 1))
  {
    result.x = 0;
    result.y = 0;
    result.z = 0;
    return;
  }

  int idx0_floor = (int)floorf(idx0);
  int idx0_ceil = (int)ceilf(idx0);
  int idx1_floor = (int)floorf(idx1);
  int idx1_ceil = (int)ceilf(idx1);

  uchar3 s1 = src[(idx0_floor * prop->width) + idx1_floor];
  uchar3 s2 = src[(idx0_floor * prop->width) + idx1_ceil];
  uchar3 s3 = src[(idx0_ceil * prop->width) + idx1_ceil];
  uchar3 s4 = src[(idx0_ceil * prop->width) + idx1_floor];

  float x = idx0 - idx0_floor;
  float y = idx1 - idx1_floor;

  result.x = s1.x * (1.f - x) * (1.f - y) + s2.x * (1.f - x) * y + s3.x * x * y + s4.x * x * (1.f - y);
  result.y = s1.y * (1.f - x) * (1.f - y) + s2.y * (1.f - x) * y + s3.y * x * y + s4.y * x * (1.f - y);
  result.z = s1.z * (1.f - x) * (1.f - y) + s2.z * (1.f - x) * y + s3.z * x * y + s4.z * x * (1.f - y);
}

__global__ void barrel_distort (
  const uchar3 *__restrict__ src,
        uchar3 *__restrict__ dst,
  const struct Properties *__restrict__ prop)
{
  int h = blockIdx.y * blockDim.y + threadIdx.y;
  int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < prop->width && h < prop->height) {
    float x = getRadialX((float)w, (float)h, prop);
    float y = getRadialY((float)w, (float)h, prop);
    uchar3 temp;
    sampleImageTest(src, y, x, temp, prop);
    dst[(h * prop->width) + w] = temp;
  }
}

void reference (
  const uchar3 *src,
        uchar3 *dst,
  const struct Properties *prop)
{
  for (int h = 0; h < prop->height; h++) {
    for (int w = 0; w < prop->width; w++) {
      float x = getRadialX((float)w, (float)h, prop);
      float y = getRadialY((float)w, (float)h, prop);
      uchar3 temp;
      sampleImageTest(src, y, x, temp, prop);
      dst[(h * prop->width) + w] = temp;
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: distort.h
// RELATIVE PATH: distort-cuda/distort.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DISTORTION_H
#define DISTORTION_H

#include <cuda.h>

struct Properties{
  float K;
  float centerX;
  float centerY;
  int width;
  int height;
  float thresh;
  float xscale;
  float yscale;
  float xshift;
  float yshift;
};

float calc_shift(float x1, float x2, float cx, float k, float thresh);

void reference (
  const uchar3* src,
        uchar3* dst,
  const struct Properties* prop);

__global__ void barrel_distort (
  const uchar3*__restrict__ src,
        uchar3*__restrict__ dst,
  const struct Properties*__restrict__ prop);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: distort-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include "distort.h"

int main(int argc, char **argv)
{
  if (argc != 5) {
    std::cout << "Usage: " << argv[0] <<
      "<input image width> <input image height> <coefficient of distortion> <repeat>\n";
    return 1;
  }

  const int width = atoi(argv[1]);
  const int height = atoi(argv[2]);
  const float K = atof(argv[3]);
  const int repeat = atoi(argv[4]);

  struct Properties prop;
  prop.K = K;
  prop.centerX = width / 2;
  prop.centerY = height / 2;
  prop.width = width;
  prop.height = height;
  prop.thresh = 1.f;

  prop.xshift = calc_shift(0, prop.centerX - 1, prop.centerX, prop.K, prop.thresh);
  float newcenterX = prop.width - prop.centerX;
  float xshift_2 = calc_shift(0, newcenterX - 1, newcenterX, prop.K, prop.thresh);

  prop.yshift = calc_shift(0, prop.centerY - 1, prop.centerY, prop.K, prop.thresh);
  float newcenterY = prop.height - prop.centerY;
  float yshift_2 = calc_shift(0, newcenterY - 1, newcenterY, prop.K, prop.thresh);

  prop.xscale = (prop.width - prop.xshift - xshift_2) / prop.width;
  prop.yscale = (prop.height - prop.yshift - yshift_2) / prop.height;

  const int imageSize = height * width;
  const size_t imageSize_bytes = imageSize * sizeof(uchar3);

  uchar3* h_src = (uchar3*) malloc (imageSize_bytes);
  uchar3* h_dst = (uchar3*) malloc (imageSize_bytes);
  uchar3* r_dst = (uchar3*) malloc (imageSize_bytes);

  srand(123);
  for (int i = 0; i < imageSize; i++) {
    h_src[i] = make_uchar3(rand() % 256, rand() % 256, rand() % 256);
  }

  uchar3 *d_src, *d_dst;
  cudaMalloc((void**)&d_src, imageSize_bytes);
  cudaMemcpy(d_src, h_src, imageSize_bytes, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_dst, imageSize_bytes);

  struct Properties* d_prop;
  cudaMalloc((void**)&d_prop, sizeof(Properties));
  cudaMemcpy(d_prop, &prop, sizeof(Properties), cudaMemcpyHostToDevice);

  const dim3 blocks (16, 16);
  const dim3 grids (width / blocks.x + 1, height / blocks.y + 1);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    barrel_distort<<<grids, blocks>>>(d_src, d_dst, d_prop);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  cudaMemcpy(h_dst, d_dst, imageSize_bytes, cudaMemcpyDeviceToHost);

  // verify
  int ex = 0, ey = 0, ez = 0;
  reference(h_src, r_dst, &prop);
  for (int i = 0; i < imageSize; i++) {
    ex = std::max(abs(h_dst[i].x - r_dst[i].x), ex);
    ey = std::max(abs(h_dst[i].y - r_dst[i].y), ey);
    ez = std::max(abs(h_dst[i].z - r_dst[i].z), ez);
  }

  std::cout << "Max error of each channel: " << ex << " " << ey << " " << ez << std::endl;

  cudaFree(d_src);
  cudaFree(d_dst);
  cudaFree(d_prop);

  free(h_src);
  free(h_dst);

  return 0;
}


