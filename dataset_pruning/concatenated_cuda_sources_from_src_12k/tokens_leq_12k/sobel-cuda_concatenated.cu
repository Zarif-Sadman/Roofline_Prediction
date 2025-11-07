================================================================================
PROGRAM: sobel-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: sobel-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

/**********************************************************************
  Copyright 2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

/*
 * For a description of the algorithm and the terms used, please see the
 * documentation for this sample.
 *
 * Each thread calculates a pixel component(rgba), by applying a filter 
 * on group of 8 neighbouring pixels in both x and y directions. 
 * Both filters are summed (vector sum) to form the final result.
 */


inline __device__ float4 convert_float4(uchar4 data) 
{
   float4 r = make_float4(data.x, data.y, data.z, data.w);
   return r;
}

inline __device__ uchar4 convert_uchar4(float4 v) {
  uchar4 res;
  res.x = (uchar) ((v.x > 255.f) ? 255.f : (v.x < 0.f ? 0.f : v.x));
  res.y = (uchar) ((v.y > 255.f) ? 255.f : (v.y < 0.f ? 0.f : v.y));
  res.z = (uchar) ((v.z > 255.f) ? 255.f : (v.z < 0.f ? 0.f : v.z));
  res.w = (uchar) ((v.w > 255.f) ? 255.f : (v.w < 0.f ? 0.f : v.w));
  return res;
}

inline __device__ float4 operator+(float4 a, float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}

inline __device__ float4 operator-(float4 a, float4 b)
{
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}

inline __device__ float4 operator*(float4 a, float4 b)
{
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w);
}

__global__
void sobel_filter(const uchar4*__restrict__ inputImage, 
                        uchar4*__restrict__ outputImage, 
                  const uint width,
                  const uint height)
{
  uint x = blockDim.x * blockIdx.x + threadIdx.x;
  uint y = blockDim.y * blockIdx.y + threadIdx.y;

  /* Read each texel component and calculate the filtered value using neighbouring texel components */
  if( x >= 1 && x < (width-1) && y >= 1 && y < height - 1)
  {
    int c = x + y * width;
    float4 i00 = convert_float4(inputImage[c - 1 - width]);
    float4 i01 = convert_float4(inputImage[c - width]);
    float4 i02 = convert_float4(inputImage[c + 1 - width]);

    float4 i10 = convert_float4(inputImage[c - 1]);
    float4 i12 = convert_float4(inputImage[c + 1]);

    float4 i20 = convert_float4(inputImage[c - 1 + width]);
    float4 i21 = convert_float4(inputImage[c + width]);
    float4 i22 = convert_float4(inputImage[c + 1 + width]);

    const float4 two = make_float4(2.f, 2.f, 2.f, 2.f);

    float4 Gx = i00 + two * i10 + i20 - i02 - two * i12 - i22;

    float4 Gy = i00 - i20  + two * i01 - two * i21 + i02 - i22;

    /* taking root of sums of squares of Gx and Gy */
    outputImage[c] = convert_uchar4(make_float4(sqrtf(Gx.x*Gx.x + Gy.x*Gy.x)/2.f,
                                                sqrtf(Gx.y*Gx.y + Gy.y*Gy.y)/2.f,
                                                sqrtf(Gx.z*Gx.z + Gy.z*Gy.z)/2.f,
                                                sqrtf(Gx.w*Gx.w + Gy.w*Gy.w)/2.f));
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cu
// RELATIVE PATH: sobel-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/**********************************************************************
  Copyright 2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

     Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
     Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/


#include "sobel.h"
#include "SDKBitMap.h"
#include "kernels.cu"

static bool compare(const float *refData, const float *data,
                    const int length, const float epsilon = 1e-6f)
{
  float error = 0.0f;
  float ref = 0.0f;
  for(int i = 1; i < length; ++i)
  {
    float diff = refData[i] - data[i];
    // if (diff != 0) printf("mismatch @%d: %f %f\n", i, refData[i] , data[i]);
    error += diff * diff;
    ref += refData[i] * refData[i];
  }
  float normRef = sqrtf((float) ref);
  if (fabs((float) ref) < 1e-7f)
  {
    return false;
  }
  float normError = sqrtf((float) error);
  error = normError / normRef;
  return error < epsilon;
}

int main(int argc, char * argv[])
{
  if (argc != 3) {
    printf("Usage: %s <path to file> <repeat>\n", argv[0]);
    return 1;
  }
  const char* filePath = argv[1];
  const int iterations = atoi(argv[2]);

  // load input bitmap image
  SDKBitMap inputBitmap;

  inputBitmap.load(filePath);

  // error if image did not load
  if(!inputBitmap.isLoaded())
  {
    printf("Failed to load input image!");
    return SDK_FAILURE;
  }

  // get width and height of input image
  const int height = inputBitmap.getHeight();
  const int width = inputBitmap.getWidth();
  const int pixelSize = sizeof(uchar4);
  const int imageSize = width * height * pixelSize;
  printf("Image height = %d and width = %d\n", height, width);

  // allocate memory for input image data
  uchar4 *inputImageData  = (uchar4*) malloc (imageSize);
  if (inputImageData == NULL)
    printf("Failed to allocate memory! (inputImageData)");

  // allocate memory for output image data
  uchar4 *outputImageData = (uchar4*) malloc (imageSize);
  if (outputImageData == NULL) 
    printf("Failed to allocate memory! (outputImageData)");

  // initialize the output
  memset(outputImageData, 0, imageSize);

  // get the pointer to pixel data
  uchar4 *pixelData = inputBitmap.getPixels();
  if(pixelData == NULL)
    printf("Failed to read pixel Data!");

  // Copy pixel data into inputImageData
  memcpy(inputImageData, pixelData, imageSize);

  // allocate memory for verification output
  uchar4* verificationOutput = (uchar4*) malloc (imageSize);
  if (verificationOutput == NULL) 
    printf("verificationOutput heap allocation failed!");

  // initialize the output
  memset(verificationOutput, 0, imageSize);

  // Create memory object for input Image
  uchar4 *inputImageBuffer;
  cudaMalloc((void**)&inputImageBuffer, imageSize); 
  cudaMemcpy(inputImageBuffer, inputImageData, imageSize, cudaMemcpyHostToDevice);

  uchar4 *outputImageBuffer;
  cudaMalloc((void**)&outputImageBuffer, imageSize); 
  cudaMemset(outputImageBuffer, 0, imageSize); 

  // Enqueue a kernel run call.
  const int blockSizeX = 16;
  const int blockSizeY = 16;
  dim3 grid (width/blockSizeX, height/blockSizeY);
  dim3 block (blockSizeX, blockSizeY);

  printf("Executing kernel for %d iterations", iterations);
  printf("-------------------------------------------\n");

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for(int i = 0; i < iterations; i++)
  {
    sobel_filter<<<grid, block>>>(inputImageBuffer, outputImageBuffer, width, height);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / iterations);

  cudaMemcpy(outputImageData, outputImageBuffer, imageSize, cudaMemcpyDeviceToHost);
  cudaFree(inputImageBuffer);
  cudaFree(outputImageBuffer);

  // reference implementation
  reference (verificationOutput, inputImageData, width, height, pixelSize);

  float *outputDevice = (float*) malloc (imageSize * sizeof(float));
  if (outputDevice == NULL)
    printf("Failed to allocate host memory! (outputDevice)");

  float *outputReference = (float*) malloc (imageSize * sizeof(float));

  if (outputReference == NULL)
    printf("Failed to allocate host memory!" "(outputReference)");

  // copy uchar data to float array
  for(int i = 0; i < width * height; i++)
  {
    outputDevice[i * 4 + 0] = outputImageData[i].x;
    outputDevice[i * 4 + 1] = outputImageData[i].y;
    outputDevice[i * 4 + 2] = outputImageData[i].z;
    outputDevice[i * 4 + 3] = outputImageData[i].w;

    outputReference[i * 4 + 0] = verificationOutput[i].x;
    outputReference[i * 4 + 1] = verificationOutput[i].y;
    outputReference[i * 4 + 2] = verificationOutput[i].z;
    outputReference[i * 4 + 3] = verificationOutput[i].w;
  }

  // compare the results and see if they match
  if(compare(outputReference, outputDevice, imageSize))
    printf("PASS\n");
  else
    printf("FAIL\n");

  free(outputDevice);
  free(outputReference);
  free(verificationOutput);
  free(inputImageData);
  free(outputImageData);
  return SDK_SUCCESS;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: reference.cu
// RELATIVE PATH: sobel-cuda/reference.cu
////////////////////////////////////////////////////////////////////////////////

#include "sobel.h"

inline uchar clamp (float f) {
  if (f < 0.f) return 0;
  if (f > 255.f) return 255;
  return (uchar)f;
}

// convolution at the anchor point (c) using a 3x3 kernel(k) 
// on an image pointed by ptr. The image width is "width"
void conv(float4 &g, const int k[][3], const uchar4 *ptr, const int c, const int width) {
  g.x =  
    k[0][0] * ptr[c-1-width].x + k[0][1] * ptr[c-width].x + k[0][2] * ptr[c+1-width].x +
    k[1][0] * ptr[c-1].x       + k[1][1] * ptr[c].x       + k[1][2] * ptr[c+1].x +
    k[2][0] * ptr[c-1+width].x + k[2][1] * ptr[c+width].x + k[2][2] * ptr[c+1+width].x;
  g.y =  
    k[0][0] * ptr[c-1-width].y + k[0][1] * ptr[c-width].y + k[0][2] * ptr[c+1-width].y +
    k[1][0] * ptr[c-1].y       + k[1][1] * ptr[c].y       + k[1][2] * ptr[c+1].y +
    k[2][0] * ptr[c-1+width].y + k[2][1] * ptr[c+width].y + k[2][2] * ptr[c+1+width].y;
  g.z =  
    k[0][0] * ptr[c-1-width].z + k[0][1] * ptr[c-width].z + k[0][2] * ptr[c+1-width].z +
    k[1][0] * ptr[c-1].z       + k[1][1] * ptr[c].z       + k[1][2] * ptr[c+1].z +
    k[2][0] * ptr[c-1+width].z + k[2][1] * ptr[c+width].z + k[2][2] * ptr[c+1+width].z;
  g.w =  
    k[0][0] * ptr[c-1-width].w + k[0][1] * ptr[c-width].w + k[0][2] * ptr[c+1-width].w +
    k[1][0] * ptr[c-1].w       + k[1][1] * ptr[c].w       + k[1][2] * ptr[c+1].w +
    k[2][0] * ptr[c-1+width].w + k[2][1] * ptr[c+width].w + k[2][2] * ptr[c+1+width].w;
}

// gradient magnitude
void magnitude(uchar4 &result, float4 &gx, float4 &gy) {
  result.x = clamp(sqrtf(powf(gx.x, 2.f) + powf(gy.x, 2.f)) / 2.f);
  result.y = clamp(sqrtf(powf(gx.y, 2.f) + powf(gy.y, 2.f)) / 2.f);
  result.z = clamp(sqrtf(powf(gx.z, 2.f) + powf(gy.z, 2.f)) / 2.f);
  result.w = clamp(sqrtf(powf(gx.w, 2.f) + powf(gy.w, 2.f)) / 2.f);
}

void reference (uchar4 *verificationOutput,
                const uchar4 *inputImageData, 
                const uint width,
                const uint height,
                const int pixelSize)
{
  // x-axis gradient mask
  const int kx[][3] =
  {
    { 1, 0, -1},
    { 2, 0, -2},
    { 1, 0, -1}
  };

  // y-axis gradient mask
  const int ky[][3] =
  {
    { 1, 2, 1},
    { 0, 0, 0},
    { -1,-2,-1}
  };

  // apply filter on each pixel (except boundary pixels)
  for (uint y = 0; y < height; y++) {
    for (uint x = 0; x < width; x++) {
      if( x >= 1 && x < (width-1) && y >= 1 && y < height - 1) {
        int c = x + y * width;
          float4 gx, gy;
          conv(gx, kx, inputImageData, c, width);
          conv(gy, ky, inputImageData, c, width);

          uchar4 result;
          magnitude(result, gx, gy);

          *(verificationOutput + c) = result;  
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: sobel.h
// RELATIVE PATH: sobel-cuda/sobel.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SOBEL_H
#define SOBEL_H

#include <chrono>
#include <cmath>
#include <cuda.h>

typedef unsigned char uchar;

void reference (uchar4 *verificationOutput,
                const uchar4 *inputImageData, 
                const uint width,
                const uint height,
                const int pixelSize);

#endif


