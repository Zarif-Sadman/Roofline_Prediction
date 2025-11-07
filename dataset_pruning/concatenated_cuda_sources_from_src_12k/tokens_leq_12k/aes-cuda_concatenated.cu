================================================================================
PROGRAM: aes-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: aes.h
// RELATIVE PATH: aes-cuda/aes.h
////////////////////////////////////////////////////////////////////////////////


#ifndef AESENCRYPTDECRYPT_H_
#define AESENCRYPTDECRYPT_H_

typedef unsigned char uchar;

uchar sbox[256] = 
{  0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76 //0
 , 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0 //1
 , 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15 //2
 , 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75 //3
 , 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84 //4
 , 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf //5
 , 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8 //6
 , 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2 //7
 , 0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73 //8
 , 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb //9
 , 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79 //A
 , 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08 //B
 , 0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a //C
 , 0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e //D
 , 0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf //E
 , 0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16};//F
//0      1    2      3     4    5     6     7      8    9     A      B    C     D     E     F


uchar rsbox[256] =
{ 0x52, 0x09, 0x6a, 0xd5, 0x30, 0x36, 0xa5, 0x38, 0xbf, 0x40, 0xa3, 0x9e, 0x81, 0xf3, 0xd7, 0xfb
, 0x7c, 0xe3, 0x39, 0x82, 0x9b, 0x2f, 0xff, 0x87, 0x34, 0x8e, 0x43, 0x44, 0xc4, 0xde, 0xe9, 0xcb
, 0x54, 0x7b, 0x94, 0x32, 0xa6, 0xc2, 0x23, 0x3d, 0xee, 0x4c, 0x95, 0x0b, 0x42, 0xfa, 0xc3, 0x4e
, 0x08, 0x2e, 0xa1, 0x66, 0x28, 0xd9, 0x24, 0xb2, 0x76, 0x5b, 0xa2, 0x49, 0x6d, 0x8b, 0xd1, 0x25
, 0x72, 0xf8, 0xf6, 0x64, 0x86, 0x68, 0x98, 0x16, 0xd4, 0xa4, 0x5c, 0xcc, 0x5d, 0x65, 0xb6, 0x92
, 0x6c, 0x70, 0x48, 0x50, 0xfd, 0xed, 0xb9, 0xda, 0x5e, 0x15, 0x46, 0x57, 0xa7, 0x8d, 0x9d, 0x84
, 0x90, 0xd8, 0xab, 0x00, 0x8c, 0xbc, 0xd3, 0x0a, 0xf7, 0xe4, 0x58, 0x05, 0xb8, 0xb3, 0x45, 0x06
, 0xd0, 0x2c, 0x1e, 0x8f, 0xca, 0x3f, 0x0f, 0x02, 0xc1, 0xaf, 0xbd, 0x03, 0x01, 0x13, 0x8a, 0x6b
, 0x3a, 0x91, 0x11, 0x41, 0x4f, 0x67, 0xdc, 0xea, 0x97, 0xf2, 0xcf, 0xce, 0xf0, 0xb4, 0xe6, 0x73
, 0x96, 0xac, 0x74, 0x22, 0xe7, 0xad, 0x35, 0x85, 0xe2, 0xf9, 0x37, 0xe8, 0x1c, 0x75, 0xdf, 0x6e
, 0x47, 0xf1, 0x1a, 0x71, 0x1d, 0x29, 0xc5, 0x89, 0x6f, 0xb7, 0x62, 0x0e, 0xaa, 0x18, 0xbe, 0x1b
, 0xfc, 0x56, 0x3e, 0x4b, 0xc6, 0xd2, 0x79, 0x20, 0x9a, 0xdb, 0xc0, 0xfe, 0x78, 0xcd, 0x5a, 0xf4
, 0x1f, 0xdd, 0xa8, 0x33, 0x88, 0x07, 0xc7, 0x31, 0xb1, 0x12, 0x10, 0x59, 0x27, 0x80, 0xec, 0x5f
, 0x60, 0x51, 0x7f, 0xa9, 0x19, 0xb5, 0x4a, 0x0d, 0x2d, 0xe5, 0x7a, 0x9f, 0x93, 0xc9, 0x9c, 0xef
, 0xa0, 0xe0, 0x3b, 0x4d, 0xae, 0x2a, 0xf5, 0xb0, 0xc8, 0xeb, 0xbb, 0x3c, 0x83, 0x53, 0x99, 0x61
, 0x17, 0x2b, 0x04, 0x7e, 0xba, 0x77, 0xd6, 0x26, 0xe1, 0x69, 0x14, 0x63, 0x55, 0x21, 0x0c, 0x7d};       


uchar Rcon[255] = 
{ 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a
, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39
, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a
, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8
, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef
, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc
, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b
, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3
, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94
, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20
, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63, 0xc6, 0x97, 0x35
, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd, 0x61, 0xc2, 0x9f
, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb, 0x8d, 0x01, 0x02, 0x04
, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1b, 0x36, 0x6c, 0xd8, 0xab, 0x4d, 0x9a, 0x2f, 0x5e, 0xbc, 0x63
, 0xc6, 0x97, 0x35, 0x6a, 0xd4, 0xb3, 0x7d, 0xfa, 0xef, 0xc5, 0x91, 0x39, 0x72, 0xe4, 0xd3, 0xbd
, 0x61, 0xc2, 0x9f, 0x25, 0x4a, 0x94, 0x33, 0x66, 0xcc, 0x83, 0x1d, 0x3a, 0x74, 0xe8, 0xcb      };


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: kernels.cu
// RELATIVE PATH: aes-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

inline __device__ uchar4 operator^(uchar4 a, uchar4 b)
{
  return make_uchar4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

inline __device__ void operator^=(uchar4 &a, const uchar4 b)
{
  a.x ^= b.x;
  a.y ^= b.y;
  a.z ^= b.z;
  a.w ^= b.w;
}

__host__ __device__
uchar galoisMultiplication(uchar a, uchar b)
{
  uchar p = 0; 
  for(unsigned int i=0; i < 8; ++i)
  {
    if((b&1) == 1)
    {
      p^=a;
    }
    uchar hiBitSet = (a & 0x80);
    a <<= 1;
    if(hiBitSet == 0x80)
    {
      a ^= 0x1b;
    }
    b >>= 1;
  }
  return p;
}

inline __device__
uchar4 sboxRead(const uchar * SBox, uchar4 block)
{
  return make_uchar4(SBox[block.x], SBox[block.y], SBox[block.z], SBox[block.w]);
}

__device__
uchar4 mixColumns(const uchar4 * block, const uchar4 * galiosCoeff, unsigned int j)
{
  unsigned int bw = 4;

  uchar x, y, z, w;

  x = galoisMultiplication(block[0].x, galiosCoeff[(bw-j)%bw].x);
  y = galoisMultiplication(block[0].y, galiosCoeff[(bw-j)%bw].x);
  z = galoisMultiplication(block[0].z, galiosCoeff[(bw-j)%bw].x);
  w = galoisMultiplication(block[0].w, galiosCoeff[(bw-j)%bw].x);

  for(unsigned int k=1; k< 4; ++k)
  {
    x ^= galoisMultiplication(block[k].x, galiosCoeff[(k+bw-j)%bw].x);
    y ^= galoisMultiplication(block[k].y, galiosCoeff[(k+bw-j)%bw].x);
    z ^= galoisMultiplication(block[k].z, galiosCoeff[(k+bw-j)%bw].x);
    w ^= galoisMultiplication(block[k].w, galiosCoeff[(k+bw-j)%bw].x);
  }

  return make_uchar4(x, y, z, w);
}

__device__
uchar4 shiftRows(uchar4 row, unsigned int j)
{
  uchar4 r = row;
  for(uint i=0; i < j; ++i)  
  {
    //r.xyzw() = r.yzwx();
    uchar x = r.x;
    uchar y = r.y;
    uchar z = r.z;
    uchar w = r.w;
    r = make_uchar4(y,z,w,x);
  }
  return r;
}

__global__
void AESEncrypt(      uchar4  *__restrict output  ,
                const uchar4  *__restrict input   ,
                const uchar4  *__restrict roundKey,
                const uchar   *__restrict SBox    ,
                const uint     width , 
                const uint     rounds )

{
  __shared__ uchar4 block0[4];
  __shared__ uchar4 block1[4];

  unsigned int bx = blockIdx.x;
  unsigned int by = blockIdx.y;

  //unsigned int localIdx = threadIdx.x;
  unsigned int localIdy = threadIdx.y;

  unsigned int globalIndex = (((by * width/4) + bx) * 4) + (localIdy);
  unsigned int localIndex  = localIdy;

  uchar4 galiosCoeff[4];
  galiosCoeff[0] = make_uchar4(2, 0, 0, 0);
  galiosCoeff[1] = make_uchar4(3, 0, 0, 0);
  galiosCoeff[2] = make_uchar4(1, 0, 0, 0);
  galiosCoeff[3] = make_uchar4(1, 0, 0, 0);

  block0[localIndex]  = input[globalIndex];

  block0[localIndex] ^= roundKey[localIndex];

  for(unsigned int r=1; r < rounds; ++r)
  {
    block0[localIndex] = sboxRead(SBox, block0[localIndex]);

    block0[localIndex] = shiftRows(block0[localIndex], localIndex); 

    __syncthreads();
    block1[localIndex]  = mixColumns(block0, galiosCoeff, localIndex); 

    __syncthreads();
    block0[localIndex] = block1[localIndex]^roundKey[r*4 + localIndex];
  }
  block0[localIndex] = sboxRead(SBox, block0[localIndex]);

  block0[localIndex] = shiftRows(block0[localIndex], localIndex); 

  output[globalIndex] =  block0[localIndex]^roundKey[(rounds)*4 + localIndex];
}

__device__
uchar4 shiftRowsInv(uchar4 row, unsigned int j)
{
  uchar4 r = row;
  for(uint i=0; i < j; ++i)  
  {
    // r = r.wxyz();
    uchar x = r.x;
    uchar y = r.y;
    uchar z = r.z;
    uchar w = r.w;
    r = make_uchar4(w,x,y,z);
  }
  return r;
}

__global__
void AESDecrypt(       uchar4  *__restrict output    ,
                const  uchar4  *__restrict input     ,
                const  uchar4  *__restrict roundKey  ,
                const  uchar   *__restrict SBox      ,
                const  uint    width , 
                const  uint    rounds)

{
  __shared__ uchar4 block0[4];
  __shared__ uchar4 block1[4];

  unsigned int bx = blockIdx.x;
  unsigned int by = blockIdx.y;

  //unsigned int localIdx = threadIdx.x;
  unsigned int localIdy = threadIdx.y;

  unsigned int globalIndex = (((by * width/4) + bx) * 4) + (localIdy);
  unsigned int localIndex  = localIdy;

  uchar4 galiosCoeff[4];
  galiosCoeff[0] = make_uchar4(14, 0, 0, 0);
  galiosCoeff[1] = make_uchar4(11, 0, 0, 0);
  galiosCoeff[2] = make_uchar4(13, 0, 0, 0);
  galiosCoeff[3] = make_uchar4( 9, 0, 0, 0);

  block0[localIndex]  = input[globalIndex];

  block0[localIndex] ^= roundKey[4*rounds + localIndex];

  for(unsigned int r=rounds -1 ; r > 0; --r)
  {
    block0[localIndex] = shiftRowsInv(block0[localIndex], localIndex); 

    block0[localIndex] = sboxRead(SBox, block0[localIndex]);

    __syncthreads();
    block1[localIndex] = block0[localIndex]^roundKey[r*4 + localIndex];

    __syncthreads();
    block0[localIndex]  = mixColumns(block1, galiosCoeff, localIndex); 
  }  

  block0[localIndex] = shiftRowsInv(block0[localIndex], localIndex); 

  block0[localIndex] = sboxRead(SBox, block0[localIndex]);

  output[globalIndex] =  block0[localIndex]^roundKey[localIndex];
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: main.cu
// RELATIVE PATH: aes-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cuda.h>

#include "SDKBitMap.h"
#include "aes.h"
#include "kernels.cu"
#include "reference.cu"
#include "utils.cu"

int main(int argc, char * argv[])
{
  if (argc != 4) {
    printf("Usage: %s <iterations> <0 or 1> <path to bitmap image file>\n", argv[0]);
    printf("0=encrypt, 1=decrypt\n");
    return 1;
  }

  const unsigned int keySizeBits = 128;
  const unsigned int rounds = 10;
  const unsigned int seed = 123;

  const int iterations = atoi(argv[1]);
  const bool decrypt = atoi(argv[2]);
  const char* filePath = argv[3];

  SDKBitMap image;
  image.load(filePath);
  const int width  = image.getWidth();
  const int height = image.getHeight();

  /* check condition for the bitmap to be initialized */
  if (width <= 0 || height <= 0) return 1;

  std::cout << "Image width and height: " 
            << width << " " << height << std::endl;

  uchar4 *pixels = image.getPixels();

  unsigned int sizeBytes = width*height*sizeof(uchar);
  uchar *input = (uchar*)malloc(sizeBytes); 

  /* initialize the input array, do NOTHING but assignment when decrypt*/
  if (decrypt)
    convertGrayToGray(pixels, input, height, width);
  else
    convertColorToGray(pixels, input, height, width);

  unsigned int keySize = keySizeBits/8; // 1 Byte = 8 bits

  unsigned int keySizeBytes = keySize*sizeof(uchar);

  uchar *key = (uchar*)malloc(keySizeBytes);

  fillRandom<uchar>(key, keySize, 1, 0, 255, seed); 

  // expand the key
  unsigned int explandedKeySize = (rounds+1)*keySize;

  unsigned int explandedKeySizeBytes = explandedKeySize*sizeof(uchar);

  uchar *expandedKey = (uchar*)malloc(explandedKeySizeBytes);
  uchar *roundKey    = (uchar*)malloc(explandedKeySizeBytes);

  keyExpansion(key, expandedKey, keySize, explandedKeySize);
  for(unsigned int i = 0; i < rounds+1; ++i)
  {
    createRoundKey(expandedKey + keySize*i, roundKey + keySize*i);
  }

  // save device result
  uchar* output = (uchar*)malloc(sizeBytes);

  uchar *inputBuffer;
  cudaMalloc((void**)&inputBuffer, sizeBytes);
  cudaMemcpy(inputBuffer, input, sizeBytes, cudaMemcpyHostToDevice);

  uchar *outputBuffer;
  cudaMalloc((void**)&outputBuffer, sizeBytes);

  uchar *rKeyBuffer;
  cudaMalloc((void**)&rKeyBuffer, explandedKeySizeBytes);
  cudaMemcpy(rKeyBuffer, roundKey, explandedKeySizeBytes, cudaMemcpyHostToDevice);

  uchar *sBoxBuffer;
  cudaMalloc((void**)&sBoxBuffer, 256);
  cudaMemcpy(sBoxBuffer, sbox, 256, cudaMemcpyHostToDevice);

  uchar *rsBoxBuffer;
  cudaMalloc((void**)&rsBoxBuffer, 256);
  cudaMemcpy(rsBoxBuffer, rsbox, 256, cudaMemcpyHostToDevice);

  std::cout << "Executing kernel for " << iterations 
            << " iterations" << std::endl;
  std::cout << "-------------------------------------------" << std::endl;

  dim3 grid (width/4, height/4);
  dim3 block (1, 4);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for(int i = 0; i < iterations; i++)
  {
    if (decrypt) 
      AESDecrypt<<< grid, block >>>(
        (uchar4*)outputBuffer,
        (uchar4*)inputBuffer,
        (uchar4*)rKeyBuffer,
        rsBoxBuffer,
        width, rounds);
    else
      AESEncrypt<<< grid, block >>>(
        (uchar4*)outputBuffer,
        (uchar4*)inputBuffer,
        (uchar4*)rKeyBuffer,
        sBoxBuffer,
        width, rounds);

  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-9f) / iterations << " (s)\n";

  cudaMemcpy(output, outputBuffer, width * height, cudaMemcpyDeviceToHost);

  // Verify
  uchar *verificationOutput = (uchar *) malloc(sizeBytes);

  reference(verificationOutput, input, roundKey, explandedKeySize, 
      width, height, decrypt, rounds, keySize);

  /* compare the results and see if they match */
  if(memcmp(output, verificationOutput, sizeBytes) == 0)
    std::cout<<"Pass\n";
  else
    std::cout<<"Fail\n";

  /* release program resources (input memory etc.) */
  cudaFree(inputBuffer);
  cudaFree(outputBuffer);
  cudaFree(rKeyBuffer);
  cudaFree(sBoxBuffer);
  cudaFree(rsBoxBuffer);

  if(input) free(input);

  if(key) free(key);

  if(expandedKey) free(expandedKey);

  if(roundKey) free(roundKey);

  if(output) free(output);

  if(verificationOutput) free(verificationOutput);

  return 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: reference.cu
// RELATIVE PATH: aes-cuda/reference.cu
////////////////////////////////////////////////////////////////////////////////

uchar getRconValue(unsigned int num)
{
  return Rcon[num];
}

uchar getSBoxValue(unsigned int num)
{
  return sbox[num];
}

uchar getSBoxInvert(unsigned int num)
{
  return rsbox[num];
}

void mixColumn(uchar *column)
{
  uchar cpy[4];
  for(unsigned int i=0; i < 4; ++i)
  {
    cpy[i] = column[i];
  }
  column[0] = galoisMultiplication(cpy[0], 2)^
    galoisMultiplication(cpy[3], 1)^
    galoisMultiplication(cpy[2], 1)^
    galoisMultiplication(cpy[1], 3);

  column[1] = galoisMultiplication(cpy[1], 2)^
    galoisMultiplication(cpy[0], 1)^
    galoisMultiplication(cpy[3], 1)^
    galoisMultiplication(cpy[2], 3);

  column[2] = galoisMultiplication(cpy[2], 2)^
    galoisMultiplication(cpy[1], 1)^
    galoisMultiplication(cpy[0], 1)^
    galoisMultiplication(cpy[3], 3);

  column[3] = galoisMultiplication(cpy[3], 2)^
    galoisMultiplication(cpy[2], 1)^
    galoisMultiplication(cpy[1], 1)^
    galoisMultiplication(cpy[0], 3);
}

void mixColumnInv(uchar *column)
{
  uchar cpy[4];
  for(unsigned int i=0; i < 4; ++i)
  {
    cpy[i] = column[i];
  }
  column[0] = galoisMultiplication(cpy[0], 14 )^
    galoisMultiplication(cpy[3], 9 )^
    galoisMultiplication(cpy[2], 13)^
    galoisMultiplication(cpy[1], 11);

  column[1] = galoisMultiplication(cpy[1], 14 )^
    galoisMultiplication(cpy[0], 9 )^
    galoisMultiplication(cpy[3], 13)^
    galoisMultiplication(cpy[2], 11);

  column[2] = galoisMultiplication(cpy[2], 14 )^
    galoisMultiplication(cpy[1], 9 )^
    galoisMultiplication(cpy[0], 13)^
    galoisMultiplication(cpy[3], 11);

  column[3] = galoisMultiplication(cpy[3], 14 )^
    galoisMultiplication(cpy[2], 9 )^
    galoisMultiplication(cpy[1], 13)^
    galoisMultiplication(cpy[0], 11);
}

void mixColumns(uchar * state, bool inverse)
{
  uchar column[4];
  for(unsigned int i=0; i < 4; ++i)
  {
    for(unsigned int j=0; j < 4; ++j)
    {
      column[j] = state[j*4 + i];
    }

    if(inverse)
    {
      mixColumnInv(column);
    }
    else
    {
      mixColumn(column);
    }

    for(unsigned int j=0; j < 4; ++j)
    {
      state[j*4 + i] = column[j];
    }
  }
}

void subBytes(uchar * state, bool inverse, unsigned int keySize)
{
  for(unsigned int i=0; i < keySize; ++i)
  {
    state[i] = inverse ? getSBoxInvert(state[i]): getSBoxValue(state[i]);
  }
}

void shiftRow(uchar *state, uchar nbr)
{
  for(unsigned int i=0; i < nbr; ++i)
  {
    uchar tmp = state[0];
    for(unsigned int j = 0; j < 3; ++j)
    {
      state[j] = state[j+1];
    }
    state[3] = tmp;
  }
}

void shiftRowInv(uchar *state, uchar nbr)
{
  for(unsigned int i=0; i < nbr; ++i)
  {
    uchar tmp = state[3];
    for(unsigned int j = 3; j > 0; --j)
    {
      state[j] = state[j-1];
    }
    state[0] = tmp;
  }
}

__host__
void shiftRows(uchar * state, bool inverse)
{
  for(unsigned int i=0; i < 4; ++i)
  {
    if(inverse)
      shiftRowInv(state + i*4, i);
    else
      shiftRow(state + i*4, i);
  }
}

void addRoundKey(uchar * state,
    uchar * rKey,
    unsigned int keySize)
{
  for(unsigned int i=0; i < keySize; ++i)
  {
    state[i] = state[i] ^ rKey[i];
  }
}


void aesRound(uchar * state, uchar * rKey, 
    bool decrypt, unsigned int keySize)
{
  subBytes(state, decrypt, keySize);
  shiftRows(state, decrypt);
  mixColumns(state, decrypt);
  addRoundKey(state, rKey, keySize);
}

void aesMain(uchar * state, uchar * rKey, unsigned int rounds, 
             bool decrypt, unsigned int keySize)
{
  addRoundKey(state, rKey, keySize);
  for(unsigned int i=1; i < rounds; ++i)
  {
    aesRound(state, rKey + keySize*i, decrypt, keySize);
  } 
  subBytes(state, decrypt, keySize);
  shiftRows(state, decrypt);
  addRoundKey(state, rKey + keySize*rounds, keySize);
}

void aesRoundInv(uchar * state, uchar * rKey, 
                 bool decrypt, unsigned int keySize)
{
  shiftRows(state, decrypt);
  subBytes(state, decrypt, keySize);
  addRoundKey(state, rKey, keySize);
  mixColumns(state, decrypt);
}

void aesMainInv(uchar * state, uchar * rKey, unsigned int rounds,
                  bool decrypt, unsigned int keySize)
{
  addRoundKey(state, rKey + keySize*rounds, keySize);
  for(unsigned int i=rounds-1; i > 0; --i)
  {
    aesRoundInv(state, rKey + keySize*i, decrypt, keySize);
  } 
  shiftRows(state, decrypt);
  subBytes(state, decrypt, keySize);
  addRoundKey(state, rKey, keySize);
}

/**
 *
 *
 */
void reference(uchar * output       ,
               uchar * input        ,
               uchar * rKey         ,
               unsigned int explandedKeySize,
               unsigned int width           ,
               unsigned int height          ,
               bool inverse,
               unsigned int rounds          ,
               unsigned int keySize         )
{
  uchar block[16];

  for(unsigned int blocky = 0; blocky < height/4; ++blocky)
    for(unsigned int blockx= 0; blockx < width/4; ++blockx)
    { 
      for(unsigned int i=0; i < 4; ++i)
      {
        for(unsigned int j=0; j < 4; ++j)
        {
          unsigned int index  = (((blocky * width/4) + blockx) * keySize )+ (i*4 + j);
          block[i*4 + j] = input[index];
        }
      }

      if(inverse)
        aesMainInv(block, rKey, rounds, inverse, keySize);
      else
        aesMain(block, rKey, rounds, inverse, keySize);

      for(unsigned int i=0; i <4 ; ++i)
      {
        for(unsigned int j=0; j <4; ++j)
        {
          unsigned int index  = (((blocky * width/4) + blockx) * keySize )+ (i*4 + j);
          output[index] = block[i*4 + j];
        } 
      }
    }
}





////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: utils.cu
// RELATIVE PATH: aes-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

//
// utilities called by functions in main.cpp
//
void convertColorToGray(const uchar4 *pixels, 
                        uchar *gray,
                        const int height,
                        const int width)
{
  for(int i=0; i< height; ++i)
    for(int j=0; j<width; ++j)
    {
      unsigned int index = i*width + j;
      // gray = (0.3*R + 0.59*G + 0.11*B)
      gray[index] = (uchar) (pixels[index].x * 0.3f  + 
                             pixels[index].y * 0.59f + 
                             pixels[index].z * 0.11f );
    }
}

void convertGrayToGray(const uchar4 *pixels, 
                       uchar *gray,
                       const int height,
                       const int width)
{
  for(int i=0; i< height; ++i)
    for(int j=0; j<width; ++j)
    {
      unsigned int index = i*width + j;
      gray[index] = pixels[index].x;
    }
}

void createRoundKey(uchar * eKey, uchar * rKey)
{
  for(unsigned int i=0; i < 4; ++i)
    for(unsigned int j=0; j < 4; ++j)
    {
      rKey[i+ j*4] = eKey[i*4 + j];
    }
}

void rotate(uchar * word)
{
  uchar c = word[0];
  for(unsigned int i=0; i<3; ++i)
    word[i] = word[i+1];
  word[3] = c;
}

void core(uchar * word, unsigned int iter)
{
  rotate(word);

  for(unsigned int i=0; i < 4; ++i)
  {
    word[i] = getSBoxValue(word[i]);
  }    

  word[0] = word[0]^getRconValue(iter);
}


void keyExpansion(uchar * key, uchar * expandedKey,
                  unsigned int keySize, unsigned int explandedKeySize)
{
  unsigned int currentSize   = 0;
  unsigned int rConIteration = 1;
  uchar temp[4] = {0};

  for(unsigned int i=0; i < keySize; ++i)
  {
    expandedKey[i] = key[i];
  }

  currentSize += keySize;

  while(currentSize < explandedKeySize)
  {
    for(unsigned int i=0; i < 4; ++i)
    {
      temp[i] = expandedKey[(currentSize - 4) + i];
    }

    if(currentSize%keySize == 0)
    {
      core(temp, rConIteration++);
    }

    //XXX: add extra SBOX here if the keySize is 32 Bytes

    for(unsigned int i=0; i < 4; ++i)
    {
      expandedKey[currentSize] = expandedKey[currentSize - keySize]^temp[i];
      currentSize++;
    }
  }
}

/**
 * fill array with random values
 */
template<typename T>
int fillRandom(
    T * arrayPtr,
    const int width,
    const int height,
    const T rangeMin,
    const T rangeMax,
    unsigned int seed=123)
{
  if(!arrayPtr)
  {
    std::cerr << "Cannot fill array. NULL pointer.\n";
    return 1;
  }
  if(!seed)
  {
    seed = (unsigned int)time(NULL);
  }
  srand(seed);
  double range = double(rangeMax - rangeMin) + 1.0;
  /* random initialisation of input */
  for(int i = 0; i < height; i++)
    for(int j = 0; j < width; j++)
    {
      int index = i*width + j;
      arrayPtr[index] = rangeMin + T(range*rand()/(RAND_MAX + 1.0));
    }
  return 0;
}


