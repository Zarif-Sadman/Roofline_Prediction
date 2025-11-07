================================================================================
PROGRAM: ert-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernel.h
// RELATIVE PATH: ert-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#include <inttypes.h>
#include <type_traits>
#include <typeinfo>
#include <cuda_fp16.h>
#include "rep.h"

int gpu_blocks;
int gpu_threads;


#define KERNEL1(a, b, c) ((a) = (b) + (c))
#define KERNEL2(a, b, c) ((a) = (a) * (b) + (c))
#define KERNEL2HALF(a, b, c) ((a) = __hadd2((b), (c)))
#define KERNEL4HALF(a, b, c) ((a) = __hfma2((a), (b), (c)))


// If data type is "half2"
template <typename T, typename std::enable_if<std::is_same<T, half2>::value, int>::type = 0>
void initialize(uint64_t nsize, T *__restrict__ A, float value)
{
  uint64_t i;
  for (i = 0; i < nsize; ++i) {
    A[i] = __float2half2_rn(value);
  }
}

// If data type is float or double
template <typename T, typename std::enable_if<!std::is_same<T, half2>::value, int>::type = 0>
void initialize(uint64_t nsize, T *__restrict__ A, float value)
{
  uint64_t i;
  for (i = 0; i < nsize; ++i) {
    A[i] = (T)value;
  }
}

// If data type is "half2"
template <typename T, typename std::enable_if<std::is_same<T, half2>::value, int>::type = 0>
__global__ void block_stride(uint32_t ntrials, uint32_t nsize, T *__restrict__ A)
{
  uint32_t total_thr    = gridDim.x * blockDim.x;
  uint32_t elem_per_thr = (nsize + (total_thr - 1)) / total_thr;
  uint32_t blockOffset  = blockIdx.x * blockDim.x;

  uint32_t start_idx  = blockOffset + threadIdx.x;
  uint32_t end_idx    = start_idx + elem_per_thr * total_thr;
  uint32_t stride_idx = total_thr;

  if (start_idx > nsize) {
    start_idx = nsize;
  }

  if (end_idx > nsize) {
    end_idx = nsize;
  }

  // A needs to be initilized to -1 coming in
  // And with alpha=2 and beta=1, A=-1 is preserved upon return
  T alpha, const_beta;
  alpha      = __float2half2_rn(2.0f);
  const_beta = __float2half2_rn(1.0f);

  uint32_t i, j;
  for (j = 0; j < ntrials; ++j) {
    for (i = start_idx; i < end_idx; i += stride_idx) {
      T beta = const_beta;
      /* add 2+4+8+16+32+64+128+256+512+1024 flops */
      KERNEL2HALF(beta, A[i], alpha);
      KERNEL4HALF(beta, A[i], alpha);
      REP2(KERNEL4HALF(beta, A[i], alpha));
      REP4(KERNEL4HALF(beta, A[i], alpha));
      REP8(KERNEL4HALF(beta, A[i], alpha));
      REP16(KERNEL4HALF(beta, A[i], alpha));
      REP32(KERNEL4HALF(beta, A[i], alpha));
      REP64(KERNEL4HALF(beta, A[i], alpha));
      REP128(KERNEL4HALF(beta, A[i], alpha));
      REP256(KERNEL4HALF(beta, A[i], alpha));
      A[i] = -beta;
    }
  }
}

// If data type is float or double
template <typename T, typename std::enable_if<!std::is_same<T, half2>::value, int>::type = 0>
__global__ void block_stride(uint32_t ntrials, uint32_t nsize, T *__restrict__ A)
{
  uint32_t total_thr    = gridDim.x * blockDim.x;
  uint32_t elem_per_thr = (nsize + (total_thr - 1)) / total_thr;

  uint32_t start_idx  = blockIdx.x * blockDim.x + threadIdx.x;
  uint32_t end_idx    = start_idx + elem_per_thr * total_thr;
  uint32_t stride_idx = total_thr;

  if (start_idx > nsize) {
    start_idx = nsize;
  }

  if (end_idx > nsize) {
    end_idx = nsize;
  }

  // A needs to be initilized to -1 coming in
  // And with alpha=2 and beta=1, A=-1 is preserved upon return
  T alpha, const_beta;
  alpha      = 2.0;
  const_beta = 1.0;

  uint32_t i, j;
  for (j = 0; j < ntrials; ++j) {
    for (i = start_idx; i < end_idx; i += stride_idx) {
      T beta = const_beta;
      /* add 1+2+4+8+16+32+64+128+256+512+1024 flops */
      KERNEL1(beta, A[i], alpha);
      KERNEL2(beta, A[i], alpha);
      REP2(KERNEL2(beta, A[i], alpha));
      REP4(KERNEL2(beta, A[i], alpha));
      REP8(KERNEL2(beta, A[i], alpha));
      REP16(KERNEL2(beta, A[i], alpha));
      REP32(KERNEL2(beta, A[i], alpha));
      REP64(KERNEL2(beta, A[i], alpha));
      REP128(KERNEL2(beta, A[i], alpha));
      REP256(KERNEL2(beta, A[i], alpha));
      REP512(KERNEL2(beta, A[i], alpha));
      A[i] = -beta;
    }
  }
}

template <typename T>
void gpuKernel(uint32_t nsize, uint32_t ntrials, T *__restrict__ A, int *bytes_per_elem, int *mem_accesses_per_elem)
{
  *bytes_per_elem        = sizeof(*A);
  *mem_accesses_per_elem = 2;
  block_stride<T><<<gpu_blocks, gpu_threads>>>(ntrials, nsize, A);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: ert-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <sys/time.h>

#define ERT_ALIGN           256
#define ERT_NUM_EXPERIMENTS 1
#define ERT_MEMORY_MAX      33554432
#define ERT_WORKING_SET_MIN 128
#define ERT_TRIALS_MIN      1
#define ERT_WSS_MULT        1.3

#include "kernel.h"

double getTime()
{
  double time;
  struct timeval tm;
  gettimeofday(&tm, NULL);
  time = tm.tv_sec + (tm.tv_usec / 1000000.0);
  return time;
}

template <typename T>
T *alloc(uint64_t psize)
{
  T* buffer = (T *)calloc(psize/sizeof(T), sizeof(T));
  if (buffer == nullptr) {
    fprintf(stderr, "Out of memory!\n");
    exit(1);
  }
  return buffer;
}

template <typename T>
inline void launchKernel(uint64_t n, uint64_t t, T *buf, T *d_buf, int *bytes_per_elem_ptr,
    int *mem_accesses_per_elem_ptr)
{
  gpuKernel<T>(n, t, d_buf, bytes_per_elem_ptr, mem_accesses_per_elem_ptr);
}

template <typename T>
void run(uint64_t PSIZE, T *buf)
{

  uint64_t nsize = PSIZE;
  nsize          = nsize & (~(ERT_ALIGN - 1));
  nsize          = nsize / sizeof(T);

  T *d_buf;
  cudaMalloc((void **)&d_buf, nsize * sizeof(T));
  cudaMemset(d_buf, 0, nsize * sizeof(T));

  uint64_t n, nNew;
  uint64_t t;
  int bytes_per_elem;
  int mem_accesses_per_elem;

  n = ERT_WORKING_SET_MIN;
  while (n <= nsize) { // working set - nsize

    uint64_t ntrials = nsize / n;
    if (ntrials < ERT_TRIALS_MIN)
      ntrials = ERT_TRIALS_MIN;

    // initialize small chunck of buffer within each thread
    float value = -1.f;
    initialize<T>(nsize, buf, value);

    cudaMemcpy(d_buf, buf, n * sizeof(T), cudaMemcpyHostToDevice);

    for (t = 1; t <= ntrials; t = t * 2) { // working set - ntrials
      launchKernel<T>(n, t, buf, d_buf, &bytes_per_elem, &mem_accesses_per_elem);
    } // working set - ntrials

    cudaMemcpy(buf, d_buf, n * sizeof(T), cudaMemcpyDeviceToHost);

    nNew = ERT_WSS_MULT * n;
    if (nNew == n) {
      nNew = n + 1;
    }

    n = nNew;
  } // working set - nsize

  cudaFree(d_buf);

  if (cudaGetLastError() != cudaSuccess) {
    printf("Last GPU error: %s\n", cudaGetErrorString(cudaGetLastError()));
  }
}

int main(int argc, char *argv[])
{
  if (argc != 3) {
    fprintf(stderr, "Usage: %s gpu_blocks gpu_threads\n", argv[0]);
    return -1;
  }

  gpu_blocks  = atoi(argv[1]);
  gpu_threads = atoi(argv[2]);
  printf("\n");
  printf("GPU_BLOCKS     %d\n", gpu_blocks);
  printf("GPU_THREADS    %d\n", gpu_threads);

  uint64_t TSIZE = ERT_MEMORY_MAX;
  uint64_t PSIZE = TSIZE;
  double start, checksum;

  // FP16
  half2 *hlfbuf = alloc<half2>(PSIZE);
  start = getTime();
  run<half2>(PSIZE, hlfbuf);
  printf("runtime (half2): %lf (s)\n", getTime() - start);
  checksum = 0; 
  for (uint64_t i = 0; i < PSIZE / sizeof(half2); i++) {
    float2 t = __half22float2(hlfbuf[i]);
    checksum += t.x + t.y;
  }
  printf("checksum: %lf\n", checksum);
  free(hlfbuf);

  // FP32
  float *sglbuf = alloc<float>(PSIZE);
  start = getTime();
  run<float>(PSIZE, sglbuf);
  printf("runtime (float): %lf (s)\n", getTime() - start);
  checksum = 0; 
  for (uint64_t i = 0; i < PSIZE/sizeof(float); i++) {
    checksum += sglbuf[i];
  }
  printf("checksum: %lf\n", checksum);
  free(sglbuf);

  // FP64
  double *dblbuf = alloc<double>(PSIZE);
  start = getTime();
  run<double>(PSIZE, dblbuf);
  printf("runtime (double): %lf (s)\n", getTime() - start);
  checksum = 0; 
  for (uint64_t i = 0; i < PSIZE/sizeof(double); i++) {
    checksum += dblbuf[i];
  }
  printf("checksum: %lf\n", checksum);
  free(dblbuf);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: rep.h
// RELATIVE PATH: ert-cuda/rep.h
////////////////////////////////////////////////////////////////////////////////

#ifndef REP_H
#define REP_H

#define REP2(S)     S;            S
#define REP4(S)     REP2(S);      REP2(S)
#define REP8(S)     REP4(S);      REP4(S)
#define REP16(S)    REP8(S);      REP8(S)
#define REP32(S)    REP16(S);     REP16(S)
#define REP64(S)    REP32(S);     REP32(S)
#define REP128(S)   REP64(S);     REP64(S)
#define REP256(S)   REP128(S);    REP128(S)
#define REP512(S)   REP256(S);    REP256(S)

#endif


