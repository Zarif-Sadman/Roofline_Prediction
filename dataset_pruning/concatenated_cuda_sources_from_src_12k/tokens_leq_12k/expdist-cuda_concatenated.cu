================================================================================
PROGRAM: expdist-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: kernel.h
// RELATIVE PATH: expdist-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#ifndef block_size_x
#define block_size_x 32
#endif
#ifndef block_size_y
#define block_size_y 8
#endif

#ifndef tile_size_x
#define tile_size_x 4
#endif
#ifndef tile_size_y
#define tile_size_y 4
#endif

#ifndef reduce_block_size
#define reduce_block_size 256
#endif

template <int tile_size, int stride, typename T>
__device__ __forceinline__
void fill_shared_mem_tiled_1D(
  T (&sh_mem)[tile_size*stride], 
  const T *__restrict__ d_mem,
  int sh_offset, int d_offset)
{
  #pragma unroll
  for (int ti=0; ti<tile_size; ti++) {
    sh_mem[sh_offset+ti*stride] = d_mem[d_offset+ti*stride];
  }
}

/*
 * This function performs the main body of work for computing the Bhattacharya
 * cost function for two given point sets.
 * The parallelization is such that a 2D array of 2D thread blocks are created
 * to match the m*n iteration space. The amount of work per thread is controlled
 * through tiling factors tile_size_x and tile_size_y.
 * The cross term is reduced to a single value per thread block, which then needs
 * to be reduced to a single value in a second kernel. 
 */
template<typename T, int dim>
__device__ __forceinline__
void distance_tiled(
  const T *__restrict__ A, 
  const T *__restrict__ B,
  int m, int n, 
  const T *__restrict__ scale_A,
  const T *__restrict__ scale_B,
  T *__restrict__ cross_term)
{
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  int i = tx + blockIdx.x * block_size_x * tile_size_x;
  int j = ty + blockIdx.y * block_size_y * tile_size_y;

  __shared__ T sh_A[dim][block_size_x*tile_size_x];
  __shared__ T sh_B[dim][block_size_y*tile_size_y];
  __shared__ T sh_scale_A[block_size_x*tile_size_x];
  __shared__ T sh_scale_B[block_size_y*tile_size_y];
  __shared__ T sum;

  if (tx == 0 && ty == 0) sum = 0;

  #pragma unroll
  for (int d=0; d<dim; d++) {
    fill_shared_mem_tiled_1D<tile_size_x, block_size_x>(sh_A[d], A+d*m, tx, i);
    fill_shared_mem_tiled_1D<tile_size_y, block_size_y>(sh_B[d], B+d*n, ty, j);
  }
  fill_shared_mem_tiled_1D<tile_size_x, block_size_x>(sh_scale_A, scale_A, tx, i);
  fill_shared_mem_tiled_1D<tile_size_y, block_size_y>(sh_scale_B, scale_B, ty, j);

  T s_cross_term = 0.0;
  #pragma unroll
  for (int ti=0; ti<tile_size_x; ti++) {
    #pragma unroll
    for (int tj=0; tj<tile_size_y; tj++) {

      if ((i+ti*block_size_x < m) && (j+tj*block_size_y < n)) {

        T dist_ij = 0;

        #pragma unroll
        for (int d=0; d<dim; d++) {
          dist_ij += (sh_A[d][tx+ti*block_size_x]-sh_B[d][ty+tj*block_size_y])*
                     (sh_A[d][tx+ti*block_size_x]-sh_B[d][ty+tj*block_size_y]);
        }
        s_cross_term += exp(-dist_ij/(sh_scale_A[tx+ti*block_size_x] + sh_scale_B[ty+tj*block_size_y]));
      }
    }
  }

  atomicAdd(&sum, s_cross_term);
  __syncthreads();

  //write back the per-thread block partial cross term
  if (tx == 0 && ty == 0) {
    cross_term[blockIdx.y*gridDim.x+blockIdx.x] = sum;
  }
}

template<typename T>
__global__ 
void distance(
  const T *__restrict__ A,
  const T *__restrict__ B,
  int m, int n,
  const T *__restrict__ scale_A,
  const T *__restrict__ scale_B, 
        T *__restrict__ cross_term)
{
  //2-dimensional with T precision
  distance_tiled<T, 2>(A, B, m, n, scale_A, scale_B, cross_term);
}


/*
 * Reduce the per thread block cross terms computed in the GaussTransform kernel to single value
 *
 * This kernel is designed to run as single-thread block, because the number of terms to reduce is
 * of size n or m, which is expected to be around 2000 or so. The number of items to reduce
 * is passed as the last argument 'nblocks', which corresponds to the number of thread blocks used
 * by the first kernel.
 */
template<typename T>
__global__
void reduce_cross_term(
        T *__restrict__ output,
  const T *__restrict__ cross_term,
  int m, int n, int nblocks)
{
  int tx = threadIdx.x;

  __shared__ T sum;

  if (tx == 0) sum = 0;
  __syncthreads();

  T s_cross_term = 0;
  for (int i=tx; i<nblocks; i+=reduce_block_size)
    s_cross_term += cross_term[i];

  atomicAdd(&sum, s_cross_term);

  __syncthreads();

  if (tx == 0) output[0] = sum;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: main.cu
// RELATIVE PATH: expdist-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <random>
#include <cuda.h>
#include "kernel.h"

template <typename FP, int dim>
FP cost (FP *A, FP *B, FP *scale_A, FP *scale_B, int m, int n) {
  double sum = 0;
  for (int i = 0; i < m; i++) {
    for (int j = 0; j < n; j++) {
      FP dist = 0;
      for (int d = 0; d < dim; d++) {
        dist += (A[i + d * m] - B[j + d * n]) *
                (A[i + d * m] - B[j + d * n]);
      }
      sum += exp(-dist/(scale_A[i] + scale_B[j]));
    }
  }
  return sum;
}

template <typename FP>
void test(const int size, const int repeat) {

  const int nblocks = ceilf(size / (block_size_x * tile_size_x)) * 
                      ceilf(size / (block_size_y * tile_size_y));

  size_t point_size_bytes = sizeof(FP) * size * 2;
  size_t scale_size_bytes = sizeof(FP) * size;
  size_t cost_size_bytes = sizeof(FP) * nblocks;

  FP *A = (FP*) malloc (point_size_bytes);
  FP *B = (FP*) malloc (point_size_bytes);
  for (int i = 0; i < size * 2; i++) {
    A[i] = 1;
    B[i] = 0;
  }

  FP *scaleA = (FP*) malloc (scale_size_bytes);
  FP *scaleB = (FP*) malloc (scale_size_bytes);
  for (int i = 0; i < size; i++) {
    scaleA[i] = 1;
    scaleB[i] = 1;
  }

  FP output;

  FP *d_A;
  FP *d_B;
  FP *d_scaleA;
  FP *d_scaleB;
  FP *d_cost;
  FP *d_output;

  cudaMalloc((void**)&d_A, point_size_bytes);
  cudaMalloc((void**)&d_B, point_size_bytes);
  cudaMalloc((void**)&d_scaleA, scale_size_bytes);
  cudaMalloc((void**)&d_scaleB, scale_size_bytes);
  cudaMalloc((void**)&d_cost, cost_size_bytes);
  cudaMalloc((void**)&d_output, sizeof(FP));

  cudaMemcpy(d_A, A, point_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, point_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_scaleA, scaleA, scale_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_scaleB, scaleB, scale_size_bytes, cudaMemcpyHostToDevice);

  dim3 grids (size / (block_size_x * tile_size_x), 
              size / (block_size_y * tile_size_y));
  dim3 blocks (block_size_x, block_size_y);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    distance<FP><<<grids, blocks>>>(d_A, d_B, size, size, d_scaleA, d_scaleB, d_cost);  
    reduce_cross_term<FP><<<1, reduce_block_size>>>(d_output, d_cost, size, size, nblocks);  
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / repeat);

  cudaMemcpy(&output, d_output, sizeof(FP), cudaMemcpyDeviceToHost);
  printf("    device result: %lf\n", (double)output);

  output = cost<FP, 2>(A, B, scaleA, scaleB, size, size);
  printf("      host result: %lf\n", (double)output);

  printf("analytical result: %lf\n\n", size * size * exp(-1.0));

  cudaFree(d_A);
  cudaFree(d_B);
  cudaFree(d_scaleA);
  cudaFree(d_scaleB);
  cudaFree(d_output);
  cudaFree(d_cost);

  free(A);
  free(B);
  free(scaleA);
  free(scaleB);
} 

int main(int argc, char* argv[]) {
  if (argc != 3) {
    printf("Usage ./%s <size> <repeat>\n", argv[0]);
    return 1;
  }

  const int size = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  printf("Test single precision\n");
  test<float>(size, repeat);

  printf("Test double precision\n");
  test<double>(size, repeat);

  return 0;
}


