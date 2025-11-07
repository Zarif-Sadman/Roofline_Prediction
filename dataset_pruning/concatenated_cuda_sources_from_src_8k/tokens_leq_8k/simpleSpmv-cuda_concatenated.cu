================================================================================
PROGRAM: simpleSpmv-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: simpleSpmv-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <chrono>
#include <cuda.h>
#include "mv.h"

// sparse matrix vector multiply using the CSR format
__global__ void mv_csr(const size_t num_rows,
                       const size_t *row_indices,
                       const size_t *col_indices,
                       const REAL *values,
                       const REAL *x,
                             REAL *y)
{
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_rows) {
    size_t row_start = row_indices[i];
    size_t row_end = row_indices[i+1];

    REAL temp = 0;
    for(size_t n = row_start; n < row_end; n++){
      temp += values[n] * x[col_indices[n]];
    }
    y[i] = temp;
  }
}

// vector sparse matrix vector multiply using the CSR format
template <int BS>
__global__ void vector_mv_csr(const size_t num_rows,
                              const size_t *row_indices,
                              const size_t *col_indices,
                              const REAL *values,
                              const REAL *x,
                                    REAL *y)
{
  size_t m = blockIdx.x * blockDim.y + threadIdx.y;
  if (m < num_rows) {
    size_t row_start = row_indices[m];
    size_t row_end = row_indices[m+1];

    REAL temp = 0;
    for(size_t n = row_start + threadIdx.x; n < row_end; n += BS){
      temp += values[n] * x[col_indices[n]];
    }
    #pragma unroll
    for (int i = BS >> 1; i > 0; i >>= 1)
      temp += __shfl_down_sync(0xFFFFFFFF, temp, i, BS);

    y[m] = temp;
  }
}


// dense matrix vector multiply
__global__ void mv_dense(const size_t num_rows, const REAL* matrix, const REAL* x, REAL* y)
{
  size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_rows) {
    REAL temp = 0;
    for (size_t j = 0; j < num_rows; j++) {
      if (matrix[i * num_rows + j] != (REAL)0) 
        temp += matrix[i * num_rows + j] * x[j];
    }
    y[i] = temp;
  }
}

long mv_dense_parallel(const int repeat,
                       const int bs,
                       const size_t num_rows,
                       const REAL* x,
                             REAL* matrix,
                             REAL* y)
{
  REAL *d_x, *d_matrix, *d_y;
  cudaMalloc(&d_x, num_rows*sizeof(REAL));
  cudaMalloc(&d_matrix, num_rows * num_rows * sizeof(REAL));
  cudaMalloc(&d_y, num_rows*sizeof(REAL));

  cudaMemcpy(d_x, x, num_rows*sizeof(REAL), cudaMemcpyHostToDevice);
  cudaMemcpy(d_matrix, matrix, num_rows*num_rows*sizeof(REAL), cudaMemcpyHostToDevice);

  dim3 grids ((num_rows + bs - 1) / bs);
  dim3 blocks (bs);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    mv_dense<<<grids, blocks>>>(num_rows, d_matrix, d_x, d_y);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  cudaMemcpy(y, d_y, num_rows*sizeof(REAL), cudaMemcpyDeviceToHost);

  cudaFree(d_x);
  cudaFree(d_y);
  cudaFree(d_matrix);

  return time;
}

long mv_csr_parallel(const int repeat,
                     const int bs,
                     const size_t num_rows,
                     const size_t *row_indices,
                     const size_t *col_indices,
                     const REAL* values,
                     const REAL* x,
                     const size_t nnz,
                     REAL* matrix,
                     REAL* y)
{
  size_t *d_row_indices;
  size_t *d_col_indices;
  REAL *d_values, *d_x, *d_y;

  cudaMalloc(&d_row_indices, (num_rows+1)*sizeof(size_t));
  cudaMalloc(&d_col_indices, nnz*sizeof(size_t));
  cudaMalloc(&d_values, nnz*sizeof(REAL));
  cudaMalloc(&d_x, num_rows*sizeof(REAL));
  cudaMalloc(&d_y, num_rows*sizeof(REAL));

  cudaMemcpy(d_row_indices, row_indices, (num_rows+1)*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_col_indices, col_indices, nnz*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_values, values, nnz*sizeof(REAL), cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, x, num_rows*sizeof(REAL), cudaMemcpyHostToDevice);

  dim3 grids ((num_rows + bs - 1) / bs);
  dim3 blocks (bs);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    mv_csr<<<grids, blocks>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  cudaMemcpy(y, d_y, num_rows*sizeof(REAL), cudaMemcpyDeviceToHost);

  cudaFree(d_row_indices);
  cudaFree(d_col_indices);
  cudaFree(d_values);
  cudaFree(d_x);
  cudaFree(d_y);

  return time;
}

// Reference
// https://github.com/ROCm/rocm-blogs/blob/release/blogs/high-performance-computing/spmv/part-1/examples/vector_csr.cpp
size_t prevPowerOf2(size_t v) {
  v--;
  v |= v >> 1;
  v |= v >> 2;
  v |= v >> 4;
  v |= v >> 8;
  v |= v >> 16;
  v++;
  return v >> 1;
}

long vector_mv_csr_parallel(const int repeat,
                            const int bs,
                            const size_t num_rows,
                            const size_t *row_indices,
                            const size_t *col_indices,
                            const REAL* values,
                            const REAL* x,
                            const size_t nnz,
                            REAL* matrix,
                            REAL* y)
{
  size_t *d_row_indices;
  size_t *d_col_indices;
  REAL *d_values, *d_x, *d_y;

  cudaMalloc(&d_row_indices, (num_rows+1)*sizeof(size_t));
  cudaMalloc(&d_col_indices, nnz*sizeof(size_t));
  cudaMalloc(&d_values, nnz*sizeof(REAL));
  cudaMalloc(&d_x, num_rows*sizeof(REAL));
  cudaMalloc(&d_y, num_rows*sizeof(REAL));

  cudaMemcpy(d_row_indices, row_indices, (num_rows+1)*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_col_indices, col_indices, nnz*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_values, values, nnz*sizeof(REAL), cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, x, num_rows*sizeof(REAL), cudaMemcpyHostToDevice);

  int nnz_per_row = nnz / num_rows;
  int threads_per_row = prevPowerOf2(nnz_per_row);
  int warpSize = 32;
  // limit the number of threads per row to be no larger than the wavefront (warp) size
  threads_per_row = threads_per_row > warpSize ? warpSize : threads_per_row;
  int rows_per_block = bs / threads_per_row;
  if (rows_per_block == 0) rows_per_block = 1;
  int num_blocks = (num_rows + rows_per_block - 1) / rows_per_block;

  dim3 grid(num_blocks, 1, 1);
  dim3 block(threads_per_row, rows_per_block, 1);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    if (threads_per_row <= 2)
      vector_mv_csr<2><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
    else if (threads_per_row <= 4)
      vector_mv_csr<4><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
    else if (threads_per_row <= 8)
      vector_mv_csr<8><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
    else if (threads_per_row <= 16)
      vector_mv_csr<16><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
    else if (threads_per_row <= 32)
      vector_mv_csr<32><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
    else
      vector_mv_csr<64><<<grid, block>>>(num_rows, d_row_indices, d_col_indices, d_values, d_x, d_y);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  cudaMemcpy(y, d_y, num_rows*sizeof(REAL), cudaMemcpyDeviceToHost);

  cudaFree(d_row_indices);
  cudaFree(d_col_indices);
  cudaFree(d_values);
  cudaFree(d_x);
  cudaFree(d_y);

  return time;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cpp
// RELATIVE PATH: simpleSpmv-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "mv.h"

int main(int argc, char *argv[])
{
  size_t nnz = 0;
  size_t num_rows = 0;
  int repeat = 0;

  if (argc != 4) {
    printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", argv[0]);
    return 1;
  }

  nnz = atol(argv[1]);
  num_rows = atol(argv[2]);
  repeat = atoi(argv[3]);

  size_t num_elems = num_rows * num_rows;

  assert(nnz > 0);
  assert(num_rows > 0);
  assert(nnz <= num_elems);

  size_t vector_size_bytes = num_rows * sizeof(REAL);
  size_t matrix_size_bytes = num_elems * sizeof(REAL);
  size_t value_size_bytes  = nnz * sizeof(REAL);
  size_t colidx_size_bytes = nnz * sizeof(size_t);
  size_t rowidx_size_bytes = (num_rows + 1) * sizeof(size_t);

  size_t *row_indices = (size_t *) malloc (rowidx_size_bytes);
  size_t *col_indices = (size_t *) malloc (colidx_size_bytes);
  REAL *values = (REAL *) malloc (value_size_bytes);

  REAL *y[4];

  REAL *x = (REAL *) malloc (vector_size_bytes);
  for (int i = 0; i < 4; i++)
    y[i] = (REAL *) malloc (vector_size_bytes);
  REAL *matrix = (REAL *) malloc (matrix_size_bytes);

  srand48(1<<12);
  init_matrix(matrix, num_rows, nnz);
  init_vector(x, num_rows);
  init_csr(row_indices, values, col_indices, matrix, num_rows, nnz);

  // reference results in y
  mv_csr_serial(num_rows, row_indices, col_indices, values, x, y[0]);

  printf("Number of non-zero elements: %lu\n", nnz);
  printf("Number of rows in a square matrix: %lu\n", num_rows);
  printf("Sparsity: %lf%%\n", (num_elems - nnz) * 1.0 / num_elems * 100.0);

  long elapsed[3];

  // thread block size
  for (int bs = 32; bs <= 1024; bs = bs * 2) {
    printf("\nThread block size: %d\n", bs);

    elapsed[0] = mv_dense_parallel(repeat, bs, num_rows, x, matrix, y[1]);
    elapsed[1] = mv_csr_parallel(repeat, bs, num_rows, row_indices,
                                 col_indices, values, x, nnz, matrix, y[2]);
    elapsed[2] = vector_mv_csr_parallel(repeat, bs, num_rows, row_indices,
                                        col_indices, values, x, nnz, matrix, y[3]);

    printf("Average dense, sparse, and vector sparse kernel execution time (ms):");
    for (int i = 0; i < 3; i++)
      printf(" %lf", elapsed[i] * 1e-6 / repeat);

    printf("\nError rate:");
    for (int i = 1; i < 4; i++) printf(" %f", check(y[0], y[i], num_rows));
    printf("\n");
  }

  free(row_indices);
  free(col_indices);
  free(values);
  free(x);
  free(matrix);
  for (int i = 0; i < 4; i++) free(y[i]);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: mv.h
// RELATIVE PATH: simpleSpmv-cuda/mv.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SPMV_H
#define SPMV_H

#define REAL float
//#define REAL double
void mv_csr_serial( const size_t num_rows, const size_t *row_indices, const size_t *col_indices, const REAL *data, const REAL *x, REAL *y);
long mv_csr_parallel(const int repeat, const int bs, const size_t num_rows, const size_t *row_indices, const size_t *col_indices, const REAL *data, const REAL *x, const size_t nnz, REAL *matrix, REAL *y);
long vector_mv_csr_parallel(const int repeat, const int bs, const size_t num_rows, const size_t *row_indices, const size_t *col_indices, const REAL *data, const REAL *x, const size_t nnz, REAL *matrix, REAL *y);
long mv_dense_parallel(const int repeat, const int bs, const size_t num_rows, const REAL *x, REAL* matrix, REAL *y);
float check(REAL *A, REAL *B, size_t n);
void init_vector(REAL *vector, size_t m);
void init_matrix(REAL *matrix, size_t num_rows, size_t nnz);
void init_csr(size_t *row_indices, REAL *values, size_t *col_indices, REAL *matrix, size_t num_rows, size_t nnz);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.cpp
// RELATIVE PATH: simpleSpmv-cuda/utils.cpp
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <assert.h>
#include "mv.h"

void init_vector(REAL *vector, size_t m)
{
  for (size_t i = 0; i<m; i++) {
    vector[i] = (REAL)drand48();
  }
}

void init_matrix(REAL *matrix, size_t num_rows, size_t nnz)
{
  size_t n = num_rows * num_rows;

  REAL *d = (REAL *) malloc(n * sizeof(REAL));

  srand(123);
  for (size_t i = 0; i < n; i++) d[i] = (REAL)i;
  for (size_t i = n; i > 0; i--) {
    size_t a = i-1;
    size_t b = rand() % i;
    if (a != b) {
      auto t = d[a];
      d[a] = d[b];
      d[b] = t;
    }
  }

  for (size_t i = 0; i < num_rows; i++) {
    for (size_t j = 0; j < num_rows; j++) {
      matrix[i*num_rows+j] = (d[i*num_rows+j] >= nnz) ? 0 : (REAL)(drand48()+1);
    }
  }

  free(d);
}

void init_csr(size_t *row_indices, REAL *values,
              size_t *col_indices, REAL *matrix,
              size_t num_rows, size_t nnz)
{
  row_indices[num_rows] = nnz;
  row_indices[0] = 0;
  size_t *non_zero_elements = (size_t*) malloc (num_rows * sizeof(size_t));

  size_t tmp = 0;
  for (size_t i = 0; i < num_rows; i++) {
    size_t nnz_per_row = 0; // nnz per row
    for (size_t j = 0; j < num_rows; j++) {
      if(matrix[i*num_rows+j] != 0) {
        values[tmp] = matrix[i*num_rows+j];
        col_indices[tmp] = j;
        tmp++;
        nnz_per_row++;
      }
    }
    non_zero_elements[i] = nnz_per_row;
  }
  assert(tmp == nnz);

  for (size_t i = 1; i < num_rows; i++) {
    row_indices[i] = row_indices[i-1] + non_zero_elements[i-1];
  }

  free(non_zero_elements);
}

void mv_csr_serial(const size_t num_rows,
                   const size_t *row_indices,
                   const size_t *col_indices,
                   const REAL *values, const REAL *x, REAL *y)
{
  for(size_t row = 0; row < num_rows; row++){
    size_t row_start = row_indices[row];
    size_t row_end = row_indices[row+1];

    REAL dot = 0;
    for ( size_t i = row_start; i < row_end; i++)
      dot += values[i] * x[col_indices[i]];

    y[row] = dot;
  }
}

/* compare two arrays and return rate of difference */
float check(REAL *A, REAL *B, size_t n)
{
  double diffsum = 0, sum = 0;
  for (size_t i = 0; i < n; i++) {
    diffsum += fabs(A[i] - B[i]);
    sum += fabs(B[i]);
  }
  return diffsum / sum;
}



