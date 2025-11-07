================================================================================
PROGRAM: spmv-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: spmv-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <chrono>
#include <cuda.h>
#include <cusparse.h>
#include "mv.h"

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

long reference(const int repeat,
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

  dim3 grids ((num_rows + 256 - 1) / 256);
  dim3 blocks (256);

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

#define CHECK_CUSPARSE(func)                                                   \
{                                                                              \
    cusparseStatus_t status = (func);                                          \
    if (status != CUSPARSE_STATUS_SUCCESS) {                                   \
        printf("CUSPARSE API failed at line %d with error: %s (%d)\n",         \
               __LINE__, cusparseGetErrorString(status), status);              \
        return EXIT_FAILURE;                                                   \
    }                                                                          \
}

long spmv_csr(const int repeat,
              const size_t num_rows,
              const REAL* x,
              const size_t nnz,
              REAL* matrix,
              REAL* y)
{
  size_t *row_indices = (size_t *) malloc((num_rows+1) * sizeof(size_t));
  size_t *col_indices = (size_t *) malloc(nnz * sizeof(size_t));
  REAL *values = (REAL *) malloc(nnz * sizeof(REAL));

  // initialize csr structure
  init_csr(row_indices, values, col_indices, matrix, num_rows, nnz);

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

  cusparseHandle_t     handle = NULL;
  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecX, vecY;
  const cudaDataType DT = (sizeof(REAL) == 4) ? CUDA_R_32F : CUDA_R_64F;
 
  void*                dBuffer    = NULL;
  size_t               bufferSize = 0;
  REAL                 alpha      = 1.f;
  REAL                 beta       = 0.f;
  CHECK_CUSPARSE( cusparseCreate(&handle) )

  // Create sparse matrix A in CSR format
  CHECK_CUSPARSE( cusparseCreateCsr(&matA, num_rows, num_rows, nnz,
                                    d_row_indices, d_col_indices, d_values,
                                    CUSPARSE_INDEX_64I, CUSPARSE_INDEX_64I,
                                    CUSPARSE_INDEX_BASE_ZERO, DT) )
  // Create dense vector X
  CHECK_CUSPARSE( cusparseCreateDnVec(&vecX, num_rows, d_x, DT) )
  // Create dense vector y
  CHECK_CUSPARSE( cusparseCreateDnVec(&vecY, num_rows, d_y, DT) )
  // allocate an external buffer if needed
  CHECK_CUSPARSE( cusparseSpMV_bufferSize(
                               handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               &alpha, matA, vecX, &beta, vecY, DT,
                               CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize) )
  cudaMalloc(&dBuffer, bufferSize);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    // execute SpMV
    CHECK_CUSPARSE( cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha, matA, vecX, &beta, vecY, DT,
                                 CUSPARSE_SPMV_ALG_DEFAULT, dBuffer) )
  }
  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  // destroy matrix/vector descriptors
  CHECK_CUSPARSE( cusparseDestroySpMat(matA) )
  CHECK_CUSPARSE( cusparseDestroyDnVec(vecX) )
  CHECK_CUSPARSE( cusparseDestroyDnVec(vecY) )
  CHECK_CUSPARSE( cusparseDestroy(handle) )

  cudaMemcpy(y, d_y, num_rows*sizeof(REAL), cudaMemcpyDeviceToHost);

  free(values);
  free(row_indices);
  free(col_indices);

  cudaFree(d_row_indices);
  cudaFree(d_col_indices);
  cudaFree(d_values);
  cudaFree(d_x);
  cudaFree(d_y);

  return time;
}

long spmv_coo(const int repeat,
              const size_t num_rows,
              const REAL* x,
              const size_t nnz,
              REAL* matrix,
              REAL* y)
{
  size_t *row_indices = (size_t *) malloc(nnz * sizeof(size_t));
  size_t *col_indices = (size_t *) malloc(nnz * sizeof(size_t));
  REAL *values = (REAL *) malloc(nnz * sizeof(REAL));

  // initialize coo structure
  init_coo(row_indices, values, col_indices, matrix, num_rows, nnz);

  size_t *d_row_indices;
  size_t *d_col_indices;
  REAL *d_values, *d_x, *d_y;

  cudaMalloc(&d_row_indices, nnz*sizeof(size_t));
  cudaMalloc(&d_col_indices, nnz*sizeof(size_t));

  cudaMalloc(&d_values, nnz*sizeof(REAL));
  cudaMalloc(&d_x, num_rows*sizeof(REAL));
  cudaMalloc(&d_y, num_rows*sizeof(REAL));

  cudaMemcpy(d_row_indices, row_indices, nnz*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_col_indices, col_indices, nnz*sizeof(size_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_values, values, nnz*sizeof(REAL), cudaMemcpyHostToDevice);
  cudaMemcpy(d_x, x, num_rows*sizeof(REAL), cudaMemcpyHostToDevice);

  cusparseHandle_t     handle = NULL;
  cusparseSpMatDescr_t matA;
  cusparseDnVecDescr_t vecX, vecY;
  const cudaDataType DT = (sizeof(REAL) == 4) ? CUDA_R_32F : CUDA_R_64F;
 
  void*                dBuffer    = NULL;
  size_t               bufferSize = 0;
  REAL                 alpha      = 1.f;
  REAL                 beta       = 0.f;
  CHECK_CUSPARSE( cusparseCreate(&handle) )

  // Create sparse matrix A in COO format
  CHECK_CUSPARSE( cusparseCreateCoo(&matA, num_rows, num_rows, nnz,
                                    d_row_indices, d_col_indices, d_values,
                                    CUSPARSE_INDEX_64I,
                                    CUSPARSE_INDEX_BASE_ZERO, DT) )
  // Create dense vector X
  CHECK_CUSPARSE( cusparseCreateDnVec(&vecX, num_rows, d_x, DT) )
  // Create dense vector y
  CHECK_CUSPARSE( cusparseCreateDnVec(&vecY, num_rows, d_y, DT) )
  // allocate an external buffer if needed
  CHECK_CUSPARSE( cusparseSpMV_bufferSize(
                               handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                               &alpha, matA, vecX, &beta, vecY, DT,
                               CUSPARSE_SPMV_ALG_DEFAULT, &bufferSize) )
  cudaMalloc(&dBuffer, bufferSize);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    // execute SpMV
    CHECK_CUSPARSE( cusparseSpMV(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                 &alpha, matA, vecX, &beta, vecY, DT,
                                 CUSPARSE_SPMV_ALG_DEFAULT, dBuffer) )
  }
  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  // destroy matrix/vector descriptors
  CHECK_CUSPARSE( cusparseDestroySpMat(matA) )
  CHECK_CUSPARSE( cusparseDestroyDnVec(vecX) )
  CHECK_CUSPARSE( cusparseDestroyDnVec(vecY) )
  CHECK_CUSPARSE( cusparseDestroy(handle) )

  cudaMemcpy(y, d_y, num_rows*sizeof(REAL), cudaMemcpyDeviceToHost);

  free(values);
  free(row_indices);
  free(col_indices);

  cudaFree(d_row_indices);
  cudaFree(d_col_indices);
  cudaFree(d_values);
  cudaFree(d_x);
  cudaFree(d_y);

  return time;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cpp
// RELATIVE PATH: spmv-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include "mv.h"

int main(int argc, char *argv[])
{
  if (argc != 4) {
    printf("Usage %s <number of non-zero elements> <number of rows in a square matrix> <repeat>\n", argv[0]);
    return 1;
  }

  size_t nnz = atol(argv[1]);
  assert(nnz > 0);

  size_t num_rows = atol(argv[2]);
  assert(num_rows > 0);

  int repeat = atoi(argv[3]);

  size_t num_elems = num_rows * num_rows;
  assert(nnz <= num_elems);

  size_t vector_size_bytes = num_rows * sizeof(REAL);
  size_t matrix_size_bytes = num_elems * sizeof(REAL);
  size_t value_size_bytes  = nnz * sizeof(REAL);

  REAL *values = (REAL *) malloc (value_size_bytes);
  REAL *x = (REAL *) malloc (vector_size_bytes);
  REAL *y_ref = (REAL *) malloc (vector_size_bytes);
  REAL *y = (REAL *) malloc (vector_size_bytes);
  REAL *matrix = (REAL *) malloc (matrix_size_bytes);

  srand48(1<<12);
  init_matrix(matrix, num_rows, nnz);
  init_vector(x, num_rows);

  long elapsed = reference(repeat, num_rows, x, matrix, y_ref);  

  printf("Number of non-zero elements: %lu\n", nnz);
  printf("Number of rows in a square matrix: %lu\n", num_rows);
  printf("Sparsity: %lf%%\n", (num_elems - nnz) * 1.0 / num_elems * 100.0);

  elapsed = spmv_csr(repeat, num_rows, x, nnz, matrix, y);
  printf("Average kernel (CSR) execution time (ms): %lf\n", elapsed * 1e-6 / repeat);
  printf("Error rate: %f\n", check(y, y_ref, num_rows));

  elapsed = spmv_coo(repeat, num_rows, x, nnz, matrix, y);
  printf("Average kernel (COO) execution time (ms): %lf\n", elapsed * 1e-6 / repeat);
  printf("Error rate: %f\n", check(y, y_ref, num_rows));

  free(values);
  free(x);
  free(y);
  free(y_ref);
  free(matrix);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: mv.h
// RELATIVE PATH: spmv-cuda/mv.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SPMV_H
#define SPMV_H

#define REAL float
//#define REAL double
long spmv_csr(const int repeat, const size_t num_rows, const REAL *x, const size_t nnz, REAL *matrix, REAL *y);
long spmv_coo(const int repeat, const size_t num_rows, const REAL *x, const size_t nnz, REAL *matrix, REAL *y);
long reference(const int repeat, const size_t num_rows, const REAL *x, REAL* matrix, REAL *y);
float check(REAL *A, REAL *B, size_t n);
void init_vector(REAL *vector, size_t m);
void init_matrix(REAL *matrix, size_t num_rows, size_t nnz);
void init_csr(size_t *row_indices, REAL *values, size_t *col_indices, REAL *matrix, size_t num_rows, size_t nnz);
void init_coo(size_t *row_indices, REAL *values, size_t *col_indices, REAL *matrix, size_t num_rows, size_t nnz);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.cpp
// RELATIVE PATH: spmv-cuda/utils.cpp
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

void init_coo(size_t *row_indices, REAL *values,
              size_t *col_indices, REAL *matrix,
              size_t num_rows, size_t nnz)
{
  size_t tmp = 0;
  for (size_t i = 0; i < num_rows; i++) {
    for (size_t j = 0; j < num_rows; j++) {
      if(matrix[i*num_rows+j] != 0) {
        values[tmp] = matrix[i*num_rows+j];
        row_indices[tmp] = i;
        col_indices[tmp] = j;
        tmp++;
      }
    }
  }
  assert(tmp == nnz);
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


