================================================================================
PROGRAM: blas-gemmBatched-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: main.cu
// RELATIVE PATH: blas-gemmBatched-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <assert.h>
#include <stdlib.h>
#include <unistd.h>
#include <chrono>
#include <cmath>
#include <iostream>
#include <type_traits> // is_same
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "reference.h"

using namespace std;

template <typename T>
void gemmBatched(
  int lower,
  int upper,
  int num,
  int reps,
  int verbose) 
{
  if(verbose) cout << "initializing inputs" << endl;
  size_t matrices_size = upper * upper * num * sizeof(T);
  size_t vectors_size = upper * num * sizeof(T);

  T *matrices = (T*)malloc(matrices_size);
  assert(matrices);

  T *vectors = (T*)malloc(vectors_size);
  assert(vectors);

  T *result = (T*)malloc(vectors_size);
  assert(result);

  T *result_ref = (T*)malloc(vectors_size);
  assert(result_ref);

  srand48(48);
  for(int i = 0; i < num * upper * upper; i++)
    matrices[i] = static_cast<T>(drand48());

  for(int i = 0; i < num * upper; i++)
    vectors[i] = static_cast<T>(drand48());

  cudaError_t cudaStat;
  cublasStatus_t stat;
  cublasHandle_t handle;

  stat = cublasCreate(&handle);
  if(stat != CUBLAS_STATUS_SUCCESS){
    cerr << "cublas init failed" << endl;
    exit(1);
  }

  if(verbose) cout << "allocating device variables" << endl;

  // allocate input space on device
  T *devMatrices;
  cudaStat = cudaMalloc((void**)&devMatrices, matrices_size);
  assert(!cudaStat);

  T *devVectors;
  cudaStat = cudaMalloc((void**)&devVectors, vectors_size);
  assert(!cudaStat);

  // allocate result space on device
  T *devResult;
  cudaStat = cudaMalloc((void**)&devResult, vectors_size);

  assert(!cudaStat);

  if(verbose) cout << "copying data to device" << endl;
  // copy data to device
  cudaStat = 
    cudaMemcpy(devMatrices, matrices, matrices_size, cudaMemcpyHostToDevice);

  assert(!cudaStat);
  
  cudaStat = 
    cudaMemcpy(devVectors, vectors, vectors_size, cudaMemcpyHostToDevice);

  assert(!cudaStat);

  // create lists of device pointers to inputs and outputs
  T **AList = 0, **BList = 0, **CList = 0;

  AList = (T**)malloc(num * sizeof(T*));
  BList = (T**)malloc(num * sizeof(T*));
  CList = (T**)malloc(num * sizeof(T*));

  int lda = upper, // lda >= max(1,m)
      ldb = upper, // ldb >= max(1,k)
      ldc = upper; // ldc >= max(1,m)

  const T alpha = 1.0f, beta = 0.0f;
  for(int i = 0; i < num; i++){
    // each array of dim. lda x k
    AList[i] = devMatrices + upper * upper * i;
    // each array of dim. ldb x n
    BList[i] = devVectors + upper * i;
    // each array of dim. ldc x n
    CList[i] = devResult + upper * i;
  }

  // copy pointer lists to device
  T **devAList, **devBList, **devCList;
  cudaStat = cudaMalloc((void**)&devAList, num * sizeof(T*));
  assert(!cudaStat);

  cudaStat = cudaMalloc((void**)&devBList, num * sizeof(T*));
  assert(!cudaStat);

  cudaStat = cudaMalloc((void**)&devCList, num * sizeof(T*));
  assert(!cudaStat);

  cudaStat = cudaMemcpy(devAList, AList, num * sizeof(T*), cudaMemcpyHostToDevice);
  assert(!cudaStat);
  
  cudaStat = cudaMemcpy(devBList, BList, num * sizeof(T*), cudaMemcpyHostToDevice);
  assert(!cudaStat);

  cudaStat = cudaMemcpy(devCList, CList, num * sizeof(T*), cudaMemcpyHostToDevice);
  assert(!cudaStat);


  /* perform <num> <size x size> x <size x 1> multiplications 
     with distinct matrices
   */
#define GEMM_BATCHED_PARAMETERS handle,              \
                                CUBLAS_OP_N,         \
                                CUBLAS_OP_N,         \
                                m, n, k,             \
                                &alpha,              \
                                (const T**)devAList, \
                                lda,                 \
                                (const T**)devBList, \
                                ldb,                 \
                                &beta,               \
                                devCList,            \
                                ldc,                 \
                                num

  for(int size = lower; size <= upper; size++){
    if(verbose) cout << "running with <size x size> x <size x 1> " << size << endl;
    double sum = 0.0;
    const int m = size, n = 1, k = size;
    for(int rep = 0; rep <= reps; rep++){
      auto start = std::chrono::steady_clock::now();

      if constexpr (std::is_same_v<T, double>)
        stat = cublasDgemmBatched(GEMM_BATCHED_PARAMETERS);
      else if constexpr (std::is_same_v<T, float>)
        stat = cublasSgemmBatched(GEMM_BATCHED_PARAMETERS);
      else if constexpr (std::is_same_v<T, __half>)
        stat = cublasHgemmBatched(GEMM_BATCHED_PARAMETERS);

      cudaDeviceSynchronize();
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      auto elapsed = time * 1e-3;

      if(stat != CUBLAS_STATUS_SUCCESS){
        cerr << "cublasXgemmBatched failed" << endl;
        break;
      }

      if (rep != 0) sum += elapsed;
      
      if(verbose)
	cout << "size " << size << ": " << elapsed << " us; " 
	     << elapsed / num << " us per operation" << endl;
    }
    cout << "size " << size << " average execution time: " << sum/reps << " us; "
	 << sum / reps / num << " us per operation; "
         << "floating-point operations per second: ";
    performance(m, n, k, 1e3 * (sum / reps / num));

    // verify double precision operations 
    if constexpr (std::is_same_v<T, double>) {
      cudaMemcpy(result, devResult, vectors_size, cudaMemcpyDeviceToHost);
      gemmBatched_ref (num, upper, upper, 1, m, k, n, alpha, beta,
                       matrices, lda, vectors, ldb, result_ref, ldc);

      for (int i = 0; i < num; i++) {
      for (int j = 0; j < m; j++) {
        if (abs(result[i*upper+j] - result_ref[i*upper+j]) > 1e-6) {
          cout << "Mismatch at batch index " << i << ": " << result[i*upper+j] << "!="
               << result_ref[i*upper+j] << endl;
          break;
        }
      }}
    }
  }

  cudaFree(devMatrices);
  cudaFree(devVectors);
  cudaFree(devResult);
  cudaFree(devAList);
  cudaFree(devBList);
  cudaFree(devCList);
  cublasDestroy(handle);

  free(matrices);
  free(vectors);
  free(result);
  free(result_ref);
  free(AList);
  free(BList);
  free(CList);
}

int main(int argc, char ** argv){

  int status;
  int lower = 2;    // lower bound to the matrix dimension
  int upper = 100;  // upper bound to the matrix dimension
  int num = 25000;  // batch size
  int reps = 10;
  int verbose = 0;
  
  while((status = getopt(argc, argv, "l:u:n:r:v")) != -1){
    switch(status){
    case 'l':
      lower = strtoul(optarg, 0, 0);
      break;
    case 'u':
      upper = strtoul(optarg, 0, 0);
      break;
    case 'n':
      num = strtoul(optarg, 0, 0);  // batch size
      break;
    case 'r':
      reps = strtoul(optarg, 0, 0);
      break;
    case 'v':
      verbose = 1;
      break;
    default:
      cerr << "invalid argument: " << status << endl;
      exit(1);
    }
  }

  cout << "running with" << " lower: " << lower << " upper: " << upper
       << " num: " << num << " reps: " << reps << endl;

  cout << ">>>>>>>>>>>>>>> Half precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<__half>(lower, upper, num, reps, verbose);
  cout << ">>>>>>>>>>>>>>> Single precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<float>(lower, upper, num, reps, verbose);
  cout << ">>>>>>>>>>>>>>> Double precision gemmBatched >>>>>>>>>>>>>>> " << endl;
  gemmBatched<double>(lower, upper, num, reps, verbose);
      
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: reference.h
// RELATIVE PATH: blas-gemmBatched-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

// B and C are vectors
template <typename T>
void gemmBatched_ref (int batchCount,
                      const int M_upper, const int K_upper, const int N_upper,
                      const int M, const int K, const int N,
                      const T alpha, const T beta,
                      const T* A, int lda, T* B, int ldb, T* C, int ldc)
{
  for (int p = 0; p < batchCount; ++p) {
    for (int m = 0; m < M; ++m) {
      for (int n = 0; n < N; ++n) {
        T c_mnp = 0;
        for (int k = 0; k < K; ++k)
          c_mnp += A[p * M_upper * K_upper + m + k*lda] * B[p * K_upper * N_upper + k + n*ldb];
        C[p * M_upper * N_upper + m + n*ldc] = alpha*c_mnp + beta*C[p * M_upper * N_upper + m + n*ldc];
      }
    }
  }
}

void performance (int m, int n, int k, double avg_time, bool is_integer = false) {
  double total_ops = double(m) * double(n) * double(k) * 2;
  double perf = total_ops / avg_time;
  auto scale_string = "G";
  auto unit_string = is_integer ? "OP/s" : "FLOP/s";

  if (perf >= 1000) {
    perf /= 1000;
    scale_string = "T";
  }

  std::cout << perf << " " << scale_string << unit_string << std::endl;
}



