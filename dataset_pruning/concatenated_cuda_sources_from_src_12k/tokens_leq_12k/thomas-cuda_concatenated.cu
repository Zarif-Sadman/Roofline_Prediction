================================================================================
PROGRAM: thomas-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: ThomasMatrix.hpp
// RELATIVE PATH: thomas-cuda/ThomasMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

/**
 *
 *  @file ThomasMatrix.cu
 *
 *  @brief cuThomasBatch kernel implementaion.
 *
 *  cuThomasBatch is a software package provided by
 *  Barcelona Supercomputing Center - Centro Nacional de Supercomputacion
 *
 *  @author Ivan Martinez-Perez ivan.martinez@bsc.es
 *  @author Pedro Valero-Lara   pedro.valero@bsc.es
 *
 **/

#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <algorithm>
#include <iterator>
#include <cassert>
#include <sstream>


template<typename T>
void copyContainer(std::vector<T> &start,T* &end ){

    end = (T*) malloc(start.size()*sizeof start[0]);
    std::copy(start.begin(),start.end(),end);

}

struct ThomasMatrix {
    double *a;
    double *b; 
    double *d; 
    double *rhs;
    int batchCount;
    int M;
};

double fRand(double fMin, double fMax){

    double f = (double)rand() / RAND_MAX;
    return fMin + f * (fMax - fMin);

}

ThomasMatrix loadThomasMatrixSyn(int size){

    ThomasMatrix tm;

    std::vector<double> u;
    std::vector<double> l;
    std::vector<double> d;
    std::vector<double> rhs;

    for (int i = 0; i < size; ++i)
    {
      
        u.push_back(fRand((double)-2.,(double)2.));
        l.push_back(fRand((double)-2.,(double)2.));
        d.push_back(fRand((double)5.,(double)10.));
        rhs.push_back(fRand((double)-2.,(double)2.));
      
    }

    copyContainer(u,tm.a);
    copyContainer(l,tm.b);
    copyContainer(d,tm.d);
    copyContainer(rhs,tm.rhs);
    tm.batchCount=1;
    tm.M=size;

    return tm;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: cuThomasBatch.cu
// RELATIVE PATH: thomas-cuda/cuThomasBatch.cu
////////////////////////////////////////////////////////////////////////////////


/**
 *
 *  @file cuThomasBatch.cu
 *
 *  @brief cuThomasBatch kernel implementaion.
 *
 *  cuThomasBatch is a software package provided by
 *  Barcelona Supercomputing Center - Centro Nacional de Supercomputacion
 *
 *  @author Ivan Martinez-Perez ivan.martinez@bsc.es
 *  @author Pedro Valero-Lara   pedro.valero@bsc.es
 *
 **/

/**
 *
 *  @ingroup cuThomasBatch
 *  
 *  Solve a set of Tridiagonal linear systems:
 *
 *      A_ix_i = RHS_i, for all i = 0, ..., N
 *
 *      N = BATCHCOUNT
 *
 *  where A is a MxM tridiagonal matrix:
 *
 *      A_i = [ D_i[0]     U_i[1]    .        .    .          .       
 *              L_i[0]     D_i[1]    U_i[2]   .    .          .          
 *              .          L_i[1]    D_i[2]   .    .          .     
 *              .          .         L_i[2]   .    .          U_i[M-1] 
 *              .          .         .        .    L_i[M-2]   D_i[M-1] ]
 *
 *  Note that the elements of the inputs must be interleaved by following the
 *  next pattern for N (BATCHCOUNT) tridiagonal systems and M elements each:
 *
 *      D_0[0], D_1[0], ..., D_N[0], ..., D_0[M-1], D_1[M-1], ..., D_N[M-1]
 *
**/

/**
 *  
 *  @param[in]
 *  L           double *.
 *              L is a pointer to the lower-diagonal vector
 *          
 *  @param[in]
 *  D           double *.
 *              D is a pointer to the diagonal vector
 *
 *  @param[in,out]
 *  U           double *.
 *              U is a pointer to the uper-diagonal vector
 *
 *  @param[in,out]
 *  RHS         double *.    
 *              RHS is a pointer to the Right Hand Side vector
 *   
 *   
 *  @param[in]
 *  M           int.
 *              M specifies the number of elemets of the systems 
 *
 *  @param[in]
 *  BATCHCOUNT  int.
 *              BATCHCOUNT specifies to number of systems to be procesed
 **/
#include "cuThomasBatch.h"

__global__ void cuThomasBatch(
            const double *L, const double *D, double *U, double *RHS,
            const int M,
            const int BATCHCOUNT
    ) {

        int tid = threadIdx.x + blockDim.x*blockIdx.x;

        if(tid < BATCHCOUNT) {

            int first = tid;
            int last  = BATCHCOUNT*(M-1)+tid;

            U[first] /= D[first];
            RHS[first] /= D[first];

            for (int i = first + BATCHCOUNT; i < last; i+=BATCHCOUNT) {
                U[i] /= D[i] - L[i] * U[i-BATCHCOUNT];
                RHS[i] = ( RHS[i] - L[i] * RHS[i-BATCHCOUNT] ) / 
							( D[i] - L[i] * U[i-BATCHCOUNT] );
            }

            RHS[last] = ( RHS[last] - L[last] * RHS[last-BATCHCOUNT] ) / 
							( D[last] - L[last] * U[last-BATCHCOUNT] );

            for (int i = last-BATCHCOUNT; i >= first; i-=BATCHCOUNT) {
                RHS[i] -= U[i] * RHS[i+BATCHCOUNT];
            }
       }
        
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: cuThomasBatch.h
// RELATIVE PATH: thomas-cuda/cuThomasBatch.h
////////////////////////////////////////////////////////////////////////////////

/**
 *
 *  @file cuThomasBatch.h
 *
 *  @brief cuThomasBatch kernel implementaion.
 *
 *  cuThomasBatch is a software package provided by
 *  Barcelona Supercomputing Center - Centro Nacional de Supercomputacion
 *
 *  @author Ivan Martinez-Perez ivan.martinez@bsc.es
 *  @author Pedro Valero-Lara   pedro.valero@bsc.es
 *
 **/

__global__ void cuThomasBatch(
            const double *L, const double *D, double *U, double *RHS,
            const int M,
            const int BATCHCOUNT);



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: main.cu
// RELATIVE PATH: thomas-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <iostream>
#include <cuda.h>
#include "ThomasMatrix.hpp"
#include "utils.hpp"
#include "cuThomasBatch.h"

// CPU kernel
void solve_seq(const double* l, const double* d,
               double* u, double* rhs,
               const int n, const int N) 
{
  int first,last;
  for (int j = 0; j < N; ++j)
  {
    first = j*n;
    last = first + n - 1;

    u[first] /= d[first];
    rhs[first] /= d[first];

    for (int i = first+1; i < last; i++) {
      u[i] /= d[i] - l[i]*u[i-1];
      rhs[i] = (rhs[i] - l[i]*rhs[i-1]) / (d[i] - l[i]*u[i-1]);
    }

    rhs[last] = (rhs[last] - l[last]*rhs[last-1]) / (d[last] - l[last]*u[last-1]);

    for (int i = last-1; i >= first; i--) {
      rhs[i] -= u[i]*rhs[i+1];
    }
  }
}

int main(int argc, char const *argv[])
{
  if(argc != 5) {
    std::cout << "Usage: %s [system size] [#systems] [thread block size] [repeat]" << std::endl;
    return -1;
  }

  const int M = std::stoi(argv[1]);
  const int N = std::stoi(argv[2]);
  const int BlockSize = std::stoi(argv[3]);  // GPU thread block size
  const int repeat = std::stoi(argv[4]);

  const size_t matrix_size = (size_t)M * N;
  const size_t matrix_size_bytes = matrix_size * sizeof(double);

  //Loading a synthetic tridiagonal matrix into our structure
  ThomasMatrix params = loadThomasMatrixSyn(M);

  double* u_seq = (double*) malloc(matrix_size_bytes);
  double* u_Thomas_host =  (double*) malloc(matrix_size_bytes);
  double* u_input = (double*) malloc(matrix_size_bytes);

  double* d_seq = (double*) malloc(matrix_size_bytes);
  double* d_Thomas_host =  (double*) malloc(matrix_size_bytes);
  double* d_input = (double*) malloc(matrix_size_bytes);

  double* l_seq = (double*) malloc(matrix_size_bytes);
  double* l_Thomas_host =  (double*) malloc(matrix_size_bytes);
  double* l_input = (double*) malloc(matrix_size_bytes);

  double* rhs_seq = (double*) malloc(matrix_size_bytes);
  double* rhs_Thomas_host = (double*) malloc(matrix_size_bytes);
  double* rhs_input = (double*) malloc(matrix_size_bytes);

  double* rhs_seq_output = (double*) malloc(matrix_size_bytes);
  double* rhs_seq_interleave = (double*) malloc(matrix_size_bytes);

  for (int i = 0; i < N; ++i)
  {
    for (int j = 0; j < M; ++j)
    {
      u_seq[(i * M) + j] = params.a[j];
      u_input[(i * M) + j] = params.a[j];

      d_seq[(i * M) + j] = params.d[j];
      d_input[(i * M) + j] = params.d[j];

      l_seq[(i * M) + j] = params.b[j];
      l_input[(i * M) + j] = params.b[j];

      rhs_seq[(i * M) + j] = params.rhs[j];
      rhs_input[(i * M) + j] = params.rhs[j];
    }
  }

  auto start = std::chrono::steady_clock::now();

  // Sequantial CPU Execution for correct error check
  for (int n = 0; n < repeat; n++) {
    solve_seq( l_seq, d_seq, u_seq, rhs_seq, M, N );
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average serial execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  for (size_t i = 0; i < matrix_size; ++i) {
    rhs_seq_output[i] = rhs_seq[i];
  }

  // initialize again because u_seq and rhs_seq are modified by solve_seq
  for (int i = 0; i < N; ++i)
  {
    for (int j = 0; j < M; ++j)
    {
      u_seq[(i * M) + j] = params.a[j];
      u_input[(i * M) + j] = params.a[j];

      d_seq[(i * M) + j] = params.d[j];
      d_input[(i * M) + j] = params.d[j];

      l_seq[(i * M) + j] = params.b[j];
      l_input[(i * M) + j] = params.b[j];

      rhs_seq[(i * M) + j] = params.rhs[j];
      rhs_input[(i * M) + j] = params.rhs[j];

    }
  }

  // transpose the inputs for sequential accesses on a GPU 
  for (int i = 0; i < M; ++i)
  {
    for (int j = 0; j < N; ++j)
    {
      u_Thomas_host[i*N+j] = u_input[j*M+i];
      l_Thomas_host[i*N+j] = l_input[j*M+i];
      d_Thomas_host[i*N+j] = d_input[j*M+i];
      rhs_Thomas_host[i*N+j] = rhs_input[j*M+i];
      rhs_seq_interleave[i*N+j] = rhs_seq_output[j*M+i];
    }
  }
 
  // Run GPU kernel

  double *u_device;
  double *d_device;
  double *l_device;
  double *rhs_device;

  cudaMalloc((void**)&u_device, matrix_size_bytes);
  cudaMalloc((void**)&l_device, matrix_size_bytes);
  cudaMalloc((void**)&d_device, matrix_size_bytes);
  cudaMalloc((void**)&rhs_device, matrix_size_bytes);

  cudaMemcpy(u_device, u_Thomas_host, matrix_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(l_device, l_Thomas_host, matrix_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_device, d_Thomas_host, matrix_size_bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(rhs_device, rhs_Thomas_host, matrix_size_bytes, cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  start = std::chrono::steady_clock::now();

  for (int n = 0; n < repeat; n++) {
    cuThomasBatch<<<(N/BlockSize)+1, BlockSize>>>(l_device, d_device, u_device, rhs_device, M, N);
  }

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (ms)\n", (time * 1e-6f) / repeat);

  cudaMemcpy(rhs_Thomas_host, rhs_device, matrix_size_bytes, cudaMemcpyDeviceToHost);
  cudaDeviceSynchronize();

  // verify
  calcError(rhs_seq_interleave, rhs_Thomas_host, matrix_size);

  free(u_seq);  
  free(u_Thomas_host);
  free(u_input);

  free(d_seq);  
  free(d_Thomas_host);
  free(d_input);

  free(l_seq);  
  free(l_Thomas_host);
  free(l_input);

  free(rhs_seq);  
  free(rhs_Thomas_host);
  free(rhs_input);

  free(rhs_seq_output);
  free(rhs_seq_interleave);

  cudaFree(l_device);
  cudaFree(d_device);
  cudaFree(u_device);
  cudaFree(rhs_device);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: utils.hpp
// RELATIVE PATH: thomas-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

/**
 *
 *   @file utils.hpp
 *
 *   @brief utils funtions
 *
 *   cuThomasBatch is a software package provided by
 *   Barcelona Supercomputing Center - Centro Nacional de Supercomputacion
 *
 *   @author Ivan Martinez-Perez ivan.martinez@bsc.es
 *   @author Pedro Valero-Lara   pedro.valero@bsc.es
 *
 **/

#if defined( _WIN32 ) || defined( _WIN64 )
#  include <time.h>
#  include <sys/timeb.h>
#  if defined(_MSC_VER) || defined(_MSC_EXTENSIONS)
#    define DELTA_EPOCH_IN_MICROSECS  11644473600000000Ui64
#  else
#    define DELTA_EPOCH_IN_MICROSECS  11644473600000000ULL
#  endif
#else
#  include <sys/time.h>
#  include <time.h>
#endif
#include <cmath>

/* ////////////////////////////////////////////////////////////////////////////
   -- Emulate gettimeofday on Windows.
 */
#if defined( _WIN32 ) || defined( _WIN64 )
#ifndef _TIMEZONE_DEFINED
#define _TIMEZONE_DEFINED

struct timezone
{
  int  tz_minuteswest; /* minutes W of Greenwich */
  int  tz_dsttime;     /* type of dst correction */
};
#endif

int gettimeofday(struct timeval* tv, struct timezone* tz)
{
  FILETIME         ft;
  unsigned __int64 tmpres = 0;
  static int       tzflag = 0;

  if (NULL != tv) {
    GetSystemTimeAsFileTime(&ft);
    tmpres |=  ft.dwHighDateTime;
    tmpres <<= 32;
    tmpres |=  ft.dwLowDateTime;

    /*converting file time to unix epoch*/
    tmpres /= 10;  /*convert into microseconds*/
    tmpres -= DELTA_EPOCH_IN_MICROSECS;

    tv->tv_sec  = (long)(tmpres / 1000000UL);
    tv->tv_usec = (long)(tmpres % 1000000UL);
  }
  if (NULL != tz) {
    if (!tzflag) {
      _tzset();
      tzflag = 1;
    }
    tz->tz_minuteswest = _timezone / 60;
    tz->tz_dsttime     = _daylight;
  }
  return 0;
}
#endif


/**
 *  Return time in seconds since arbitrary time in the past.
 *  Used for elapsed wall clock time computation.
 **/
double time_wtime( void )
{
  struct timeval t;
  gettimeofday( &t, NULL );
  return t.tv_sec + t.tv_usec*1e-6;
}

/**
 * Version callable from Fortran stores seconds in the parameter time.
 **/
void timef_wtime(double *time)
{
  *time = time_wtime();
}

template <typename T>
void calcError(T* src,T* dst, int size){
  double error=0;
  for (int i = 0; i < size; ++i)
  {
    if (error < std::fabs(std::fabs(src[i]) - std::fabs(dst[i])))
    {
      error = std::fabs(std::fabs(src[i]) - std::fabs(dst[i]));
    }
  }
  printf("Maximum error: %e\n",error);
}

template <typename T>
void calcError_print(T* src,T* dst, int size){

  double error=0;

  for (int i = 0; i < size; ++i)
  {
    printf("src: %e - dst: %e\n",src[i],dst[i]);

    if (error < std::fabs(std::fabs(src[i]) - std::fabs(dst[i])))
    {
      error = std::fabs(std::fabs(src[i]) - std::fabs(dst[i]));
    }
  }
  printf("Maximum error: %e\n",error);
}


