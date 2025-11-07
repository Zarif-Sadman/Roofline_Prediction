================================================================================
PROGRAM: slu-cuda
SOURCE FILES: 10
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/10: Timer.h
// RELATIVE PATH: include/Timer.h
////////////////////////////////////////////////////////////////////////////////

/* C++ interface for program benchmark timer management. */
#ifndef _TIMER_H_
#define _TIMER_H_

#include <stdlib.h>
#include <sys/time.h>
#include <sys/resource.h>

// extern "C" int gettimeofday(timeval *tp, void *tzp);
// extern "C" int getrusage(int who, struct rusage *rusag);

class Timer
{
	public:
	    int start();
	    int elapsedWallclockTime (double &);
	    int elapsedUserTime (double &);
	    int elapsedSystemTime (double &);
	    int elapsedTime (double &wc, double &us, double &system);

	private:
	    rusage old_us_time;
	    rusage new_us_time;
	    timeval old_wc_time;
	    timeval new_wc_time;
};


// int
// Timer::start()
// {
//     if (gettimeofday (&this->old_wc_time, 0) == -1
//         || getrusage (RUSAGE_SELF, &this->old_us_time) == -1)
//         return -1;
//     else
//         return 0;
// }

// int
// Timer::elapsedWallclockTime (double &wc)
// {
//     if (gettimeofday (&this->new_wc_time, 0) == -1)
//         return -1;
//     wc = (this->new_wc_time.tv_sec - this->old_wc_time.tv_sec) * 1000.0
//          + (this->new_wc_time.tv_usec - this->old_wc_time.tv_usec) / 1000.0;
//     return 0;
// }

// int
// Timer::elapsedUserTime (double &ut)
// {
//     if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
//         return -1;
//     ut = (this->new_us_time.ru_utime.tv_sec - this->old_us_time.ru_utime.tv_sec) * 1000.0
// 	        + ((this->new_us_time.ru_utime.tv_usec
//             - this->old_us_time.ru_utime.tv_usec) / 1000.0);
//     return 0;
// }

// int
// Timer::elapsedSystemTime (double &st)
// {
//     if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
//         return -1;
//     st = (this->new_us_time.ru_stime.tv_sec - this->old_us_time.ru_stime.tv_sec) * 1000.0
// 	        + ((this->new_us_time.ru_stime.tv_usec
//             - this->old_us_time.ru_stime.tv_usec) / 1000.0);
//     return 0;
// }

// int
// Timer::elapsedTime (double &wallclock, double &user_time, double &system_time)
// {
//     if (this->elapsedWallclockTime (wallclock) == -1)
//         return -1;
//     else
//     {
//         if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
// 	        return -1;
//         user_time = (this->new_us_time.ru_utime.tv_sec
// 		                - this->old_us_time.ru_utime.tv_sec) * 1000.0
// 				        + ((this->new_us_time.ru_utime.tv_usec
// 			            - this->old_us_time.ru_utime.tv_usec) / 1000.0);
//         system_time = (this->new_us_time.ru_stime.tv_sec
// 		                - this->old_us_time.ru_stime.tv_sec) * 1000.0
// 				        + ((this->new_us_time.ru_stime.tv_usec
// 			            - this->old_us_time.ru_stime.tv_usec) / 1000.0);
//         return 0;
//     }
// }
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/10: numeric.h
// RELATIVE PATH: include/numeric.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _NUMERIC_H_
#define _NUMERIC_H_
#include "symbolic.h"

using namespace std;
void LUonDevice(Symbolic_Matrix &, ostream &, ostream &, bool);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/10: preprocess.h
// RELATIVE PATH: include/preprocess.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __PREPROCESS__
#define __PREPROCESS__

#include "nics_config.h"
#include "nicslu.h"
#include "type.h"

#define IN__
#define OUT__

int preprocess( \
  IN__ char *matrixName, \
  IN__ SNicsLU *nicslu,\
  OUT__ double **ax, \
  OUT__ unsigned int **ai, \
  OUT__ unsigned int **ap);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/10: symbolic.h
// RELATIVE PATH: include/symbolic.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _SYMBOLIC_H_
#define _SYMBOLIC_H_
#include <vector>
#include <unordered_set>
#include <iostream>
#include "type.h"
#include "nicslu.h"

class Symbolic_Matrix
{
public:
    unsigned int n;
    unsigned int nnz;
    int num_lev;
    std::vector<unsigned> sym_c_ptr;
    std::vector<unsigned> sym_r_idx;
    std::vector<unsigned> csr_r_ptr;
    std::vector<unsigned> csr_c_idx;
    std::vector<unsigned> csr_diag_ptr;
    std::vector<REAL> val;
    std::vector<unsigned> l_col_ptr; //Indices of diagonal elements
    std::vector<int> level_idx;
    std::vector<int> level_ptr;

    void predictLU(unsigned*, unsigned*, double*);
    void csr();
    void leveling();
    void fill_in(unsigned*, unsigned*);
    std::vector<REAL> solve(SNicsLU*, const std::vector<REAL> &);

#ifdef VERIFY
    void PrintLevel();
    //ABFT
    std::vector<REAL> CCA;
    void ABFTCalculateCCA();
    void ABFTCheckResult();
#endif

    Symbolic_Matrix(unsigned n, std::ostream &out, std::ostream &err):
        n(n),
        num_lev(0),
        m_out(out),
        m_err(err) {};

    Symbolic_Matrix(std::ostream &out, std::ostream &err):
        m_out(out), m_err(err) {};

private:
    std::ostream &m_out;
    std::ostream &m_err;
};


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/10: type.h
// RELATIVE PATH: include/type.h
////////////////////////////////////////////////////////////////////////////////

#ifndef TYPE_H
#define TYPE_H
typedef float REAL;
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/10: Timer.cpp
// RELATIVE PATH: src/Timer.cpp
////////////////////////////////////////////////////////////////////////////////

#include "Timer.h"

int Timer::start()
{
  if (gettimeofday (&this->old_wc_time, 0) == -1
      || getrusage (RUSAGE_SELF, &this->old_us_time) == -1)
    return -1;
  else
    return 0;
}

int Timer::elapsedWallclockTime (double &wc)
{
  if (gettimeofday (&this->new_wc_time, 0) == -1)
    return -1;
  wc = (this->new_wc_time.tv_sec - this->old_wc_time.tv_sec) * 1000.0
    + (this->new_wc_time.tv_usec - this->old_wc_time.tv_usec) / 1000.0;
  return 0;
}

int Timer::elapsedUserTime (double &ut)
{
  if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
    return -1;
  ut = (this->new_us_time.ru_utime.tv_sec - this->old_us_time.ru_utime.tv_sec) * 1000.0
    + ((this->new_us_time.ru_utime.tv_usec
          - this->old_us_time.ru_utime.tv_usec) / 1000.0);
  return 0;
}

int Timer::elapsedSystemTime (double &st)
{
  if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
    return -1;
  st = (this->new_us_time.ru_stime.tv_sec - this->old_us_time.ru_stime.tv_sec) * 1000.0
    + ((this->new_us_time.ru_stime.tv_usec
          - this->old_us_time.ru_stime.tv_usec) / 1000.0);
  return 0;
}

int Timer::elapsedTime (double &wallclock, double &user_time, double &system_time)
{
  if (this->elapsedWallclockTime (wallclock) == -1)
    return -1;
  else
  {
    if (getrusage (RUSAGE_SELF, &this->new_us_time) == -1)
      return -1;
    user_time = (this->new_us_time.ru_utime.tv_sec
        - this->old_us_time.ru_utime.tv_sec) * 1000.0
      + ((this->new_us_time.ru_utime.tv_usec
            - this->old_us_time.ru_utime.tv_usec) / 1000.0);
    system_time = (this->new_us_time.ru_stime.tv_sec
        - this->old_us_time.ru_stime.tv_sec) * 1000.0
      + ((this->new_us_time.ru_stime.tv_usec
            - this->old_us_time.ru_stime.tv_usec) / 1000.0);
    return 0;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/10: main.cpp
// RELATIVE PATH: src/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <vector>
#include <set>
#include <iomanip>
#include <cstring>
#include <cmath>
#include <fstream>
#include "symbolic.h"
#include "numeric.h"
#include "Timer.h"
#include "preprocess.h"
#include "nicslu.h"

using namespace std;

void help_message()
{
  cout << endl;
  cout << "Sparse LU program V3.0" << endl;
  cout << "Usage: ./main -i inputfile" << endl;
  cout << "Additional usage: ./main -i inputfile -p" << endl;
  cout << "-p to enable perturbation" << endl;
}

int main(int argc, char** argv)
{
  Timer t;
  double utime;
  char *matrixName = NULL;
  bool PERTURB = false;

  double *ax = NULL;
  unsigned int *ai = NULL, *ap = NULL;

  if (argc < 3) {
    help_message();
    return -1;
  }

  for (int i = 1; i < argc;) {
    if (strcmp(argv[i], "-i") == 0) {
      if(i+1 > argc) {
        help_message();
        return -1;
      }
      matrixName = argv[i+1];
      i += 2;
    }
    else if (strcmp(argv[i], "-p") == 0) {
      PERTURB = true;
      i += 1;
    }        
    else {
      help_message();
      return -1;
    }
  }

  SNicsLU *nicslu = (SNicsLU *)malloc(sizeof(SNicsLU));

  int err = preprocess(matrixName, nicslu, &ax, &ai, &ap);
  if (err) exit(1);

  unsigned int n = nicslu->n;

  cout << "Matrix Row: " << n << endl;
  cout << "Original nonzero: " << nicslu->nnz << endl;

  t.start();
  Symbolic_Matrix A_sym(n, cout, cerr);
  A_sym.fill_in(ai, ap);
  t.elapsedUserTime(utime);
  cout << "Symbolic time: " << utime << " ms" << endl;

  t.start();
  A_sym.csr();
  t.elapsedUserTime(utime);
  cout << "CSR time: " << utime << " ms" << endl;

  t.start();
  A_sym.predictLU(ai, ap, ax);
  t.elapsedUserTime(utime);
  cout << "PredictLU time: " << utime << " ms" << endl;

  t.start();
  A_sym.leveling();
  t.elapsedUserTime(utime);
  cout << "Leveling time: " << utime << " ms" << endl;

#ifdef VERIFY
  A_sym.ABFTCalculateCCA();
#endif

  t.start();
  LUonDevice(A_sym, cout, cerr, PERTURB);
  t.elapsedUserTime(utime);
  cout << "LU device offload time: " << utime << " ms" << endl;

#ifdef VERIFY
  A_sym.ABFTCheckResult();
#endif

  //solve Ax=b
  vector<REAL> b(n, 1.);
  vector<REAL> x = A_sym.solve(nicslu, b);
  {
    ofstream x_f("x.dat");
    for (double xx: x)
      x_f << xx << '\n';
  }
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/10: numeric.cu
// RELATIVE PATH: src/numeric.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <cmath>
#include <cuda.h>
#include "symbolic.h"
#include "Timer.h"

using namespace std;

#define TMPMEMNUM  10353
#define  Nstreams  16

__global__ void RL(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    REAL* __restrict__ val_dev,
    const unsigned* __restrict__ l_col_ptr_dev,
    const unsigned* __restrict__ csr_r_ptr_dev,
    const unsigned* __restrict__ csr_c_idx_dev,
    const unsigned* __restrict__ csr_diag_ptr_dev,
    const int* __restrict__ level_idx_dev,
    REAL* __restrict__ tmpMem,
    const unsigned n,
    const int levelHead,
    const int inLevPos)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int wid = threadIdx.x / 32;

  const unsigned currentCol = level_idx_dev[levelHead+inLevPos+bid];
  const unsigned currentLColSize = sym_c_ptr_dev[currentCol + 1] - l_col_ptr_dev[currentCol] - 1;
  const unsigned currentLPos = l_col_ptr_dev[currentCol] + tid + 1;

  extern __shared__ REAL s[];

  //update current col

  int offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];

      val_dev[currentLPos + offset] /= val_dev[l_col_ptr_dev[currentCol]];
      tmpMem[bid*n + ridx]= val_dev[currentLPos + offset];
    }
    offset += blockDim.x;
  }
  __syncthreads();

  //broadcast to submatrix
  const unsigned subColPos = csr_diag_ptr_dev[currentCol] + wid + 1;
  const unsigned subMatSize = csr_r_ptr_dev[currentCol + 1] - csr_diag_ptr_dev[currentCol] - 1;
  unsigned subCol;
  const int tidInWarp = threadIdx.x % 32;
  unsigned subColElem = 0;

  int woffset = 0;
  while (subMatSize > woffset)
  {
    if (wid + woffset < subMatSize)
    {
      offset = 0;
      subCol = csr_c_idx_dev[subColPos + woffset];
      while(offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
      {
        if (tidInWarp + offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
        {

          subColElem = sym_c_ptr_dev[subCol] + tidInWarp + offset;
          unsigned ridx = sym_r_idx_dev[subColElem];

          if (ridx == currentCol)
          {
            s[wid] = val_dev[subColElem];
          }
          //Threads in a warp are always synchronized
          //__syncthreads();
          if (ridx > currentCol)
          {
            //elem in currentCol same row with subColElem might be 0, so
            //clearing tmpMem is necessary
            atomicAdd(&val_dev[subColElem], -tmpMem[ridx+n*bid]*s[wid]);
          }
        }
        offset += 32;
      }
    }
    woffset += blockDim.x/32;
  }

  __syncthreads();
  //Clear tmpMem
  offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];
      tmpMem[bid*n + ridx]= 0;
    }
    offset += blockDim.x;
  }
}

__global__ void RL_perturb(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    REAL* __restrict__ val_dev,
    const unsigned* __restrict__ l_col_ptr_dev,
    const unsigned* __restrict__ csr_r_ptr_dev,
    const unsigned* __restrict__ csr_c_idx_dev,
    const unsigned* __restrict__ csr_diag_ptr_dev,
    const int* __restrict__ level_idx_dev,
    REAL* __restrict__ tmpMem,
    const unsigned n,
    const int levelHead,
    const int inLevPos,
    const float pert)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  const int wid = threadIdx.x / 32;

  const unsigned currentCol = level_idx_dev[levelHead+inLevPos+bid];
  const unsigned currentLColSize = sym_c_ptr_dev[currentCol + 1] - l_col_ptr_dev[currentCol] - 1;
  const unsigned currentLPos = l_col_ptr_dev[currentCol] + tid + 1;

  extern __shared__ REAL s[];

  //update current col

  int offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];

      if (abs(val_dev[l_col_ptr_dev[currentCol]]) < pert)
        val_dev[l_col_ptr_dev[currentCol]] = pert;

      val_dev[currentLPos + offset] /= val_dev[l_col_ptr_dev[currentCol]];
      tmpMem[bid*n + ridx]= val_dev[currentLPos + offset];
    }
    offset += blockDim.x;
  }
  __syncthreads();

  //broadcast to submatrix
  const unsigned subColPos = csr_diag_ptr_dev[currentCol] + wid + 1;
  const unsigned subMatSize = csr_r_ptr_dev[currentCol + 1] - csr_diag_ptr_dev[currentCol] - 1;
  unsigned subCol;
  const int tidInWarp = threadIdx.x % 32;
  unsigned subColElem = 0;

  int woffset = 0;
  while (subMatSize > woffset)
  {
    if (wid + woffset < subMatSize)
    {
      offset = 0;
      subCol = csr_c_idx_dev[subColPos + woffset];
      while(offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
      {
        if (tidInWarp + offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
        {

          subColElem = sym_c_ptr_dev[subCol] + tidInWarp + offset;
          unsigned ridx = sym_r_idx_dev[subColElem];

          if (ridx == currentCol)
          {
            s[wid] = val_dev[subColElem];
          }
          //Threads in a warp are always synchronized
          //__syncthreads();
          if (ridx > currentCol)
          {
            //elem in currentCol same row with subColElem might be 0, so
            //clearing tmpMem is necessary
            atomicAdd(&val_dev[subColElem], -tmpMem[ridx+n*bid]*s[wid]);
          }
        }
        offset += 32;
      }
    }
    woffset += blockDim.x/32;
  }

  __syncthreads();
  //Clear tmpMem
  offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];
      tmpMem[bid*n + ridx]= 0;
    }
    offset += blockDim.x;
  }
}

__global__ void RL_onecol_factorizeCurrentCol(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    REAL* __restrict__ val_dev,
    const unsigned* __restrict__ l_col_ptr_dev,
    const unsigned currentCol,
    REAL* __restrict__ tmpMem,
    const int stream,
    const unsigned n)
{
  const int tid = threadIdx.x;

  const unsigned currentLColSize = sym_c_ptr_dev[currentCol + 1] - l_col_ptr_dev[currentCol] - 1;
  const unsigned currentLPos = l_col_ptr_dev[currentCol] + tid + 1;

  //update current col

  int offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];

      val_dev[currentLPos + offset] /= val_dev[l_col_ptr_dev[currentCol]];
      tmpMem[stream * n + ridx]= val_dev[currentLPos + offset];
    }
    offset += blockDim.x;
  }
}

__global__ void RL_onecol_factorizeCurrentCol_perturb(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    REAL* __restrict__ val_dev,
    const unsigned* __restrict__ l_col_ptr_dev,
    const unsigned currentCol,
    REAL* __restrict__ tmpMem,
    const int stream,
    const unsigned n,
    const float pert)
{
  const int tid = threadIdx.x;

  const unsigned currentLColSize = sym_c_ptr_dev[currentCol + 1] - l_col_ptr_dev[currentCol] - 1;
  const unsigned currentLPos = l_col_ptr_dev[currentCol] + tid + 1;

  //update current col

  int offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];

      if (abs(val_dev[l_col_ptr_dev[currentCol]]) < pert)
        val_dev[l_col_ptr_dev[currentCol]] = pert;

      val_dev[currentLPos + offset] /= val_dev[l_col_ptr_dev[currentCol]];
      tmpMem[stream * n + ridx]= val_dev[currentLPos + offset];
    }
    offset += blockDim.x;
  }
}

__global__ void RL_onecol_updateSubmat(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    REAL* __restrict__ val_dev,
    const unsigned* __restrict__ csr_c_idx_dev,
    const unsigned* __restrict__ csr_diag_ptr_dev,
    const unsigned currentCol,
    REAL* __restrict__ tmpMem,
    const int stream,
    const unsigned n)
{
  const int tid = threadIdx.x;
  const int bid = blockIdx.x;
  __shared__ REAL s;

  //broadcast to submatrix
  const unsigned subColPos = csr_diag_ptr_dev[currentCol] + bid + 1;
  unsigned subCol;
  unsigned subColElem = 0;

  int offset = 0;
  subCol = csr_c_idx_dev[subColPos];
  while(offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
  {
    if (tid + offset < sym_c_ptr_dev[subCol + 1] - sym_c_ptr_dev[subCol])
    {
      subColElem = sym_c_ptr_dev[subCol] + tid + offset;
      unsigned ridx = sym_r_idx_dev[subColElem];

      if (ridx == currentCol)
      {
        s = val_dev[subColElem];
      }
      __syncthreads();
      if (ridx > currentCol)
      {
        atomicAdd(&val_dev[subColElem], -tmpMem[stream * n + ridx] * s);
      }
    }
    offset += blockDim.x;
  }
}

__global__ void RL_onecol_cleartmpMem(
    const unsigned* __restrict__ sym_c_ptr_dev,
    const unsigned* __restrict__ sym_r_idx_dev,
    const unsigned* __restrict__ l_col_ptr_dev,
    const unsigned currentCol,
    REAL* __restrict__ tmpMem,
    const int stream,
    const unsigned n)
{
  const int tid = threadIdx.x;

  const unsigned currentLColSize = sym_c_ptr_dev[currentCol + 1] - l_col_ptr_dev[currentCol] - 1;
  const unsigned currentLPos = l_col_ptr_dev[currentCol] + tid + 1;

  unsigned offset = 0;
  while (currentLColSize > offset)
  {
    if (tid + offset < currentLColSize)
    {
      unsigned ridx = sym_r_idx_dev[currentLPos + offset];
      tmpMem[stream * n + ridx]= 0;
    }
    offset += blockDim.x;
  }
}

void LUonDevice(Symbolic_Matrix &A_sym, ostream &out, ostream &err, bool PERTURB)
{
  unsigned n = A_sym.n;
  unsigned nnz = A_sym.nnz;
  unsigned num_lev = A_sym.num_lev;
  unsigned *sym_c_ptr_dev, *sym_r_idx_dev, *l_col_ptr_dev;
  REAL *val_dev, *tmpMem;
  unsigned *csr_r_ptr_dev, *csr_c_idx_dev, *csr_diag_ptr_dev;
  int *level_idx_dev;

  cudaMalloc((void**)&sym_c_ptr_dev, (n + 1) * sizeof(unsigned));
  cudaMalloc((void**)&sym_r_idx_dev, nnz * sizeof(unsigned));
  cudaMalloc((void**)&val_dev, nnz * sizeof(REAL));
  cudaMalloc((void**)&l_col_ptr_dev, n * sizeof(unsigned));
  cudaMalloc((void**)&csr_r_ptr_dev, (n + 1) * sizeof(unsigned));
  cudaMalloc((void**)&csr_c_idx_dev, nnz * sizeof(unsigned));
  cudaMalloc((void**)&csr_diag_ptr_dev, n * sizeof(unsigned));
  cudaMalloc((void**)&level_idx_dev, n * sizeof(int));

  cudaMemcpy(sym_c_ptr_dev, &(A_sym.sym_c_ptr[0]), (n + 1) * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(sym_r_idx_dev, &(A_sym.sym_r_idx[0]), nnz * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(val_dev, &(A_sym.val[0]), nnz * sizeof(REAL), cudaMemcpyHostToDevice);
  cudaMemcpy(l_col_ptr_dev, &(A_sym.l_col_ptr[0]), n * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(csr_r_ptr_dev, &(A_sym.csr_r_ptr[0]), (n + 1) * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(csr_c_idx_dev, &(A_sym.csr_c_idx[0]), nnz * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(csr_diag_ptr_dev, &(A_sym.csr_diag_ptr[0]), n * sizeof(unsigned), cudaMemcpyHostToDevice);
  cudaMemcpy(level_idx_dev, &(A_sym.level_idx[0]), n * sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&tmpMem, TMPMEMNUM*n*sizeof(REAL));
  cudaMemset(tmpMem, 0, TMPMEMNUM*n*sizeof(REAL));

  // calculate 1-norm of A and perturbation value for perturbation
  float pert = 0;
  if (PERTURB)
  {
    float norm_A = 0;
    for (unsigned i = 0; i < n; ++i)
    {
      float tmp = 0;
      for (unsigned j = A_sym.sym_c_ptr[i]; j < A_sym.sym_c_ptr[i+1]; ++j)
        tmp += abs(A_sym.val[j]);
      if (norm_A < tmp)
        norm_A = tmp;
    }
    pert = 3.45e-4 * norm_A;
    out << "Gaussian elimination with static pivoting (GESP)..." << endl;
    out << "1-Norm of A matrix is " << norm_A << ", Perturbation value is " << pert << endl;
  }

  cudaDeviceSynchronize();

  Timer t;
  double utime;
  t.start();
  for (unsigned i = 0; i < num_lev; ++i)
  {
    int lev_size = A_sym.level_ptr[i + 1] - A_sym.level_ptr[i];

    if (lev_size > 896) { //3584 / 4
      unsigned WarpsPerBlock = 2;
      dim3 dimBlock(WarpsPerBlock * 32, 1);
      size_t MemSize = WarpsPerBlock * sizeof(REAL);

      unsigned j = 0;
      while(lev_size > 0) {
        unsigned restCol = lev_size > TMPMEMNUM ? TMPMEMNUM : lev_size;
        dim3 dimGrid(restCol, 1);
        if (!PERTURB)
          RL<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM);
        else
          RL_perturb<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM,
              pert);
        j++;
        lev_size -= TMPMEMNUM;
      }
    }
    else if (lev_size > 448) {
      unsigned WarpsPerBlock = 4;
      dim3 dimBlock(WarpsPerBlock * 32, 1);
      size_t MemSize = WarpsPerBlock * sizeof(REAL);

      unsigned j = 0;
      while(lev_size > 0) {
        unsigned restCol = lev_size > TMPMEMNUM ? TMPMEMNUM : lev_size;
        dim3 dimGrid(restCol, 1);
        if (!PERTURB)
          RL<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM);
        else
          RL_perturb<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM,
              pert);
        j++;
        lev_size -= TMPMEMNUM;
      }
    }
    else if (lev_size > Nstreams) {
      dim3 dimBlock(256, 1);
      size_t MemSize = 32 * sizeof(REAL);
      unsigned j = 0;
      while(lev_size > 0) {
        unsigned restCol = lev_size > TMPMEMNUM ? TMPMEMNUM : lev_size;
        dim3 dimGrid(restCol, 1);
        if (!PERTURB)
          RL<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM);
        else
          RL_perturb<<<dimGrid, dimBlock, MemSize>>>(sym_c_ptr_dev,
              sym_r_idx_dev,
              val_dev,
              l_col_ptr_dev,
              csr_r_ptr_dev,
              csr_c_idx_dev,
              csr_diag_ptr_dev,
              level_idx_dev,
              tmpMem,
              n,
              A_sym.level_ptr[i],
              j*TMPMEMNUM,
              pert);
        j++;
        lev_size -= TMPMEMNUM;
      }
    }
    else { // "Big" levels
      for (int offset = 0; offset < lev_size; offset += Nstreams) {
        for (int j = 0; j < Nstreams; j++) {
          if (j + offset < lev_size) {
            const unsigned currentCol = A_sym.level_idx[A_sym.level_ptr[i] + j + offset];
            const unsigned subMatSize = A_sym.csr_r_ptr[currentCol + 1]
              - A_sym.csr_diag_ptr[currentCol] - 1;

            if (!PERTURB)
              RL_onecol_factorizeCurrentCol<<<1, 256>>>(sym_c_ptr_dev,
                  sym_r_idx_dev,
                  val_dev,
                  l_col_ptr_dev,
                  currentCol,
                  tmpMem,
                  j,
                  n);
            else
              RL_onecol_factorizeCurrentCol_perturb<<<1, 256>>>(sym_c_ptr_dev,
                  sym_r_idx_dev,
                  val_dev,
                  l_col_ptr_dev,
                  currentCol,
                  tmpMem,
                  j,
                  n,
                  pert);
            if (subMatSize > 0)
              RL_onecol_updateSubmat<<<subMatSize, 256>>>(sym_c_ptr_dev,
                  sym_r_idx_dev,
                  val_dev,
                  csr_c_idx_dev,
                  csr_diag_ptr_dev,
                  currentCol,
                  tmpMem,
                  j,
                  n);
            RL_onecol_cleartmpMem<<<1, 256>>>(sym_c_ptr_dev,
                sym_r_idx_dev,
                l_col_ptr_dev,
                currentCol,
                tmpMem,
                j,
                n);
          }
        }
      }
    }
  }
  cudaDeviceSynchronize();
  t.elapsedUserTime(utime);
  out << "Total LU kernel execution time: " << utime << " ms" << std::endl;

  //copy LU val back to main mem
  cudaMemcpy(&(A_sym.val[0]), val_dev, nnz * sizeof(REAL), cudaMemcpyDeviceToHost);

#ifdef VERIFY
  //check NaN elements
  unsigned err_find = 0;
  for(unsigned i = 0; i < nnz; i++)
    if(isnan(A_sym.val[i]) || isinf(A_sym.val[i])) 
      err_find++;

  if (err_find != 0)
    err << "LU data check: NaN found!!" << std::endl;
#endif

  cudaFree(sym_c_ptr_dev);
  cudaFree(sym_r_idx_dev);
  cudaFree(val_dev);
  cudaFree(l_col_ptr_dev);
  cudaFree(csr_c_idx_dev);
  cudaFree(csr_r_ptr_dev);
  cudaFree(csr_diag_ptr_dev);
  cudaFree(level_idx_dev);
  cudaFree(tmpMem);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/10: preprocess.cpp
// RELATIVE PATH: src/preprocess.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "math.h"
#include "nicslu.h"
#include "nicslu_util.h"

int my_DumpA(SNicsLU *nicslu, double **ax, unsigned int **ai, unsigned int **ap)
{
    uint__t n, nnz;
    double *ax0;
    unsigned int *ai0, *ap0;
    uint__t *rowperm, *pinv, *piv, oldrow, start, end;
    uint__t i, j, p;

    if (NULL == nicslu || NULL == ax || NULL == ai || NULL == ap)
    {
        return -1;
    }

    if (*ax != NULL)
    {
        free(*ax);
        *ax = NULL;
    }
    if (*ai != NULL)
    {
        free(*ai);
        *ai = NULL;
    }
    if (*ap != NULL)
    {
        free(*ap);
        *ap = NULL;
    }

    n = nicslu->n;
    nnz = nicslu->nnz;
    ax0 = nicslu->ax;
    ai0 = nicslu->ai;
    ap0 = nicslu->ap;
    rowperm = nicslu->row_perm;/*row_perm[i]=j-->row i in the permuted matrix is row j in the original matrix*/
    pinv = (uint__t *)nicslu->pivot_inv;/*pivot_inv[i]=j-->column i is the jth pivot column*/
    piv = (uint__t *)nicslu->pivot;

    //generate pivot and pivot_inv for function NicsLU_DumpA
    for (i = 0; i < n; ++i)
    {
        pinv[i] = i;
        piv[i] = i;
    }

    *ax = (double *)malloc(sizeof(double)*nnz);
    *ai = (unsigned int *)malloc(sizeof(unsigned int)*nnz);
    *ap = (unsigned int *)malloc(sizeof(unsigned int)*(n+1));
    // *ax = (real__t *)malloc(sizeof(real__t)*nnz);
    // *ai = (uint__t *)malloc(sizeof(uint__t)*nnz);
    // *ap = (uint__t *)malloc(sizeof(uint__t)*(n+1));

    if (NULL == *ax || NULL == *ai || NULL == *ap)
    {
        goto FAIL;
    }
    (*ap)[0] = 0;

    p = 0;
    for (i=0; i<n; ++i)
    {
        oldrow = rowperm[i];
        start = ap0[oldrow];
        end = ap0[oldrow+1];
        (*ap)[i+1] = (*ap)[i] + end - start;

        for (j=start; j<end; ++j)
        {
            (*ax)[p] = ax0[j];
            (*ai)[p++] = pinv[ai0[j]];
        }
    }

    return 0;

FAIL:
    if (*ax != NULL)
    {
        free(*ax);
        *ax = NULL;
    }
    if (*ai != NULL)
    {
        free(*ai);
        *ai = NULL;
    }
    if (*ap != NULL)
    {
        free(*ap);
        *ap = NULL;
    }
    return -2;
}

int preprocess(char *matrixName, SNicsLU *nicslu, double **ax, unsigned int **ai, unsigned int **ap)
{
    int ret;
    uint__t *n, *nnz;

    // nicslu = (SNicsLU *)malloc(sizeof(SNicsLU));
    NicsLU_Initialize(nicslu);

    n = (uint__t *)malloc(sizeof(uint__t));
    nnz = (uint__t *)malloc(sizeof(uint__t));

    printf("Reading matrix...\n");

    ret = NicsLU_ReadTripletColumnToSparse(matrixName, n, nnz, ax, ai, ap);
    if (ret == NICSLU_MATRIX_INVALID)
    {    
        printf("Read invalid matrix\n");
        goto EXIT;
    }
    else if (ret == NICSLU_FILE_CANNOT_OPEN) 
    {    
        printf("File cannot open\n");
        goto EXIT;
    }
    else if (ret != NICS_OK) 
    {    
        printf("Open file error\n");
        goto EXIT;
    }

    NicsLU_CreateMatrix(nicslu, *n, *nnz, *ax, *ai, *ap);
    nicslu->cfgi[0] = 1;
    nicslu->cfgf[1] = 0;

    printf("Preprocessing matrix...\n");

    NicsLU_Analyze(nicslu);
    printf("Preprocessing time: %f ms\n", nicslu->stat[0] * 1000);

    my_DumpA(nicslu, ax, ai, ap);
    return 0;
EXIT:
    NicsLU_Destroy(nicslu);
    free(*ax);
    free(*ai);
    free(*ap);
    free(nicslu);
    return -1;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/10: symbolic.cpp
// RELATIVE PATH: src/symbolic.cpp
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <vector>
#include <algorithm>
#include <iterator>
#include <cmath>
#include "Timer.h"
#include "symbolic.h"

using namespace std;

void Symbolic_Matrix :: fill_in(unsigned *ai, unsigned *ap)
{
  sym_c_ptr.push_back(0);
  vector<unsigned> :: iterator it;

  for (unsigned i = 0; i < n; ++i)
  {
    vector<unsigned> tmpcol1;
    vector<unsigned> tmpcol2(ai + ap[i], ai + ap[i+1]);
    sort(tmpcol2.begin(), tmpcol2.end());

    for (unsigned j = 0; j < tmpcol2.size(); ++j)
    {
      unsigned nz_idx = tmpcol2[j];
      if (nz_idx < i)
      {
        auto colhead = sym_r_idx.begin() + l_col_ptr[nz_idx];
        auto colend = sym_r_idx.begin() + sym_c_ptr[nz_idx+1];
        tmpcol1.resize(distance(colhead, colend) + tmpcol2.size());
        it = set_union(colhead, colend, tmpcol2.begin(), tmpcol2.end(), tmpcol1.begin());
        tmpcol1.resize(it - tmpcol1.begin());
        tmpcol2.clear();
        swap(tmpcol1, tmpcol2);
      }
      else
        break;
    }

    for (unsigned j = 0; j < tmpcol2.size(); ++j)
    {
      if (tmpcol2[j] == i)
      {
        l_col_ptr.push_back(j + sym_c_ptr.back());
      }
    }
    sym_c_ptr.push_back(tmpcol2.size() + sym_c_ptr.back());
    sym_r_idx.insert(sym_r_idx.end(), tmpcol2.begin(), tmpcol2.end());
  }

  nnz = sym_c_ptr.back();

  m_out << "Symbolic nonzero: " << nnz << endl;
}

void Symbolic_Matrix :: csr()
{
  csr_r_ptr.push_back(0);
  vector<vector<unsigned> > buffer(n, vector<unsigned>());

  for (unsigned i = 0; i < n; ++i)
  {
    for (unsigned j = sym_c_ptr[i]; j < sym_c_ptr[i+1]; ++j)
    {
      unsigned row_idx = sym_r_idx[j];
      buffer[row_idx].push_back(i);
    }
  }

  for (unsigned i = 0; i < n; ++i)
  {
    for (unsigned j = 0; j < buffer[i].size(); ++j)
    {
      csr_c_idx.push_back(buffer[i][j]);
      if(buffer[i][j] == i)
        csr_diag_ptr.push_back(csr_c_idx.size()-1);
    }
    csr_r_ptr.push_back(csr_r_ptr.back() + buffer[i].size());
  }
}

//Construct val vector (including filled in zeros) of symbolic_matrix
void Symbolic_Matrix :: predictLU (unsigned *ai, unsigned *ap, double *ax)
{
  val.reserve(nnz);
  for (unsigned i = 0; i < n; ++i)
  {
    unsigned *start = ai + ap[i];
    unsigned *end = ai + ap[i+1];
    for (unsigned j = sym_c_ptr[i]; j < sym_c_ptr[i+1]; ++j)
    {
      unsigned *idx = find(start, end, sym_r_idx[j]);
      if (idx != end)
      {
        double* x_idx = ax + distance(ai, idx);
        val.push_back((REAL)*x_idx);
      }
      else
      {
        val.push_back(0);
      }
    }
  }
}


void Symbolic_Matrix :: leveling()
{
  vector<int> inlevel, level_size(n, 0);
  inlevel.reserve(n);

  for (unsigned i = 0; i < n; ++i)
  {
    int max_lv = -1, lv;
    //search dependent columns on the left
    for (unsigned j = sym_c_ptr[i]; j < l_col_ptr[i]; ++j) {
      unsigned nz_idx = sym_r_idx[j]; //Nonzero row in col i, U part

      //L part of col nz_idx exists , U-dependency found
      if (l_col_ptr[nz_idx] + 1 != sym_c_ptr[nz_idx+1]) {
        lv = inlevel[nz_idx];
        if (lv > max_lv)
          max_lv = lv;
      }
    }
    for (unsigned j = csr_r_ptr[i]; j < csr_diag_ptr[i]; ++j) {
      unsigned nz_idx = csr_c_idx[j];
      lv = inlevel[nz_idx];
      if (lv > max_lv)
        max_lv = lv;
    }        
    lv = max_lv + 1;
    inlevel.push_back(lv);
    ++level_size[lv];
    if (lv > num_lev)
      num_lev = lv;
  }

  ++num_lev;

  level_ptr.reserve(num_lev);
  level_ptr.push_back(0);
  for (int i = 0; i < num_lev; ++i)
    level_ptr.push_back(level_ptr[i] + level_size[i]);

  level_idx.resize(n);
  vector<int> tlen(level_ptr);
  for (unsigned i = 0; i < n; ++i)
    level_idx[tlen[inlevel[i]]++] = i;

  m_out << "Number of levels: " << num_lev << endl;
}

#ifdef VERIFY
void Symbolic_Matrix::PrintLevel()
{
  for (int i = 0; i < num_lev; ++i) {
    for (int j = level_ptr[i]; j < level_ptr[i + 1]; ++j)
      m_out << level_idx[j] << ' ';
    m_out << '\n';
  }
}

void Symbolic_Matrix::ABFTCalculateCCA()
{
  CCA.assign(n, 0.0);
  for (unsigned i = 0; i < n; ++i) {
    for (unsigned j = sym_c_ptr[i]; j < sym_c_ptr[i + 1]; ++j)
      CCA[i] += val[j];
  }
}

void Symbolic_Matrix::ABFTCheckResult()
{
  vector<REAL> CCL(n, 1.0);
  for(unsigned i = 0; i < n; i++)
    for(unsigned j = l_col_ptr[i] + 1; j < sym_c_ptr[i + 1]; j++)
      CCL[i] += val[j];

  vector<REAL> CCA_ABFT(n, 0.0);
  for(unsigned i = 0; i < n; i++)
  {
    CCA_ABFT[i] = 0;
    for(unsigned j = sym_c_ptr[i]; j <= l_col_ptr[i]; j++)
      CCA_ABFT[i] += CCL[sym_r_idx[j]] * val[j];
  }

  //Compare CCA and CCA_ABFT
  for(unsigned i = 0; i < n; ++i) {
    if (fabs(CCA_ABFT[i] - CCA[i]) > 1e-3) {
      m_err << "Column " << i << ": CCA = " << CCA[i] <<
        ", CCA_ABFT[i] = " << CCA_ABFT[i] << endl;
      m_err << "More to come..." << endl;
      return;
    }
  }
  m_out << "Results passed ABFT check." << endl;
}
#endif

vector<REAL> Symbolic_Matrix::solve(SNicsLU *nicslu, const vector<REAL> &rhs)
{
  vector<REAL> b(n);
  vector<REAL> x(n);
  unsigned mc64_scale = nicslu->cfgi[1];

  unsigned *rp = nicslu->col_perm;
  unsigned *cp = nicslu->row_perm_inv;
  int *piv = nicslu->pivot;
  double *rows = nicslu->col_scale_perm;
  double *cols = nicslu->row_scale;

  //apply row permutation and row scaling to rhs
  if (mc64_scale)
    for (unsigned j = 0; j < n; ++j) {
      unsigned p = piv[j];
      b[j] = rhs[rp[piv[j]]] * rows[p];
    }
  else
    for (unsigned j = 0; j < n; ++j)
      b[j] = rhs[rp[piv[j]]];

  //left-multiply inv(L)
  for (unsigned j = 0; j < n; ++j) {
    for (unsigned p = l_col_ptr[j] + 1; p < sym_c_ptr[j + 1]; ++p)
      b[sym_r_idx[p]] -= val[p] * b[j];
  }

  //left-multiply inv(U)
  for (int jj = n - 1; jj >= 0; --jj) {
    unsigned diag = l_col_ptr[jj];
    b[jj] /= val[diag];

    for (unsigned p = sym_c_ptr[jj]; p < l_col_ptr[jj]; ++p) {
      b[sym_r_idx[p]] -= val[p] * b[jj];
    }
  }

  //apply col permutation and scaling
  if (mc64_scale)
    for (unsigned j = 0; j < n; ++j)
      x[j] = b[cp[j]] * cols[j];
  else
    for (unsigned j = 0; j < n; ++j)
      x[j] = b[cp[j]];


  return x;
}


