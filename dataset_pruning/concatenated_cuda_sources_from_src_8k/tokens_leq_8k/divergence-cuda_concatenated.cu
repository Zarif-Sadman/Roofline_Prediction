================================================================================
PROGRAM: divergence-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: divergence.cu
// RELATIVE PATH: divergence-cuda/divergence.cu
////////////////////////////////////////////////////////////////////////////////


#include <iostream>
#include <fstream>
#include <sys/time.h>

#include "timer/timer.hpp"
#include "divergence.hpp"

template <int np, typename real>
void readVelocity(real v[np][np][2], std::istream *input) {
  for(int i = 0; i < 2; i++) {
    for(int j = 0; j < np; j++) {
      for(int k = 0; k < np; k++) {
        (*input) >> v[k][j][i];
      }
    }
  }
}

template <int np, typename real>
void readElement(element<np, real> &elem,
                 std::istream *input) {
  for(int i = 0; i < np; i++) {
    for(int j = 0; j < np; j++) {
      (*input) >> elem.metdet[i][j];
      elem.rmetdet[i][j] = 1 / elem.metdet[i][j];
    }
  }
  for(int i = 0; i < 2; i++) {
    for(int j = 0; j < 2; j++) {
      for(int k = 0; k < np; k++) {
        for(int l = 0; l < np; l++) {
          (*input) >> elem.Dinv[l][k][i][j];
        }
      }
    }
  }
}

template <int np, typename real>
void readDerivative(derivative<np, real> &deriv,
                    std::istream *input) {
  for(int i = 0; i < np; i++) {
    for(int j = 0; j < np; j++) {
      (*input) >> deriv.Dvv[j][i];
    }
  }
}

template <int np, typename real>
void readDivergence(real divergence[np][np],
                    std::istream *input) {
  for(int i = 0; i < np; i++) {
    for(int j = 0; j < np; j++) {
      (*input) >> divergence[i][j];
    }
  }
}

constexpr const int DIMS = 2;

template <int np, typename real>
void compareDivergences(const real v[np][np][DIMS],
                        const element<np, real> &elem,
                        const derivative<np, real> &deriv,
                        const real divergence_e[np][np],
                        const int numtests) {
  Timer::Timer time_c;
  /* Initial run to prevent cache timing from affecting us
   */
  std::cout << "Divergence on the CPU\n";
  real divergence_c[np][np];
  for(int i = 0; i < numtests; i++) {
    divergence_sphere_cpu<np, real>(v, deriv, elem, divergence_c);
  }

  time_c.startTimer();
  for(int i = 0; i < numtests; i++) {
    divergence_sphere_cpu<np, real>(v, deriv, elem, divergence_c);
  }
  time_c.stopTimer();

  std::cout << "Divergence on the GPU\n";
  Timer::Timer time_f;
  real divergence_f[np][np];
  for(int i = 0; i < numtests; i++) {
    divergence_sphere_gpu(v, deriv, elem, divergence_f);
  }
  time_f.startTimer();
  for(int i = 0; i < numtests; i++) {
    divergence_sphere_gpu(v, deriv, elem, divergence_f);
  }
  time_f.stopTimer();
  std::cout << "Divergence Errors\n";
  std::cout << "CPU             GPU\n";
  for(int i = 0; i < np; i++) {
    for(int j = 0; j < np; j++) {
      std::cout << divergence_c[i][j] - divergence_e[i][j]
                << "    "
                << divergence_f[i][j] - divergence_e[i][j]
                << "\n";
    }
    std::cout << "\n";
  }

  std::cout << "CPU Time:\n" << time_c
            << "\n\nGPU Time:\n" << time_f << "\n";
}

int main(int argc, char **argv) {
  constexpr const int NP = 4;
  real v[NP][NP][DIMS];
  element<NP, real> elem;
  derivative<NP, real> deriv;
  real divergence_e[NP][NP];
  {
    std::istream *input;
    if(argc > 1) {
      input = new std::ifstream(argv[1]);
    } else {
      input = &std::cin;
    }
    readVelocity(v, input);
    readElement(elem, input);
    readDerivative(deriv, input);
    readDivergence(divergence_e, input);
    if(argc > 1) {
      delete input;
    }
  }

  constexpr const int defNumTests = 1e5;
  const int numtests = (argc > 2) ? std::stoi(argv[2]) : defNumTests;
  compareDivergences(v, elem, deriv, divergence_e, numtests);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: divergence.hpp
// RELATIVE PATH: divergence-cuda/divergence.hpp
////////////////////////////////////////////////////////////////////////////////


#ifndef _DIVERGENCE_HPP_
#define _DIVERGENCE_HPP_

#if defined(__INTEL_COMPILER)
#define NOVECDEP _Pragma("ivdep")
#define ALWAYSVECTORIZE _Pragma("vector always")
#define ALIGN(vardec) __declspec(align) vardec
#define ALIGNTO(vardec, boundary) \
  __declspec(align(boundary)) vardec
#elif defined(__GNUG__)
#if(__GNUG__ == 4 && __GNUC_MINOR__ >= 9) || __GNUG__ > 4
#define NOVECDEP _Pragma("GCC ivdep")
#define ALWAYSVECTORIZE _Pragma("GCC vector always")
#else
#pragma message( \
    "G++ <4.9 Does not support vectorization pragmas")
#define NOVECDEP
#define ALWAYSVECTORIZE
#endif

#define ALIGN(vardec) __attribute__((aligned)) vardec
#define ALIGNTO(vardec, boundary) \
  __attribute__((aligned(boundary))) vardec
#endif

#include <cuda.h>
#define BLOCK_SIZE 16

constexpr const int dim = 2;

template <int np, typename real>
using real_vector = real[np][np][dim];

template <int np, typename real>
using real_scalar = real[np][np];

template <int np, typename real>
struct element {
  real_scalar<np, real> metdet;
  real Dinv[np][np][2][2];
  real_scalar<np, real> rmetdet;
};

template <int np, typename real>
struct derivative {
  real_scalar<np, real> Dvv;
};

using real = double;

__global__ void 
div_kernel (real* gv, 
            real* Dvv, 
            real* div, 
            real* vvtemp, 
            real* rmetdet, 
            int np )
{

  constexpr const real rrearth = 1.5683814303638645E-7;
  int l = blockDim.x * blockIdx.x + threadIdx.x;
  int j = blockDim.y * blockIdx.y + threadIdx.y;
  if (l < np && j < np) {

    real dudx00 = 0.0;
    real dvdy00 = 0.0;
    for(int i = 0; i < np; i++) {
      dudx00 += Dvv[l*np+i] * gv[j*np*dim+i*dim];
      dvdy00 += Dvv[l*np+i] * gv[i*np*dim+j*dim+1];
    }
    div[j*np+l] = dudx00;
    vvtemp[l*np+j] = dvdy00;
  }
  __syncthreads();

  if (l < np && j < np) 
    div[l*np+j] = (div[l*np+j] + vvtemp[l*np+j]) * 
                  (rmetdet[l*np+j] * rrearth);
}

template <int np, typename real>
__attribute__((noinline)) void divergence_sphere_gpu(
    const  real_vector<np, real> v,
    const derivative<np, real> & deriv,
    const element<np, real> & elem,
     real_scalar<np, real> div) {

  using rv = real_vector<np, real>;
  ALIGNTO(rv gv, 16);

  /* Convert to contra variant form and multiply by g */
  for(int j = 0; j < np; j++) {
    for(int i = 0; i < np; i++) {
      for(int k = 0; k < dim; k++) {
        gv[j][i][k] = elem.metdet[j][i] *
                      (elem.Dinv[j][i][k][0] * v[j][i][0] +
                       elem.Dinv[j][i][k][1] * v[j][i][1]);
      }
    }
  }

  real* d_gv;
  real* d_Dvv;
  real* d_div;
  real* d_vvtemp;
  real* d_rmetdet;

  cudaMalloc((void**)&d_gv, sizeof(real)*np*np*dim); 
  cudaMalloc((void**)&d_Dvv, sizeof(real)*np*np); 
  cudaMalloc((void**)&d_div, sizeof(real)*np*np);
  cudaMalloc((void**)&d_vvtemp, sizeof(real)*np*np);
  cudaMalloc((void**)&d_rmetdet, sizeof(real)*np*np);

  cudaMemcpy(d_Dvv, deriv.Dvv, sizeof(real)*np*np, cudaMemcpyHostToDevice); 
  cudaMemcpy(d_gv, gv, sizeof(real)*np*np*dim, cudaMemcpyHostToDevice); 
  cudaMemcpy(d_rmetdet, elem.rmetdet, sizeof(real)*np*np, cudaMemcpyHostToDevice); 

  div_kernel <<< dim3((np+BLOCK_SIZE-1)/BLOCK_SIZE, (np+BLOCK_SIZE-1)/BLOCK_SIZE), dim3(BLOCK_SIZE, BLOCK_SIZE) >>> (
		  d_gv, d_Dvv, d_div, d_vvtemp, d_rmetdet, np);

  cudaMemcpy(div, d_div, sizeof(real)*np*np, cudaMemcpyDeviceToHost); 

  cudaFree(d_gv);
  cudaFree(d_Dvv);
  cudaFree(d_div);
  cudaFree(d_vvtemp);
  cudaFree(d_rmetdet);
}

template <int np, typename real>
__attribute__((noinline)) void divergence_sphere_cpu(
    const  real_vector<np, real> v,
    const derivative<np, real> & deriv,
    const element<np, real> & elem,
     real_scalar<np, real> div) {
  /* Computes the spherical divergence of v based on the
   * provided metric terms in elem and deriv
   * Returns the divergence in div
   */
  using rs = real_scalar<np, real>;
  using rv = real_vector<np, real>;
  /* Convert to contra variant form and multiply by g */
  ALIGNTO( rv gv, 16);
  for(int j = 0; j < np; j++) {
    for(int i = 0; i < np; i++) {
      for(int k = 0; k < dim; k++) {
        gv[j][i][k] = elem.metdet[j][i] *
                      (elem.Dinv[j][i][k][0] * v[j][i][0] +
                       elem.Dinv[j][i][k][1] * v[j][i][1]);
      }
    }
  }
  /* Compute d/dx and d/dy */
  ALIGNTO( rs vvtemp, 16);
  for(int l = 0; l < np; l++) {
    for(int j = 0; j < np; j++) {
      ALIGNTO(real dudx00, 16) = 0.0;
      ALIGNTO(real dvdy00, 16) = 0.0;
      for(int i = 0; i < np; i++) {
        dudx00 = dudx00 + deriv.Dvv[l][i] * gv[j][i][0];
        dvdy00 += deriv.Dvv[l][i] * gv[i][j][1];
      }
      div[j][l] = dudx00;
      vvtemp[l][j] = dvdy00;
    }
  }
  constexpr const real rrearth = 1.5683814303638645E-7;

  for(int i = 0; i < np; i++) {
    for(int j = 0; j < np; j++) {
      div[i][j] = (div[i][j] + vvtemp[i][j]) *
                  (elem.rmetdet[i][j] * rrearth);
    }
  }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: timer.cpp
// RELATIVE PATH: timer/timer.cpp
////////////////////////////////////////////////////////////////////////////////


#include "timer.hpp"

#include <time.h>
#include <sys/time.h>

#include <iomanip>

namespace Timer {

struct Timer::TimerData {
  struct timespec startTime, endTime;
  struct timespec elapsedTime;
  struct timespec deltaTime;
  bool started;
  int err;
};

Timer::Timer() : data(new Timer::TimerData) { reset(); }

void Timer::reset() {
  data->startTime.tv_nsec = 0;
  data->startTime.tv_sec = 0;
  data->endTime.tv_nsec = 0;
  data->endTime.tv_sec = 0;
  data->elapsedTime.tv_nsec = 0;
  data->elapsedTime.tv_sec = 0;
  data->deltaTime.tv_nsec = 0;
  data->deltaTime.tv_sec = 0;
  data->started = false;
}

void Timer::startTimer() {
  if(!data->started) {
    data->started = true;
    data->deltaTime.tv_nsec = 0;
    data->deltaTime.tv_sec = 0;
    data->err = clock_gettime(CLOCK_PROCESS_CPUTIME_ID,
                              &data->startTime);
  }
}

void Timer::stopTimer() {
  if(data->started) {
    data->err = clock_gettime(CLOCK_PROCESS_CPUTIME_ID,
                              &data->endTime);
    data->started = false;
    updateTimer();
  }
}

void Timer::updateTimer() {
  /* Update the "instantaneous" time elapsed */
  data->deltaTime.tv_sec =
      data->endTime.tv_sec - data->startTime.tv_sec;
  data->deltaTime.tv_nsec =
      data->endTime.tv_nsec - data->startTime.tv_nsec;
  if(data->deltaTime.tv_nsec < 0) {
    data->deltaTime.tv_nsec += 1 * s_to_ns;
    data->deltaTime.tv_sec -= 1;
  }
  /* Update the total time elapsed */
  data->elapsedTime.tv_sec += data->deltaTime.tv_sec;
  data->elapsedTime.tv_nsec += data->deltaTime.tv_nsec;
  if(data->elapsedTime.tv_nsec > s_to_ns) {
    data->elapsedTime.tv_nsec -= 1 * s_to_ns;
    data->elapsedTime.tv_sec += 1;
  }
}

int Timer::elapsed_ns() {
  /* Reports the total number of us mod 1e9 */
  return data->elapsedTime.tv_nsec % s_to_ns;
}

int Timer::elapsed_us() {
  /* Reports the total number of us mod 1e9 */
  int us = data->elapsedTime.tv_nsec / us_to_ns;
  int s = data->elapsedTime.tv_sec % (((int)1e9) / s_to_us);
  us += s_to_us * s;
  return us;
}

int Timer::elapsed_ms() {
  /* Reports the total number of ms mod 1e9 */
  int ms = data->elapsedTime.tv_nsec / ms_to_ns;
  int s = data->elapsedTime.tv_sec % (((int)1e9) / s_to_ms);
  ms += s_to_ms * s;
  return ms;
}

int Timer::elapsed_s() {
  /* Reports the total number of s mod 1e9 */
  return data->elapsedTime.tv_sec;
}

int Timer::instant_ns() {
  /* Reports the total number of us mod 1e9 */
  return data->deltaTime.tv_nsec % s_to_ns;
}

int Timer::instant_us() {
  /* Reports the total number of us mod 1e9 */
  int us = data->deltaTime.tv_nsec / us_to_ns;
  int s = data->deltaTime.tv_sec % (((int)1e9) / s_to_us);
  us += s_to_us * s;
  return us;
}

int Timer::instant_ms() {
  /* Reports the total number of ms mod 1e9 */
  int ms = data->deltaTime.tv_nsec / ms_to_ns;
  int s = data->deltaTime.tv_sec % (((int)1e9) / s_to_ms);
  ms += s_to_ms * s;
  return ms;
}

int Timer::instant_s() {
  /* Reports the total number of s mod 1e9 */
  return data->deltaTime.tv_sec;
}

std::ostream &operator<<(std::ostream &os, const Timer &t) {
  os << "Instantaneous Time: " << t.data->deltaTime.tv_sec
     << "." << std::setfill('0') << std::setw(9)
     << t.data->deltaTime.tv_nsec << "\n";
  os << "Total Time: " << t.data->elapsedTime.tv_sec << "."
     << std::setfill('0') << std::setw(9)
     << t.data->elapsedTime.tv_nsec;
  return os;
}
};



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: timer.hpp
// RELATIVE PATH: timer/timer.hpp
////////////////////////////////////////////////////////////////////////////////


#ifndef _TIMER_HPP_
#define _TIMER_HPP_

#include <memory>
#include <ostream>
#include <type_traits>

namespace Timer {
class Timer {
 public:
  Timer();
  void reset();
  virtual void startTimer();
  virtual void stopTimer();
  /* Reports the total number of ns mod 1e9 */
  virtual int elapsed_ns();
  /* Reports the total number of us mod 1e9 */
  virtual int elapsed_us();
  /* Reports the total number of ms mod 1e9 */
  virtual int elapsed_ms();
  /* Reports the total number of s mod 1e9 */
  virtual int elapsed_s();

  /* Reports the total number of ns mod 1e9 */
  virtual int instant_ns();
  /* Reports the total number of us mod 1e9 */
  virtual int instant_us();
  /* Reports the total number of ms mod 1e9 */
  virtual int instant_ms();
  /* Reports the total number of s mod 1e9 */
  virtual int instant_s();

  friend std::ostream &operator<<(std::ostream &os,
                                  const Timer &t);

  static constexpr const int us_to_ns = 1e3;
  static constexpr const int ms_to_ns = 1e6;
  static constexpr const int s_to_ns = 1e9;
  static constexpr const int ms_to_us = 1e3;
  static constexpr const int s_to_us = 1e6;
  static constexpr const int s_to_ms = 1e3;

 private:
  virtual void updateTimer();

  struct TimerData;
  std::shared_ptr<TimerData> data;
};
};

#endif


