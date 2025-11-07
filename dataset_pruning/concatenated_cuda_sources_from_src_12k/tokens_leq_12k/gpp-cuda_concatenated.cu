================================================================================
PROGRAM: gpp-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: CustomComplex.h
// RELATIVE PATH: gpp-cuda/CustomComplex.h
////////////////////////////////////////////////////////////////////////////////

//
// Complex number computation class
//
#ifndef __CustomComplex
#define __CustomComplex

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sys/time.h>

#if defined(__NVCC__) || defined(__HIPCC__)
#define ESS __host__ __device__
#else
#define ESS
#endif

#define nstart 0
#define nend 3

template <class T>
class CustomComplex
{
  private:
  public:
    T x;
    T y;
    explicit CustomComplex()
    {
      x = 0.00;
      y = 0.00;
    }

    ESS
      explicit CustomComplex(const T& a, const T& b)
      {
        x = a;
        y = b;
      }

    ESS
      CustomComplex(const CustomComplex& src)
      {
        x = src.x;
        y = src.y;
      }

    ESS
      CustomComplex& operator=(const CustomComplex& src)
      {
        x = src.x;
        y = src.y;
        return *this;
      }

    ESS
      CustomComplex& operator+=(const CustomComplex& src)
      {
        x = src.x + this->x;
        y = src.y + this->y;
        return *this;
      }

    ESS
      CustomComplex& operator-=(const CustomComplex& src)
      {
        x = src.x - this->x;
        y = src.y - this->y;
        return *this;
      }

    ESS
      CustomComplex& operator-()
      {
        x = -this->x;
        y = -this->y;
        return *this;
      }

    ESS
      CustomComplex conj()
      {
        T re_this = this->x;
        T im_this = -1 * this->y;

        CustomComplex<T> result(re_this, im_this);
        return result;
      }

    ESS
      T real() { return this->x; }

    ESS
      T imag() { return this->y; }

    ESS
      CustomComplex& operator~() { return *this; }

    void print() const
    {
      printf("( %f, %f) ", this->x, this->y);
      printf("\n");
    }

    friend std::ostream& operator<<(std::ostream& os, const CustomComplex<T>& obj)
    {
      os << "( " << obj.x << ", " << obj.y << ") ";
      return os;
    }

    T get_real() const { return this->x; }

    T get_imag() const { return this->y; }

    void set_real(T val) { this->x = val; }

    void set_imag(T val) { this->y = val; }

    // 6 flops
      ESS 
      friend inline CustomComplex<T> operator*(const CustomComplex<T>& a,
          const CustomComplex<T>& b)
      {
        T                x_this = a.x * b.x - a.y * b.y;
        T                y_this = a.x * b.y + a.y * b.x;
        CustomComplex<T> result(x_this, y_this);
        return (result);
      }

    // 2 flops
      ESS 
      friend inline CustomComplex<T> operator*(const CustomComplex<T> &a,
          const T &b)
      {
        CustomComplex<T> result(a.x * b, a.y * b);
        return result;
      }

      ESS 
      friend inline CustomComplex<T> operator*(const T &b,
          const CustomComplex<T> &a)
      {
        CustomComplex<T> result(a.x * b, a.y * b);
        return result;
      }

      ESS 
      friend inline CustomComplex<T> operator-(const CustomComplex<T> &a,
          const CustomComplex<T> &b)
      {
        CustomComplex<T> result(a.x - b.x, a.y - b.y);
        return result;
      }

    // 2 flops
      ESS 
      friend inline CustomComplex<T> operator-(const T &a,
          const CustomComplex<T> &src)
      {
        CustomComplex<T> result(a - src.x, 0 - src.y);
        return result;
      }

      ESS
      friend inline CustomComplex<T> operator+(const T &a,
          CustomComplex<T> &src)
      {
        CustomComplex<T> result(a + src.x, src.y);
        return result;
      }

      ESS
      friend inline CustomComplex<T> operator+(CustomComplex<T> &a,
          CustomComplex<T> &b)
      {
        CustomComplex<T> result(a.x + b.x, a.y + b.y);
        return result;
      }

      ESS
      friend inline CustomComplex<T> operator/(CustomComplex<T> &a,
          CustomComplex<T> &b)
      {
        CustomComplex<T> b_conj      = CustomComplex_conj(b);
        CustomComplex<T> numerator   = a * b_conj;
        CustomComplex<T> denominator = b * b_conj;

        T re_this = numerator.x / denominator.x;
        T im_this = numerator.y / denominator.x;

        CustomComplex<T> result(re_this, im_this);
        return result;
      }

      ESS
      friend inline CustomComplex<T> operator/(CustomComplex<T> &a, T &b)
      {
        CustomComplex<T> result(a.x / b, a.y / b);
        return result;
      }

      ESS
      friend inline CustomComplex<T> CustomComplex_conj(
          const CustomComplex<T> &src)
      {   
        T re_this = src.x;
        T im_this = -1 * src.y;
       
        CustomComplex<T> result(re_this, im_this);
        return result;
       }

      ESS
      friend inline T CustomComplex_abs(const CustomComplex<T> &src)
      {
        T re_this = src.x * src.x;
        T im_this = src.y * src.y;

        T result = sqrt(re_this + im_this);
        return result;
      }

      ESS
      friend inline T CustomComplex_real(const CustomComplex<T> &src) 
      {
        return src.x;
      }

      ESS
      friend inline T CustomComplex_imag(const CustomComplex<T> &src)
      {
        return src.y;
      }
};
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: kernel.h
// RELATIVE PATH: gpp-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

__global__ void solver(
    int number_bands, int ngpown, int ncouls,
    const int *__restrict__ inv_igp_index,
    const int *__restrict__ indinv,
    const dataType *__restrict__ wx_array,
    const CustomComplex<dataType> *__restrict__ wtilde_array,
    const CustomComplex<dataType> *__restrict__ aqsmtemp,
    const CustomComplex<dataType> *__restrict__ aqsntemp,
    const CustomComplex<dataType> *__restrict__ I_eps_array,
    const dataType *__restrict__ vcoul,
    dataType *__restrict__ achtemp_re,
    dataType *__restrict__ achtemp_im) 
{
  dataType achtemp_re_loc[nend - nstart], achtemp_im_loc[nend - nstart];
  for (int iw = nstart; iw < nend; ++iw) {
    achtemp_re_loc[iw] = 0.00;
    achtemp_im_loc[iw] = 0.00;
  }

  for (int n1 = blockIdx.x; n1 < number_bands; n1 += gridDim.x) // 512 iterations
  {
    for (int my_igp = blockIdx.y; my_igp < ngpown; my_igp += gridDim.y) // 1634 iterations
    {
      int indigp = inv_igp_index[my_igp];
      int igp = indinv[indigp];
      CustomComplex<dataType> sch_store1 =
          CustomComplex_conj(aqsmtemp(n1, igp)) * aqsntemp(n1, igp) * 0.5 *
          vcoul[igp];

      for (int ig = threadIdx.x; ig < ncouls; ig += blockDim.x) {
        #pragma unroll
        for (int iw = nstart; iw < nend; ++iw) // 3 iterations
        {
          CustomComplex<dataType> wdiff =
              wx_array[iw] - wtilde_array(my_igp, ig);
          CustomComplex<dataType> delw =
              wtilde_array(my_igp, ig) * CustomComplex_conj(wdiff) *
              (1 / CustomComplex_real((wdiff * CustomComplex_conj(wdiff))));
          CustomComplex<dataType> sch_array =
              delw * I_eps_array(my_igp, ig) * sch_store1;

          achtemp_re_loc[iw] += CustomComplex_real(sch_array);
          achtemp_im_loc[iw] += CustomComplex_imag(sch_array);
        }
      }
    } // ngpown
  }   // number_bands

  // Add the final results here
  for (int iw = nstart; iw < nend; ++iw) {
    atomicAdd(&achtemp_re[iw], achtemp_re_loc[iw]);
    atomicAdd(&achtemp_im[iw], achtemp_im_loc[iw]);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: main.cu
// RELATIVE PATH: gpp-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <string.h>
#include <chrono>
#include <cuda.h>

#ifndef dataType
#define dataType double
#endif

#include "CustomComplex.h"
#include "utils.h"
#include "kernel.h"

int main(int argc, char **argv) {

  int number_bands = 0, nvband = 0, ncouls = 0, nodes_per_group = 0;
  if (argc == 1) {
    number_bands = 512;
    nvband = 2;
    ncouls = 512;
    nodes_per_group = 20;
  } else if (argc == 2) {
    if (strcmp(argv[1], "benchmark") == 0) {
      number_bands = 512;
      nvband = 2;
      ncouls = 32768;
      nodes_per_group = 20;
    } else if (strcmp(argv[1], "test") == 0) {
      number_bands = 512;
      nvband = 2;
      ncouls = 512;
      nodes_per_group = 20;
    } else {
      std::cout
          << "Usage: ./main <test or benchmark>\n"
          << "Problem unrecognized, use 'test' or 'benchmark'"
          << std::endl;
      exit(0);
    }
  } else if (argc == 5) {
    number_bands = atoi(argv[1]);
    nvband = atoi(argv[2]);
    ncouls = atoi(argv[3]);
    nodes_per_group = atoi(argv[4]);
  } else {
    std::cout << "The correct form of input is : " << std::endl;
    std::cout << " ./main <number_bands> <number_valence_bands> "
                 "<number_plane_waves> <nodes_per_mpi_group> "
              << std::endl;
    exit(0);
  }
  int ngpown = ncouls / nodes_per_group;

  // Constants that will be used later
  const dataType e_lk = 10;
  const dataType dw = 1;
  const dataType to1 = 1e-6;
  const dataType e_n1kq = 6.0;

  // Printing out the params passed.
  std::cout << "Sizeof(CustomComplex<dataType> = "
            << sizeof(CustomComplex<dataType>) << " bytes" << std::endl;
  std::cout << "number_bands = " << number_bands << "\t nvband = " << nvband
            << "\t ncouls = " << ncouls
            << "\t nodes_per_group  = " << nodes_per_group
            << "\t ngpown = " << ngpown << "\t nend = " << nend
            << "\t nstart = " << nstart << std::endl;

  CustomComplex<dataType> expr0(0.0, 0.0);
  CustomComplex<dataType> expr(0.025, 0.025);
  size_t memFootPrint = 0;

  // Start the timer before the work begins.
  dataType elapsedTimer;
  timeval startTimer, endTimer;
  gettimeofday(&startTimer, NULL);

  CustomComplex<dataType> *achtemp;
  achtemp = (CustomComplex<dataType> *)safe_malloc(
      achtemp_size * sizeof(CustomComplex<dataType>));

  memFootPrint += achtemp_size * sizeof(CustomComplex<dataType>);

  CustomComplex<dataType> *aqsmtemp, *aqsntemp;
  aqsmtemp = (CustomComplex<dataType> *)safe_malloc(
      aqsmtemp_size * sizeof(CustomComplex<dataType>));

  aqsntemp = (CustomComplex<dataType> *)safe_malloc(
      aqsntemp_size * sizeof(CustomComplex<dataType>));

  memFootPrint += 2 * aqsmtemp_size * sizeof(CustomComplex<dataType>);

  CustomComplex<dataType> *I_eps_array, *wtilde_array;
  I_eps_array = (CustomComplex<dataType> *)safe_malloc(
      I_eps_array_size * sizeof(CustomComplex<dataType>));

  wtilde_array = (CustomComplex<dataType> *)safe_malloc(
      I_eps_array_size * sizeof(CustomComplex<dataType>));

  memFootPrint += 2 * I_eps_array_size * sizeof(CustomComplex<dataType>);

  dataType *vcoul;
  vcoul = (dataType *)safe_malloc(vcoul_size * sizeof(dataType));

  memFootPrint += vcoul_size * sizeof(dataType);

  int *inv_igp_index, *indinv;
  inv_igp_index = (int *)safe_malloc(inv_igp_index_size * sizeof(int));
  indinv = (int *)safe_malloc(indinv_size * sizeof(int));

  // Real and imaginary parts of achtemp calculated separately
  dataType *achtemp_re, *achtemp_im, *wx_array;
  achtemp_re = (dataType *)safe_malloc(achtemp_re_size * sizeof(dataType));
  achtemp_im = (dataType *)safe_malloc(achtemp_im_size * sizeof(dataType));
  wx_array = (dataType *)safe_malloc(wx_array_size * sizeof(dataType));

  memFootPrint += 3 * wx_array_size * sizeof(double);

  // Creating device versions of the data
  CustomComplex<dataType> *d_aqsmtemp, *d_aqsntemp;
  cudaMalloc((void **)&d_aqsmtemp, aqsmtemp_size * sizeof(CustomComplex<dataType>));
  cudaMalloc((void **)&d_aqsntemp, aqsntemp_size * sizeof(CustomComplex<dataType>));

  CustomComplex<dataType> *d_I_eps_array, *d_wtilde_array;
  cudaMalloc((void **)&d_I_eps_array, I_eps_array_size * sizeof(CustomComplex<dataType>));
  cudaMalloc((void **)&d_wtilde_array, wtilde_array_size * sizeof(CustomComplex<dataType>));

  dataType *d_vcoul, *d_achtemp_re, *d_achtemp_im, *d_wx_array;
  cudaMalloc((void **)&d_vcoul, vcoul_size * sizeof(dataType));
  cudaMalloc((void **)&d_wx_array, wx_array_size * sizeof(dataType));
  cudaMalloc((void **)&d_achtemp_re, achtemp_re_size * sizeof(dataType));
  cudaMalloc((void **)&d_achtemp_im, achtemp_im_size * sizeof(dataType));

  int *d_inv_igp_index, *d_indinv;
  cudaMalloc((void **)&d_inv_igp_index, inv_igp_index_size * sizeof(int));
  cudaMalloc((void **)&d_indinv, indinv_size * sizeof(int));

  // Memory footprint
  std::cout << "Memory Foot Print = " << memFootPrint / pow(1024, 3) << " GBs"
            << std::endl;

  for (int n1 = 0; n1 < number_bands; n1++)
    for (int ig = 0; ig < ncouls; ig++) {
      aqsmtemp(n1, ig) = expr;
      aqsntemp(n1, ig) = expr;
    }

  for (int my_igp = 0; my_igp < ngpown; my_igp++)
    for (int ig = 0; ig < ncouls; ig++) {
      I_eps_array(my_igp, ig) = expr;
      wtilde_array(my_igp, ig) = expr;
    }

  for (int i = 0; i < ncouls; i++)
    vcoul[i] = i * 0.025;

  for (int ig = 0; ig < ngpown; ++ig)
    inv_igp_index[ig] = (ig + 1) * ncouls / ngpown;

  for (int ig = 0; ig < ncouls; ++ig)
    indinv[ig] = ig;
  indinv[ncouls] = ncouls - 1;

  for (int iw = nstart; iw < nend; ++iw) {
    achtemp_re[iw] = 0.0;
    achtemp_im[iw] = 0.0;
  }

  for (int iw = nstart; iw < nend; ++iw) {
    wx_array[iw] = e_lk - e_n1kq + dw * ((iw + 1) - 2);
    if (wx_array[iw] < to1)
      wx_array[iw] = to1;
  }

  cudaMemcpy(d_aqsmtemp, aqsmtemp,
             aqsmtemp_size * sizeof(CustomComplex<dataType>), cudaMemcpyHostToDevice);
  cudaMemcpy(d_aqsntemp, aqsntemp,
             aqsntemp_size * sizeof(CustomComplex<dataType>), cudaMemcpyHostToDevice);
  cudaMemcpy(d_I_eps_array, I_eps_array,
             I_eps_array_size * sizeof(CustomComplex<dataType>), cudaMemcpyHostToDevice);
  cudaMemcpy(d_wtilde_array, wtilde_array,
             wtilde_array_size * sizeof(CustomComplex<dataType>), cudaMemcpyHostToDevice);
  cudaMemcpy(d_vcoul, vcoul, vcoul_size * sizeof(dataType), cudaMemcpyHostToDevice);

  cudaMemcpy(d_wx_array, wx_array,
             wx_array_size * sizeof(dataType), cudaMemcpyHostToDevice);
  cudaMemcpy(d_inv_igp_index, inv_igp_index,
             inv_igp_index_size * sizeof(int), cudaMemcpyHostToDevice);
  cudaMemcpy(d_indinv, indinv, indinv_size * sizeof(int), cudaMemcpyHostToDevice);

  dim3 grid(number_bands, ngpown, 1);
  dim3 threads(32, 1, 1);  // kernel time is longer with a work-group size of 256 
  printf("Launching a kernel with grid = "
         "(%d,%d,%d), and threads = (%d,%d,%d) \n",
         number_bands, ngpown, 1, 32, 1, 1);

  float total_time = 0.f;

  for (int i = 0; i < 10; i++) {
    // Reset the atomic sums
    cudaMemcpy(d_achtemp_re, achtemp_re,
               achtemp_re_size * sizeof(dataType), cudaMemcpyHostToDevice);
    cudaMemcpy(d_achtemp_im, achtemp_im,
               achtemp_im_size * sizeof(dataType), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    solver<<<grid, threads>>>(
        number_bands, ngpown, ncouls, d_inv_igp_index, d_indinv, d_wx_array,
        d_wtilde_array, d_aqsmtemp, d_aqsntemp, d_I_eps_array, d_vcoul, d_achtemp_re,
        d_achtemp_im);

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;
  }

  printf("Average kernel execution time %f (s)\n", (total_time * 1e-9f) / 10.f);

  cudaMemcpy(achtemp_re, d_achtemp_re,
             achtemp_re_size * sizeof(dataType), cudaMemcpyDeviceToHost);

  cudaMemcpy(achtemp_im, d_achtemp_im,
             achtemp_re_size * sizeof(dataType), cudaMemcpyDeviceToHost);

  for (int iw = nstart; iw < nend; ++iw)
    achtemp[iw] = CustomComplex<dataType>(achtemp_re[iw], achtemp_im[iw]);

  // Check for correctness
  if (argc == 2) {
    if (strcmp(argv[1], "benchmark") == 0)
      correctness(0, achtemp[0]);
    else if (strcmp(argv[1], "test") == 0)
      correctness(1, achtemp[0]);
  } else
    correctness(1, achtemp[0]);

  printf("\n Final achtemp\n");
  achtemp[0].print();

  // Free the allocated memory
  free(achtemp);
  free(aqsmtemp);
  free(aqsntemp);
  free(I_eps_array);
  free(wtilde_array);
  free(vcoul);
  free(inv_igp_index);
  free(indinv);
  free(achtemp_re);
  free(achtemp_im);
  free(wx_array);

  cudaFree(d_aqsmtemp);
  cudaFree(d_aqsntemp);
  cudaFree(d_I_eps_array);
  cudaFree(d_wtilde_array);
  cudaFree(d_vcoul);
  cudaFree(d_inv_igp_index);
  cudaFree(d_indinv);
  cudaFree(d_achtemp_re);
  cudaFree(d_achtemp_im);
  cudaFree(d_wx_array);

  gettimeofday(&endTimer, NULL);
  elapsedTimer = (endTimer.tv_sec - startTimer.tv_sec) +
                 1e-6 * (endTimer.tv_usec - startTimer.tv_usec);

  std::cout << "********** Total Time Taken **********= " << elapsedTimer << " secs"
            << std::endl;
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.h
// RELATIVE PATH: gpp-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>

#define aqsmtemp_size      (number_bands * ncouls)
#define aqsntemp_size      (number_bands * ncouls)
#define I_eps_array_size   (ngpown * ncouls)
#define achtemp_size       (nend - nstart)
#define achtemp_re_size    (nend - nstart)
#define achtemp_im_size    (nend - nstart)
#define vcoul_size         ncouls
#define inv_igp_index_size ngpown
#define indinv_size        (ncouls + 1)
#define wx_array_size      (nend - nstart)
#define wtilde_array_size  (ngpown * ncouls)

#define aqsmtemp(n1, ig) aqsmtemp[n1 * ncouls + ig]
#define aqsntemp(n1, ig) aqsntemp[n1 * ncouls + ig]
#define I_eps_array(my_igp, ig) I_eps_array[my_igp * ncouls + ig]
#define wtilde_array(my_igp, ig) wtilde_array[my_igp * ncouls + ig]

inline void *safe_malloc(size_t n) {
  void *p = malloc(n);
  if (p == NULL) {
    fprintf(stderr, "Fatal: failed to allocate %zu bytes.\n", n);
    abort();
  }
  return p;
}

// Here we are checking to see if the answers are correct
inline void correctness(int problem_size, CustomComplex<dataType> result) {
  if (problem_size == 0) {
    dataType re_diff = result.get_real() - -24852.551547;
    dataType im_diff = result.get_imag() - 2957453.638101;

    if (re_diff < 0.00001 && im_diff < 0.00001)
      printf("\nBenchmark result: SUCCESS\n");
    else
      printf("\nBenchmark result: FAILURE\n");

  } else {
    dataType re_diff = result.get_real() - -0.096066;
    dataType im_diff = result.get_imag() - 11.431852;

    if (re_diff < 0.00001 && im_diff < 0.00001)
      printf("\nTest result: SUCCESS\n");
    else
      printf("\nTest result: FAILURE\n");
  }
}


