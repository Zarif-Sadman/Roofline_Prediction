================================================================================
PROGRAM: idivide-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: fastdiv.h
// RELATIVE PATH: idivide-cuda/fastdiv.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _INT_FASTDIV_
#define _INT_FASTDIV_

#if (defined(__CUDACC__) || defined (__HIPCC__))
 #define ESS __host__ __device__ __forceinline__
#else
 #define ESS inline
#endif

class int_fastdiv
{
  public:
    // divisor != 0 
    ESS 
    int_fastdiv(int divisor = 0) : d(divisor)
    {
      update_magic_numbers();
    }

    ESS
    int_fastdiv& operator= (int divisor)
    {
      this->d = divisor;
      update_magic_numbers();
      return *this;
    }

    ESS
    operator int() const
    {
      return d;
    }

  private:
    int d;
    int M;
    int s;
    int n_add_sign;

    // Hacker's Delight, Second Edition, Chapter 10, Integer Division By Constants
    ESS
    void update_magic_numbers()
    {
      if (d == 1)
      {
        M = 0;
        s = -1;
        n_add_sign = 1;
        return;
      }
      else if (d == -1)
      {
        M = 0;
        s = -1;
        n_add_sign = -1;
        return;
      }

      int p;
      unsigned int ad, anc, delta, q1, r1, q2, r2, t;
      const unsigned two31 = 0x80000000;
      if (d < 0) 
        ad = -d;
      else if (d == 0)
        ad = 1;
      else 
        ad = d;
      t = two31 + ((unsigned int)d >> 31);
      anc = t - 1 - t % ad;
      p = 31;
      q1 = two31 / anc;
      r1 = two31 - q1 * anc;
      q2 = two31 / ad;
      r2 = two31 - q2 * ad;
      do
      {
        ++p;
        q1 = 2 * q1;
        r1 = 2 * r1;
        if (r1 >= anc)
        {
          ++q1;
          r1 -= anc;
        }
        q2 = 2 * q2;
        r2 = 2 * r2;
        if (r2 >= ad)
        {
          ++q2;
          r2 -= ad;
        }
        delta = ad - r2;
      } while (q1 < delta || (q1 == delta && r1 == 0));
      this->M = q2 + 1;
      if (d < 0)
        this->M = -this->M;
      this->s = p - 32;

      if ((d > 0) && (M < 0))
        n_add_sign = 1;
      else if ((d < 0) && (M > 0))
        n_add_sign = -1;
      else
        n_add_sign = 0;      
    }

    ESS
    friend int operator/(const int divident, const int_fastdiv& divisor);
};

ESS
int operator/(const int n, const int_fastdiv& divisor)
{
  int q;
  q = (((unsigned long long)((long long)divisor.M * (long long)n)) >> 32);
  q += n * divisor.n_add_sign;
  if (divisor.s >= 0)
  {
    q >>= divisor.s; // we rely on this to be implemented as arithmetic shift
    q += (((unsigned int)q) >> 31);
  }
  return q;
}

ESS
int operator%(const int n, const int_fastdiv& divisor)
{
  int quotient = n / divisor;
  int remainder = n - quotient * divisor;
  return remainder;
}

ESS
int operator/(const unsigned int n, const int_fastdiv& divisor)
{
  return ((int)n) / divisor;
}

ESS
int operator%(const unsigned int n, const int_fastdiv& divisor)
{
  return ((int)n) % divisor;
}

ESS
int operator/(const short n, const int_fastdiv& divisor)
{
  return ((int)n) / divisor;
}

ESS
int operator%(const short n, const int_fastdiv& divisor)
{
  return ((int)n) % divisor;
}

ESS
int operator/(const unsigned short n, const int_fastdiv& divisor)
{
  return ((int)n) / divisor;
}

ESS
int operator%(const unsigned short n, const int_fastdiv& divisor)
{
  return ((int)n) % divisor;
}

ESS
int operator/(const char n, const int_fastdiv& divisor)
{
  return ((int)n) / divisor;
}

ESS
int operator%(const char n, const int_fastdiv& divisor)
{
  return ((int)n) % divisor;
}

ESS
int operator/(const unsigned char n, const int_fastdiv& divisor)
{
  return ((int)n) / divisor;
}

ESS
int operator%(const unsigned char n, const int_fastdiv& divisor)
{
  return ((int)n) % divisor;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: kernels.h
// RELATIVE PATH: idivide-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

template<typename divisor_type>
__global__ void throughput_test(
    divisor_type d1,
    divisor_type d2,
    divisor_type d3,
    int dummy,
    int * buf)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int x1 = x / d1;
  int x2 = x / d2;
  int x3 = x / d3;
  int aggregate = x1 + x2 + x3;  
  if (aggregate & dummy == 1) buf[0] = aggregate;
}

template<typename divisor_type>
__global__ void latency_test(
    divisor_type d1,
    divisor_type d2,
    divisor_type d3,
    divisor_type d4,
    divisor_type d5,
    divisor_type d6,
    divisor_type d7,
    divisor_type d8,
    divisor_type d9,
    divisor_type d10,
    int dummy,
    int * buf)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  x /= d1;
  x /= d2;
  x /= d3;
  x /= d4;
  x /= d5;
  x /= d6;
  x /= d7;
  x /= d8;
  x /= d9;
  x /= d10;
  if (x & dummy == 1) buf[0] = x;
}

__global__ void check(int_fastdiv divisor, int * results)
{
  int divident = blockIdx.x * blockDim.x + threadIdx.x;

  int quotient = divident / (int)divisor;
  int fast_quotient = divident / divisor;

  if (quotient != fast_quotient)
  {
    int error_id = atomicAdd(&results[0], 1);
    if (error_id == 0)
    {
      results[1] = divident;
      results[2] = quotient;
      results[3] = fast_quotient;
    }
  }

  divident = -divident;
  quotient = divident / (int)divisor;
  fast_quotient = divident / divisor;

  if (quotient != fast_quotient)
  {
    int error_id = atomicAdd(&results[0], 1);
    if (error_id == 0)
    {
      results[1] = divident;
      results[2] = quotient;
      results[3] = fast_quotient;
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: idivide-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <cstdio>
#include <chrono>
#include <cuda.h>

#define NOW std::chrono::high_resolution_clock::now()

#include "fastdiv.h"
#include "kernels.h"

// Functional test returns 1 when it fails; otherwise it returns 0
int test()
{
  const int blocks = 256;
  const int divisor_count = 100000;
  const int divident_count = 1000000;

  int grids = (divident_count + blocks - 1) / blocks;

  int buf[4];
  int * buf_d;
  cudaMalloc(&buf_d, sizeof(int) * 4);

  std::cout << "Running functional test on " << divisor_count << " divisors, with " 
            << grids * blocks << " dividents for each divisor" << std::endl;

  for(int d = 1; d < divisor_count; ++d)
  {
    for(int sign = 1; sign >= -1; sign -= 2)
    {
      int divisor = d * sign;
      cudaMemset(buf_d, 0, sizeof(int) * 4);
      check<<<grids, blocks>>>(divisor, buf_d);
      cudaMemcpy(buf, buf_d, sizeof(int) * 4, cudaMemcpyDeviceToHost);

      if (buf[0] > 0)
      {
        std::cout << buf[0] << " wrong results, one of them is for divident " 
                  << buf[1] << ", correct quotient = " << buf[2] 
                  << ", fast computed quotient = " << buf[3] << std::endl;
        cudaFree(buf_d);
        return 1;
      }
    }
  }

  cudaFree(buf_d);
  return 0;
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    std::cerr << "Usage: " << argv[0] << " <repeat>\n";
    return 1;
  }
  const int repeat = atoi(argv[1]);

  // performance evaluation after functional test is done
  if (test()) return 1;

  const int grids = 32 * 1024;
  const int blocks = 256;

  // warmup may be needed for accurate performance measurement with chrono
  for (int i = 0; i < 100; i++) {
    throughput_test<int><<<grids, blocks>>>(3, 5, 7, 0, 0);
    throughput_test<int_fastdiv><<<grids, blocks>>>(3, 5, 7, 0, 0);
  }
  cudaDeviceSynchronize();

  std::cout << "THROUGHPUT TEST" << std::endl;

  std::cout << "Benchmarking plain division by constant... ";
  auto start = NOW;

  for (int i = 0; i < repeat; i++)
    throughput_test<int><<<grids, blocks>>>(3, 5, 7, 0, 0);
  cudaDeviceSynchronize();

  auto end = NOW;
  std::chrono::duration<double> elapsed_time_slow = end-start;
  std::cout << elapsed_time_slow.count() << " seconds" << std::endl;

  std::cout << "Benchmarking fast division by constant... ";
  start = NOW;

  for (int i = 0; i < repeat; i++)
    throughput_test<int_fastdiv><<<grids, blocks>>>(3, 5, 7, 0, 0);
  cudaDeviceSynchronize();

  end = NOW;
  std::chrono::duration<double> elapsed_time_fast = end-start;
  std::cout << elapsed_time_fast.count() << " seconds" << std::endl;

  std::cout << "Speedup = " << elapsed_time_slow.count() / elapsed_time_fast.count() << std::endl;

  // warmup
  for (int i = 0; i < 100; i++) {
    latency_test<int><<<grids, blocks>>>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0);
    latency_test<int_fastdiv><<<grids, blocks>>>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0);
  }
  cudaDeviceSynchronize();

  std::cout << "LATENCY TEST" << std::endl;
  std::cout << "Benchmarking plain division by constant... ";
  start = NOW;

  for (int i = 0; i < repeat; i++)
    latency_test<int><<<grids, blocks>>>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0);
  cudaDeviceSynchronize();

  end = NOW;
  elapsed_time_slow = end-start;
  std::cout << elapsed_time_slow.count() << " seconds" << std::endl;

  std::cout << "Benchmarking fast division by constant... ";
  start = NOW;

  for (int i = 0; i < repeat; i++)
    latency_test<int_fastdiv><<<grids, blocks>>>(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0);
  cudaDeviceSynchronize();

  end = NOW;
  elapsed_time_fast = end-start;
  std::cout << elapsed_time_fast.count() << " seconds" << std::endl;

  std::cout << "Speedup = " << elapsed_time_slow.count() / elapsed_time_fast.count() << std::endl;
  return 0;
}


