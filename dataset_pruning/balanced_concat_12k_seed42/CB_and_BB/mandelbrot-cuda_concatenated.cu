================================================================================
PROGRAM: mandelbrot-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: common.hpp
// RELATIVE PATH: mandelbrot-cuda/common.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#ifndef _COMMON_HPP
#define _COMMON_HPP

#pragma once

#include <chrono>

namespace common {

using Duration = std::chrono::duration<double>;

class MyTimer {
 public:
   MyTimer() : start(std::chrono::steady_clock::now()) {}

  Duration elapsed() {
    auto now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<Duration>(now - start);
  }

 private:
  std::chrono::steady_clock::time_point start;
};

};  // namespace common

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: mandelbrot-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include "common.hpp"
#include "mandel.hpp"

using namespace std;

void Execute() {
  // Demonstrate the Mandelbrot calculation serial and parallel
  MandelParallel m_par(row_size, col_size, max_iterations);
  MandelSerial m_ser(row_size, col_size, max_iterations);

  // Run the code once to trigger JIT
  m_par.Evaluate();

  double kernel_time = 0;

  // Run and time the parallel version

  common::MyTimer t_par;

  for (int i = 0; i < repetitions; ++i) 
    kernel_time += m_par.Evaluate();

  common::Duration parallel_time = t_par.elapsed();

  // Print the results
  m_par.Print();

  // Run the serial version
  common::MyTimer t_ser;
  m_ser.Evaluate();
  common::Duration serial_time = t_ser.elapsed();

  // Report the results
  cout << std::setw(20) << "Serial time: " << serial_time.count() << " s\n";
  cout << std::setw(20) << "Average parallel time: "
                        << (parallel_time / repetitions).count() * 1e3 << " ms\n";
  cout << std::setw(20) << "Average kernel execution time: "
                        << kernel_time / repetitions * 1e3 << " ms\n";

  // Validating
  m_par.Verify(m_ser);
}

void Usage(string program_name) {
  // Utility function to display argument usage
  cout << " Incorrect parameters\n";
  cout << " Usage: ";
  cout << program_name << " <repeat>\n\n";
  exit(-1);
}

int main(int argc, char *argv[]) {
  if (argc != 2) {
    Usage(argv[0]);
  }

  try {
    repetitions = atoi(argv[1]);
    Execute();
  } catch (...) {
    cout << "Failure\n";
    terminate();
  }
  cout << "Success\n";
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: mandel.hpp
// RELATIVE PATH: mandelbrot-cuda/mandel.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#pragma once

#include <exception>
#include <iomanip>
#include <iostream>
#include <cuda.h>

constexpr int row_size = 1080;
constexpr int col_size = 1920;
constexpr int max_iterations = 100;
int repetitions;

#define THREADS_PER_BLOCK_X 16
#define THREADS_PER_BLOCK_Y 16

// define a type of floating-point complex number
typedef struct {
	float real;
	float imag;
} ComplexF;

struct MandelParameters {
  int row_count_;
  int col_count_;
  int max_iterations_;

  MandelParameters(int row_count, int col_count, int max_iterations)
      : row_count_(row_count),
        col_count_(col_count),
        max_iterations_(max_iterations) { }

  __host__ 
  int row_count() const { return row_count_; }
  __host__ 
  int col_count() const { return col_count_; }
  __host__ 
  int max_iterations() const { return max_iterations_; } 

  // scale from 0..row_count to -1.5..0.5
  __host__ __device__
  float ScaleRow(int i) const { return -1.5f + (i * (2.0f / row_count_)); }

  // scale from 0..col_count to -1..1
  __host__ __device__
  float ScaleCol(int i) const { return -1.0f + (i * (2.0f / col_count_)); }

  // mandelbrot set are points that do not diverge within max_iterations
  __host__ __device__
  int Point(const ComplexF& c) const {
    int count = 0;
    ComplexF z = {0, 0};
    for (int i = 0; i < max_iterations_; ++i) {
      auto r = z.real;
      auto im = z.imag;
      // leave loop if diverging
      if (((r * r) + (im * im)) >= 4.0f) {
        break;
      }
      //z = z * z + c;
      z.real = r*r-im*im + c.real;
      z.imag = 2*r*im + c.imag;

      count++;
    }
    return count;
  }
};

class Mandel {
 private:
  MandelParameters p_;
  int *data_;  // [p_.row_count_][p_.col_count_];

 public:

  Mandel(int row_count, int col_count, int max_iterations)
      : p_(row_count, col_count, max_iterations) {
    data_ = new int[ p_.row_count() * p_.col_count() ];
  }

  ~Mandel() { delete[] data_; }

  MandelParameters GetParameters() const { return p_; }

  // use only for debugging with small dimensions
  void Print() {
    if (p_.row_count() > 128 || p_.col_count() > 128) {
      std::cout << "No Print() output due to size too large" << std::endl;
      return;
    }
    for (int i = 0; i < p_.row_count(); ++i) {
      for (int j = 0; j < p_.col_count_; ++j) {
        std::cout << std::setw(1) << ((GetValue(i,j) >= p_.max_iterations()) ? "x" : " ");
      }
      std::cout << std::endl;
    }
  }

  // accessors for data and count values
  int *data() const { return data_; }

  // accessors to read a value into the mandelbrot data matrix
  void SetValue(int i, int j, float v) { data_[i * p_.col_count_ + j] = v; }

  // accessors to store a value into the mandelbrot data matrix
  int GetValue(int i, int j) const { return data_[i * p_.col_count_ + j]; }

  // validate the results match
  void Verify(Mandel &m) {
    if ((m.p_.row_count() != p_.row_count_) || (m.p_.col_count() != p_.col_count_)) {
      std::cout << "Fail verification - matrix size is different" << std::endl;
      throw std::runtime_error("Verification failure");
    }

    int diff = 0;
    for (int i = 0; i < p_.row_count(); ++i) {
      for (int j = 0; j < p_.col_count(); ++j) {
        if (m.GetValue(i,j) != GetValue(i,j)) 
          diff++;
      }
    }

    double tolerance = 0.05;
    double ratio = (double)diff / (double)(p_.row_count() * p_.col_count());

#if _DEBUG
    std::cout << "diff: " << diff << std::endl;
    std::cout << "total count: " << p_.row_count() * p_.col_count() << std::endl;
#endif

    if (ratio > tolerance) {
      std::cout << "Fail verification - diff larger than tolerance"<< std::endl;
      throw std::runtime_error("Verification failure");
    }
#if _DEBUG
    std::cout << "Pass verification" << std::endl;
#endif
  }
};

class MandelSerial : public Mandel {
public:
  MandelSerial(int row_count, int col_count, int max_iterations)
    : Mandel(row_count, col_count, max_iterations) { }

  void Evaluate() {
    // iterate over image and compute mandel for each point
    MandelParameters p = GetParameters();

    for (int i = 0; i < p.row_count(); ++i) {
      for (int j = 0; j < p.col_count(); ++j) {
        //auto c = MandelParameters::ComplexF(p.ScaleRow(i), p.ScaleCol(j));
	ComplexF c= {p.ScaleRow(i), p.ScaleCol(j)};
        SetValue(i, j, p.Point(c));
      }
    }
  }
};

__global__
void mandel(int* b, const MandelParameters* p, const int rows, const int cols) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  int j = blockDim.y * blockIdx.y + threadIdx.y;
  if (i < rows && j < cols)
    b[i * cols + j] = p->Point({p->ScaleRow(i), p->ScaleCol(j)});
}

class MandelParallel : public Mandel {
public:
  MandelParallel(int row_count, int col_count, int max_iterations)
    : Mandel(row_count, col_count, max_iterations) { }

  double Evaluate() {
    // iterate over image and check if each point is in mandelbrot set
    MandelParameters p = GetParameters();

    const int rows = p.row_count();
    const int cols = p.col_count();

    //buffer<int, 2> data_buf(data(), range<2>(rows, cols));
    int *data_buf;
    cudaMalloc((void**)&data_buf, rows * cols * sizeof(int));
    cudaMemcpy(data_buf, data(), rows * cols * sizeof(int), cudaMemcpyHostToDevice);

    MandelParameters *p_buf;
    cudaMalloc((void**)&p_buf, sizeof(MandelParameters));
    cudaMemcpy(p_buf, &p, sizeof(MandelParameters), cudaMemcpyHostToDevice);

    int block_x = (rows + THREADS_PER_BLOCK_X - 1)/THREADS_PER_BLOCK_X;
    int block_y = (cols + THREADS_PER_BLOCK_Y - 1)/THREADS_PER_BLOCK_Y;

    cudaDeviceSynchronize();
    common::MyTimer t_ker;

    mandel <<< dim3(block_x, block_y), 
	       dim3(THREADS_PER_BLOCK_X, THREADS_PER_BLOCK_Y) >>> (data_buf, p_buf, rows, cols);

    cudaDeviceSynchronize();
    common::Duration kernel_time = t_ker.elapsed();

    cudaMemcpy(data(), data_buf, rows * cols * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(data_buf);
    cudaFree(p_buf);
    
    return kernel_time.count();
  }
};


