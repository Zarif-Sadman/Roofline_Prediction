================================================================================
PROGRAM: reverse2D-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: main.cu
// RELATIVE PATH: reverse2D-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <random>
#include "reverse.cuh"

template <typename T>
void eval_case(T* d_in, T* h_in, T* d_out, T* h_out, 
               bool rowMajor, bool alongRows,
               int nrows, int ncols, const int repeat)
{ 
  // Debug the reverse of a 8x8 matrix for more details
  printf("\nInput matrix is %s major and reverse along %s\n",
         rowMajor ? "row" : "column", alongRows ? "rows" : "columns" );

  const size_t matrix_size = (size_t)nrows * ncols;
  const size_t elem_size = sizeof(T) * matrix_size;
  cudaMemcpy(d_in, h_in, elem_size, cudaMemcpyHostToDevice);

  long time = 0;
  for (int i = 0; i < repeat; i++)
    time += reverse(d_out, d_in, nrows, ncols, rowMajor, alongRows, 0);
  printf("Average kernel execution time: %f (ms)\n", time * 1e-6f / repeat);

#ifdef DEBUG
  cudaMemcpy(h_out, d_out, elem_size, cudaMemcpyDeviceToHost);
  for (size_t i = 1; i <= matrix_size; i++) {
    printf("%d ", h_out[i-1]);
    if (i % ncols == 0) printf("\n");
  }
#endif
}

template <typename T>
void eval(const int nrows, const int ncols, const int repeat)
{
  const size_t matrix_size = (size_t)nrows * ncols;
  const size_t elem_size = sizeof(T) * matrix_size;

  T *d_in, *d_out;
  T *h_in = (T*) malloc (elem_size);
  T *h_out = (T*) malloc (elem_size);
  cudaMalloc((void**)&d_in, elem_size);
  cudaMalloc((void**)&d_out, elem_size);

  std::default_random_engine generator (123);
  std::uniform_int_distribution<int> distribution(0, 255);
 
#ifdef DEBUG
  printf("Input matrix:\n");
#endif
  for (size_t i = 1; i <= matrix_size; i++) {
    h_in[i-1] = static_cast<T>(distribution(generator));
#ifdef DEBUG
    printf("%d ", h_in[i-1]);
    if (i % ncols == 0) printf("\n");
#endif
  }
 
  // specify the number of test cases
  eval_case(d_in, h_in, d_out, h_out, true, true, nrows, ncols, repeat); 
  eval_case(d_in, h_in, d_out, h_out, true, false, nrows, ncols, repeat); 
  eval_case(d_in, h_in, d_out, h_out, false, true, nrows, ncols, repeat); 
  eval_case(d_in, h_in, d_out, h_out, false, false, nrows, ncols, repeat); 
  
  free(h_in);
  free(h_out);
  cudaFree(d_in);
  cudaFree(d_out);
}

int main(int argc, char* argv[]) {

  if (argc != 4) {
    printf("Usage: ./%s <nrows> <ncols> <iterations>\n", argv[0]);
    return 1;
  }

  const int nrows = atoi(argv[1]);
  const int ncols = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  printf("\nThe size of each matrix element is %zu byte\n", sizeof(unsigned char));
  eval<unsigned char>(nrows, ncols, repeat);
  printf("\nThe size of each matrix element is %zu bytes\n", sizeof(ushort));
  eval<ushort>(nrows, ncols, repeat);
  printf("\nThe size of each matrix element is %zu bytes\n", sizeof(uint));
  eval<uint>(nrows, ncols, repeat);
  printf("\nThe size of each matrix element is %zu bytes\n", sizeof(ulong));
  eval<ulong>(nrows, ncols, repeat);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: reverse.cuh
// RELATIVE PATH: reverse2D-cuda/reverse.cuh
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2019-2024, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#define DI  inline __device__
#define HDI inline __host__ __device__

#include <chrono>
#include <cuda.h>
#include "vectorized.cuh"

template <typename IntType>
constexpr HDI IntType ceildiv(IntType a, IntType b)
{
  return (a + b - 1) / b;
}

template <typename T>
HDI void swapVals(T& a, T& b)
{
  T tmp = a;
  a     = b;
  b     = tmp;
}


template <typename data_t, int veclen_>
__global__
void reverseKernel(data_t* out,
                   const data_t* in,
                   int nrows,
                   int ncols,
                   bool rowMajor,
                   bool alongRows,
                   int len)
{
  typedef TxN_t<data_t, veclen_> VecType;
  int idx = (threadIdx.x + blockIdx.x * blockDim.x) * VecType::Ratio;
  if (idx >= len) return;
  int srcIdx, dstIdx;
  if (!rowMajor && !alongRows) {
    int srcRow = idx % nrows;
    int srcCol = idx / nrows;
    int dstRow = srcRow;
    int dstCol = ncols - srcCol - 1;
    srcIdx     = idx;
    dstIdx     = dstCol * nrows + dstRow;
  } else if (!rowMajor && alongRows) {
    int mod    = ceildiv(nrows, 2);
    int srcRow = idx % mod;
    int srcCol = idx / mod;
    int dstRow = nrows - srcRow - VecType::Ratio;
    int dstCol = srcCol;
    srcIdx     = srcCol * nrows + srcRow;
    dstIdx     = dstCol * nrows + dstRow;
  } else if (rowMajor && !alongRows) {
    int mod    = ceildiv(ncols, 2);
    int srcRow = idx / mod;
    int srcCol = idx % mod;
    int dstRow = srcRow;
    int dstCol = ncols - srcCol - VecType::Ratio;
    srcIdx     = srcCol + srcRow * ncols;
    dstIdx     = dstCol + dstRow * ncols;
  } else {
    int srcRow = idx / ncols;
    int srcCol = idx % ncols;
    int dstRow = nrows - srcRow - 1;
    int dstCol = srcCol;
    srcIdx     = idx;
    dstIdx     = dstCol + dstRow * ncols;
  }
  VecType a, b;
  a.load(in, srcIdx);
  b.load(in, dstIdx);
  // while reversing along coalesced dimension, also reverse the elements
  if ((rowMajor && !alongRows) || (!rowMajor && alongRows)) {
    #pragma unroll
    for (int i = 0; i < VecType::Ratio; ++i) {
      swapVals(a.val.data[i], a.val.data[VecType::Ratio - i - 1]);
      swapVals(b.val.data[i], b.val.data[VecType::Ratio - i - 1]);
    }
  }
  a.store(out, dstIdx);
  b.store(out, srcIdx);
}

template <typename data_t, int veclen_, int TPB>
long reverseImpl(data_t* out,
                 const data_t* in,
                 int nrows,
                 int ncols,
                 bool rowMajor,
                 bool alongRows,
                 cudaStream_t stream)
{
  int len         = alongRows ? ceildiv(nrows, 2) * ncols : nrows * ceildiv(ncols, 2);
  const int nblks = ceildiv(veclen_ ? len / veclen_ : len, TPB);

  auto start = std::chrono::steady_clock::now();

  reverseKernel<data_t, veclen_>
    <<<nblks, TPB, 0, stream>>>(out, in, nrows, ncols, rowMajor, alongRows, len);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  return std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
}

/**
 * @brief Reversal of the input matrix along the specified dimension
 * @tparam data_t data-type upon which the math operation will be performed
 * @tparam TPB threads-per-block in the final kernel launched
 * @param out the output matrix (supports inplace operation)
 * @param in the input matrix
 * @param nrows number of rows in the input matrix
 * @param ncols number of cols in the input matrix
 * @param rowMajor input matrix is row major or not
 * @param alongRows whether to reverse along rows or not
 * @param stream cuda stream where to launch work
 */
template <typename data_t, int TPB = 256>
long reverse(data_t* out,
             const data_t* in,
             int nrows,
             int ncols,
             bool rowMajor,
             bool alongRows,
             cudaStream_t stream)
{
  size_t bytes = (rowMajor ? ncols : nrows) * sizeof(data_t);
  long time;
  if (16 / sizeof(data_t) && bytes % 16 == 0) {
    time = reverseImpl<data_t, 16 / sizeof(data_t), TPB>(
      out, in, nrows, ncols, rowMajor, alongRows, stream);
  } else if (8 / sizeof(data_t) && bytes % 8 == 0) {
    time = reverseImpl<data_t, 8 / sizeof(data_t), TPB>(
      out, in, nrows, ncols, rowMajor, alongRows, stream);
  } else if (4 / sizeof(data_t) && bytes % 4 == 0) {
    time = reverseImpl<data_t, 4 / sizeof(data_t), TPB>(
      out, in, nrows, ncols, rowMajor, alongRows, stream);
  } else if (2 / sizeof(data_t) && bytes % 2 == 0) {
    time = reverseImpl<data_t, 2 / sizeof(data_t), TPB>(
      out, in, nrows, ncols, rowMajor, alongRows, stream);
  } else if (1 / sizeof(data_t)) {
    time = reverseImpl<data_t, 1 / sizeof(data_t), TPB>(
      out, in, nrows, ncols, rowMajor, alongRows, stream);
  } else {
    time = reverseImpl<data_t, 1, TPB>(out, in, nrows, ncols, rowMajor, alongRows, stream);
  }
  return time;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: vectorized.cuh
// RELATIVE PATH: reverse2D-cuda/vectorized.cuh
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2018-2024, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once


#include <cuda_fp16.h>

template <typename math_, int VecLen>
struct IOType {};
template <>
struct IOType<bool, 1> {
  static_assert(sizeof(bool) == sizeof(int8_t), "IOType bool size assumption failed");
  typedef int8_t Type;
};
template <>
struct IOType<bool, 2> {
  typedef int16_t Type;
};
template <>
struct IOType<bool, 4> {
  typedef int32_t Type;
};
template <>
struct IOType<bool, 8> {
  typedef int2 Type;
};
template <>
struct IOType<bool, 16> {
  typedef int4 Type;
};
template <>
struct IOType<int8_t, 1> {
  typedef int8_t Type;
};
template <>
struct IOType<int8_t, 2> {
  typedef int16_t Type;
};
template <>
struct IOType<int8_t, 4> {
  typedef int32_t Type;
};
template <>
struct IOType<int8_t, 8> {
  typedef int2 Type;
};
template <>
struct IOType<int8_t, 16> {
  typedef int4 Type;
};
template <>
struct IOType<uint8_t, 1> {
  typedef uint8_t Type;
};
template <>
struct IOType<uint8_t, 2> {
  typedef uint16_t Type;
};
template <>
struct IOType<uint8_t, 4> {
  typedef uint32_t Type;
};
template <>
struct IOType<uint8_t, 8> {
  typedef uint2 Type;
};
template <>
struct IOType<uint8_t, 16> {
  typedef uint4 Type;
};
template <>
struct IOType<int16_t, 1> {
  typedef int16_t Type;
};
template <>
struct IOType<int16_t, 2> {
  typedef int32_t Type;
};
template <>
struct IOType<int16_t, 4> {
  typedef int2 Type;
};
template <>
struct IOType<int16_t, 8> {
  typedef int4 Type;
};
template <>
struct IOType<uint16_t, 1> {
  typedef uint16_t Type;
};
template <>
struct IOType<uint16_t, 2> {
  typedef uint32_t Type;
};
template <>
struct IOType<uint16_t, 4> {
  typedef uint2 Type;
};
template <>
struct IOType<uint16_t, 8> {
  typedef uint4 Type;
};
template <>
struct IOType<__half, 1> {
  typedef __half Type;
};
template <>
struct IOType<__half, 2> {
  typedef __half2 Type;
};
template <>
struct IOType<__half, 4> {
  typedef uint2 Type;
};
template <>
struct IOType<__half, 8> {
  typedef uint4 Type;
};
template <>
struct IOType<__half2, 1> {
  typedef __half2 Type;
};
template <>
struct IOType<__half2, 2> {
  typedef uint2 Type;
};
template <>
struct IOType<__half2, 4> {
  typedef uint4 Type;
};
template <>
struct IOType<int32_t, 1> {
  typedef int32_t Type;
};
template <>
struct IOType<int32_t, 2> {
  typedef uint2 Type;
};
template <>
struct IOType<int32_t, 4> {
  typedef uint4 Type;
};
template <>
struct IOType<uint32_t, 1> {
  typedef uint32_t Type;
};
template <>
struct IOType<uint32_t, 2> {
  typedef uint2 Type;
};
template <>
struct IOType<uint32_t, 4> {
  typedef uint4 Type;
};
template <>
struct IOType<float, 1> {
  typedef float Type;
};
template <>
struct IOType<float, 2> {
  typedef float2 Type;
};
template <>
struct IOType<float, 4> {
  typedef float4 Type;
};
template <>
struct IOType<int64_t, 1> {
  typedef int64_t Type;
};
template <>
struct IOType<int64_t, 2> {
  typedef uint4 Type;
};
template <>
struct IOType<uint64_t, 1> {
  typedef uint64_t Type;
};
template <>
struct IOType<uint64_t, 2> {
  typedef uint4 Type;
};
template <>
struct IOType<unsigned long long, 1> {
  typedef unsigned long long Type;
};
template <>
struct IOType<unsigned long long, 2> {
  typedef uint4 Type;
};
template <>
struct IOType<double, 1> {
  typedef double Type;
};
template <>
struct IOType<double, 2> {
  typedef double2 Type;
};

/**
 * @struct TxN_t
 *
 * @brief Internal data structure that is used to define a facade for vectorized
 * loads/stores across the most common POD types. The goal of this file is to
 * provide with CUDA programmers, an easy way to have compiler issue vectorized
 * load or store instructions to memory (either global or shared). Vectorized
 * accesses to memory are important as they'll utilize its resources
 * efficiently,
 * when compared to their non-vectorized counterparts. Obviously, for whatever
 * reasons if one is unable to issue such vectorized operations, one can always
 * fallback to using POD types.
 *
 * Concept of vectorized accesses : Threads process multiple elements
 * to speed up processing. These are loaded in a single read thanks
 * to type promotion. It is then reinterpreted as a vector elements
 * to perform the kernel's work.
 *
 * Caution : vectorized accesses requires input addresses to be memory aligned
 * according not to the input type but to the promoted type used for reading.
 *
 * Example demonstrating the use of load operations, performing math on such
 * loaded data and finally storing it back.
 * @code{.cu}
 * TxN_t<uint8_t,8> mydata1, mydata2;
 * int idx = (threadIdx.x + (blockIdx.x * blockDim.x)) * mydata1.Ratio;
 * mydata1.load(ptr1, idx);
 * mydata2.load(ptr2, idx);
 * #pragma unroll
 * for(int i=0;i<mydata1.Ratio;++i) {
 *     mydata1.val.data[i] += mydata2.val.data[i];
 * }
 * mydata1.store(ptr1, idx);
 * @endcode
 *
 * By doing as above, the interesting thing is that the code effectively remains
 * almost the same, in case one wants to upgrade to TxN_t<uint16_t,16> type.
 * Only change required is to replace variable declaration appropriately.
 *
 * Obviously, it's caller's responsibility to take care of pointer alignment!
 *
 * @tparam math_ the data-type in which the compute/math needs to happen
 * @tparam veclen_ the number of 'math_' types to be loaded/stored per
 * instruction
 */
template <typename math_, int veclen_>
struct TxN_t {
  /** underlying math data type */
  typedef math_ math_t;
  /** internal storage data type */
  typedef typename IOType<math_t, veclen_>::Type io_t;

  /** defines the number of 'math_t' types stored by this struct */
  static const int Ratio = veclen_;

  struct alignas(io_t) {
    /** the vectorized data that is used for subsequent operations */
    math_t data[Ratio];
  } val;

  __device__ auto* vectorized_data() { return reinterpret_cast<io_t*>(val.data); }

  ///@todo: add default constructor

  /**
   * @brief Fill the contents of this structure with a constant value
   * @param _val the constant to be filled
   */
  DI void fill(math_t _val)
  {
#pragma unroll
    for (int i = 0; i < Ratio; ++i) {
      val.data[i] = _val;
    }
  }

  ///@todo: how to handle out-of-bounds!!?

  /**
   * @defgroup LoadsStores Global/Shared vectored loads or stores
   *
   * @brief Perform vectored loads/stores on this structure
   * @tparam idx_t index data type
   * @param ptr base pointer from where to load (or store) the data. It must
   *  be aligned to 'sizeof(io_t)'!
   * @param idx the offset from the base pointer which will be loaded
   *  (or stored) by the current thread. This must be aligned to 'Ratio'!
   *
   * @note: In case of loads, after a successful execution, the val.data will
   *  be populated with the desired data loaded from the pointer location. In
   * case of stores, the data in the val.data will be stored to that location.
   * @{
   */
  template <typename idx_t = int>
  DI void load(const math_t* ptr, idx_t idx)
  {
    const io_t* bptr   = reinterpret_cast<const io_t*>(&ptr[idx]);
    *vectorized_data() = __ldg(bptr);
  }

  template <typename idx_t = int>
  DI void load(math_t* ptr, idx_t idx)
  {
    io_t* bptr         = reinterpret_cast<io_t*>(&ptr[idx]);
    *vectorized_data() = *bptr;
  }

  template <typename idx_t = int>
  DI void store(math_t* ptr, idx_t idx)
  {
    io_t* bptr = reinterpret_cast<io_t*>(&ptr[idx]);
    *bptr      = *vectorized_data();
  }
  /** @} */
};

/** this is just to keep the compiler happy! */
template <typename math_>
struct TxN_t<math_, 0> {
  typedef math_ math_t;
  static const int Ratio = 1;

  struct {
    math_t data[1];
  } val;

  DI void fill(math_t _val) {}
  template <typename idx_t = int>
  DI void load(const math_t* ptr, idx_t idx)
  {
  }
  template <typename idx_t = int>
  DI void load(math_t* ptr, idx_t idx)
  {
  }
  template <typename idx_t = int>
  DI void store(math_t* ptr, idx_t idx)
  {
  }
};


