================================================================================
PROGRAM: warpsort-cuda
SOURCE FILES: 11
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/11: Comparators.cuh
// RELATIVE PATH: cuda/Comparators.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <cuda.h>

namespace facebook { namespace cuda {

/**
   Prototype:

   ~~~{.cpp}
   template <typename T>
   struct Comparator {
     static __device__ __forceinline__ bool compare(const T lhs, const T rhs);
   };
   ~~~
*/
template <typename T>
struct GreaterThan {
  static __device__ __forceinline__ bool compare(const T lhs, const T rhs) {
    return (lhs > rhs);
  }
};

template <typename T>
struct LessThan {
  static __device__ __forceinline__ bool compare(const T lhs, const T rhs) {
    return (lhs < rhs);
  }
};

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 2/11: CudaUtils.cuh
// RELATIVE PATH: cuda/CudaUtils.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <cuda.h>

namespace facebook { namespace cuda {

/**
   Computes ceil(a / b)
*/
template <typename T>
__host__ __device__ __forceinline__ constexpr T ceil(T a, T b) {
  return (a + b - 1) / b;
}

/**
   Computes floor(a / b)
*/
template <typename T>
__host__ __device__ __forceinline__ constexpr T floor(T a, T b) {
  return (a - b + 1) / b;
}

/**
   Returns the current thread's warp ID
*/
__device__ __forceinline__ int getWarpId() {
  return threadIdx.x / warpSize;
}

/**
   Returns the number of threads in the current block (linearized).
*/
__device__ __forceinline__ int getThreadsInBlock() {
  return blockDim.x;
}

/**
   Returns the number of warps in the current block (linearized,
   rounded to whole warps).
*/
__device__ __forceinline__ int getWarpsInBlock() {
  return ceil(getThreadsInBlock(), WARP_SIZE);
}


/**
   Return the current thread's lane in the warp
*/
__device__ __forceinline__ int getLaneId() {
  int laneId = threadIdx.x % WARP_SIZE;
  return laneId;
}

/**
   Extract a single bit at `pos` from `val`
*/

__device__ __forceinline__ int getBit(int val, int pos) {
  return (val >> pos) & 0x1;
}

/**
   Returns the index of the most significant 1 bit in `val`.
*/

__device__ __forceinline__ constexpr int getMSB(int val) {
  return
    ((val >= 1024 && val < 2048) ? 10 :
     ((val >= 512) ? 9 :
      ((val >= 256) ? 8 :
       ((val >= 128) ? 7 :
        ((val >= 64) ? 6 :
         ((val >= 32) ? 5 :
          ((val >= 16) ? 4 :
           ((val >= 8) ? 3 :
            ((val >= 4) ? 2 :
             ((val >= 2) ? 1 :
              ((val == 1) ? 0 : -1)))))))))));
}

} }  // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 3/11: DeviceTensor-inl.cuh
// RELATIVE PATH: cuda/DeviceTensor-inl.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <assert.h>
#include <sstream>

#ifndef __CUDA_ARCH__
// host code
#include <stdexcept>
#endif

namespace facebook { namespace cuda {

namespace detail {

template <typename T, int N>
__host__ __device__ void copy(T to[N], T from[N]) {
  for (int i = 0; i < N; ++i) {
    to[i] = from[i];
  }
}

} // namespace detail

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__
DeviceTensor<T, Dim, IndexT, PtrTraits>::DeviceTensor()
    : data_(NULL) {
  static_assert(Dim > 0, "Dimension is a positive number");

  for (int i = 0; i < Dim; ++i) {
    size_[i] = 0;
    stride_[i] = (IndexT) 1;
  }
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__
DeviceTensor<T, Dim, IndexT, PtrTraits>::
DeviceTensor(DataPtrType data, const IndexT sizes[Dim])
    : data_(data) {
  static_assert(Dim > 0, "Dimension is a positive number");

  for (int i = 0; i < Dim; ++i) {
    size_[i] = sizes[i];
  }

  stride_[Dim - 1] = (IndexT) 1;
  for (int i = Dim - 2; i >= 0; --i) {
    stride_[i] = stride_[i + 1] * sizes[i + 1];
  }
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__
DeviceTensor<T, Dim, IndexT, PtrTraits>::DeviceTensor(DataPtrType data,
                                                      const IndexT sizes[Dim],
                                                      const IndexT strides[Dim])
    : data_(data) {
  static_assert(Dim > 0, "Dimension is a positive number");

  for (int i = 0; i < Dim; ++i) {
    size_[i] = sizes[i];
    stride_[i] = strides[i];
  }
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int OtherDim>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isSameSize(
  const DeviceTensor<T, OtherDim, IndexT, PtrTraits>& rhs) const {
  if (Dim != OtherDim) {
    return false;
  }

  for (int i = 0; i < Dim; ++i) {
    if (size_[i] != rhs.size_[i]) {
      return false;
    }
  }

  return true;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int OtherDim>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isSameSizeAndStride(
  const DeviceTensor<T, OtherDim, IndexT, PtrTraits>& rhs) const {
  if (!isSameSize(rhs)) {
    return false;
  }

  for (int i = 0; i < Dim; ++i) {
    if (stride_[i] != rhs.stride_[i]) {
      return false;
    }
  }

  return true;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
std::string
DeviceTensor<T, Dim, IndexT, PtrTraits>::toString() const {
  std::stringstream ss;

  ss << "sizes: [";
  for (int i = 0; i < Dim; ++i) {
    ss << getSize(i);

    if (i < Dim - 1) {
      ss << ", ";
    }
  }

  ss << "]  strides: [";

  for (int i = 0; i < Dim; ++i) {
    ss << getStride(i);

    if (i < Dim - 1) {
      ss << ", ";
    }
  }

  ss << "]";
  return ss.str();
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <typename U>
__host__ __device__ DeviceTensor<U, Dim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::cast() {
  static_assert(sizeof(U) == sizeof(T), "Data types mismatch");

  return DeviceTensor<U, Dim, IndexT, PtrTraits>(
    reinterpret_cast<U*>(data_), size_, stride_);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <typename U>
__host__ __device__ const DeviceTensor<U, Dim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::cast() const {
  static_assert(sizeof(U) == sizeof(T), "Data types mismatch");

  return DeviceTensor<U, Dim, IndexT, PtrTraits>(reinterpret_cast<U*>(data_),
                                                 size_,
                                                 stride_);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ long
DeviceTensor<T, Dim, IndexT, PtrTraits>::numElements() const {
  long size = getSize(0);

  for (int i = 1; i < Dim; ++i) {
    size *= getSize(i);
  }

  return size;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
void
DeviceTensor<T, Dim, IndexT, PtrTraits>::
permuteDims(const std::vector<int>& perm) {
  // This only works for contiguous tensors since strides are
  // recomputed
#ifndef __CUDA_ARCH__
  if (perm.size() != Dim) {
    throw std::invalid_argument("Permutation list must be of the same size "
                                "as our dimension");
  }

  if (getStride(Dim - 1) != (IndexT) 1) {
    throw std::invalid_argument("Innermost dimension must have stride 1");
  }

  for (int i = 0; i < Dim; ++i) {
    if (!isContiguousDim(i)) {
      throw std::invalid_argument("All dimensions must be contiguous");
    }
  }
#endif

  // Permute
  IndexT newSizes[Dim];
  IndexT newStrides[Dim];
  for (int i = 0; i < Dim; ++i) {
    newSizes[i] = getSize(perm[i]);
  }

  newStrides[Dim - 1] = 1;
  for (int i = Dim - 2; i >= 0; --i) {
    newStrides[i] = newStrides[i + 1] * newSizes[i + 1];
  }

  detail::copy<IndexT, Dim>(size_, newSizes);
  detail::copy<IndexT, Dim>(stride_, newStrides);

  // Output sanity check
  for (int i = 0; i < Dim; ++i) {
    assert(isContiguousDim(i));
  }
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isContiguous() const {
  long prevSize = 1;

  for (int i = Dim - 1; i >= 0; --i) {
    if (getSize(i) != (IndexT) 1) {
      if (getStride(i) == prevSize) {
        prevSize *= getSize(i);
      } else {
        return false;
      }
    }
  }

  return true;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isConsistentlySized(int i) const {
  if (i == 0 && getStride(i) > 0 && getSize(i) > 0) {
    return true;
  } else if ((i > 0) && (i < Dim) && (getStride(i) > 0) &&
             ((getStride(i - 1) / getStride(i)) >= getSize(i))) {
    return true;
  }

  return false;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isConsistentlySized() const {
  for (int i = 0; i < Dim; ++i) {
    if (!isConsistentlySized(i)) {
      return false;
    }
  }

  return true;
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ bool
DeviceTensor<T, Dim, IndexT, PtrTraits>::isContiguousDim(int i) const {
  return (i == Dim - 1) || // just in case
    ((i < Dim - 1) &&
     ((getStride(i) / getStride(i + 1)) == getSize(i + 1)));
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ DeviceTensor<T, Dim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::transpose(int dim1, int dim2) const {
#ifdef __CUDA_ARCH__
  // Device code
  assert(dim1 >= 0 && dim1 < Dim);
  assert(dim1 >= 0 && dim2 < Dim);
#else
  // Host code
  if (dim1 < 0 || dim1 >= Dim) {
    throw std::invalid_argument("dim1 out of bounds");
  }

  if (dim2 < 0 || dim2 >= Dim) {
    throw std::invalid_argument("dim2 out of bounds");
  }
#endif

  IndexT newSize[Dim];
  IndexT newStride[Dim];

  for (int i = 0; i < Dim; ++i) {
    newSize[i] = size_[i];
    newStride[i] = stride_[i];
  }

  IndexT tmp = newSize[dim1];
  newSize[dim1] = newSize[dim2];
  newSize[dim2] = tmp;

  tmp = newStride[dim1];
  newStride[dim1] = newStride[dim2];
  newStride[dim2] = tmp;

  return DeviceTensor<T, Dim, IndexT, PtrTraits>(data_, newSize, newStride);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int NewDim>
__host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::upcastOuter() {
  // Can only create tensors of greater dimension
  static_assert(NewDim > Dim, "Can only create tensors of greater dimension");

  IndexT newSize[NewDim];
  IndexT newStride[NewDim];

  int shift = NewDim - Dim;

  for (int i = 0; i < NewDim; ++i) {
    if (i < shift) {
      // These are the extended dimensions
      newSize[i] = (IndexT) 1;
      newStride[i] = size_[0] * stride_[0];
    } else {
      // Shift the remaining dimensions
      newSize[i] = size_[i - shift];
      newStride[i] = stride_[i - shift];
    }
  }

  return DeviceTensor<T, NewDim, IndexT, PtrTraits>(data_, newSize, newStride);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int NewDim>
__host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::upcastInner() {
  // Can only create tensors of greater dimension
  static_assert(NewDim > Dim, "Can only create tensors of greater dimension");

  IndexT newSize[NewDim];
  IndexT newStride[NewDim];

  for (int i = 0; i < NewDim; ++i) {
    if (i < Dim) {
      // Existing dimensions get copied over
      newSize[i] = size_[i];
      newStride[i] = stride_[i];
    } else {
      // Extended dimensions
      newSize[i] = (IndexT) 1;
      newStride[i] = (IndexT) 1;
    }
  }

  return DeviceTensor<T, NewDim, IndexT, PtrTraits>(data_, newSize, newStride);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int NewDim>
__host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::downcastOuter() {
  // Can only create tensors of lesser dimension
  static_assert(NewDim < Dim, "Can only create tensors of lesser dimension");

  // We can't downcast non-contiguous tensors, since it leaves
  // garbage data in the tensor. The tensor needs to be contiguous
  // in all of the dimensions we are collapsing (no padding in
  // them).
  for (int i = 0; i < Dim - NewDim; ++i) {
    bool cont = isContiguousDim(i);
#ifdef __CUDA_ARCH__
    // Device code
    assert(cont);
#else
    // Host code
    if (!cont) {
      throw std::invalid_argument("Can only downcast contiguous tensors");
    }
#endif
  }

  IndexT newSize[NewDim];
  IndexT newStride[NewDim];

  int ignoredDims = Dim - NewDim;
  IndexT collapsedSize = 1;

  for (int i = 0; i < Dim; ++i) {
    if (i < ignoredDims) {
      // Collapse these dimensions
      collapsedSize *= getSize(i);
    } else {
      // Non-collapsed dimensions
      if (i == ignoredDims) {
        // This is the first non-collapsed dimension
        newSize[i - ignoredDims] = collapsedSize * getSize(i);
      } else {
        // Subsequent non-collapsed dimensions
        newSize[i - ignoredDims] = getSize(i);
      }

      newStride[i - ignoredDims] = getStride(i);
    }
  }

  return DeviceTensor<T, NewDim, IndexT, PtrTraits>(
    data_, newSize, newStride);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int NewDim>
__host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::downcastInner() {
  // Can only create tensors of lesser dimension
  static_assert(NewDim < Dim, "Can only create tensors of lesser dimension");

  // We can't downcast non-contiguous tensors, since it leaves
  // garbage data in the tensor. The tensor needs to be contiguous
  // in all of the dimensions we are collapsing (no padding in
  // them).
  for (int i = NewDim; i < Dim; ++i) {
    bool cont = isContiguousDim(i);
#ifdef __CUDA_ARCH__
    // Device code
    assert(cont);
#else
    // Host code
    if (!cont) {
      throw std::invalid_argument("Can only downcast contiguous tensors");
    }
#endif
  }

  IndexT newSize[NewDim];
  IndexT newStride[NewDim];

  IndexT collapsedSize = 1;

  for (int i = Dim - 1; i >= 0; --i) {
    if (i >= NewDim) {
      // Collapse these dimensions
      collapsedSize *= getSize(i);
    } else {
      // Non-collapsed dimensions
      if (i == NewDim - 1) {
        // This is the first non-collapsed dimension
        newSize[i] = collapsedSize * getSize(i);
        newStride[i] = getStride(Dim - 1);
      } else {
        // Subsequent non-collapsed dimensions
        newSize[i] = getSize(i);
        newStride[i] = getStride(i);
      }
    }
  }

  return DeviceTensor<T, NewDim, IndexT, PtrTraits>(data_, newSize, newStride);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int SubDim>
__host__ __device__ DeviceTensor<T, SubDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::view(DataPtrType at) {
  static_assert(SubDim >= 1 && SubDim < Dim, "subDim out of range");

  IndexT viewSizes[SubDim];
  IndexT viewStrides[SubDim];

  for (int i = 0; i < SubDim; ++i) {
    viewSizes[i] = size_[Dim - SubDim + i];
    viewStrides[i] = stride_[Dim - SubDim + i];
  }

  return DeviceTensor<T, SubDim, IndexT, PtrTraits>(at, viewSizes, viewStrides);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
template <int SubDim>
__host__ __device__ DeviceTensor<T, SubDim, IndexT, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::view() {
  return view<SubDim>(data_);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
void
DeviceTensor<T, Dim, IndexT, PtrTraits>::zero(cudaStream_t stream) {
#ifndef __CUDA_ARCH__
  if (!isContiguous()) {
    throw std::invalid_argument("fillAsync only works on contiguous data");
  }
#endif

  cudaMemsetAsync(data(), 0, numElements() * sizeof(T), stream);
}

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 4/11: DeviceTensor.cuh
// RELATIVE PATH: cuda/DeviceTensor.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <iostream>
#include <string>
#include <vector>
#include <cuda.h>

namespace facebook { namespace cuda {

/// Our tensor type
template <typename T,
          int Dim,
          typename IndexT,
          template <typename U> class PtrTraits>
class DeviceTensor;

/// Type of a subspace of a tensor
namespace detail {
template <typename TensorType,
          int SubDim,
          template <typename U> class PtrTraits>
class DeviceSubTensor;
}

template <typename T>
struct RestrictPtrTraits {
  typedef T* __restrict__ PtrType;
};

template <typename T>
struct DefaultPtrTraits {
  typedef T* PtrType;
};

/**
   Templated multi-dimensional array that supports strided access of
   elements. Main access is through `operator[]`; e.g.,
   `tensor[x][y][z]`.

- `T` is the contained type (e.g., `float`)
- `Dim` is the tensor rank
- `IndexT` is the integer type used for size/stride arrays, and for
- all indexing math. Default is `int`, but for large tensors, `long`
- can be used instead.
- `PtrTraits` are traits applied to our data pointer (T*). By default,
- this is just T*, but RestrictPtrTraits can be used to apply T*
- __restrict__ for alias-free analysis.
*/
template <typename T,
          int Dim,
          typename IndexT = int,
          template <typename U> class PtrTraits = DefaultPtrTraits>
class DeviceTensor {
 public:
  enum { NumDim = Dim };
  typedef T DataType;
  typedef IndexT IndexType;
  typedef typename PtrTraits<T>::PtrType DataPtrType;
  typedef DeviceTensor<T, Dim, IndexT, PtrTraits> TensorType;

  /// Default constructor
  __host__ __device__ DeviceTensor();

  /// Constructor that calculates strides with no padding
  __host__ __device__ DeviceTensor(DataPtrType data,
                                   const IndexT sizes[Dim]);

  /// Constructor that takes arbitrary size/stride arrays
  __host__ __device__ DeviceTensor(DataPtrType data,
                                   const IndexT sizes[Dim],
                                   const IndexT strides[Dim]);

  /// Returns true if the two tensors are of the same dimensionality
  /// and size.
  template <int OtherDim>
  __host__ __device__ bool
  isSameSize(
    const DeviceTensor<T, OtherDim, IndexT, PtrTraits>& rhs) const;

  /// Returns true if the two tensors are of the same dimensionality,
  /// size and stride.
  template <int OtherDim>
  __host__ __device__ bool
  isSameSizeAndStride(
    const DeviceTensor<T, OtherDim, IndexT, PtrTraits>& rhs) const;

  /// Produces a string containing our size and stride array contents;
  /// for debugging purposes
  std::string toString() const;

  /// Cast to a tensor of a different type of the same size and stride
  template <typename U>
  __host__ __device__ DeviceTensor<U, Dim, IndexT, PtrTraits> cast();

  template <typename U>
  __host__ __device__
  const DeviceTensor<U, Dim, IndexT, PtrTraits> cast() const;

  /// Returns a raw pointer to the start of our data.
  __host__ __device__ __forceinline__ DataPtrType data() {
    return data_;
  }

  /// Returns a raw pointer to the start of our data (const).
  __host__ __device__ __forceinline__
  const DataPtrType data() const {
    return data_;
  }

  /// Cast to a different datatype
  template <typename U>
  __host__ __device__ __forceinline__
  typename PtrTraits<U>::PtrType dataAs() {
    return reinterpret_cast<typename PtrTraits<U>::PtrType>(data_);
  }

  /// Cast to a different datatype
  template <typename U>
  __host__ __device__ __forceinline__
  const typename PtrTraits<const U>::PtrType dataAs() const {
    return reinterpret_cast<typename PtrTraits<const U>::PtrType>(data_);
  }

  /// Returns a read/write view of a portion of our tensor.
  __host__ __device__ __forceinline__
  detail::DeviceSubTensor<TensorType, Dim - 1, PtrTraits>
    operator[](IndexT);

  /// Returns a read/write view of a portion of our tensor (const).
  __host__ __device__ __forceinline__
  const detail::DeviceSubTensor<TensorType, Dim - 1, PtrTraits>
    operator[](IndexT) const;

  /// Returns the size of a given dimension, `[0, Dim - 1]`. No bounds
  /// checking.
  __host__ __device__ __forceinline__ int getSize(int i) const {
    return size_[i];
  }

  /// Returns the stride of a given dimension, `[0, Dim - 1]`. No bounds
  /// checking.
  __host__ __device__ __forceinline__ int getStride(int i) const {
    return stride_[i];
  }

  /// Returns the total number of elements contained within our data
  /// (product of `getSize(i)`)
  __host__ __device__ long numElements() const;

  /// Returns the size array.
  __host__ __device__ __forceinline__ const IndexT* sizes() const {
    return size_;
  }

  /// Returns the stride array.
  __host__ __device__ __forceinline__ const IndexT* strides() const {
    return stride_;
  }

  /// Limited form of resize by permutation, make sure your permutation array
  /// is legit. Only works for contiguous tensors.
  void permuteDims(const std::vector<int>& perm);

  /// Returns true if there is no padding within the tensor and no
  /// re-ordering of the dimensions.
  /// ~~~
  /// (stride(i) == size(i + 1) * stride(i + 1))
  /// ~~~
  __host__ __device__ bool isContiguous() const;

  /// Returns whether a given dimension has only increasing stride
  /// from the previous dimension. A tensor that was permuted by
  /// exchanging size and stride only will fail this check.
  /// If `i == 0` just check `size > 0`. Returns `false` if `stride` is `<= 0`.
  __host__ __device__ bool isConsistentlySized(int i) const;

  // Returns whether at each dimension `stride <= size`.
  // If this is not the case then iterating once over the size space will
  // touch the same memory locations multiple times.
  __host__ __device__ bool isConsistentlySized() const;

  /// Returns true if the given dimension index has no padding
  __host__ __device__ bool isContiguousDim(int i) const;

  /// Returns a tensor of the same dimension after transposing the two
  /// dimensions given. Does not actually move elements; transposition
  /// is made by permuting the size/stride arrays.
  __host__ __device__ DeviceTensor<T, Dim, IndexT, PtrTraits>
  transpose(int dim1, int dim2) const;

  /// Upcast a tensor of dimension `D` to some tensor of dimension
  /// D' > D by padding the leading dimensions by 1
  /// e.g., upcasting a 2-d tensor `[2][3]` to a 4-d tensor `[1][1][2][3]`
  template <int NewDim>
  __host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits> upcastOuter();

  /// Upcast a tensor of dimension `D` to some tensor of dimension
  /// D' > D by padding the lowest/most varying dimensions by 1
  /// e.g., upcasting a 2-d tensor `[2][3]` to a 4-d tensor `[2][3][1][1]`
  template <int NewDim>
  __host__ __device__ DeviceTensor<T, NewDim, IndexT, PtrTraits> upcastInner();

  /// Downcast a tensor of dimension `D` to some tensor of dimension
  /// D' < D by collapsing the leading dimensions. asserts if there is
  /// padding on the leading dimensions.
  template <int NewDim>
  __host__ __device__
  DeviceTensor<T, NewDim, IndexT, PtrTraits> downcastOuter();

  /// Downcast a tensor of dimension `D` to some tensor of dimension
  /// D' < D by collapsing the leading dimensions. asserts if there is
  /// padding on the leading dimensions.
  template <int NewDim>
  __host__ __device__
  DeviceTensor<T, NewDim, IndexT, PtrTraits> downcastInner();

  /// Returns a tensor that is a view of the `SubDim`-dimensional slice
  /// of this tensor, starting at `at`.
  template <int SubDim>
  __host__ __device__ DeviceTensor<T, SubDim, IndexT, PtrTraits>
  view(DataPtrType at);

  /// Returns a tensor that is a view of the `SubDim`-dimensional slice
  /// of this tensor, starting where our data begins
  template <int SubDim>
  __host__ __device__ DeviceTensor<T, SubDim, IndexT, PtrTraits>
  view();

  /// Zeroes out the tensor asynchronously. Asserts if the contents
  /// in question are not contiguous.
  void zero(cudaStream_t stream = 0);

 private:
  /// Raw pointer to where the tensor data begins
  DataPtrType data_;

  /// Array of strides (in sizeof(T) terms) per each dimension
  IndexT stride_[Dim];

  /// Size per each dimension
  IndexT size_[Dim];
};

namespace detail {

/// Specialization for a view of a single value (0-dimensional)
template <typename TensorType, template <typename U> class PtrTraits>
class DeviceSubTensor<TensorType, 0, PtrTraits> {
 public:
  __host__ __device__ DeviceSubTensor<TensorType, 0, PtrTraits>
  operator=(typename TensorType::DataType val) {
    *data_ = val;
    return *this;
  }

  // operator T&
  __host__ __device__ operator typename TensorType::DataType&() {
    return *data_;
  }

  // const operator T& returning const T&
  __host__ __device__ operator const typename TensorType::DataType&() const {
    return *data_;
  }

  // operator& returning T*
  __host__ __device__ typename TensorType::DataType* operator&() {
    return data_;
  }

  // const operator& returning const T*
  __host__ __device__ const typename TensorType::DataType* operator&() const {
    return data_;
  }

  /// Returns a raw accessor to our slice.
  __host__ __device__ __forceinline__ typename TensorType::DataPtrType data() {
    return data_;
  }

  /// Returns a raw accessor to our slice (const).
  __host__ __device__ __forceinline__
  const typename TensorType::DataPtrType data() const {
    return data_;
  }

  /// Cast to a different datatype.
  template <typename T>
  __host__ __device__ T& as() {
    return *dataAs<T>();
  }

  /// Cast to a different datatype (const).
  template <typename T>
  __host__ __device__ const T& as() const {
    return *dataAs<T>();
  }

  /// Cast to a different datatype
  template <typename T>
  __host__ __device__ __forceinline__
  typename PtrTraits<T>::PtrType dataAs() {
    return reinterpret_cast<typename PtrTraits<T>::PtrType>(data_);
  }

  /// Cast to a different datatype (const)
  template <typename T>
  __host__ __device__ __forceinline__
  typename PtrTraits<const T>::PtrType dataAs() const {
    return reinterpret_cast<typename PtrTraits<const T>::PtrType>(data_);
  }

  /// Use the texture cache for reads
  __device__ __forceinline__ typename TensorType::DataType ldg() const {
#if __CUDA_ARCH__ >= 350
    return __ldg(data_);
#else
    return *data_;
#endif
  }

  /// Use the texture cache for reads; cast as a particular type
  template <typename T>
  __device__ __forceinline__ T ldgAs() const {
#if __CUDA_ARCH__ >= 350
    return __ldg(dataAs<T>());
#else
    return as<T>();
#endif
  }

  private:
  /// One dimension greater can create us
  friend class DeviceSubTensor<TensorType, 1, PtrTraits>;

  /// Our parent tensor can create us
  friend class DeviceTensor<typename TensorType::DataType,
                            1,
                            typename TensorType::IndexType,
                            PtrTraits>;

  __host__ __device__ __forceinline__ DeviceSubTensor(
    TensorType& t,
    typename TensorType::DataPtrType data)
      : tensor_(t),
        data_(data) {
  }

  /// The tensor we're referencing
  TensorType& tensor_;

  /// Where our value is located
  typename TensorType::DataPtrType const data_;
};

/// A `SubDim`-rank slice of a parent DeviceTensor
template <typename TensorType,
          int SubDim,
          template <typename U> class PtrTraits>
class DeviceSubTensor {
 public:
  /// Returns a view of the data located at our offset (the dimension
  /// `SubDim` - 1 tensor).
  __host__ __device__ __forceinline__
  DeviceSubTensor<TensorType, SubDim - 1, PtrTraits>
    operator[](typename TensorType::IndexType index) {
    return DeviceSubTensor<TensorType, SubDim - 1, PtrTraits>(
      tensor_,
      data_ + index * tensor_.getStride(TensorType::NumDim - SubDim));
  }

  /// Returns a view of the data located at our offset (the dimension
  /// `SubDim` - 1 tensor) (const).
  __host__ __device__ __forceinline__
  const DeviceSubTensor<TensorType, SubDim - 1, PtrTraits>
    operator[](typename TensorType::IndexType index) const {
    return DeviceSubTensor<TensorType, SubDim - 1, PtrTraits>(
      tensor_,
      data_ + index * tensor_.getStride(TensorType::NumDim - SubDim));
  }

  // operator& returning T*
  __host__ __device__ typename TensorType::DataType* operator&() {
    return data_;
  }

  // const operator& returning const T*
  __host__ __device__ const typename TensorType::DataType* operator&() const {
    return data_;
  }

  /// Returns a raw accessor to our slice.
  __host__ __device__ __forceinline__ typename TensorType::DataPtrType data() {
    return data_;
  }

  /// Returns a raw accessor to our slice (const).
  __host__ __device__ __forceinline__
  const typename TensorType::DataPtrType data() const {
    return data_;
  }

    /// Cast to a different datatype.
  template <typename T>
  __host__ __device__ T& as() {
    return *dataAs<T>();
  }

  /// Cast to a different datatype (const).
  template <typename T>
  __host__ __device__ const T& as() const {
    return *dataAs<T>();
  }

  /// Cast to a different datatype
  template <typename T>
  __host__ __device__ __forceinline__
  typename PtrTraits<T>::PtrType dataAs() {
    return reinterpret_cast<typename PtrTraits<T>::PtrType>(data_);
  }

  /// Cast to a different datatype (const)
  template <typename T>
  __host__ __device__ __forceinline__
  typename PtrTraits<const T>::PtrType dataAs() const {
    return reinterpret_cast<typename PtrTraits<const T>::PtrType>(data_);
  }

  /// Use the texture cache for reads
  __device__ __forceinline__ typename TensorType::DataType ldg() const {
#if __CUDA_ARCH__ >= 350
    return __ldg(data_);
#else
    return *data_;
#endif
  }

  /// Use the texture cache for reads; cast as a particular type
  template <typename T>
  __device__ __forceinline__ T ldgAs() const {
#if __CUDA_ARCH__ >= 350
    return __ldg(dataAs<T>());
#else
    return as<T>();
#endif
  }

  /// Returns a tensor that is a view of the SubDim-dimensional slice
  /// of this tensor, starting where our data begins
  DeviceTensor<typename TensorType::DataType,
               SubDim,
               typename TensorType::IndexType,
               PtrTraits> view() {
    return tensor_.template view<SubDim>(data_);
  }

 private:
  /// One dimension greater can create us
  friend class DeviceSubTensor<TensorType, SubDim + 1, PtrTraits>;

  /// Our parent tensor can create us
  friend class
  DeviceTensor<typename TensorType::DataType,
               TensorType::NumDim,
               typename TensorType::IndexType,
               PtrTraits>;

  __host__ __device__ __forceinline__ DeviceSubTensor(
    TensorType& t,
    typename TensorType::DataPtrType data)
      : tensor_(t),
        data_(data) {
  }

  /// The tensor we're referencing
  TensorType& tensor_;

  /// The start of our sub-region
  typename TensorType::DataPtrType const data_;
};

} // namespace detail

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ __forceinline__
detail::DeviceSubTensor<DeviceTensor<T, Dim, IndexT, PtrTraits>,
                        Dim - 1, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::operator[](IndexT index) {
  return detail::DeviceSubTensor<TensorType, Dim - 1, PtrTraits>(
    detail::DeviceSubTensor<TensorType, Dim, PtrTraits>(
      *this, data_)[index]);
}

template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
__host__ __device__ __forceinline__
const detail::DeviceSubTensor<DeviceTensor<T, Dim, IndexT, PtrTraits>,
                              Dim - 1, PtrTraits>
DeviceTensor<T, Dim, IndexT, PtrTraits>::operator[](IndexT index) const {
  return detail::DeviceSubTensor<TensorType, Dim - 1, PtrTraits>(
    detail::DeviceSubTensor<TensorType, Dim, PtrTraits>(
      const_cast<TensorType&>(*this), data_)[index]);
}

/// Streaming operator for logging
template <typename T, int Dim,
          typename IndexT, template <typename U> class PtrTraits>
std::ostream& operator<<(
  std::ostream& os, const DeviceTensor<T, Dim, IndexT, PtrTraits>& t) {
  os << t.toString();
  return os;
}

} } // namespace

#include "cuda/DeviceTensor-inl.cuh"



////////////////////////////////////////////////////////////////////////////////
// FILE 5/11: NumericLimits.cuh
// RELATIVE PATH: cuda/NumericLimits.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <math_constants.h>

namespace facebook { namespace cuda {

/// Numeric limits for CUDA
template <typename T>
struct NumericLimits {};

template<>
struct NumericLimits<float> {
  /// The minimum possible valid float (i.e., not NaN)
  __device__ __forceinline__ static float minPossible() {
    return -CUDART_INF_F;
  }

  /// The maximum possible valid float (i.e., not NaN)
  __device__ __forceinline__ static float maxPossible() {
    return CUDART_INF_F;
  }
};

template<>
struct NumericLimits<int> {
  /// The minimum possible int
  __device__ __forceinline__ static int minPossible() {
    return INT_MIN;
  }

  /// The maximum possible int
  __device__ __forceinline__ static int maxPossible() {
    return INT_MAX;
  }
};

template<>
struct NumericLimits<unsigned int> {
  /// The minimum possible unsigned int
  __device__ __forceinline__ static unsigned int minPossible() {
    return 0;
  }

  /// The maximum possible unsigned int
  __device__ __forceinline__ static unsigned int maxPossible() {
    return UINT_MAX;
  }
};

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 6/11: Pair.cuh
// RELATIVE PATH: cuda/Pair.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include <cuda.h>

namespace facebook { namespace cuda {

/// A simple pair type for CUDA device usage
template <typename K, typename V>
struct Pair {
  __host__ __device__ __forceinline__ Pair() {
  }

  __host__ __device__ __forceinline__ Pair(K key, V value)
      : k(key), v(value) {
  }

  __host__ __device__ __forceinline__ bool
  operator==(const Pair<K, V>& rhs) const {
    return (k == rhs.k) && (v == rhs.v);
  }

  __host__ __device__ __forceinline__ bool
  operator!=(const Pair<K, V>& rhs) const {
    return !operator==(rhs);
  }

  __host__ __device__ __forceinline__ bool
  operator<(const Pair<K, V>& rhs) const {
    return (k < rhs.k) || ((k == rhs.k) && (v < rhs.v));
  }

  __host__ __device__ __forceinline__ bool
  operator>(const Pair<K, V>& rhs) const {
    return (k > rhs.k) || ((k == rhs.k) && (v > rhs.v));
  }

  K k;
  V v;
};

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 7/11: RegisterUtils.cuh
// RELATIVE PATH: cuda/RegisterUtils.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include "cuda/CudaUtils.cuh"
#include "cuda/DeviceTensor.cuh"
#include "cuda/Pair.cuh"
#include "cuda/ShuffleTypes.cuh"

#include <boost/preprocessor/repetition/repeat.hpp>

namespace facebook { namespace cuda {

/// Various utilities for dealing with arrays of values which are
/// maintained in thread-local registers. All accesses are done in such
/// a way such that the index is statically known, which preserves the
/// compiler's ability to allocate the values to registers, as opposed
/// to local memory.
template <typename T, int N>
struct RegisterUtils {
  /// Register shifting: move elements towards the beginning of the
  /// array (towards 0) by `Shift` places:
  /// arr[i] = arr[i + Shift]
  /// The `Shift` elements at the end are left unchanged.
  template <int Shift>
  __device__ __forceinline__ static void shiftLeft(T arr[N]) {
    // e.g., N = 5, Shift = 2:
    // 0 1 2 3 4 becomes =>
    // 2 3 4 3 4 (last are unchanged)
#pragma unroll
    for (int i = 0; i < N - Shift; ++i) {
      arr[i] = arr[i + Shift];
    }
  }

  /// Register shifting: move elements towards the end of the
  /// array (towards N - 1) by `Shift` places:
  /// arr[i] = arr[i - Shift]
  /// The `Shift` elements at the beginning are left unchanged.
  template <int Shift>
  __device__ __forceinline__ static void shiftRight(T arr[N]) {
    // e.g., N = 5, Shift = 2:
    // 0 1 2 3 4 becomes =>
    // 0 1 0 1 2 (first are unchanged)
#pragma unroll
    for (int i = N - 1; i >= Shift; --i) {
      arr[i] = arr[i - Shift];
    }
  }

  /// Register rotation: move elements cyclically towards the beginning
  /// of the array with wrap around (towards 0).
  template <int Rotate>
  __device__ __forceinline__ static void rotateLeft(T arr[N]) {
    T tmp[Rotate];
    // e.g., N = 5, Rotate = 2:
    // 0 1 2 3 4 becomes =>
    // 2 3 4 0 1

    // copy 0 1
#pragma unroll
    for (int i = 0; i < Rotate; ++i) {
      tmp[i] = arr[i];
    }

    // 0 1 2 x x =>
    // 2 3 4 x x
#pragma unroll
    for (int i = 0; i < N - Rotate; ++i) {
      arr[i] = arr[i + Rotate];
    }

    // x x x 3 4 =>
    // x x x 0 1
#pragma unroll
    for (int i = 0; i < Rotate; ++i) {
      arr[N - Rotate + i] = tmp[i];
    }
  }

  /// Register rotation: move elements cyclically towards the end
  /// of the array with wrap around (towards N - 1).
  template <int Rotate>
  __device__ __forceinline__ static void rotateRight(T arr[N]) {
    T tmp[Rotate];
    // e.g., N = 5, Rotate = 2:
    // 0 1 2 3 4 becomes =>
    // 3 4 0 1 2

    // copy 3 4
#pragma unroll
    for (int i = 0; i < Rotate; ++i) {
      tmp[i] = arr[N - Rotate + i];
    }

    // x x 2 3 4 =>
    // x x 0 1 2
#pragma unroll
    for (int i = N - 1; i >= Rotate; --i) {
      arr[i] = arr[i - Rotate];
    }

    // 0 1 x x x =>
    // 3 4 x x x
#pragma unroll
    for (int i = 0; i < Rotate; ++i) {
      arr[i] = tmp[i];
    }
  }
};

/**
   
   Utilities for addressing values held in register arrays, but with a
   dynamic index. For instance, if you had:

   ~~~{.cpp}
   float arr[6];
   int index = calculation();
   arr[index + 1] = doStuffWith(arr[index]);
   ~~~
   
   the dynamic indexing of `arr` with `index` requires that the
   compiler address `arr` in local memory, not registers, removing any
   performance benefit.
   Usually one should use static indexing for register arrays, for
   example:

   ~~~{.cpp}
   #pragma unroll
   for (int i = 0; i < 6; ++i) { arr[i] = foo; }
   ~~~
   
   or

   ~~~{.cpp}
   arr[3] = foo;
   ~~~
   
   in order to allow the compiler to assign registers to `arr`, but
   there are occasions when one needs to dynamically index the array.
   The arrays in question should often be very small (e.g., N = 2-3)
   to avoid any lookup penalty.

   These utilities translate the dynamic request to a static request,
   for array sizes N = 1 to 32.

   So, to take our original case, you'd use it like:

   ~~~{.cpp}
   float arr[6];
   int index = calculation();
   float val = doStuffWith(RegisterUtils<float, 6>::get(arr, index));
   RegisterUtils<float, 6>::set(arr, index + 1, val);
   ~~~
   
   which will preserve the compiler's ability to assign `arr` to
   registers.
*/
template <typename T, int N>
struct RegisterIndexUtils {
  /// Retrieve a single value from our thread-local register array
  __device__ __forceinline__ static T get(const T arr[N], int index);

  /// Set a single value in our thread-local register array
  __device__ __forceinline__ static void set(T arr[N], int index, T val);
};

/// Utilities for warp-wide held register arrays
template <typename T, int N>
struct WarpRegisterUtils {
  /// Broadcast a single value from the warp-wide array `arr`,
  /// considering `index` as an index across the warp threads.
  /// In other words, returns arr[index / warpSize] from lane (index %
  /// warpSize) to all threads in the warp.
  __device__ static T broadcast(const T arr[N], int index) {
    // Figure out which lane
    const int lane = index & (WARP_SIZE - 1);
    const int bucket = index / WARP_SIZE;

    return shfl(RegisterIndexUtils<T, N>::get(arr, bucket), lane);
  }
};

/// Tensor <-> register load/save utils, for managing a set of
/// registers distributed across the warp
template <typename T, int N>
struct WarpRegisterLoaderUtils {
  /// Convenience utility to load values from a 1-d array into
  /// registers using within-warp striding.
  /// Registers for which there is no entry in the array get `fillVal`
  /// as a value
  __device__ static void load(T arr[N],
                              const DeviceTensor<T, 1>& in,
                              const T fill) {
    const int lane = getLaneId();

    for (int i = 0; i < N; ++i) {
      const int offset = lane + i * WARP_SIZE;
      arr[i] = (offset < in.getSize(0)) ? in[offset] : fill;
    }
  }

  /// Convenience utility to save values into a 1-d array from
  /// registers using within-warp striding.
  /// Saves up to `num` values from the registers.
  __device__ static void save(DeviceTensor<T, 1>& out,
                              const T arr[N],
                              const int num) {
    const int lane = getLaneId();

    for (int i = 0; i < N; ++i) {
      const int offset = lane + i * WARP_SIZE;
      if (offset < num) {
        out[offset] = arr[i];
      }
    }
  }
};

/// Tensor <-> register load/save utils for Pair<>, for managing a set
/// of registers distributed across the warp
template <typename K, typename V, int N>
struct WarpRegisterPairLoaderUtils {
  /// Like WarpRegisterUtils<T>::load, but for key/value pair
  /// types. Initializes the value with the source index.
  __device__ static void load(Pair<K, V> arr[N],
                              const DeviceTensor<K, 1>& in,
                              const K keyFill,
                              const V valueFill) {
    const int lane = getLaneId();

    for (int i = 0; i < N; ++i) {
      const int offset = lane + i * WARP_SIZE;
      arr[i] = (offset < in.getSize(0)) ?
        Pair<K, V>(in[offset], offset) : Pair<K, V>(keyFill, valueFill);
    }
  }

  /// Like WarpRegisterUtils<T>::load, but for key/value pair
  /// types. The value for each key is at the corresponding index in
  /// the value array. The arrays are presumed to be the same size.
  __device__ static void load(Pair<K, V> arr[N],
                              const DeviceTensor<K, 1>& key,
                              const DeviceTensor<V, 1>& value,
                              const K keyFill,
                              const V valueFill) {
    const int lane = getLaneId();

    for (int i = 0; i < N; ++i) {
      const int offset = lane + i * WARP_SIZE;
      arr[i] = (offset < key.getSize(0)) ?
        Pair<K, V>(key[offset], value[offset]) : Pair<K, V>(keyFill, valueFill);
    }
  }

  /// Like WarpRegisterUtils<T>::save, but for key/value pair types.
  __device__ static void save(DeviceTensor<K, 1>& key,
                              DeviceTensor<V, 1>& value,
                              const Pair<K, V> arr[N],
                              const int num) {
    const int lane = getLaneId();

    for (int i = 0; i < N; ++i) {
      const int offset = lane + i * WARP_SIZE;

      if (offset < num) {
        key[offset] = arr[i].k;
        value[offset] = arr[i].v;
      }
    }
  }
};

#define GET_CASE(UNUSED1, I, UNUSED2)           \
  case I:                                       \
  return arr[I];

#define SET_CASE(UNUSED1, I, UNUSED2)           \
  case I:                                       \
  arr[I] = val;                                 \
  break;

#define IMPL_REGISTER_ARRAY(N)                                          \
template <typename T>                                                   \
  struct RegisterIndexUtils<T, N> {                                     \
  __device__ __forceinline__ static T get(const T arr[N], int index) {  \
    switch (index) {                                                    \
      BOOST_PP_REPEAT(N, GET_CASE, 0);                                  \
      default:                                                          \
        return T();                                                     \
    };                                                                  \
  }                                                                     \
                                                                        \
  __device__ __forceinline__ static void set(T arr[N], int index, T val) { \
    switch (index) {                                                    \
      BOOST_PP_REPEAT(N, SET_CASE, 0);                                  \
    }                                                                   \
  }                                                                     \
};

#define IMPL_REGISTER_ARRAY_CASE(UNUSED1, I, UNUSED2) IMPL_REGISTER_ARRAY(I);

BOOST_PP_REPEAT(32, IMPL_REGISTER_ARRAY_CASE, 0);

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 8/11: ShuffleTypes.cuh
// RELATIVE PATH: cuda/ShuffleTypes.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include "cuda/Pair.cuh"

#include <cuda.h>

namespace facebook { namespace cuda {

/** @file

    Templated warp shuffles that work for basic and pair types
*/

template <typename T>
__device__ __forceinline__ T
shfl(const T val, int srcLane, int width = WARP_SIZE) {
  return __shfl_sync(0xffffffff, val, srcLane, width);
}

template <typename T>
__device__ __forceinline__ T
shfl_up(const T val, int delta, int width = WARP_SIZE) {
  return __shfl_up_sync(0xffffffff, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T
shfl_down(const T val, int delta, int width = WARP_SIZE) {
  return __shfl_down_sync(0xffffffff, val, delta, width);
}

template <typename T>
__device__ __forceinline__ T
shfl_xor(const T val, int laneMask, int width = WARP_SIZE) {
  return __shfl_xor_sync(0xffffffff, val, laneMask, width);
}

template <typename K, typename V>
__device__ __forceinline__ Pair<K, V>
shfl(const Pair<K, V>& p, int srcLane, int width = WARP_SIZE) {
  return Pair<K, V>(__shfl_sync(0xffffffff, p.k, srcLane, width),
                    __shfl_sync(0xffffffff, p.v, srcLane, width));
}

template <typename K, typename V>
__device__ __forceinline__ Pair<K, V>
shfl_up(const Pair<K, V>& p, int delta, int width = WARP_SIZE) {
  return Pair<K, V>(__shfl_up_sync(0xffffffff, p.k, delta, width),
                    __shfl_up_sync(0xffffffff, p.v, delta, width));
}

template <typename K, typename V>
__device__ __forceinline__ Pair<K, V>
shfl_down(const Pair<K, V>& p, int delta, int width = WARP_SIZE) {
  return Pair<K, V>(__shfl_down_sync(0xffffffff, p.k, delta, width),
                    __shfl_down_sync(0xffffffff, p.v, delta, width));
}

template <typename K, typename V>
__device__ __forceinline__ Pair<K, V>
shfl_xor(const Pair<K, V>& p, int laneMask, int width = WARP_SIZE) {
  return Pair<K, V>(__shfl_xor_sync(0xffffffff, p.k, laneMask, width),
                    __shfl_xor_sync(0xffffffff, p.v, laneMask, width));
}

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 9/11: WarpBitonicSort.cuh
// RELATIVE PATH: cuda/WarpBitonicSort.cuh
////////////////////////////////////////////////////////////////////////////////

// Copyright 2004-present Facebook. All Rights Reserved.
#pragma once

#include "cuda/Comparators.cuh"
#include "cuda/CudaUtils.cuh"
#include "cuda/ShuffleTypes.cuh"

namespace facebook { namespace cuda {

namespace detail {

template <typename T, typename Comparator>
__device__ __forceinline__ T shflSwap(const T x, int mask, int dir) {
  T y = shfl_xor(x, mask);
  return Comparator::compare(x, y) == dir ? y : x;
}

} // namespace

/// Defines a bitonic sort network to exchange 'V' according to
/// `SWAP()`'s compare and exchange mechanism across the warp, ordered
/// according to the comparator `comp`. In other words, if `comp` is
/// `GreaterThan<T>`, then lane 0 will contain the highest `val`
/// presented across the warp
///
/// See also 
/// http://on-demand.gputechconf.com/gtc/2013/presentations/S3174-Kepler-Shuffle-Tips-Tricks.pdf
template <typename T, typename Comparator>
__device__ T warpBitonicSort(T val) {
  const int laneId = getLaneId();
  // 2
  val = detail::shflSwap<T, Comparator>(
    val, 0x01, getBit(laneId, 1) ^ getBit(laneId, 0));

  // 4
  val = detail::shflSwap<T, Comparator>(
    val, 0x02, getBit(laneId, 2) ^ getBit(laneId, 1));
  val = detail::shflSwap<T, Comparator>(
    val, 0x01, getBit(laneId, 2) ^ getBit(laneId, 0));

  // 8
  val = detail::shflSwap<T, Comparator>(
    val, 0x04, getBit(laneId, 3) ^ getBit(laneId, 2));
  val = detail::shflSwap<T, Comparator>(
    val, 0x02, getBit(laneId, 3) ^ getBit(laneId, 1));
  val = detail::shflSwap<T, Comparator>(
    val, 0x01, getBit(laneId, 3) ^ getBit(laneId, 0));

  // 16
  val = detail::shflSwap<T, Comparator>(
    val, 0x08, getBit(laneId, 4) ^ getBit(laneId, 3));
  val = detail::shflSwap<T, Comparator>(
    val, 0x04, getBit(laneId, 4) ^ getBit(laneId, 2));
  val = detail::shflSwap<T, Comparator>(
    val, 0x02, getBit(laneId, 4) ^ getBit(laneId, 1));
  val = detail::shflSwap<T, Comparator>(
    val, 0x01, getBit(laneId, 4) ^ getBit(laneId, 0));

  // 32
  val = detail::shflSwap<T, Comparator>(
    val, 0x10, getBit(laneId, 4));
  val = detail::shflSwap<T, Comparator>(
    val, 0x08, getBit(laneId, 3));
  val = detail::shflSwap<T, Comparator>(
    val, 0x04, getBit(laneId, 2));
  val = detail::shflSwap<T, Comparator>(
    val, 0x02, getBit(laneId, 1));
  val = detail::shflSwap<T, Comparator>(
    val, 0x01, getBit(laneId, 0));

  return val;
}

} } // namespace



////////////////////////////////////////////////////////////////////////////////
// FILE 10/11: main.cpp
// RELATIVE PATH: warpsort-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

// 
// Copyright 2004-present Facebook. All Rights Reserved.
//

#include <algorithm>
#include <random>
#include <unordered_set>
#include <vector>

namespace facebook { namespace cuda {

// test the warp-wide sort code
std::vector<float> sort(const std::vector<float>& data, double &time);

// test the warp-wide sort with indices code
std::vector<std::pair<float, int> >
sortWithIndices(const std::vector<float>& data, double &time);

} } // namespace

// Add in +/- inf, +/- 0, denorms
void addSpecialFloats(std::vector<float>& vals) {
  // Add in +/- infinity, with duplicates
  vals.push_back(std::numeric_limits<float>::infinity());
  vals.push_back(std::numeric_limits<float>::infinity());
  vals.push_back(-std::numeric_limits<float>::infinity());
  vals.push_back(-std::numeric_limits<float>::infinity());

  // Add in +/- zero, with duplicates
  vals.push_back(0.0f);
  vals.push_back(0.0f);
  vals.push_back(-0.0f);
  vals.push_back(-0.0f);

  // Add in some denorm floats, with duplicates
  vals.push_back(std::numeric_limits<float>::denorm_min() * 4.0f);
  vals.push_back(std::numeric_limits<float>::denorm_min());
  vals.push_back(std::numeric_limits<float>::denorm_min());
  vals.push_back(-std::numeric_limits<float>::denorm_min());
  vals.push_back(-std::numeric_limits<float>::denorm_min());
  vals.push_back(-std::numeric_limits<float>::denorm_min() * 4.0f);
}


bool test_sort(const int repeat) {
  std::vector<float> vals;
  addSpecialFloats(vals);

  std::vector<float> sorted = vals;
  std::sort(sorted.begin(), sorted.end(), std::greater<float>());

  double time = 0.0;
 
  bool ok = true;
  for (int i = 0; i < repeat; ++i) {
    std::shuffle(vals.begin(), vals.end(), std::random_device());
    auto out = facebook::cuda::sort(vals, time);

    if (sorted.size() != out.size()) {
      ok = false;
      goto DONE;
    }

    for (int j = 0; j < (int)out.size(); ++j) {
      if (sorted[j] != out[j]) {
        ok = false;
        goto DONE;
      }
    }
  }
  printf("Size = %3d | average kernel execution time: %f (us)\n",
         (int)sorted.size(), (time * 1e-3f) / repeat);
  DONE:
  return ok;
}

bool test_sortInRegisters(const int repeat) {
  // Test sorting std::vectors of size 1 to 4 x warpSize, which is the
  // maximum in-register size we support
  bool ok = true;

  for (int size = 16; size <= 4 * 32; size = size * 2) {
    std::vector<float> vals;

    for (int i = 0; i < size; ++i) {
      vals.push_back((float) i + 1);
    }

    std::vector<float> sorted = vals;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());

    double time = 0.0;
    
    for (int i = 0; i < repeat; ++i) {
      std::shuffle(vals.begin(), vals.end(), std::random_device());
      auto out = facebook::cuda::sort(vals, time);

      if (sorted.size() != out.size()) {
        ok = false;
        goto DONE;
      }

      for (int j = 0; j < (int)out.size(); ++j) {
        if (sorted[j] != out[j]) {
          ok = false;
          goto DONE;
        }
      }
    }
    printf("Size = %3d | average kernel execution time: %f (us)\n",
           size, (time * 1e-3f) / repeat);
  }
  DONE:
  return ok;
}

bool test_sortIndicesInRegisters(const int repeat) {
  // Test sorting std::vectors of size 1 to 4 x warpSize, which is the
  // maximum in-register size we support

  bool ok = true;
  for (int size = 16; size <= 4 * 32; size = size * 2) {
    std::vector<float> vals;

    for (int i = 0; i < size; ++i) {
      vals.push_back((float) i);
    }

    std::vector<float> sorted = vals;
    std::sort(sorted.begin(), sorted.end(), std::greater<float>());

    double time = 0.0;

    for (int i = 0; i < repeat; ++i) {
      std::shuffle(vals.begin(), vals.end(), std::random_device());
      auto out = facebook::cuda::sortWithIndices(vals, time);

      if (sorted.size() != out.size()) {
        ok = false;
        goto DONE;
      }

      for (int j = 0; j < (int)out.size(); ++j) {
        if (sorted[j] != out[j].first) {
          ok = false;
          goto DONE;
        }

        int idx = out[j].second;
        if (idx < 0 || idx >= (int)vals.size()  || out[j].first != vals[idx]) {
          ok = false;
          goto DONE;
        }
      }

      // Test for uniqueness of indices
      std::unordered_set<int> indices;
      for (const auto &p : out) {
        if (indices.count(p.second) == true) {
          ok = false;
          goto DONE;
        }
        indices.emplace(p.second);
      }
    }
    printf("Size = %3d | average kernel execution time: %f (us)\n",
           size, (time * 1e-3f) / repeat);
  }
  DONE:
  return ok;
}

int main(int argc, char** argv) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  bool ok;
  ok = test_sort(repeat);
  printf("test_sort: %s\n\n", ok ? "PASS" : "FAIL");

  ok = test_sortInRegisters(repeat);
  printf("test_sortInRegisters: %s\n\n", ok ? "PASS" : "FAIL");

  ok = test_sortIndicesInRegisters(repeat);
  printf("test_sortIndicesInRegisters: %s\n\n", ok ? "PASS" : "FAIL");

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/11: warpsort.cu
// RELATIVE PATH: warpsort-cuda/warpsort.cu
////////////////////////////////////////////////////////////////////////////////

//
// Copyright 2004-present Facebook. All Rights Reserved.
//

#include <assert.h>
#include <chrono>
#include "cuda/CudaUtils.cuh"
#include "cuda/DeviceTensor.cuh"
#include "cuda/NumericLimits.cuh"
#include "cuda/RegisterUtils.cuh"
#include "cuda/ShuffleTypes.cuh"
#include "cuda/WarpBitonicSort.cuh"

namespace facebook { namespace cuda {

/** @file

    Sorting routines for in-register warp shuffle sorting. Can
    handle arbitrary sizes via recursive decomposition as long as you
    have enough registers allocated for the problem, though efficiency
    dies as you get significantly larger than 128.

    Template instantiations are provided for input sizes 1-128 (`4 * warpSize`).
*/

// Retrieves 16 values from the warp-held arr[N] from `index` to `index
// + 15`, considering it as an index across the warp threads.
// e.g., returns arr[index / warpSize] from lanes
// L = 16 * ((index / halfWarpSize) % 2) to L + 15 inclusive.
template <int N, typename T>
__device__ T
getMulti(const T arr[N], int index, T val) {
  // Only lanes 0-15 load new data
  const int bucket = index / WARP_SIZE;

  // 0 if we are reading using lanes 0-15, 1 otherwise
  const int halfWarp = (index / HALF_WARP_SIZE) & 0x1;

  T load = RegisterIndexUtils<T, N>::get(arr, bucket);
  T shift = shfl_down(load, HALF_WARP_SIZE);

  load = halfWarp ? shift : load;
  return (getLaneId() < HALF_WARP_SIZE) ? load : val;
}

// Writes 16 values from the warp-held arr[N] from `index` to `index +
// 15`, considering it as an index across the warp threads. Only
// writes `val` from the first half-warp.
// e.g, sets arr[index / warpSize] in lanes
// L = 16 * ((index / halfWarpSize) % 2) to L + 15 inclusive, using
// the values in `val` from lanes 0-15 inclusive.
template <int N, typename T>
__device__ void
scatterHalfWarp(T arr[N], int index, T val) {
  // Destination index of arr
  const int bucket = index / WARP_SIZE;

  // Which half warp threads participate in the write?
  // 0 if arr[bucket]:lane 0-15 = val:lane 0-15
  // 1 if arr[bucket]:lane 16-31 = val:lane 0-15
  // `val` always comes from lanes 0-15
  const int halfWarp = (index / HALF_WARP_SIZE) & 0x1;

  // If we are writing to lanes 16-31, we need to get the value from
  // lanes 0-15
  T shift = shfl_up(val, HALF_WARP_SIZE);
  val = halfWarp ? shift : val;

  // Are we in the half-warp that we want to be in?
  if ((getLaneId() & (halfWarp << 4)) == (halfWarp << 4)) {
    RegisterIndexUtils<T, N>::set(arr, bucket, val);
  }
}

// Performs the merging step of a merge sort within a warp, using
// registers `a[M]` and `b[N]` as the two sorted input lists,
// outputting a sorted `dst[M + N]`. All storage is in registers
// across the warp, and uses warp shuffles for data manipulation.
template <typename T, typename Comparator, int M, int N>
__device__ void
warpMergeMN(const T a[M], const T b[N], T dst[M + N]) {
  const int laneId = getLaneId();

  // It is presumed that `a` and `b` are sorted lists of the form:
  // A: [0:lane 0-31], [1: lane 0-31], ..., [N-1: lane 0-31]
  // B: [0:lane 0-31], [1: lane 0-31], ..., [N-1: lane 0-31]
  // We are merging `a` and `b` into dst

  // `val` is the working array that we are merging into and sorting
  // Populate `val` with initial values:
  // lanes 0-15 take a[0:lane 0-15], lanes 16-31 take b[0:lane 0-15]
  T val = shfl_up(b[0], HALF_WARP_SIZE);
  val = (laneId < HALF_WARP_SIZE) ? a[0] : val;

  int aIndex = HALF_WARP_SIZE;
  int bIndex = HALF_WARP_SIZE;
  int dstIndex = 0;

  // Each time through we use a sort of 32 elements as our merge
  // primitive, and output 16 elements. For the following 16 elements,
  // we take from either `a` or `b` depending on which list is
  // guaranteed to have the larger or equivalent elements to the
  // following list.
  for ( ; ; ) {
    // Sort entries in `val`
    val = warpBitonicSort<T, Comparator>(val);

    if (dstIndex < ((M + N) * WARP_SIZE - WARP_SIZE)) {
      // Values val[lane 0-15] are sorted, output them
      scatterHalfWarp<M + N>(dst, dstIndex, val);
      dstIndex += HALF_WARP_SIZE;
    } else {
      // We've exhausted `a` and `b`. Everything left in `val` across
      // all lanes are the final values
      assert(aIndex == WARP_SIZE * M);
      assert(bIndex == WARP_SIZE * N);
      dst[M + N - 1] = val;
      break;
    }

    // It is possible that we've exhausted one of the branches (A or
    // B).
    if (aIndex == WARP_SIZE * M) {
      // We have to load from `b`; `a` has no more elements
      val = getMulti<N>(b, bIndex, val);
      bIndex += HALF_WARP_SIZE;
    } else if (bIndex == WARP_SIZE * N) {
      // We have to load from `a`; `b` has no more elements
      val = getMulti<M>(a, aIndex, val);
      aIndex += HALF_WARP_SIZE;
    } else {
      // Should we take from `a` or `b` next?
      const T compA = WarpRegisterUtils<T, M>::broadcast(a, aIndex - 1);
      const T compB = WarpRegisterUtils<T, N>::broadcast(b, bIndex - 1);

      if (Comparator::compare(compA, compB)) {
        // Load from `a` next
        val = getMulti<M>(a, aIndex, val);
        aIndex += HALF_WARP_SIZE;
      } else {
        // Load from `b` next
        val = getMulti<N>(b, bIndex, val);
        bIndex += HALF_WARP_SIZE;
      }
    }
  }
}

#define STATIC_FLOOR(N, DIV) (int) (N / DIV)
#define STATIC_CEIL(N, DIV) (int) ((N + DIV - 1) / DIV)

// Recursive merging of N sorted lists into 1 sorted list
template <typename T, typename Comparator, int N>
struct Merge {
  __device__ static void splitAndMerge(const T in[N], T out[N]) {
    // Split the input into two sub-lists `a` and `b` as best as
    // possible
    T a[STATIC_FLOOR(N, 2)];
    T b[STATIC_CEIL(N, 2)];

    for (int i = 0; i < STATIC_FLOOR(N, 2); ++i) {
      a[i] = in[i];
    }

    for (int i = STATIC_FLOOR(N, 2); i < N; ++i) {
      b[i - STATIC_FLOOR(N, 2)] = in[i];
    }

    // Recursively split `a` and merge to a sorted list `aOut`
    T aOut[STATIC_FLOOR(N, 2)];
    Merge<T, Comparator, STATIC_FLOOR(N, 2)>::splitAndMerge(a, aOut);

    // Recursively split `b` and merge to a sorted list `bOut`
    T bOut[STATIC_CEIL(N, 2)];
    Merge<T, Comparator, STATIC_CEIL(N, 2)>::splitAndMerge(b, bOut);

    // Merge `aOut` with `bOut` to produce the final sorted list `out`
    warpMergeMN<T, Comparator, STATIC_FLOOR(N, 2), STATIC_CEIL(N, 2)>(
      aOut, bOut, out);
  }
};

#undef STATIC_FLOOR
#undef STATIC_CEIL

// Base case: 1 list requires no merging
template <typename T, typename Comparator>
struct Merge<T, Comparator, 1> {
  __device__ static void splitAndMerge(const T in[1], T out[1]) {
    out[0] = in[0];
  }
};

template <typename T, typename Comparator, int N>
__device__ void warpSortRegisters(T a[N], T dst[N]) {
  // Sort all sub-lists of 32. We could do this in Merge's base case
  // instead, but that increases register usage, since it is at the
  // leaf of the recursion.
  for (int i = 0; i < N; ++i) {
    a[i] = warpBitonicSort<T, Comparator>(a[i]);
  }

  // Recursive subdivision to sort all a[i] together
  Merge<T, Comparator, N>::splitAndMerge(a, dst);
}

// Sort keys only
template <typename T, typename Comparator, int N>
__device__ void
warpSortRegisters(const DeviceTensor<T, 1>& key,
                  DeviceTensor<T, 1>& sortedKey) {

  // Load the elements we have available
  T val[N];
  WarpRegisterLoaderUtils<T, N>::load(
    val, key, NumericLimits<T>::minPossible());

  // Recursively split, shuffle sort and merge sort back
  T sortedVal[N];
  warpSortRegisters<T, Comparator, N>(val, sortedVal);

  // Write the warp's registers back out
  WarpRegisterLoaderUtils<T, N>::save(
    sortedKey, sortedVal, key.getSize(0));
}

// Sort keys, writing the sorted keys and the original indices of the
// sorted keys out into two different arrays
template <typename T, typename IndexType, typename Comparator, int N>
__device__ void
warpSortRegisters(const DeviceTensor<T, 1>& key,
                  DeviceTensor<T, 1>& sortedKey,
                  DeviceTensor<IndexType, 1>& sortedKeyIndices) {

  // Load the elements we have available
  Pair<T, int> pairs[N];
  WarpRegisterPairLoaderUtils<T, IndexType, N>::load(
    pairs, key,
    NumericLimits<T>::minPossible(),
    NumericLimits<IndexType>::minPossible());

  // Recursively split, shuffle sort and merge sort back
  Pair<T, IndexType> sortedPairs[N];
  warpSortRegisters<Pair<T, IndexType>, Comparator, N>(pairs, sortedPairs);

  // Write the warp's registers back out
  WarpRegisterPairLoaderUtils<T, IndexType, N>::save(
    sortedKey, sortedKeyIndices, sortedPairs, key.getSize(0));
}

// Sort a key/value pair in two different arrays
template <typename K, typename V, typename Comparator, int N>
__device__ void
warpSortRegisters(const DeviceTensor<K, 1>& key,
                  const DeviceTensor<V, 1>& value,
                  DeviceTensor<K, 1>& sortedKey,
                  DeviceTensor<V, 1>& sortedValue) {

  // Load the elements we have available
  Pair<K, V> pairs[N];
  WarpRegisterPairLoaderUtils<K, V, N>::load(
    pairs, key, value,
    NumericLimits<K>::minPossible(),
    NumericLimits<V>::minPossible());

  // Recursively split, shuffle sort and merge sort back
  Pair<K, V> sortedPairs[N];
  warpSortRegisters<Pair<K, V>, Comparator, N>(pairs, sortedPairs);

  // Write the warp's registers back out
  WarpRegisterPairLoaderUtils<K, V, N>::save(
    sortedKey, sortedValue, sortedPairs, key.getSize(0));
}

// Sort keys only; returns true if we could handle an array of this size
template <typename T, typename Comparator>
__device__ bool warpSort(const DeviceTensor<T, 1>& key,
                         DeviceTensor<T, 1>& sortedKey) {
  assert(key.getSize(0) <= sortedKey.getSize(0));

  if (key.getSize(0) <= WARP_SIZE) {
    warpSortRegisters<float, Comparator, 1>(key, sortedKey);
    return true;
  } else if (key.getSize(0) <= 2 * WARP_SIZE) {
    warpSortRegisters<float, Comparator, 2>(key, sortedKey);
    return true;
  } else if (key.getSize(0) <= 3 * WARP_SIZE) {
    warpSortRegisters<float, Comparator, 3>(key, sortedKey);
    return true;
  } else if (key.getSize(0) <= 4 * WARP_SIZE) {
    warpSortRegisters<float, Comparator, 4>(key, sortedKey);
    return true;
  }

  // size too large
  return false;
}

// Sort keys, writing the sorted keys and the original indices of the
// sorted keys out into two different arrays. Returns true if we could
// handle an array of this size.
template <typename T, typename IndexType, typename Comparator>
__device__ bool warpSort(const DeviceTensor<T, 1>& key,
                         DeviceTensor<T, 1>& sortedKey,
                         DeviceTensor<IndexType, 1>& sortedKeyIndices) {
  assert(key.getSize(0) <= sortedKey.getSize(0) &&
         key.getSize(0) <= sortedKeyIndices.getSize(0));

  if (key.getSize(0) <= WARP_SIZE) {
    warpSortRegisters<float, IndexType, Comparator, 1>(
      key, sortedKey, sortedKeyIndices);
    return true;
  } else if (key.getSize(0) <= 2 * WARP_SIZE) {
    warpSortRegisters<float, IndexType, Comparator, 2>(
      key, sortedKey, sortedKeyIndices);
    return true;
  } else if (key.getSize(0) <= 3 * WARP_SIZE) {
    warpSortRegisters<float, IndexType, Comparator, 3>(
      key, sortedKey, sortedKeyIndices);
    return true;
  } else if (key.getSize(0) <= 4 * WARP_SIZE) {
    warpSortRegisters<float, IndexType, Comparator, 4>(
      key, sortedKey, sortedKeyIndices);
    return true;
  }

  // size too large
  return false;
}

// Sort a key/value pair in two different arrays. Returns true if we
// could handle an array of this size.
template <typename K, typename V, typename Comparator>
__device__ bool warpSort(const DeviceTensor<K, 1>& key,
                         const DeviceTensor<V, 1>& value,
                         DeviceTensor<K, 1>& sortedKey,
                         DeviceTensor<V, 1>& sortedValue) {
  assert(key.getSize(0) <= sortedKey.getSize(0) &&
         value.getSize(0) <= sortedValue.getSize(0) &&
         key.getSize(0) == value.getSize(0));

  if (key.getSize(0) <= WARP_SIZE) {
    warpSortRegisters<K, V, Comparator, 1>(
      key, value, sortedKey, sortedValue);
    return true;
  } else if (key.getSize(0) <= 2 * WARP_SIZE) {
    warpSortRegisters<K, V, Comparator, 2>(
      key, value, sortedKey, sortedValue);
    return true;
  } else if (key.getSize(0) <= 3 * WARP_SIZE) {
    warpSortRegisters<K, V, Comparator, 3>(
      key, value, sortedKey, sortedValue);
    return true;
  } else if (key.getSize(0) <= 4 * WARP_SIZE) {
    warpSortRegisters<K, V, Comparator, 4>(
      key, value, sortedKey, sortedValue);
    return true;
  }

  // size too large
  return false;
}

// Define sort kernels

__global__ void
sortDevice(DeviceTensor<float, 1> data, DeviceTensor<float, 1> out) {
  warpSort<float, GreaterThan<float> >(data, out);
}

__global__ void
sortDevice(DeviceTensor<float, 1> data,
           DeviceTensor<float, 1> out,
           DeviceTensor<int, 1> indices) {
  warpSort<float, int, GreaterThan<Pair<float, int> > >(data, out, indices);
}

// Define sort functions called in the main

std::vector<float>
sort(const std::vector<float>& data, double &time) {
  const size_t sizeBytes = data.size() * sizeof(float);

  float* devFloat = NULL;
  cudaMalloc(&devFloat, sizeBytes);
  cudaMemcpy(devFloat, data.data(), sizeBytes, cudaMemcpyHostToDevice);

  float* devResult = NULL;
  cudaMalloc(&devResult, sizeBytes);
  cudaMemset(devResult, 0, sizeBytes);

  dim3 grid(1);
  dim3 block(32);

  int dataSizes[] = { (int) data.size() };
  int outSizes[] = { (int) data.size() };

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  sortDevice<<<grid, block>>>(
    DeviceTensor<float, 1>(devFloat, dataSizes),
    DeviceTensor<float, 1>(devResult, outSizes));

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::vector<float> vals(data.size());
  cudaMemcpy(vals.data(), devResult, sizeBytes, cudaMemcpyDeviceToHost);

  cudaFree(devFloat);
  cudaFree(devResult);

  return vals;
}

std::vector<std::pair<float, int> >
sortWithIndices(const std::vector<float>& data, double &time) {
  const size_t sizeBytes = data.size() * sizeof(float);
  const size_t sizeIndicesBytes = data.size() * sizeof(int);

  float* devFloat = NULL;
  cudaMalloc(&devFloat, sizeBytes);
  cudaMemcpy(devFloat, data.data(), sizeBytes, cudaMemcpyHostToDevice);

  float* devResult = NULL;
  cudaMalloc(&devResult, sizeBytes);
  cudaMemset(devResult, 0, sizeBytes);
  int* devIndices = NULL;
  cudaMalloc(&devIndices, sizeIndicesBytes);
  cudaMemset(devIndices, 0, sizeIndicesBytes);

  dim3 grid(1);
  dim3 block(32);

  int dataSizes[] = { (int) data.size() };
  int outSizes[] = { (int) data.size() };

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  sortDevice<<<grid, block>>>(
    DeviceTensor<float, 1>(devFloat, dataSizes),
    DeviceTensor<float, 1>(devResult, outSizes),
    DeviceTensor<int, 1>(devIndices, outSizes));

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  time += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  std::vector<float> vals(data.size());
  cudaMemcpy(vals.data(),
             devResult, sizeBytes, cudaMemcpyDeviceToHost);

  std::vector<int> indices(data.size());
  cudaMemcpy(indices.data(),
             devIndices, sizeIndicesBytes, cudaMemcpyDeviceToHost);

  cudaFree(devFloat);
  cudaFree(devResult);
  cudaFree(devIndices);

  std::vector<std::pair<float, int> > result;
  for (int i = 0; i < (int)data.size(); ++i) {
    result.push_back(std::make_pair(vals[i], indices[i]));
  }

  return result;
}

} } // namespace


