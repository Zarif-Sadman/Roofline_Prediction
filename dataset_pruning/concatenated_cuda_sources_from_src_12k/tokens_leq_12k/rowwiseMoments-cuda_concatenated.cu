================================================================================
PROGRAM: rowwiseMoments-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: main.cu
// RELATIVE PATH: rowwiseMoments-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <type_traits>
#include <cuda.h>
#include <thrust/tuple.h>
#include "utils.h"

template <typename T>
__global__
void RowwiseMomentsKernel(
    int64_t N,
    T eps,
    const T* X,
    T* mean,
    T* rstd) 
{
  using T_ACC = T;
  using WelfordType = WelfordData<T_ACC, int64_t>;
  using WelfordOp =
    WelfordOps<T_ACC, T_ACC, int64_t, thrust::pair<T_ACC, T_ACC>>;

  const int64_t i = blockIdx.x;
  WelfordOp welford_op = {/*correction=*/0, /*take_sqrt=*/false};
  WelfordType val(0, 0, 0, 0);
  for (int64_t j = threadIdx.x; j < N; j += blockDim.x) {
    const int64_t index = i * N + j;
    val = welford_op.reduce(val, static_cast<T_ACC>(X[index]), index);
  }

  // There will be a warning if we declare a __shared__ WelfordType array.
  // https://github.com/pytorch/pytorch/pull/13967
  __shared__ typename std::aligned_storage<
    sizeof(WelfordType),
    alignof(WelfordType)>::type val_shared[WARP_SIZE];

  WelfordType* val_shared_ptr = reinterpret_cast<WelfordType*>(val_shared);
  val = BlockReduce(
      val,
      welford_op,
      /*identity_element=*/WelfordType(0, 0, 0, 0),
      val_shared_ptr);

  if (threadIdx.x == 0) {
    T_ACC m1;
    T_ACC m2;
    thrust::tie(m1, m2) = welford_op.project(val);
    rstd[i] = rsqrt(m1 + static_cast<T_ACC>(eps));
    mean[i] = m2;
  }
}

int main(int argc, char* argv[])
{
  if (argc != 7) {
    printf("Usage: %s <batch> <channel> <width> <height> <group> <repeat>\n", argv[0]);
    return 1;
  }
  const int N = atoi(argv[1]);
  const int C = atoi(argv[2]);
  const int W = atoi(argv[3]);
  const int H = atoi(argv[4]);
  const int G = atoi(argv[5]);
  const int repeat = atoi(argv[6]);

  const int64_t D = C / G;

  double eps = 1e-6;

  size_t input_size = (size_t)N * C * W * H; 
  size_t input_size_bytes = input_size * sizeof(float);

  size_t output_size = N * G;
  size_t output_size_bytes = output_size * sizeof(float);

  float* h_X = (float*) malloc (input_size_bytes);
  float* h_mean = (float*) malloc (output_size_bytes);
  float* h_rstd = (float*) malloc (output_size_bytes);

  srand(123);
  for (size_t i = 0; i < input_size; i++) {
    h_X[i] = rand() / (float)RAND_MAX;
  }

  float *d_X;
  cudaMalloc((void**)&d_X, input_size_bytes);
  cudaMemcpy(d_X, h_X, input_size_bytes, cudaMemcpyHostToDevice); 

  float* d_mean, *d_rstd;
  cudaMalloc((void**)&d_mean, output_size_bytes);
  cudaMalloc((void**)&d_rstd, output_size_bytes);

  dim3 grid (N * G);
  dim3 block (kNumThreads);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    RowwiseMomentsKernel<float><<<grid, block>>>(
        D * H * W, eps, d_X, d_mean, d_rstd);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of RowwiseMoments kernel: %f (us)\n",
         (time * 1e-3f) / repeat);

  cudaMemcpy(h_mean, d_mean, output_size_bytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(h_rstd, d_rstd, output_size_bytes, cudaMemcpyDeviceToHost);

  double avg_rstd = 0.0, avg_mean = 0.0;
  for (size_t i = 0; i < output_size; i++) {
    avg_mean += h_mean[i];
    avg_rstd += h_rstd[i];
  }
  avg_rstd /= output_size;
  avg_mean /= output_size;

  printf("Checksum: mean = %lf and rstd = %lf\n", avg_mean, avg_rstd);

  cudaFree(d_X);
  cudaFree(d_mean);
  cudaFree(d_rstd);

  free(h_X);
  free(h_mean);
  free(h_rstd);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: utils.h
// RELATIVE PATH: rowwiseMoments-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#define WARP_SIZE 32
#define num_threads 256

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HOST_DEVICE  __host__ __device__
#define DEVICE       __forceinline__ __device__
#else
#define HOST_DEVICE 
#define DEVICE inline
#endif

constexpr int kNumThreads = 256;

template <typename T>
DEVICE T WARP_SHFL_DOWN(T value, unsigned int delta, int width = warpSize, unsigned int mask = 0xffffffff)
{
#if defined(__HIPCC__)
  return __shfl_down(value, delta, width);
#else
  return __shfl_down_sync(mask, value, delta, width);
#endif
}

struct Block1D {
  static DEVICE int Tid() { return threadIdx.x; }

  static DEVICE int Warps() {
    return blockDim.x / WARP_SIZE;
  }
};

template <typename T, class ReduceOp>
DEVICE T WarpReduce(T val, const ReduceOp& op) {
  #pragma unroll
  for (int offset = (WARP_SIZE >> 1); offset > 0; offset >>= 1) {
    val = op.combine(val, op.warp_shfl_down(val, offset));
  }
  return val;
}

template <typename T, class ReduceOp, typename B = Block1D>
DEVICE T
BlockReduce(T val, const ReduceOp& op, const T& identity_element, T* shared) {
  const int tid = B::Tid();
  const int lid = tid % WARP_SIZE;
  const int wid = tid / WARP_SIZE;
  val = WarpReduce(val, op);
  __syncthreads();
  if (lid == 0) {
    shared[wid] = val;
  }
  __syncthreads();
  val = (tid < B::Warps()) ? shared[lid] : identity_element;
  if (wid == 0) {
    val = WarpReduce(val, op);
  }
  return val;
}

template <typename scalar_t, typename index_t>
struct WelfordData {
  scalar_t mean;
  scalar_t m2;
  index_t n;
  scalar_t nf;

  HOST_DEVICE WelfordData() : mean(0), m2(0), n(0), nf(0) {}

  HOST_DEVICE WelfordData(
      scalar_t mean,
      scalar_t m2,
      index_t n,
      scalar_t nf)
    : mean(mean), m2(m2), n(n), nf(nf) {}
};

template <typename scalar_t, typename acc_scalar_t, typename index_t, typename res_t>
struct WelfordOps {
  index_t correction;
  bool take_sqrt;
  public:
  using acc_t = WelfordData<acc_scalar_t, index_t>;
  DEVICE acc_t reduce(acc_t acc, scalar_t data, index_t /*idx*/) const {
    // We accumulate n in index_t to avoid cumulative rounding error, but still
    // need nf for use in combine where int32 may overflow.
    index_t new_n = acc.n + 1;
    acc_scalar_t new_nf = static_cast<acc_scalar_t>(new_n);
    acc_scalar_t delta = data - acc.mean;
    acc_scalar_t new_mean = acc.mean + delta / new_nf;
    acc_scalar_t new_delta = data - new_mean;
    return {
      new_mean,
        acc.m2 + delta * new_delta,
        new_n,
        new_nf,
    };
  }
  DEVICE acc_t combine(acc_t a, acc_t b) const {
    if (a.nf == 0) {
      return b;
    }
    if (b.nf == 0) {
      return a;
    }
    acc_scalar_t delta = b.mean - a.mean;
    acc_scalar_t new_count = a.nf + b.nf;
    acc_scalar_t nb_over_n = b.nf / new_count;
    return {
      a.mean + delta * nb_over_n,
        a.m2 + b.m2 + delta * delta * a.nf * nb_over_n,
        // setting acc.n as -1 since acc.n might not be able to represent the count
        // correctly within its range, setting it to -1 to avoid confusion
        -1,
        new_count
    };
  }
  DEVICE res_t project(acc_t acc) const {
    const auto mean = static_cast<scalar_t>(acc.mean);
    const auto divisor = acc.nf > correction ? acc.nf - correction : 0;
    const auto var = acc.m2 / divisor;
    res_t results(take_sqrt ? sqrt(var) : var, mean);
    return results;
  }

  DEVICE acc_t warp_shfl_down(acc_t acc, int offset) const {
    return {
          WARP_SHFL_DOWN(acc.mean, offset)
        , WARP_SHFL_DOWN(acc.m2, offset)
        , WARP_SHFL_DOWN(acc.n, offset)
        , WARP_SHFL_DOWN(acc.nf, offset)
    };
  }

  HOST_DEVICE WelfordOps(index_t correction, bool take_sqrt)
    : correction(correction), take_sqrt(take_sqrt) {}
};




