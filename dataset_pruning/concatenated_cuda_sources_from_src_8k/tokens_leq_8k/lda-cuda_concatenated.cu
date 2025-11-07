================================================================================
PROGRAM: lda-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernel.h
// RELATIVE PATH: lda-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2021 Jisang Yoon
// All rights reserved.
//
// This source code is licensed under the Apache 2.0 license found in the
// LICENSE file in the root directory of this source tree.
//
#define WARP_SIZE 32
#define EPS 1e-6f

__inline__ __device__
float warp_reduce_sum(float val) {
  #if __CUDACC_VER_MAJOR__ >= 9
  // __shfl_down is deprecated with cuda 9+
  unsigned int active = __activemask();
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
      val += __shfl_down_sync(active, val, offset);
  }
  #else
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    val += __shfl_down(val, offset);
  }
  #endif
  return val;
}

__inline__ __device__
float ReduceSum(const float* vec, const int length) {
  
  __shared__ float shared[32];

  // figure out the warp/ position inside the warp
  int warp =  threadIdx.x / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;
  
  // paritial sum
  float val = 0.0f;
  for (int i = threadIdx.x; i < length; i += blockDim.x) 
    val += vec[i];
  val = warp_reduce_sum(val);
  
  // write out the partial reduction to shared memory if appropiate
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  
  // if we we don't have multiple warps, we're done
  if (blockDim.x <= WARP_SIZE) {
    return shared[0];
  }

  // otherwise reduce again in the first warp
  val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane]: 0.0f;
  if (warp == 0) {
    val = warp_reduce_sum(val);
    // broadcast back to shared memory
    if (threadIdx.x == 0) {
        shared[0] = val;
    }
  }
  __syncthreads();
  return shared[0];
}

// reference: http://web.science.mq.edu.au/~mjohnson/code/digamma.c
__inline__ __device__
float Digamma(float x) {
  float result = 0.0f, xx, xx2, xx4;
  for ( ; x < 7.0f; ++x)
    result -= 1.0f / x;
  x -= 0.5f;
  xx = 1.0f / x;
  xx2 = xx * xx;
  xx4 = xx2 * xx2;
  result += logf(x) + 1.0f / 24.0f * xx2 
    - 7.0f / 960.0f * xx4 + 31.0f / 8064.0f * xx4 * xx2 
    - 127.0f / 30720.0f * xx4 * xx4;
  return result;
}

__global__ void EstepKernel(
  const int*__restrict__ cols,
  const int*__restrict__ indptr, 
  const bool*__restrict__ vali,
  const float*__restrict__ counts,
  const bool init_gamma,
  const int num_cols,
  const int num_indptr, 
  const int num_topics,
  const int num_iters,
  const float*__restrict__ alpha,
  const float*__restrict__ beta,
  float*__restrict__ gamma,
  float*__restrict__ grad_alpha,
  float*__restrict__ new_beta, 
  float*__restrict__ train_losses,
  float*__restrict__ vali_losses,
  int*__restrict__ locks)
{  
  // storage for block
  extern __shared__ float shared_memory[];
  float*__restrict__  _new_gamma = &shared_memory[0];
  float*__restrict__  _phi = &shared_memory[num_topics];
  float*__restrict__  _loss_vec = &shared_memory[num_topics * 2];
  float*__restrict__  _vali_phi_sum = &shared_memory[num_topics * 3];

  float* _grad_alpha = grad_alpha + num_topics * blockIdx.x;

  for (int i = blockIdx.x; i < num_indptr; i += gridDim.x) {
    int beg = indptr[i], end = indptr[i + 1];
    float* _gamma = gamma + num_topics * i;
    if (init_gamma) {
      for (int j = threadIdx.x; j < num_topics; j += blockDim.x) {
        _gamma[j] = alpha[j] + (end - beg) / num_topics;
      }
    }
    __syncthreads();
    
    // initiate phi sum for validation data for computing vali loss 
    for (int j = threadIdx.x; j < num_topics; j += blockDim.x)
      _vali_phi_sum[j] = 0.0f;

    // iterate E step
    for (int j = 0; j < num_iters; ++j) {
      // initialize new gamma
      for (int k = threadIdx.x; k < num_topics; k += blockDim.x)
        _new_gamma[k] = 0.0f;
      __syncthreads();

      // compute phi from gamma
      for (int k = beg; k < end; ++k) {
        const int w = cols[k];  // word
        const bool _vali = vali[k];
        const float c = counts[k]; 
        // compute phi
        if (not _vali or j + 1 == num_iters) {
          for (int l = threadIdx.x; l < num_topics; l += blockDim.x)
            _phi[l] = beta[w * num_topics + l] * expf(Digamma(_gamma[l]));
          __syncthreads();
          
          // normalize phi and add it to new gamma and new beta
          float phi_sum = ReduceSum(_phi, num_topics);

          for (int l = threadIdx.x; l < num_topics; l += blockDim.x) {
            _phi[l] /= phi_sum;
            
            // update gamma for train data and phi_sum for computing loss
            if (_vali) 
              _vali_phi_sum[l] += _phi[l] * c;
            else
              _new_gamma[l] += _phi[l] * c;
          
          }
          __syncthreads();
        }
        
        if (j + 1 == num_iters) {
          // update beta for train data
          if (not _vali) {
            // write access of w th vector of new_beta 
            if (threadIdx.x == 0) {
              while (atomicCAS(&locks[w], 0, 1)) {}
            } 

            __syncthreads();
            for (int l = threadIdx.x; l < num_topics; l += blockDim.x)
              new_beta[w * num_topics + l] += _phi[l] * c;
            __syncthreads();

            // release lock
            if (threadIdx.x == 0) locks[w] = 0;
            __syncthreads();
          }
          
          // comput loss and reset shared mem
          // see Eq (15) in https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
          for (int l = threadIdx.x; l < num_topics; l += blockDim.x) {
            _loss_vec[l] = logf(fmaxf(beta[w * num_topics + l], EPS));
            _loss_vec[l] -= logf(fmaxf(_phi[l], EPS));
            _loss_vec[l] *= _phi[l];
          }
          __syncthreads();
          float _loss = ReduceSum(_loss_vec, num_topics) * c;
          if (threadIdx.x == 0) {
            if (_vali) 
              vali_losses[blockIdx.x] += _loss;
            else
              train_losses[blockIdx.x] += _loss;
          }
          __syncthreads();

        }
        __syncthreads();
      }

      // update gamma
      for (int k = threadIdx.x; k < num_topics; k += blockDim.x)
        _gamma[k] = _new_gamma[k] + alpha[k];
      __syncthreads();
    }

    // update gradient of alpha and loss from E[log(theta)]
    float gamma_sum = ReduceSum(_gamma, num_topics);
    for (int j = threadIdx.x; j < num_topics; j += blockDim.x) {
      float Elogthetad = Digamma(_gamma[j]) - Digamma(gamma_sum);
      _grad_alpha[j] += Elogthetad;
      _new_gamma[j] *= Elogthetad;
      _vali_phi_sum[j] *= Elogthetad;
    }
    
    // see Eq (15) in https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
    float train_loss = ReduceSum(_new_gamma, num_topics);
    float vali_loss = ReduceSum(_vali_phi_sum, num_topics);
    if (threadIdx.x == 0) {
      train_losses[blockIdx.x] += train_loss;
      vali_losses[blockIdx.x] += vali_loss;
    }

    __syncthreads();
  } 
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: kernels.h
// RELATIVE PATH: lda-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2021 Jisang Yoon
// All rights reserved.
//
// This source code is licensed under the Apache 2.0 license found in the
// LICENSE file in the root directory of this source tree.
//
#define WARP_SIZE 32
#define EPS 1e-6f

__inline__ __device__
float warp_reduce_sum(float val) {
  #if __CUDACC_VER_MAJOR__ >= 9
  // __shfl_down is deprecated with cuda 9+
  unsigned int active = __activemask();
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
      val += __shfl_down_sync(active, val, offset);
  }
  #else
  #pragma unroll
  for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2) {
    val += __shfl_down(val, offset);
  }
  #endif
  return val;
}

__inline__ __device__
float ReduceSum(const float* vec, const int length) {
  
  __shared__ float shared[32];

  // figure out the warp/ position inside the warp
  int warp =  threadIdx.x / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;
  
  // paritial sum
  float val = 0.0f;
  for (int i = threadIdx.x; i < length; i += blockDim.x) 
    val += vec[i];
  val = warp_reduce_sum(val);
  
  // write out the partial reduction to shared memory if appropiate
  if (lane == 0) {
    shared[warp] = val;
  }
  __syncthreads();
  
  // if we we don't have multiple warps, we're done
  if (blockDim.x <= WARP_SIZE) {
    return shared[0];
  }

  // otherwise reduce again in the first warp
  val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane]: 0.0f;
  if (warp == 0) {
    val = warp_reduce_sum(val);
    // broadcast back to shared memory
    if (threadIdx.x == 0) {
        shared[0] = val;
    }
  }
  __syncthreads();
  return shared[0];
}


// reference: http://web.science.mq.edu.au/~mjohnson/code/digamma.c
__inline__ __device__
float Digamma(float x) {
  float result = 0.0f, xx, xx2, xx4;
  for ( ; x < 7.0f; ++x)
    result -= 1.0f / x;
  x -= 0.5f;
  xx = 1.0f / x;
  xx2 = xx * xx;
  xx4 = xx2 * xx2;
  result += logf(x) + 1.0f / 24.0f * xx2 
    - 7.0f / 960.0f * xx4 + 31.0f / 8064.0f * xx4 * xx2 
    - 127.0f / 30720.0f * xx4 * xx4;
  return result;
}

__global__ void EstepKernel(
  const int*__restrict__ cols,
  const int*__restrict__ indptr, 
  const bool*__restrict__ vali,
  const float*__restrict__ counts,
  const bool init_gamma,
  const int num_cols,
  const int num_indptr, 
  const int num_topics,
  const int num_iters,
  const float*__restrict__ alpha,
  const float*__restrict__ beta,
  float*__restrict__ gamma,
  float*__restrict__ grad_alpha,
  float*__restrict__ new_beta, 
  float*__restrict__ train_losses,
  float*__restrict__ vali_losses,
  int*__restrict__ locks)
{  
  // storage for block
  extern __shared__ float shared_memory[];
  float*__restrict__  _new_gamma = &shared_memory[0];
  float*__restrict__  _phi = &shared_memory[num_topics];
  float*__restrict__  _loss_vec = &shared_memory[num_topics * 2];
  float*__restrict__  _vali_phi_sum = &shared_memory[num_topics * 3];

  float* _grad_alpha = grad_alpha + num_topics * blockIdx.x;

  for (int i = blockIdx.x; i < num_indptr; i += gridDim.x) {
    int beg = indptr[i], end = indptr[i + 1];
    float* _gamma = gamma + num_topics * i;
    if (init_gamma) {
      for (int j = threadIdx.x; j < num_topics; j += blockDim.x) {
        _gamma[j] = alpha[j] + (end - beg) / num_topics;
      }
    }
    __syncthreads();
    
    // initiate phi sum for validation data for computing vali loss 
    for (int j = threadIdx.x; j < num_topics; j += blockDim.x)
      _vali_phi_sum[j] = 0.0f;

    // iterate E step
    for (int j = 0; j < num_iters; ++j) {
      // initialize new gamma
      for (int k = threadIdx.x; k < num_topics; k += blockDim.x)
        _new_gamma[k] = 0.0f;
      __syncthreads();

      // compute phi from gamma
      for (int k = beg; k < end; ++k) {
        const int w = cols[k];  // word
        const bool _vali = vali[k];
        const float c = counts[k]; 
        // compute phi
        if (not _vali or j + 1 == num_iters) {
          for (int l = threadIdx.x; l < num_topics; l += blockDim.x)
            _phi[l] = beta[w * num_topics + l] * expf(Digamma(_gamma[l]));
          __syncthreads();
          
          // normalize phi and add it to new gamma and new beta
          float phi_sum = ReduceSum(_phi, num_topics);

          for (int l = threadIdx.x; l < num_topics; l += blockDim.x) {
            _phi[l] /= phi_sum;
            
            // update gamma for train data and phi_sum for computing loss
            if (_vali) 
              _vali_phi_sum[l] += _phi[l] * c;
            else
              _new_gamma[l] += _phi[l] * c;
          
          }
          __syncthreads();
        }
        
        if (j + 1 == num_iters) {
          // update beta for train data
          if (not _vali) {
            // write access of w th vector of new_beta 
            if (threadIdx.x == 0) {
              while (atomicCAS(&locks[w], 0, 1)) {}
            } 

            __syncthreads();
            for (int l = threadIdx.x; l < num_topics; l += blockDim.x)
              new_beta[w * num_topics + l] += _phi[l] * c;
            __syncthreads();

            // release lock
            if (threadIdx.x == 0) locks[w] = 0;
            __syncthreads();
          }
          
          // comput loss and reset shared mem
          // see Eq (15) in https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
          for (int l = threadIdx.x; l < num_topics; l += blockDim.x) {
            _loss_vec[l] = logf(fmaxf(beta[w * num_topics + l], EPS));
            _loss_vec[l] -= logf(fmaxf(_phi[l], EPS));
            _loss_vec[l] *= _phi[l];
          }
          __syncthreads();
          float _loss = ReduceSum(_loss_vec, num_topics) * c;
          if (threadIdx.x == 0) {
            if (_vali) 
              vali_losses[blockIdx.x] += _loss;
            else
              train_losses[blockIdx.x] += _loss;
          }
          __syncthreads();

        }
        __syncthreads();
      }

      // update gamma
      for (int k = threadIdx.x; k < num_topics; k += blockDim.x)
        _gamma[k] = _new_gamma[k] + alpha[k];
      __syncthreads();
    }

    // update gradient of alpha and loss from E[log(theta)]
    float gamma_sum = ReduceSum(_gamma, num_topics);
    for (int j = threadIdx.x; j < num_topics; j += blockDim.x) {
      float Elogthetad = Digamma(_gamma[j]) - Digamma(gamma_sum);
      _grad_alpha[j] += Elogthetad;
      _new_gamma[j] *= Elogthetad;
      _vali_phi_sum[j] *= Elogthetad;
    }
    
    // see Eq (15) in https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf
    float train_loss = ReduceSum(_new_gamma, num_topics);
    float vali_loss = ReduceSum(_vali_phi_sum, num_topics);
    if (threadIdx.x == 0) {
      train_losses[blockIdx.x] += train_loss;
      vali_losses[blockIdx.x] += vali_loss;
    }

    __syncthreads();
  } 
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: lda-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <numeric>
#include <cuda.h>
#include "kernel.h"

int main(int argc, char* argv[]) {

  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }

  // repeat kernel execution
  const int repeat = atoi(argv[1]);

  int i;
  srand(123);

  const int num_topics = 1000;
  const int num_words  = 10266;
  const int block_cnt  = 500;
  const int num_indptr = block_cnt; // max: num_words
  const int block_dim  = 256;
  const int num_iters  = 64;
 
  std::vector<float> alpha(num_topics);
  for (i = 0; i < num_topics; i++)  alpha[i] = (float) rand() / (float) RAND_MAX;

  std::vector<float> beta(num_topics * num_words);
  for (i = 0; i < num_topics * num_words; i++)  beta[i] = (float) rand() / (float) RAND_MAX;

  std::vector<float> grad_alpha(num_topics * block_cnt, 0.0f);
  std::vector<float> new_beta(num_topics * num_words, 0.0f);
  std::vector<int> h_locks(num_words, 0);
  std::vector<float> gamma (num_indptr * num_topics);

  std::vector<int> indptr (num_indptr+1, 0);
  indptr[num_indptr] = num_words-1;
  for (i = num_indptr; i >= 1; i--) {
    int t = indptr[i] - 1 - (rand() % (num_words/num_indptr));
    if (t < 0) break;
    indptr[i-1] = t;
  }
  const int num_cols = num_words;

  std::vector<int> cols (num_cols);
  std::vector<float> counts (num_cols);

  for (i = 0; i < num_cols; i++) {
    cols[i] = i;
    counts[i] = 0.5f; // arbitrary
  }

  float *d_alpha, *d_beta, *d_grad_alpha, *d_new_beta;
  float *d_counts, *d_gamma, *d_vali_losses, *d_train_losses;
  int *d_locks, *d_cols, *d_indptr;
  bool *d_vali;

  cudaMalloc((void**)&d_alpha, sizeof(float) * num_topics);
  cudaMemcpy(d_alpha, alpha.data(), sizeof(float) * num_topics, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_beta, sizeof(float) * num_topics * num_words);
  cudaMemcpy(d_beta, beta.data(), sizeof(float) * num_topics * num_words, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_grad_alpha, sizeof(float) * num_topics * block_cnt);
  cudaMemcpy(d_grad_alpha, grad_alpha.data(), sizeof(float) * block_cnt * num_topics, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_new_beta, sizeof(float) * num_topics * num_words);
  cudaMemcpy(d_new_beta, new_beta.data(), sizeof(float) * num_topics * num_words, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_locks, sizeof(int) * num_words);
  cudaMemcpy(d_locks, h_locks.data(), sizeof(int) * num_words, cudaMemcpyHostToDevice);
  
  cudaMalloc((void**)&d_cols, sizeof(int) * num_cols);
  cudaMemcpy(d_cols, cols.data(), sizeof(int) * num_cols, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_indptr, sizeof(int) * (num_indptr + 1));
  cudaMemcpy(d_indptr, indptr.data(), sizeof(int) * (num_indptr + 1), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_vali, sizeof(bool) * num_cols);

  cudaMalloc((void**)&d_counts, sizeof(float) * num_cols);
  cudaMemcpy(d_counts, counts.data(), sizeof(float) * num_cols, cudaMemcpyHostToDevice);

  // gamma will be initialized in the kernel
  cudaMalloc((void**)&d_gamma, sizeof(float) * num_indptr * num_topics);

  // reset losses
  cudaMalloc((void**)&d_train_losses, sizeof(float) * block_cnt);
  cudaMemset(d_train_losses, 0, sizeof(float) * block_cnt);

  cudaMalloc((void**)&d_vali_losses, sizeof(float) * block_cnt);
  cudaMemset(d_vali_losses, 0, sizeof(float) * block_cnt);

  // store device results
  std::vector<float> train_losses(block_cnt), vali_losses(block_cnt);

  // training
  cudaMemset(d_vali, 0, sizeof(bool) * num_cols); 
  bool init_gamma = false;

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (i = 0; i < repeat; i++) {
    init_gamma = (i == 0) ? true : false;
    EstepKernel<<<block_cnt, block_dim, 4 * num_topics * sizeof(float)>>>(
      d_cols,
      d_indptr,
      d_vali,
      d_counts,
      init_gamma, num_cols, num_indptr, num_topics, num_iters,
      d_alpha,
      d_beta,
      d_gamma,
      d_grad_alpha,
      d_new_beta,
      d_train_losses,
      d_vali_losses,
      d_locks);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (training): %f (s)\n", (time * 1e-9f) / repeat);

  // validation
  cudaMemset(d_vali, 0xFFFFFFFF, sizeof(bool) * num_cols); 

  cudaDeviceSynchronize();
  start = std::chrono::steady_clock::now();

  for (i = 0; i < repeat; i++) {
    EstepKernel<<<block_cnt, block_dim, 4 * num_topics * sizeof(float)>>>(
      d_cols,
      d_indptr,
      d_vali,
      d_counts,
      init_gamma, num_cols, num_indptr, num_topics, num_iters,
      d_alpha,
      d_beta,
      d_gamma,
      d_grad_alpha,
      d_new_beta,
      d_train_losses,
      d_vali_losses,
      d_locks);
  }

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time (validation): %f (s)\n", (time * 1e-9f) / repeat);

  cudaMemcpy(vali_losses.data(), d_vali_losses, sizeof(float) * block_cnt, cudaMemcpyDeviceToHost);
  cudaMemcpy(train_losses.data(), d_train_losses, sizeof(float) * block_cnt, cudaMemcpyDeviceToHost);

  float total_train_loss = std::accumulate(train_losses.begin(), train_losses.end(), 0.0f);
  float total_vali_loss = std::accumulate(vali_losses.begin(), vali_losses.end(), 0.0f);
  printf("Total train and validate loss: %f %f\n", total_train_loss, total_vali_loss);

  cudaFree(d_cols);
  cudaFree(d_indptr);
  cudaFree(d_vali);
  cudaFree(d_counts);
  cudaFree(d_alpha);
  cudaFree(d_beta);
  cudaFree(d_gamma);
  cudaFree(d_grad_alpha);
  cudaFree(d_new_beta);
  cudaFree(d_train_losses);
  cudaFree(d_vali_losses);
  cudaFree(d_locks);

  return 0;
}


