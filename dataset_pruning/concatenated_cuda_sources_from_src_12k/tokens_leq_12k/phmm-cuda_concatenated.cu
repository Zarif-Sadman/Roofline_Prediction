================================================================================
PROGRAM: phmm-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: constants_types.h
// RELATIVE PATH: phmm-cuda/constants_types.h
////////////////////////////////////////////////////////////////////////////////

// constants for host and kernel codes
#define x_dim   11
#define y_dim   40
#define batch   4
#define states  3

// forward type
typedef double fArray[y_dim+1][batch][states-1];

// transition type
typedef double tArray[batch][states-1][states];

// likelihood type
typedef double lArray[2][batch][states-1];

// start type
typedef double sArray[states-1];




////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: kernel.h
// RELATIVE PATH: phmm-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

__global__ void pair_HMM_forward(
    const int cur_i,
    const int cur_j,
    //const double forward_matrix_in[x_dim+1][y_dim+1][batch][states-1],
    const fArray *__restrict__ forward_matrix_in,
    //const double transitions[x_dim+1][batch][states-1][states],
    const tArray *__restrict__ transitions,
    //const double emissions[x_dim+1][y_dim+1][batch][states-1],
    const fArray *__restrict__ emissions,
    // const double likelihood[2][2][batch][states-1],
    const lArray *__restrict__ likelihood,
    //const double start_transitions[batch][states-1],
    const sArray *__restrict__ start_transitions,
          //double forward_matrix_out[x_dim+1][y_dim+1][batch][states-1])
          fArray *__restrict__ forward_matrix_out)
{
  int batch_id = blockIdx.x;
  int states_id = threadIdx.x;

  __shared__ double e[batch][states-1];
  __shared__ double f01[1][batch][2];
  __shared__ double mul_3d[1][batch][2];
  __shared__ double mul_4d[4][batch][1][2];

  e[batch_id][states_id] = emissions[cur_i][cur_j][batch_id][states_id];

  double t[2][2][batch][2][2];
  for (int k = 0; k < 2; k++) {
    for (int l = 0; l < 2; l++) {
      t[0][0][batch_id][k][l] = transitions[cur_i - 1][batch_id][k][l];
      t[0][1][batch_id][k][l] = transitions[cur_i - 1][batch_id][k][l];
      t[1][0][batch_id][k][l] = transitions[cur_i][batch_id][k][l];
      t[1][1][batch_id][k][l] = transitions[cur_i][batch_id][k][l];
    }
  }
  __syncthreads();

  if (cur_i > 0 && cur_j == 0) {
    if (cur_i == 1) {
      forward_matrix_out[1][0][batch_id][states_id] = 
        start_transitions[batch_id][states_id] * e[0][states_id];
    }
    else {
      double t01[batch][2][2];
      for (int j = 0; j < 2; j++) {
        for (int k = 0; k < 2; k++) {
          t01[batch_id][j][k] = t[0][1][batch_id][j][k];
        }
      }

      f01[0][batch_id][states_id] = 
        forward_matrix_in[cur_i - 1][cur_j][batch_id][states_id];

      __syncthreads();

      double s = 0.0;
      for (int k = 0; k < 2; k++)
        s += f01[0][batch_id][k] * t01[batch_id][k][states_id];
      s *= (e[batch_id][states_id] * likelihood[0][1][batch_id][states_id]);
      mul_3d[0][batch_id][states_id] = s;

      __syncthreads();

      forward_matrix_out[cur_i][0][batch_id][states_id] = mul_3d[0][batch_id][states_id];
    }
  }
  else if (cur_i > 0 and cur_j > 0) {

    double f[2][2][batch][1][2];
    for (int i = 0; i < 2; i++) {
      f[0][0][batch_id][0][i] = forward_matrix_in[cur_i-1][cur_j-1][batch_id][i];
      f[0][1][batch_id][0][i] = forward_matrix_in[cur_i-1][cur_j][batch_id][i];
      f[1][0][batch_id][0][i] = forward_matrix_in[cur_i][cur_j-1][batch_id][i];
      f[1][1][batch_id][0][i] = forward_matrix_in[cur_i][cur_j][batch_id][i];
    }
    __syncthreads();

    double s0 = 0.0;
    double s1 = 0.0;
    double s2 = 0.0;
    double s3 = 0.0;

    for (int k = 0; k < 2; k++) {
      s0 += f[0][0][batch_id][0][k] * t[0][0][batch_id][k][states_id];
      s1 += f[0][1][batch_id][0][k] * t[0][1][batch_id][k][states_id];
      s2 += f[1][0][batch_id][0][k] * t[1][0][batch_id][k][states_id];
      s3 += f[1][1][batch_id][0][k] * t[1][1][batch_id][k][states_id];
    }
    s0 *= likelihood[0][0][batch_id][states_id];
    s1 *= likelihood[0][1][batch_id][states_id];
    s2 *= likelihood[1][0][batch_id][states_id];
    s3 *= likelihood[1][1][batch_id][states_id];
    mul_4d[0][batch_id][0][states_id] = s0;
    mul_4d[1][batch_id][0][states_id] = s1;
    mul_4d[2][batch_id][0][states_id] = s2;
    mul_4d[3][batch_id][0][states_id] = s3;

    __syncthreads();

    for (int j = 0; j < 2; j++) {
      double summation = mul_4d[0][batch_id][0][j] + 
                         mul_4d[1][batch_id][0][j] +
                         mul_4d[2][batch_id][0][j] +
                         mul_4d[3][batch_id][0][j];

      summation *= e[batch_id][j];

      forward_matrix_out[cur_i][cur_j][batch_id][j] = summation;
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: phmm-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <cstdlib>
#include <chrono>
#include <random>
#include <cuda.h>
#include "constants_types.h"
#include "kernel.h"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  fArray *d_cur_forward;
  fArray *d_next_forward;
  fArray *d_emis;
  tArray *d_trans;
  lArray *d_like;
  sArray *d_start;

  dim3 dimGrid(batch);
  dim3 dimBlock(states-1);

  size_t forward_matrix_size = (x_dim+1)*(y_dim+1)*batch*(states-1)*sizeof(double);
  size_t emissions_size = (x_dim+1)*(y_dim+1)*batch*(states-1)*sizeof(double);
  size_t transitions_size = (x_dim+1)*(states-1)*states*batch*sizeof(double);
  size_t start_transitions_size = batch*(states-1)*sizeof(double);
  size_t likelihood_size = 2*2*(states-1)*batch*sizeof(double);

  fArray *h_cur_forward = (fArray*) malloc (forward_matrix_size); 
  fArray *h_emis = (fArray*) malloc (emissions_size);
  tArray *h_trans = (tArray*) malloc (transitions_size);
  lArray *h_like = (lArray*) malloc (likelihood_size);
  sArray *h_start = (sArray*) malloc (start_transitions_size);

  std::default_random_engine rng (123);
  std::uniform_real_distribution<double> dist (0.0, 1.0);
  for (int i = 0; i < x_dim+1; i++) {
    for (int j = 0; j < y_dim+1; j++) {
      for (int b = 0; b < batch; b++) {
        for (int s = 0; s < states-1; s++) {
           h_cur_forward[i][j][b][s] = dist(rng);
           h_emis[i][j][b][s] = dist(rng);
        }
      }
    }
  }

  for (int i = 0; i < x_dim+1; i++) {
    for (int b = 0; b < batch; b++) {
      for (int s = 0; s < states-1; s++) {
        for (int t = 0; t < states; t++) {
          h_trans[i][b][s][t] = dist(rng);
        }
      }
    }
  }
         
  for (int i = 0; i < batch; i++) {
    for (int s = 0; s < states-1; s++) {
      h_start[i][s] = dist(rng);
    }
  }

  for (int i = 0; i < 2; i++) {
    for (int j = 0; j< 2; j++) {
      for (int b = 0; b < batch; b++) {
        for (int s = 0; s < states-1; s++) {
          h_like[i][j][b][s] = dist(rng);
        }
      }
    }
  }

  cudaMalloc((void**)&d_cur_forward, forward_matrix_size); 
  cudaMemcpy(d_cur_forward, h_cur_forward, forward_matrix_size, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_next_forward, forward_matrix_size);  

  cudaMalloc((void**)&d_emis, emissions_size);
  cudaMemcpy(d_emis, h_emis, forward_matrix_size, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_trans, transitions_size);
  cudaMemcpy(d_trans, h_trans, transitions_size, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_like, likelihood_size);
  cudaMemcpy(d_like, h_like, likelihood_size, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_start, start_transitions_size);
  cudaMemcpy(d_start, h_start, start_transitions_size, cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();

  auto t1 = std::chrono::high_resolution_clock::now();

  for(int count = 0; count < repeat; count++) {
    for (int i = 1; i < x_dim + 1; i++) {
      for (int j = 1; j < y_dim + 1; j++) {
        pair_HMM_forward<<<dimGrid, dimBlock>>>(i, j, d_cur_forward, d_trans, d_emis, d_like, d_start, d_next_forward);
        auto t = d_cur_forward;
        d_cur_forward = d_next_forward;
        d_next_forward = t;
      }
    }
  }
  cudaDeviceSynchronize();

  auto t2 = std::chrono::high_resolution_clock::now();
  std::chrono::duration<double, std::milli> milli = (t2 - t1);
  std::cout << "Total execution time " <<  milli.count() << " milliseconds\n" ;

  cudaMemcpy(h_cur_forward, d_cur_forward, forward_matrix_size, cudaMemcpyDeviceToHost);

  double checkSum = 0.0;
  for (int i = 0; i < x_dim+1; i++) {
    for (int j = 0; j < y_dim+1; j++) {
      for (int b = 0; b < batch; b++) {
        for (int s = 0; s < states-1; s++) {
          #ifdef DEBUG
          std::cout << h_cur_forward[i][j][b][s] << std::endl;
          #endif
          checkSum += h_cur_forward[i][j][b][s];
        }
      }
    }
  }
  std::cout << "Checksum " << checkSum << std::endl;

  cudaFree(d_cur_forward);
  cudaFree(d_next_forward);
  cudaFree(d_emis);
  cudaFree(d_trans);
  cudaFree(d_like);
  cudaFree(d_start);
  free(h_cur_forward);
  free(h_emis);
  free(h_trans);
  free(h_like);
  free(h_start);

  return 0;
}


