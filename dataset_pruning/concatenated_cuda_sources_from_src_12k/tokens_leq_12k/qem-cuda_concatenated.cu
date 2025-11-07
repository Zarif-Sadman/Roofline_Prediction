================================================================================
PROGRAM: qem-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: gpu_solver.cu
// RELATIVE PATH: qem-cuda/gpu_solver.cu
////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cuda.h>
#include <stdio.h>

// Convenience function for checking CUDA runtime API results
// can be wrapped around any runtime API call. No-op in release builds.
cudaError_t checkCuda(cudaError_t result) {
#if defined(DEBUG) || defined(_DEBUG)
  if (result != cudaSuccess) {
    fprintf(stderr, "CUDA Runtime Error: %s\n", cudaGetErrorString(result));
  }
#endif
  return result;
}

__global__ void QRdel(int n, const float *A, const float *B, const float *C,
                      const float *D, float *__restrict__ b,
                      float *__restrict__ c, float *__restrict__ d,
                      float *__restrict__ Q, float *__restrict__ R,
                      float *__restrict__ Qint, float *__restrict__ Rint,
                      float *__restrict__ del) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {

    b[i] = 0.75f * (B[i] / A[i]);
    c[i] = 0.50f * (C[i] / A[i]);
    d[i] = 0.25f * (D[i] / A[i]);

    Q[i] = (c[i] / 3.f) - ((b[i] * b[i]) / 9.f);
    R[i] = (b[i] * c[i]) / 6.f - (b[i] * b[i] * b[i]) / 27.f - 0.5f * d[i];

    // round Q and R to get around problems caused by floating point precision
    Q[i] = roundf(Q[i] * 1E5f) / 1E5f;
    R[i] = roundf(R[i] * 1E5f) / 1E5f;

    Qint[i] = (Q[i] * Q[i] * Q[i]);
    Rint[i] = (R[i] * R[i]);

    del[i] = Rint[i] + Qint[i];
    // del[i] = (R[i] * R[i]) + (Q[i] * Q[i] * Q[i]); // why not just Q*Q*Q +
    // R*R? Heisenbug. Heisenbug in release code
  }
}

__global__ void QuarticSolver(int n, const float *A, const float *B,
                              const float *C, const float *D, const float *b,
                              const float *Q, const float *R, const float *del,
                              float *__restrict__ theta,
                              float *__restrict__ sqrtQ, float *__restrict__ x1,
                              float *__restrict__ x2, float *__restrict__ x3,
                              float *__restrict__ temp,
                              float *__restrict__ min) {
  // solver for finding minimum (xmin) for f(x) = Ax^4 + Bx^3 + Cx^2 + Dx + E
  // undefined behaviour if A=0

  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    // comparing against 1E-5 to deal with potential problems with comparing
    // floats to zero
    if (del[i] <= 1E-5f) { // all 3 roots real

      /*sqrtQ = 2 * sqrt(-Q);
         theta = acos(R / (sqrtQ ^ 3));

         x1 = 2 * (sqrtQ*cos(theta / 3) - b/3;
         x2 = 2 * (sqrtQ*cos((theta + 2 * pi) / 3) - b/3);
         x3 = 2 * (sqrtQ*cos((theta + 4 * pi) / 3) - b/3);*/

      theta[i] = acosf((R[i] / sqrtf(-(Q[i] * Q[i] * Q[i]))));
      sqrtQ[i] = 2.f * sqrtf(-Q[i]);

      x1[i] = ((sqrtQ[i] * cosf((theta[i]) / 3.f)) - (b[i] / 3.f));
      x2[i] = ((sqrtQ[i] * cosf((theta[i] + 2.f * 3.1415927f) / 3.f)) -
               (b[i] / 3.f));
      x3[i] = ((sqrtQ[i] * cosf((theta[i] + 4.f * 3.1415927f) / 3.f)) -
               (b[i] / 3.f));

      // unrolled bubble sort
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      } // { swap(x1[i], x2[i]); }//swap
      if (x2[i] < x3[i]) {
        temp[i] = x2[i];
        x2[i] = x3[i];
        x3[i] = temp[i];
      } //{ swap(x2[i], x3[i]); }//swap
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      } //{ swap(x1[i], x2[i]); }//swap

      min[i] =
          A[i] *
                          ((x1[i] * x1[i] * x1[i] * x1[i]) -
                           (x3[i] * x3[i] * x3[i] * x3[i])) /
                          4.f +
                      B[i] *
                          ((x1[i] * x1[i] * x1[i]) - (x3[i] * x3[i] * x3[i])) /
                          3.f +
                      C[i] * ((x1[i] * x1[i]) - (x3[i] * x3[i])) / 2.f +
                      D[i] * (x1[i] - x3[i]) <=
                  0.f
              ? x1[i]
              : x3[i];

    }

    // if (del[i] > 0) { // only 1 real root
    else {

      /*S = (R + sqrtD)^(1 / 3);
         T = (R - sqrtD)^(1 / 3);
         x = S + T - b/3;*/

      x1[i] = cbrtf((R[i] + sqrtf(del[i]))) + cbrtf((R[i] - sqrtf(del[i]))) -
              (b[i] / 3.f); // real root

      // complex conjugate roots not relevant for minimisation

      x2[i] = 0;
      x3[i] = 0;

      min[i] = x1[i];
    }
  }
}

void QuarticMinimumGPU(int N, float *A, float *B, float *C, float *D, float *E,
                       float *min) {

  float *d_A, *d_B, *d_C, *d_D, *d_E, *d_bi, *d_ci, *d_di, *d_theta, *d_sqrtQ,
      *d_Q, *d_R, *d_Qint, *d_Rint, *d_del, *d_x1, *d_x2, *d_x3, *d_min,
      *d_temp;

  // kernel dims
  const int block_dim = 64;

  // device malloc
  checkCuda(cudaMalloc(&d_A, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_B, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_C, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_D, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_E, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_bi, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_ci, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_di, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_theta, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_sqrtQ, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_Q, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_R, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_Qint, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_Rint, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_del, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_x1, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_x2, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_x3, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_min, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_temp, N * sizeof(float)));

  cudaMemcpy(d_A, A, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_B, B, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_C, C, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_D, D, N * sizeof(float), cudaMemcpyHostToDevice);

  QRdel<<<(N + block_dim - 1) / block_dim, block_dim>>>(
      N, d_A, d_B, d_C, d_D, d_bi, d_ci, d_di, d_Q, d_R, d_Qint, d_Rint, d_del);

  QuarticSolver<<<(N + block_dim - 1) / block_dim, block_dim>>>(
      N, d_A, d_B, d_C, d_D, d_bi, d_Q, d_R, d_del, d_theta, d_sqrtQ, d_x1,
      d_x2, d_x3, d_temp, d_min);

  cudaMemcpy(min, d_min, N * sizeof(float), cudaMemcpyDeviceToHost);

  checkCuda(cudaFree(d_A));
  checkCuda(cudaFree(d_B));
  checkCuda(cudaFree(d_C));
  checkCuda(cudaFree(d_D));
  checkCuda(cudaFree(d_E));

  checkCuda(cudaFree(d_bi));
  checkCuda(cudaFree(d_ci));
  checkCuda(cudaFree(d_di));
  checkCuda(cudaFree(d_theta));
  checkCuda(cudaFree(d_sqrtQ));

  checkCuda(cudaFree(d_Q));
  checkCuda(cudaFree(d_R));
  checkCuda(cudaFree(d_Qint));
  checkCuda(cudaFree(d_Rint));
  checkCuda(cudaFree(d_del));

  checkCuda(cudaFree(d_x1));
  checkCuda(cudaFree(d_x2));
  checkCuda(cudaFree(d_x3));

  checkCuda(cudaFree(d_min));
  checkCuda(cudaFree(d_temp));
}

void QuarticMinimumGPUStreams(int N, float *A, float *B, float *C, float *D,
                              float *E, float *min) {

  float *d_A, *d_B, *d_C, *d_D, *d_E, *d_bi, *d_ci, *d_di, *d_theta, *d_sqrtQ,
      *d_Q, *d_R, *d_Qint, *d_Rint, *d_del, *d_x1, *d_x2, *d_x3, *d_min,
      *d_temp;

  // kernel dims
  const int block_dim = 64;

  // initialize streams
  const int nStreams = 4;
  const int streamSize = N / nStreams;
  const int streamBytes = streamSize * sizeof(float);

  cudaStream_t stream[nStreams + 1];

  for (int i = 0; i <= nStreams; ++i) {
    checkCuda(cudaStreamCreate(&stream[i]));
  }

  int offset = 0;

  // device malloc
  checkCuda(cudaMalloc(&d_A, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_B, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_C, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_D, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_E, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_bi, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_ci, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_di, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_theta, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_sqrtQ, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_Q, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_R, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_Qint, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_Rint, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_del, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_x1, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_x2, N * sizeof(float)));
  checkCuda(cudaMalloc(&d_x3, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_min, N * sizeof(float)));

  checkCuda(cudaMalloc(&d_temp, N * sizeof(float)));

  for (int i = 0; i < nStreams; ++i) {
    offset = i * streamSize;
    cudaMemcpyAsync(&d_A[offset], &A[offset], streamBytes,
                    cudaMemcpyHostToDevice, stream[i]);
    cudaMemcpyAsync(&d_B[offset], &B[offset], streamBytes,
                    cudaMemcpyHostToDevice, stream[i]);
    cudaMemcpyAsync(&d_C[offset], &C[offset], streamBytes,
                    cudaMemcpyHostToDevice, stream[i]);
    cudaMemcpyAsync(&d_D[offset], &D[offset], streamBytes,
                    cudaMemcpyHostToDevice, stream[i]);

    QRdel<<<(streamSize + block_dim - 1) / block_dim, block_dim, 0,
            stream[i]>>>(streamSize, &d_A[offset], &d_B[offset], &d_C[offset],
                         &d_D[offset], &d_bi[offset], &d_ci[offset],
                         &d_di[offset], &d_Q[offset], &d_R[offset],
                         &d_Qint[offset], &d_Rint[offset], &d_del[offset]);

    QuarticSolver<<<(streamSize + block_dim - 1) / block_dim, block_dim, 0,
                    stream[i]>>>(
        streamSize, &d_A[offset], &d_B[offset], &d_C[offset], &d_D[offset],
        &d_bi[offset], &d_Q[offset], &d_R[offset], &d_del[offset],
        &d_theta[offset], &d_sqrtQ[offset], &d_x1[offset], &d_x2[offset],
        &d_x3[offset], &d_temp[offset], &d_min[offset]);

    cudaMemcpyAsync(&min[offset], &d_min[offset], streamBytes,
                    cudaMemcpyDeviceToHost, stream[i]);
  }

  const int resstreamSize = N % nStreams;
  const int resstreamBytes = resstreamSize * sizeof(float);
  if (resstreamSize != 0) {// Catch last bit of data from potential unequal
                           // division between streams
    offset = nStreams * streamSize;

    cudaMemcpyAsync(&d_A[offset], &A[offset], resstreamBytes,
                    cudaMemcpyHostToDevice, stream[nStreams]);
    cudaMemcpyAsync(&d_B[offset], &B[offset], resstreamBytes,
                    cudaMemcpyHostToDevice, stream[nStreams]);
    cudaMemcpyAsync(&d_C[offset], &C[offset], resstreamBytes,
                    cudaMemcpyHostToDevice, stream[nStreams]);
    cudaMemcpyAsync(&d_D[offset], &D[offset], resstreamBytes,
                    cudaMemcpyHostToDevice, stream[nStreams]);

    QRdel<<<(resstreamSize + block_dim - 1) / block_dim, block_dim, 0,
            stream[nStreams]>>>(
        resstreamSize, &d_A[offset], &d_B[offset], &d_C[offset], &d_D[offset],
        &d_bi[offset], &d_ci[offset], &d_di[offset], &d_Q[offset], &d_R[offset],
        &d_Qint[offset], &d_Rint[offset], &d_del[offset]);

    QuarticSolver<<<(resstreamSize + block_dim - 1) / block_dim, block_dim, 0,
                    stream[nStreams]>>>(
        resstreamSize, &d_A[offset], &d_B[offset], &d_C[offset], &d_D[offset],
        &d_bi[offset], &d_Q[offset], &d_R[offset], &d_del[offset],
        &d_theta[offset], &d_sqrtQ[offset], &d_x1[offset], &d_x2[offset],
        &d_x3[offset], &d_temp[offset], &d_min[offset]);

    cudaMemcpyAsync(&min[offset], &d_min[offset], resstreamBytes,
                    cudaMemcpyDeviceToHost, stream[nStreams]);
  }

  cudaDeviceSynchronize();

  checkCuda(cudaFree(d_A));
  checkCuda(cudaFree(d_B));
  checkCuda(cudaFree(d_C));
  checkCuda(cudaFree(d_D));
  checkCuda(cudaFree(d_E));

  checkCuda(cudaFree(d_bi));
  checkCuda(cudaFree(d_ci));
  checkCuda(cudaFree(d_di));
  checkCuda(cudaFree(d_theta));
  checkCuda(cudaFree(d_sqrtQ));

  checkCuda(cudaFree(d_Q));
  checkCuda(cudaFree(d_R));
  checkCuda(cudaFree(d_Qint));
  checkCuda(cudaFree(d_Rint));
  checkCuda(cudaFree(d_del));

  checkCuda(cudaFree(d_x1));
  checkCuda(cudaFree(d_x2));
  checkCuda(cudaFree(d_x3));

  checkCuda(cudaFree(d_min));
  checkCuda(cudaFree(d_temp));

  for (int i = 0; i <= nStreams; ++i) {
    checkCuda(cudaStreamDestroy(stream[i]));
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: gpu_solver.h
// RELATIVE PATH: qem-cuda/gpu_solver.h
////////////////////////////////////////////////////////////////////////////////

#ifndef GPU_SOLVER_CUH
#define GPU_SOLVER_CUH

#include <cuda_runtime.h>

cudaError_t checkCuda(cudaError_t result);

__global__ void cubicSolver(int n, float *A, float *B, float *C, float *D,
                            float *Q, float *R, float *del, float *theta,
                            float *sqrtQ, float *x1, float *x2, float *x3,
                            float *x1_img, float *x2_img, float *x3_img);

__global__ void QRdel(int n, float *A, float *B, float *C, float *D, float *b,
                      float *c, float *d, float *Q, float *R, float *Qint,
                      float *Rint, float *del);

__global__ void QuarticSolver(int n, float *A, float *B, float *C, float *D,
                              float *b, float *Q, float *R, float *del,
                              float *theta, float *sqrtQ, float *x1, float *x2,
                              float *x3, float *temp, float *min);

__global__ void QuarticSolver_full(int n, float *A, float *B, float *C,
                                   float *D, float *b, float *c, float *d,
                                   float *Q, float *R, float *del, float *theta,
                                   float *sqrtQ, float *x1, float *x2,
                                   float *x3, float *temp, float *min);

void QuarticMinimumGPU(int N, float *A, float *B, float *C, float *D, float *E,
                       float *min);

void QuarticMinimumGPUStreams(int N, float *A, float *B, float *C, float *D,
                              float *E, float *min);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: main.cu
// RELATIVE PATH: qem-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <chrono> // for high_resolution_clock
#include <cstdio>
#include <random>

#include "reference.h"
#include "gpu_solver.h"

void generate_data(int size, int min, int max, float *data) {
  std::mt19937_64 generator{1993764};
  std::uniform_int_distribution<> dist{min, max};
  for (int i = 0; i < size; ++i) {
    data[i] = dist(generator);
  }
}


int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  int repeat = atoi(argv[1]);

  // number of functions
  int N = 1999999;
  printf("N = %d\n", N);

  float *A, *B, *C, *D, *E;
  float *minimum_ref, *minimum;

  checkCuda(cudaMallocHost((void **)&A, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&B, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&C, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&D, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&E, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&minimum_ref, N * sizeof(float)));
  checkCuda(cudaMallocHost((void **)&minimum, N * sizeof(float)));

  printf("generating data...\n");

  generate_data(N, -100, 100, A);
  generate_data(N, -100, 100, B);
  generate_data(N, -100, 100, C);
  generate_data(N, -100, 100, D);
  generate_data(N, -100, 100, E);

  for (int i = 0; i < N; i++) {
    if (A[i] == 0) {
      A[i] = 1;
    } // avoid undefined behaviour in solver when A=0
  }

  float dur = 0;
  float avg = 0;
  bool ok;

  printf("####################### Reference #############\n");

  for (int k = 0; k < repeat; ++k) {
    auto start = std::chrono::high_resolution_clock::now();

    QuarticMinimumCPU(N, A, B, C, D, E, minimum_ref);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> elapsed = end - start;
    dur = elapsed.count() * 1000;
    // printf("Time (ms): %f\n", dur);
    avg += dur;
  }

  printf("Execution time (ms): %f\n", avg / repeat);

  avg = 0;

  printf("####################### GPU (no streams) #############\n");

  for (int k = 0; k < repeat; ++k) {

    auto start = std::chrono::high_resolution_clock::now();

    QuarticMinimumGPU(N, A, B, C, D, E, minimum);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> elapsed = end - start;
    dur = elapsed.count() * 1000;
    // printf("Time (ms): %f\n", dur);
    avg += dur;
  }

  printf("Execution time (ms): %f\n", avg / repeat);

  ok = true;
  for (int i = 0; i < N; i++) {
    if (fabsf(minimum[i] - minimum_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  avg = 0;

  printf("####################### GPU (streams) #############\n");

  for (int k = 0; k < repeat; ++k) {

    auto start = std::chrono::high_resolution_clock::now();

    QuarticMinimumGPUStreams(N, A, B, C, D, E, minimum);

    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<float> elapsed = end - start;
    dur = elapsed.count() * 1000;
    // printf("Time (ms): %f\n", dur);
    avg += dur;
  }

  printf("Execution time (ms): %f\n", avg / repeat);

  ok = true;
  for (int i = 0; i < N; i++) {
    if (fabsf(minimum[i] - minimum_ref[i]) > 1e-3f) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  checkCuda(cudaFreeHost(A));
  checkCuda(cudaFreeHost(B));
  checkCuda(cudaFreeHost(C));
  checkCuda(cudaFreeHost(D));
  checkCuda(cudaFreeHost(E));
  checkCuda(cudaFreeHost(minimum_ref));
  checkCuda(cudaFreeHost(minimum));

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: reference.h
// RELATIVE PATH: qem-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

#include <cmath>
#include <memory>

void cubicSolver_cpu(int n, float *A, float *B, float *C, float *D, float *Q,
                     float *R, float *del, float *theta, float *sqrtQ,
                     float *x1, float *x2, float *x3, float *x1_img,
                     float *x2_img, float *x3_img) {
  // solver for finding roots (x1, x2, x3) for ax^3 + bx^2 + cx + d = 0

  const float TWO_PI = 2 * 3.1415927;
  const float FOUR_PI = 4 * 3.1415927;

#pragma omp parallel for
  for (int i = 0; i < n; ++i) {

    Q[i] = ((3 * C[i]) / A[i] - ((B[i] * B[i]) / (A[i] * A[i]))) / 9;
    R[i] = (((-(2 * (B[i] * B[i] * B[i])) / (A[i] * A[i] * A[i]))) +
            ((9 * (B[i] * C[i])) / (A[i] * A[i])) - ((27 * D[i]) / A[i])) /
           54;
    del[i] = ((R[i] * R[i])) + ((Q[i] * Q[i] * Q[i]));
  }

#pragma omp parallel for
  for (int i = 0; i < n; ++i) {

    // all 3 roots real
    if (del[i] <= 0) {

      theta[i] = acosf((float)(R[i] / sqrtf((float)-(Q[i] * Q[i] * Q[i]))));
      sqrtQ[i] = 2 * sqrtf((float)-Q[i]);

      x1[i] = (sqrtQ[i] * cosf((float)(theta[i] / 3)) - (B[i] / (A[i] * 3)));
      x2[i] = (sqrtQ[i] * cosf((float)(theta[i] + TWO_PI) / 3)) -
              (B[i] / (A[i] * 3));
      x3[i] = (sqrtQ[i] * cosf((float)(theta[i] + FOUR_PI) / 3)) -
              (B[i] / (A[i] * 3));
    }

    if (del[i] > 0) { // only 1 real root

      //            S = (R + sqrtD)^(1 / 3);
      //            T = (R - sqrtD)^(1 / 3);
      //            x = S + T - b/3a;

      // real root

      x1[i] = ((cbrtf((float)(R[i] + sqrtf((float)del[i])))) +
               cbrtf((float)(R[i] - sqrtf((float)del[i])))) -
              (B[i] / (3 * A[i]));

      x1_img[i] = 0;

      // complex conjugate roots

      x2[i] = -((cbrtf((float)(R[i] + sqrtf((float)del[i]))) +
                 cbrtf((float)(R[i] - sqrtf((float)del[i])))) /
                2) -
              (B[i] / (3 * A[i]));

      x2_img[i] = ((sqrtf((float)3) / 2) *
                   (cbrtf((float)(R[i] + sqrtf((float)del[i]))) -
                    cbrtf((float)(R[i] - sqrtf((float)del[i])))));

      x3[i] = x2[i];

      x3_img[i] = -x2_img[i];
    }

    if (Q[i] == 0 && R[i] == 0) { // all roots real and equal

      x1[i] = -(B[i] / 3);
      x2[i] = x1[i];
      x3[i] = x1[i];
    }
  }
}

void quarticSolver_cpu(int n, float *A, float *B, float *C, float *D, float *b,
                       float *c, float *d, float *Q, float *R, float *Qint,
                       float *Rint, float *del, float *theta, float *sqrtQ,
                       float *x1, float *x2, float *x3, float *temp,
                       float *min) {
  // solver for finding minimum (xmin) for f(x) = Ax^4 + Bx^3 + Cx^2 + Dx + E
  // undefined behaviour if A=0

#pragma omp parallel for
  for (int i = 0; i < n; ++i) {

    b[i] = 0.75 * (B[i] / A[i]);
    c[i] = 0.50 * (C[i] / A[i]);
    d[i] = 0.25 * (D[i] / A[i]);

    Q[i] = (c[i] / 3) - ((b[i] * b[i]) / 9);
    R[i] = (b[i] * c[i]) / 6 - (b[i] * b[i] * b[i]) / 27 - 0.5 * d[i];

    // round Q and R to get around problems caused by floating point precision
    Q[i] = roundf(Q[i] * 1E5) / 1E5;
    R[i] = roundf(R[i] * 1E5) / 1E5;

    Qint[i] = (Q[i] * Q[i] * Q[i]);
    Rint[i] = (R[i] * R[i]);

    del[i] = Rint[i] + Qint[i];
    // del[i] = (R[i] * R[i]) + (Q[i] * Q[i] * Q[i]); // why not just Q*Q*Q +
    // R*R? Heisenbug. Heisenbug in release code
  }
#pragma omp parallel for
  for (int i = 0; i < n; ++i) {
    // comparing against 1E-5 to deal with potential problems with comparing
    // floats to zero
    if (del[i] <= 1E-5) { // all 3 roots real

      theta[i] = acosf((float)(R[i] / sqrtf((float)-(Q[i] * Q[i] * Q[i]))));
      sqrtQ[i] = 2 * sqrtf((float)-Q[i]);

      x1[i] = ((sqrtQ[i] * cosf((float)(theta[i]) / 3)) - (b[i] / 3));
      x2[i] = ((sqrtQ[i] * cosf((float)(theta[i] + 2 * 3.1415927) / 3)) -
               (b[i] / 3));
      x3[i] = ((sqrtQ[i] * cosf((float)(theta[i] + 4 * 3.1415927) / 3)) -
               (b[i] / 3));

      // unrolled bubble sort  // this vs CUDA sort??
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      } // { swap(x1[i], x2[i]); }//swap
      if (x2[i] < x3[i]) {
        temp[i] = x2[i];
        x2[i] = x3[i];
        x3[i] = temp[i];
      } //{ swap(x2[i], x3[i]); }//swap
      if (x1[i] < x2[i]) {
        temp[i] = x1[i];
        x1[i] = x2[i];
        x2[i] = temp[i];
      } //{ swap(x1[i], x2[i]); }//swap

      min[i] =
          A[i] *
                          ((x1[i] * x1[i] * x1[i] * x1[i]) -
                           (x3[i] * x3[i] * x3[i] * x3[i])) /
                          4 +
                      B[i] *
                          ((x1[i] * x1[i] * x1[i]) - (x3[i] * x3[i] * x3[i])) /
                          3 +
                      C[i] * ((x1[i] * x1[i]) - (x3[i] * x3[i])) / 2 +
                      D[i] * (x1[i] - x3[i]) <=
                  0
              ? x1[i]
              : x3[i];
    } else {

      x1[i] = cbrtf((float)(R[i] + sqrtf((float)del[i]))) +
              cbrtf((float)(R[i] - sqrtf((float)del[i]))) -
              (b[i] / 3); // real root

      // complex conjugate roots not relevant for minimisation

      x2[i] = 0;
      x3[i] = 0;

      min[i] = x1[i];
    }
  }
}

void QuarticMinimumCPU(int N, float *A, float *B, float *C, float *D, float *E,
                       float *min_cpu) {

  auto Q = std::make_unique<float[]>(N);
  auto R = std::make_unique<float[]>(N);
  auto Qint = std::make_unique<float[]>(N);
  auto Rint = std::make_unique<float[]>(N);
  auto del = std::make_unique<float[]>(N);

  auto bi = std::make_unique<float[]>(N);
  auto ci = std::make_unique<float[]>(N);
  auto di = std::make_unique<float[]>(N);
  auto h_temp = std::make_unique<float[]>(N);

  auto h_theta = std::make_unique<float[]>(N);
  auto h_sqrtQ = std::make_unique<float[]>(N);

  auto x1_cpu = std::make_unique<float[]>(N);
  auto x2_cpu = std::make_unique<float[]>(N);
  auto x3_cpu = std::make_unique<float[]>(N);

  quarticSolver_cpu(N, A, B, C, D, bi.get(), ci.get(), di.get(), Q.get(),
                    R.get(), Qint.get(), Rint.get(), del.get(), h_theta.get(),
                    h_sqrtQ.get(), x1_cpu.get(), x2_cpu.get(), x3_cpu.get(),
                    h_temp.get(), min_cpu);
}


