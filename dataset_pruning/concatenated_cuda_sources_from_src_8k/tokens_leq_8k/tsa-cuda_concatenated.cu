================================================================================
PROGRAM: tsa-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernels.h
// RELATIVE PATH: tsa-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

template<typename T, int BLOCK_WIDTH, int BLOCK_HEIGHT, int MARGIN_X, int MARGIN_Y, int BACKWARDS>
inline __device__ void trotter_vert_pair(
    T a, T b, 
    int width, int height,
    T &cell_r, T &cell_i, 
    int kx, int ky, int py, 
    T rl[BLOCK_HEIGHT][BLOCK_WIDTH],
    T im[BLOCK_HEIGHT][BLOCK_WIDTH]) 
{
  T peer_r;
  T peer_i;

  const int ky_peer = ky + 1 - 2 * BACKWARDS;
  if (py >= BACKWARDS && py < height - 1 + BACKWARDS && ky >= BACKWARDS && ky < BLOCK_HEIGHT - 1 + BACKWARDS) {
    peer_r = rl[ky_peer][kx];
    peer_i = im[ky_peer][kx];
    rl[ky_peer][kx] = a * peer_r - b * cell_i;
    im[ky_peer][kx] = a * peer_i + b * cell_r;
    cell_r = a * cell_r - b * peer_i;
    cell_i = a * cell_i + b * peer_r;
  }
}


template<typename T, int BLOCK_WIDTH, int BLOCK_HEIGHT, int MARGIN_X, int MARGIN_Y, int BACKWARDS>
inline __device__ void trotter_horz_pair(
    T a, T b, 
    int width, int height,
    T &cell_r, T &cell_i, 
    int kx, int ky, int px, 
    T rl[BLOCK_HEIGHT][BLOCK_WIDTH],
    T im[BLOCK_HEIGHT][BLOCK_WIDTH]) 
{
  T peer_r;
  T peer_i;

  const int kx_peer = kx + 1 - 2 * BACKWARDS;
  if (px >= BACKWARDS && px < width - 1 + BACKWARDS && kx >= BACKWARDS && kx < BLOCK_WIDTH - 1 + BACKWARDS) {
    peer_r = rl[ky][kx_peer];
    peer_i = im[ky][kx_peer];
    rl[ky][kx_peer] = a * peer_r - b * cell_i;
    im[ky][kx_peer] = a * peer_i + b * cell_r;
    cell_r = a * cell_r - b * peer_i;
    cell_i = a * cell_i + b * peer_r;
  }
}


template<typename T, int STEPS, int BLOCK_X, int BLOCK_Y, int MARGIN_X, int MARGIN_Y, int STRIDE_Y>
__global__ void kernel(
    T a, T b, int width, int height, 
    const T * __restrict__ p_real,
    const T * __restrict__ p_imag,
          T * __restrict__ p2_real,
          T * __restrict__ p2_imag) 
{
  __shared__ T rl[BLOCK_Y][BLOCK_X];
  __shared__ T im[BLOCK_Y][BLOCK_X];

  int px = blockIdx.x * (BLOCK_X - 2 * STEPS * MARGIN_X) + threadIdx.x - STEPS * MARGIN_X;
  int py = blockIdx.y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + threadIdx.y - STEPS * MARGIN_Y;

  // Read block from global into shared memory
  if (px >= 0 && px < width) {
    #pragma unroll
    for (int i = 0, pidx = py * width + px; i < BLOCK_Y / STRIDE_Y; ++i, pidx += STRIDE_Y * width) {
      if (py + i * STRIDE_Y >= 0 && py + i * STRIDE_Y < height) {
        rl[threadIdx.y + i * STRIDE_Y][threadIdx.x] = p_real[pidx];
        im[threadIdx.y + i * STRIDE_Y][threadIdx.x] = p_imag[pidx];
      }
    }
  }

  __syncthreads();

  // Place threads along the black cells of a checkerboard pattern
  int sx = threadIdx.x;
  int sy;
  if ((STEPS * MARGIN_X) % 2 == (STEPS * MARGIN_Y) % 2) {
    sy = 2 * threadIdx.y + threadIdx.x % 2;
  } else {
    sy = 2 * threadIdx.y + 1 - threadIdx.x % 2;
  }

  // global y coordinate of the thread on the checkerboard (px remains the same)
  // used for range checks
  int checkerboard_py = blockIdx.y * (BLOCK_Y - 2 * STEPS * MARGIN_Y) + sy - STEPS * MARGIN_Y;

  // keep the fixed black cells on registers, reds are updated in shared memory
  T cell_r[BLOCK_Y / (STRIDE_Y * 2)];
  T cell_i[BLOCK_Y / (STRIDE_Y * 2)];

  // read black cells to registers
  #pragma unroll
  for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
    cell_r[part] = rl[sy + part * 2 * STRIDE_Y][sx];
    cell_i[part] = im[sy + part * 2 * STRIDE_Y][sx];
  }

  // update cells STEPS full steps
  #pragma unroll
  for (int i = 0; i < STEPS; i++) {
    // 12344321
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_vert_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 0>(
          a, b, width, height, cell_r[part], cell_i[part], 
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_horz_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 0>(
          a, b, width, height, cell_r[part], cell_i[part],
          sx, sy + part * 2 * STRIDE_Y, px, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_vert_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 1>(
          a, b, width, height, cell_r[part], cell_i[part], 
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_horz_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 1>(
          a, b, width, height, cell_r[part], cell_i[part],
          sx, sy + part * 2 * STRIDE_Y, px, rl, im);
    }
    __syncthreads();

    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_horz_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 1>(
          a, b, width, height, cell_r[part], cell_i[part],
          sx, sy + part * 2 * STRIDE_Y, px, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_vert_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 1>(
          a, b, width, height, cell_r[part], cell_i[part],
          sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_horz_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 0>(
          a, b, width, height, cell_r[part], cell_i[part],
          sx, sy + part * 2 * STRIDE_Y, px, rl, im);
    }
    __syncthreads();
    #pragma unroll
    for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
      trotter_vert_pair<T, BLOCK_X, BLOCK_Y, STEPS * MARGIN_X, STEPS * MARGIN_Y, 0>
        (a, b, width, height, cell_r[part], cell_i[part], 
         sx, sy + part * 2 * STRIDE_Y, checkerboard_py + part * 2 * STRIDE_Y, rl, im);
    }
    __syncthreads();
  }

  // write black cells in registers to shared memory
  #pragma unroll
  for (int part = 0; part < BLOCK_Y / (STRIDE_Y * 2); ++part) {
    rl[sy + part * 2 * STRIDE_Y][sx] = cell_r[part];
    im[sy + part * 2 * STRIDE_Y][sx] = cell_i[part];
  }
  __syncthreads();

  // discard the halo and copy results from shared to global memory
  sx = threadIdx.x + STEPS * MARGIN_X;
  sy = threadIdx.y + STEPS * MARGIN_Y;
  px += STEPS * MARGIN_X;
  py += STEPS * MARGIN_Y;
  if (sx < BLOCK_X - STEPS * MARGIN_X && px < width) {
    #pragma unroll
    for (int i = 0, pidx = py * width + px; i < BLOCK_Y / STRIDE_Y; ++i, pidx += STRIDE_Y * width) {
      if (sy + i * STRIDE_Y < BLOCK_Y - STEPS * MARGIN_Y && py + i * STRIDE_Y < height) {
        p2_real[pidx] = rl[sy + i * STRIDE_Y][sx];
        p2_imag[pidx] = im[sy + i * STRIDE_Y][sx];
      }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: tsa-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <complex>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <cuda.h>
#include "kernels.h"
#include "reference.h"

template <typename T>
void init_p(T *p_real, T *p_imag, int width, int height) {
  double s = 64.0;
  for (int j = 1; j <= height; j++) {
    for (int i = 1; i <= width; i++) {
      // p(i,j)=exp(-((i-180.)**2+(j-300.)**2)/(2*s**2))*exp(im*0.4*(i+j-480.))
      std::complex<T> tmp = std::complex<T>(
        exp(-(pow(i - 180.0, 2.0) + pow(j - 300.0, 2.0)) / (2.0 * pow(s, 2.0))), 0.0) *
        exp(std::complex<T>(0.0, 0.4 * (i + j - 480.0)));

      p_real[(j-1) * width + i-1] = real(tmp);
      p_imag[(j-1) * width + i-1] = imag(tmp);
    }
  }
}

template <typename T>
void tsa(int width, int height, int repeat) {

  T * p_real = new T[width * height];
  T * p_imag = new T[width * height];
  T * h_real = new T[width * height];
  T * h_imag = new T[width * height];

  // initialize p_real and p_imag matrices
  init_p(p_real, p_imag, width, height);

  // precomputed values
  T a = cos(0.02);
  T b = sin(0.02);

  // compute reference results
  memcpy(h_imag, p_imag, sizeof(T)*width*height);
  memcpy(h_real, p_real, sizeof(T)*width*height);
  reference(h_real, h_imag, a, b, width, height, repeat);

  // thread block / shared memory block width
  const int BLOCK_X = 16;
  // shared memory block height
  const int BLOCK_Y = sizeof(T) == 8 ? 32 : 96;
  // thread block height
  const int STRIDE_Y = 16;

  // halo sizes on each side
  const int MARGIN_X = 3;
  const int MARGIN_Y = 4;

  // time step
  const int STEPS = 1;

  dim3 grids ((width + (BLOCK_X - 2 * STEPS * MARGIN_X) - 1) / (BLOCK_X - 2 * STEPS * MARGIN_X),
              (height + (BLOCK_Y - 2 * STEPS * MARGIN_Y) - 1) / (BLOCK_Y - 2 * STEPS * MARGIN_Y));
  dim3 blocks (BLOCK_X, STRIDE_Y);
  int sense = 0;

  // pointers to ping-pong arrays
  T *d_real[2];
  T *d_imag[2];

  cudaMalloc((void**)(&d_real[0]), width * height * sizeof(T));
  cudaMalloc((void**)(&d_real[1]), width * height * sizeof(T));
  cudaMalloc((void**)(&d_imag[0]), width * height * sizeof(T));
  cudaMalloc((void**)(&d_imag[1]), width * height * sizeof(T));
  cudaMemcpy(d_real[0], p_real, width * height * sizeof(T), cudaMemcpyHostToDevice);
  cudaMemcpy(d_imag[0], p_imag, width * height * sizeof(T), cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    kernel<T, STEPS, BLOCK_X, BLOCK_Y, MARGIN_X, MARGIN_Y, STRIDE_Y>
          <<<grids, blocks>>>(a, b, width, height,
           d_real[sense], d_imag[sense], d_real[1-sense], d_imag[1-sense]);
    sense = 1 - sense; // swap
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (us)\n", (time * 1e-3f) / repeat);

  cudaMemcpy(p_real, d_real[sense], width * height * sizeof(T), cudaMemcpyDeviceToHost);
  cudaMemcpy(p_imag, d_imag[sense], width * height * sizeof(T), cudaMemcpyDeviceToHost);

  // verify
  bool ok = true;
  for (int i = 0; i < width * height; i++) {
    if (fabs(p_real[i] - h_real[i]) > 1e-3) {
      ok = false;
      break;
    }
    if (fabs(p_imag[i] - h_imag[i]) > 1e-3) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");

  delete[] p_real;
  delete[] p_imag;
  delete[] h_real;
  delete[] h_imag;
  cudaFree(d_real[0]);
  cudaFree(d_real[1]);
  cudaFree(d_imag[0]);
  cudaFree(d_imag[1]);
}

int main(int argc, char** argv) {
  if (argc != 4) {
    printf("Usage: %s <matrix width> <matrix height> <repeat>\n", argv[0]);
    return 1;
  }
  int width = atoi(argv[1]);   // matrix width
  int height = atoi(argv[2]);  // matrix height
  int repeat = atoi(argv[3]);  // repeat kernel execution

  printf("TSA in float32\n");
  tsa<float>(width, height, repeat);

  printf("\n");

  printf("TSA in float64\n");
  tsa<double>(width, height, repeat);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: reference.h
// RELATIVE PATH: tsa-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

template <typename T>
void kernel1(T *p_real, T *p_imag, float a, float b, int width, int height) {
  for (int x = 0, peer = width; x < width; x += 2, peer += 2) {
    T tmp_real = p_real[x];
    T tmp_imag = p_imag[x];
    p_real[x] = a * tmp_real - b * p_imag[peer];
    p_imag[x] = a * tmp_imag + b * p_real[peer];
    p_real[peer] = a * p_real[peer] - b * tmp_imag;
    p_imag[peer] = a * p_imag[peer] + b * tmp_real;
  }
  for (int y = 1; y < height - 1; y++) {
    for (int idx = y * width + y % 2, peer = idx + width; idx < (y + 1) * width; idx += 2, peer += 2) {
      T tmp_real = p_real[idx];
      T tmp_imag = p_imag[idx];
      p_real[idx] = a * p_real[idx] - b * p_imag[peer];
      p_imag[idx] = a * p_imag[idx] + b * p_real[peer];
      p_real[peer] = a * p_real[peer] - b * tmp_imag;
      p_imag[peer] = a * p_imag[peer] + b * tmp_real;
    }
  }
}

template <typename T>
void kernel2(T *p_real, T *p_imag, float a, float b, int width, int height) {
  for (int y = 0; y < height; y++) {
    for (int idx = y * width + y % 2, peer = idx + 1; idx < (y + 1) * width - 1; idx += 2, peer += 2) {
      T tmp_real = p_real[idx];
      T tmp_imag = p_imag[idx];
      p_real[idx] = a * tmp_real - b * p_imag[peer];
      p_imag[idx] = a * tmp_imag + b * p_real[peer];
      p_real[peer] = a * p_real[peer] - b * tmp_imag;
      p_imag[peer] = a * p_imag[peer] + b * tmp_real;
    }
  }
}

template <typename T>
void kernel3(T *p_real, T *p_imag, float a, float b, int width, int height) {
  for (int x = 1, peer = width + 1; x < width; x += 2, peer += 2) {
    float tmp_real = p_real[x];
    float tmp_imag = p_imag[x];
    p_real[x] = a * tmp_real - b * p_imag[peer];
    p_imag[x] = a * tmp_imag + b * p_real[peer];
    p_real[peer] = a * p_real[peer] - b * tmp_imag;
    p_imag[peer] = a * p_imag[peer] + b * tmp_real;
  }
  for (int y = 1; y < height - 1; y++) {
    for (int idx = y * width + 1 - y % 2, peer = idx + width; idx < (y + 1) * width; idx += 2, peer += 2) {
      float tmp_real = p_real[idx];
      float tmp_imag = p_imag[idx];
      p_real[idx] = a * tmp_real - b * p_imag[peer];
      p_imag[idx] = a * tmp_imag + b * p_real[peer];
      p_real[peer] = a * p_real[peer] - b * tmp_imag;
      p_imag[peer] = a * p_imag[peer] + b * tmp_real;
    }
  }
}

template <typename T>
void kernel4(T *p_real, T *p_imag, float a, float b, int width, int height) {
  for (int y = 0; y < height; y++) {
    for (int idx = y * width + 1 - (y % 2), peer = idx + 1; idx < (y + 1) * width - 1; idx += 2, peer += 2) {
      T tmp_real = p_real[idx];
      T tmp_imag = p_imag[idx];
      p_real[idx] = a * tmp_real - b * p_imag[peer];
      p_imag[idx] = a * tmp_imag + b * p_real[peer];
      p_real[peer] = a * p_real[peer] - b * tmp_imag;
      p_imag[peer] = a * p_imag[peer] + b * tmp_real;
    }
  }
}

template <typename T>
void reference(T *p_real, T *p_imag, float a, float b, int width, int height, int repeat) {
  for (int i = 0; i < repeat; i++) {
    kernel1(p_real, p_imag, a, b, width, height);
    kernel2(p_real, p_imag, a, b, width, height);
    kernel3(p_real, p_imag, a, b, width, height);
    kernel4(p_real, p_imag, a, b, width, height);
    kernel4(p_real, p_imag, a, b, width, height);
    kernel3(p_real, p_imag, a, b, width, height);
    kernel2(p_real, p_imag, a, b, width, height);
    kernel1(p_real, p_imag, a, b, width, height);
  }
}


