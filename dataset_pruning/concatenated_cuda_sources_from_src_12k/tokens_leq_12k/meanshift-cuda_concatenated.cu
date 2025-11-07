================================================================================
PROGRAM: meanshift-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: constants.h
// RELATIVE PATH: meanshift-cuda/constants.h
////////////////////////////////////////////////////////////////////////////////

#ifndef CONSTANTS_H
#define CONSTANTS_H

#include <string>

namespace mean_shift::gpu {

    // Hyperparameters
    constexpr float RADIUS = 60;
    constexpr float SIGMA = 4;
    constexpr float DBL_SIGMA_SQ = (2 * SIGMA * SIGMA);
    constexpr float MIN_DISTANCE = 60;
    constexpr size_t NUM_ITER = 1000;
    constexpr float DIST_TO_REAL = 10;
    // Dataset
    constexpr int N = 10000;
    constexpr int D = 3;
    constexpr int M = 3;
    // Device
    constexpr int THREADS = 64;
    constexpr int BLOCKS = (N + THREADS - 1) / THREADS;
    constexpr int TILE_WIDTH = THREADS;

}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: meanshift-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <chrono>
#include <iostream>
#include <cuda.h>
#include "utils.h"
#include "constants.h"

namespace mean_shift::gpu {
  __global__ void mean_shift(const float *data, float *data_next) {
    size_t tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    if (tid < N) {
      size_t row = tid * D;
      float new_position[D] = {0.f};
      float tot_weight = 0.f;
      for (size_t i = 0; i < N; ++i) {
        size_t row_n = i * D;
        float sq_dist = 0.f;
        for (size_t j = 0; j < D; ++j) {
          sq_dist += (data[row + j] - data[row_n + j]) * (data[row + j] - data[row_n + j]);
        }
        if (sq_dist <= RADIUS) {
          float weight = expf(-sq_dist / DBL_SIGMA_SQ);
          for (size_t j = 0; j < D; ++j) {
            new_position[j] += weight * data[row_n + j];
          }
          tot_weight += weight;
        }
      }
      for (size_t j = 0; j < D; ++j) {
        data_next[row + j] = new_position[j] / tot_weight;
      }
    }
  }

  __global__ void mean_shift_tiling(const float* data, float* data_next) {

    // Shared memory allocation
    __shared__ float local_data[TILE_WIDTH * D];
    __shared__ float valid_data[TILE_WIDTH];
    // A few convenient variables
    int tid = (blockIdx.x * blockDim.x) + threadIdx.x;
    int row = tid * D;
    int local_row = threadIdx.x * D;
    float new_position[D] = {0.f};
    float tot_weight = 0.f;
    // Load data in shared memory
    for (int t = 0; t < BLOCKS; ++t) {
      int tid_in_tile = t * TILE_WIDTH + threadIdx.x;
      if (tid_in_tile < N) {
        int row_in_tile = tid_in_tile * D;
        for (int j = 0; j < D; ++j) {
          local_data[local_row + j] = data[row_in_tile + j];
        }
        valid_data[threadIdx.x] = 1;
      }
      else {
        for (int j = 0; j < D; ++j) {
          local_data[local_row + j] = 0;
        }
        valid_data[threadIdx.x] = 0;
      }
      __syncthreads();
      for (int i = 0; i < TILE_WIDTH; ++i) {
        int local_row_tile = i * D;
        float valid_radius = RADIUS * valid_data[i];
        float sq_dist = 0.;
        for (int j = 0; j < D; ++j) {
          sq_dist += (data[row + j] - local_data[local_row_tile + j]) *
                     (data[row + j] - local_data[local_row_tile + j]);
        }
        if (sq_dist <= valid_radius) {
          float weight = expf(-sq_dist / DBL_SIGMA_SQ);
          for (int j = 0; j < D; ++j) {
            new_position[j] += (weight * local_data[local_row_tile + j]);
          }
          tot_weight += (weight * valid_data[i]);
        }
      }
      __syncthreads();
    }
    if (tid < N) {
      for (int j = 0; j < D; ++j) {
        data_next[row + j] = new_position[j] / tot_weight;
      }
    }
  }
}

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cout << "Usage: " << argv[0] << " <path to data> <path to centroids>" << std::endl;
    return 1;
  }
  const auto path_to_data = argv[1];
  const auto path_to_centroids = argv[2];

  constexpr auto N = mean_shift::gpu::N;
  constexpr auto D = mean_shift::gpu::D;
  constexpr auto M = mean_shift::gpu::M;
  constexpr auto THREADS = mean_shift::gpu::THREADS;
  constexpr auto BLOCKS = mean_shift::gpu::BLOCKS;
  constexpr auto TILE_WIDTH = mean_shift::gpu::TILE_WIDTH;
  constexpr auto DIST_TO_REAL = mean_shift::gpu::DIST_TO_REAL;

  mean_shift::gpu::utils::print_info(path_to_data, N, D, BLOCKS, THREADS, TILE_WIDTH);

  // Load data
  const std::array<float, M * D> real = mean_shift::gpu::utils::load_csv<M, D>(path_to_centroids, ',');
  std::array<float, N * D> data = mean_shift::gpu::utils::load_csv<N, D>(path_to_data, ',');
  std::array<float, N * D> result;

  // Allocate GPU memory
  float *d_data;
  float *d_data_next;
  size_t data_bytes = N * D * sizeof(float);
  cudaMalloc((void**)&d_data, data_bytes);
  cudaMalloc((void**)&d_data_next, data_bytes);

  // Copy to GPU memory
  cudaMemcpy(d_data, data.data(), data_bytes, cudaMemcpyHostToDevice);

  // Run mean shift clustering and time the execution
  auto start = std::chrono::steady_clock::now();

  for (size_t i = 0; i < mean_shift::gpu::NUM_ITER; ++i) {
    mean_shift::gpu::mean_shift<<<BLOCKS, THREADS>>>(d_data, d_data_next);
    cudaDeviceSynchronize();
    mean_shift::gpu::utils::swap(d_data, d_data_next);
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "\nAverage execution time of mean-shift (base) "
            << (time * 1e-6f) / mean_shift::gpu::NUM_ITER << " ms\n" << std::endl;

  // Verify these centroids are sufficiently close to real ones
  cudaMemcpy(result.data(), d_data, data_bytes, cudaMemcpyDeviceToHost);
  auto centroids = mean_shift::gpu::utils::reduce_to_centroids<N, D>(result, mean_shift::gpu::MIN_DISTANCE);
  bool are_close = mean_shift::gpu::utils::are_close_to_real<M, D>(centroids, real, DIST_TO_REAL);
  if (centroids.size() == M && are_close)
     std::cout << "PASS\n";
  else
     std::cout << "FAIL\n";

  // Reset device data
  cudaMemcpy(d_data, data.data(), data_bytes, cudaMemcpyHostToDevice);

  start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < mean_shift::gpu::NUM_ITER; ++i) {
    mean_shift::gpu::mean_shift_tiling<<<BLOCKS, THREADS>>>(d_data, d_data_next);
    cudaDeviceSynchronize();
    mean_shift::gpu::utils::swap(d_data, d_data_next);
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "\nAverage execution time of mean-shift (opt) "
            << (time * 1e-6f) / mean_shift::gpu::NUM_ITER << " ms\n" << std::endl;

  // Verify these centroids are sufficiently close to real ones
  cudaMemcpy(result.data(), d_data, data_bytes, cudaMemcpyDeviceToHost);

  centroids = mean_shift::gpu::utils::reduce_to_centroids<N, D>(result, mean_shift::gpu::MIN_DISTANCE);
  are_close = mean_shift::gpu::utils::are_close_to_real<M, D>(centroids, real, DIST_TO_REAL);
  if (centroids.size() == M && are_close)
     std::cout << "PASS\n";
  else
     std::cout << "FAIL\n";

  cudaFree(d_data);
  cudaFree(d_data_next);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: utils.h
// RELATIVE PATH: meanshift-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILS_H
#define UTILS_H

#include <array>
#include <algorithm> // all_of
#include <cassert>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

namespace mean_shift::gpu::utils {

  template <const size_t N, const size_t D>
    std::array<float, N * D> load_csv(const std::string& path, const char delim) {
      assert(std::filesystem::exists(path));
      std::ifstream file(path);
      std::string line;
      std::array<float, N * D> data_matrix;
      for (size_t i = 0; i < N; ++i) {
        std::getline(file, line);
        std::stringstream line_stream(line);
        std::string cell;
        for (size_t j = 0; j < D; ++j) {
          std::getline(line_stream, cell, delim);
          data_matrix[i * D + j] = std::stof(cell);
        }
      }
      file.close();
      return data_matrix;
    }

  template <const size_t N, const size_t D>
    void write_csv(const std::array<float, N * D>& data, const std::string& path, const char delim) {
      std::ofstream output(path);
      for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < D - 1; ++j)
          output << data[i * D + j] << delim;
        output << data[i * D + D - 1] << '\n';
      }
      output.close();
      return;
    }

  template <typename T, const size_t K>
    void write_csv(const std::array<T, K>& data, const std::string& path, const char delim) {
      std::ofstream output(path);
      for (size_t i = 0; i < K; ++i) {
        output << data[i] << '\n';
      }
      output.close();
      return;
    }

  template <const size_t N, const size_t D>
    void print_data(const std::array<float, N * D>& data) {
      for (const auto& c : data) {
        for (int i = 0; i < D; i++)
          std::cout << c << ' ';
        std::cout << '\n';
      }
      return;
    }

  template <typename T, const size_t M>
    void print_data(const std::array<T, M>& data) {
      for (const auto& c : data)
        std::cout << c << '\n';
      return;
    }

  template <const size_t D>
    void print_data(const std::vector<std::array<float, D>>& data) {
      for (const auto& c : data) {
        for (int i = 0; i < D; i++)
          std::cout << c[i] << ' ';
        std::cout << '\n';
      }
      return;
    }

  void print_info(const std::string PATH_TO_DATA, 
      const size_t N, 
      const size_t D, 
      const size_t BLOCKS,
      const size_t THREADS) {
    std::cout << "\nDATASET:    " << PATH_TO_DATA << '\n';
    std::cout << "NUM POINTS: " << N << '\n';
    std::cout << "DIM:        " << D << '\n';
    std::cout << "BLOCKS:     " <<  BLOCKS << '\n';
    std::cout << "THREADS:    " << THREADS << '\n';
    return;
  }

  void print_info(const std::string PATH_TO_DATA, 
      const size_t N, 
      const size_t D, 
      const size_t BLOCKS,
      const size_t THREADS,
      const size_t TILE_WIDTH) {
    std::cout << "\nDATASET:    " << PATH_TO_DATA << '\n';
    std::cout << "NUM POINTS: " << N << '\n';
    std::cout << "DIM:        " << D << '\n';
    std::cout << "BLOCKS:     " <<  BLOCKS << '\n';
    std::cout << "THREADS:    " << THREADS << '\n';
    std::cout << "TILE WIDTH: " << TILE_WIDTH << '\n';
    return;
  }

  void swap(float* &a, float* &b){
    float *temp = a;
    a = b;
    b = temp;
    return;
  }

  template <const size_t N, const size_t D>
    std::vector<std::array<float, D>> reduce_to_centroids(std::array<float, N * D>& data, const float min_distance) {
      std::vector<std::array<float, D>> centroids;
      centroids.reserve(4);
      std::array<float, D> first_centroid;
      for (size_t j = 0; j < D; ++j) {
        first_centroid[j] = data[j];
      }
      centroids.emplace_back(first_centroid);
      for (size_t i = 0; i < N; ++i) {
        bool at_least_one_close = false;
        for (const auto& c : centroids) {
          float dist = 0;
          for (size_t j = 0; j < D; ++j) {
            dist += ((data[i * D + j] - c[j])*(data[i * D + j] - c[j]));
          }
          if (dist <= min_distance) {
            at_least_one_close = true;
          }
        }
        if (not at_least_one_close) {
          std::array<float, D> centroid;
          for (size_t j = 0; j < D; ++j) {
            centroid[j] = data[i * D + j];
          }
          centroids.emplace_back(centroid);
        }
      }
      return centroids;
    }

  template <const size_t M, const size_t D>
    bool are_close_to_real(const std::vector<std::array<float, D>>& centroids,
        const std::array<float, M * D>& real,
        const float eps_to_real) {
      std::array<bool, M> are_close {false};
      for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < M; ++j) {
          float dist = 0;
          for (size_t k = 0; k < D; ++k) {
            dist += ((centroids[i][k] - real[j * D + k])*(centroids[i][k] - real[j * D + k]));
          }
          if (dist <= eps_to_real) {
            are_close[i] = true;
          }
        }
      }
      return std::all_of(are_close.begin(), are_close.end(), [](const bool b){return b;}); 
    }
}

#endif


