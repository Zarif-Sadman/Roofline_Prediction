================================================================================
PROGRAM: coordinates-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: main.cu
// RELATIVE PATH: coordinates-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <thrust/transform.h>
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include "utils.hpp"

template <typename T>
void coordinates_transform(const int num_coords, const int repeat)
{
  thrust::host_vector<lonlat_2d<T>> h_input (num_coords);
  thrust::host_vector<cartesian_2d<T>> h_output (num_coords);
  thrust::host_vector<cartesian_2d<T>> h_ref_output (num_coords);

  lonlat_2d<T> h_origin;
  h_origin.x = (T)90; // arbitrary valid values
  h_origin.y = (T)45;

  // valid longitude [-180, 180] and latitude [-90, 90]
  for (int i = 0; i < num_coords; i++) {
    h_input[i].x = (T)(rand() % 360 - 180);
    h_input[i].y = (T)(rand() % 180 - 90);
  }

  thrust::device_vector<lonlat_2d<T>> d_input = h_input;
  thrust::device_vector<cartesian_2d<T>> d_output (num_coords);
 
  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    thrust::transform(d_input.cbegin(), d_input.cend(),
                      d_output.begin(), to_cartesian_functor<T>(h_origin));
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of device transform: %f (us)\n", (time * 1e-3f) / repeat);

  h_output = d_output;  // copy results from device to host

  start = std::chrono::steady_clock::now();
  for (int i = 0; i < 10; i++) {
    std::transform(h_input.cbegin(), h_input.cend(),
                   h_ref_output.begin(), to_cartesian_functor<T>(h_origin));
  }
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of host transform: %f (us)\n", (time * 1e-3f) / 10);

  bool ok = true;
  for (int i = 0; i < num_coords; i++) {
    if (!(h_output[i] == h_ref_output[i])) {
      ok = false;
      break;
    }
  }
  printf("%s\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <number of coordinates> <repeat>\n", argv[0]);
    return 1;
  }
  const int num_coords = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  srand(123);

  printf("\nDouble-precision coordinates transform\n");
  coordinates_transform<double>(num_coords, repeat);

  printf("\nSingle-precision coordinates transform\n");
  coordinates_transform<float>(num_coords, repeat);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: utils.hpp
// RELATIVE PATH: coordinates-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2022, NVIDIA CORPORATION.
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

#ifndef UTILS_HPP
#define UTILS_HPP

#pragma once

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HOST_DEVICE __host__ __device__
#else
#define HOST_DEVICE
#endif

#include <math.h>

constexpr double DEGREE_TO_RADIAN = M_PI / 180.0;
constexpr double RADIAN_TO_DEGREE = 180.0 / M_PI;

constexpr double EARTH_RADIUS_KM                = 6371.0;
constexpr double EARTH_CIRCUMFERENCE_EQUATOR_KM = 40000.0;
constexpr double EARTH_CIRCUMFERENCE_KM_PER_DEGREE = EARTH_CIRCUMFERENCE_EQUATOR_KM / 360.0;

/**
 * @brief A generic 2D vector type.
 *
 * This is the base type used in cuspatial for both Longitude/Latitude (LonLat) coordinate pairs and
 * Cartesian (X/Y) coordinate pairs. For LonLat pairs, the `x` member represents Longitude, and `y`
 * represents Latitude.
 *
 * @tparam T the base type for the coordinates
 */
template <typename T>
struct alignas(2 * sizeof(T)) vec_2d {
  using value_type = T;
  value_type x;
  value_type y;
};

/**
 * @brief A geographical Longitude/Latitude (LonLat) coordinate pair
 *
 * `x` is the longitude coordinate, `y` is the latitude coordinate.
 *
 * @tparam T the base type for the coordinates
 */
template <typename T>
struct alignas(2 * sizeof(T)) lonlat_2d : vec_2d<T> {
};

/**
 * @brief A Cartesian (x/y) coordinate pair.
 *
 * @tparam T the base type for the coordinates.
 */
template <typename T>
struct alignas(2 * sizeof(T)) cartesian_2d : vec_2d<T> {
};

/**
 * @brief Compare two 2D vectors for equality.
 */
template <typename T>
bool operator==(vec_2d<T> const& lhs, vec_2d<T> const& rhs)
{
  //return (lhs.x == rhs.x) && (lhs.y == rhs.y);
  return fabs(lhs.x - rhs.x) < 1e-3 && fabs(lhs.y - rhs.y) < 1e-3;
}

/**
 * @brief Element-wise addition of two 2D vectors.
 */
template <typename T>
vec_2d<T> HOST_DEVICE operator+(vec_2d<T> const& a, vec_2d<T> const& b)
{
  return vec_2d<T>{a.x + b.x, a.y + b.y};
}

/**
 * @brief Element-wise subtraction of two 2D vectors.
 */
template <typename T>
vec_2d<T> HOST_DEVICE operator-(vec_2d<T> const& a, vec_2d<T> const& b)
{
  return vec_2d<T>{a.x - b.x, a.y - b.y};
}

/**
 * @brief Scale a 2D vector by a factor @p r.
 */
template <typename T>
vec_2d<T> HOST_DEVICE operator*(vec_2d<T> vec, T const& r)
{
  return vec_2d<T>{vec.x * r, vec.y * r};
}

/**
 * @brief Scale a 2d vector by ratio @p r.
 */
template <typename T>
vec_2d<T> HOST_DEVICE operator*(T const& r, vec_2d<T> vec)
{
  return vec * r;
}

/**
 * @brief Compute dot product of two 2D vectors.
 */
template <typename T>
T HOST_DEVICE dot(vec_2d<T> const& a, vec_2d<T> const& b)
{
  return a.x * b.x + a.y * b.y;
}

/**
 * @brief Compute 2D determinant of a 2x2 matrix with column vectors @p a and @p b.
 */
template <typename T>
T HOST_DEVICE det(vec_2d<T> const& a, vec_2d<T> const& b)
{
  return a.x * b.y - a.y * b.x;
}

template <typename T>
HOST_DEVICE inline T midpoint(T a, T b)
{
  return (a + b) / (T)2;
}

template <typename T>
HOST_DEVICE inline T lon_to_x(T lon, T lat)
{
  return lon * EARTH_CIRCUMFERENCE_KM_PER_DEGREE * cos(lat * DEGREE_TO_RADIAN);
};

template <typename T>
HOST_DEVICE inline T lat_to_y(T lat)
{
  return lat * EARTH_CIRCUMFERENCE_KM_PER_DEGREE;
};

template <typename T>
struct to_cartesian_functor {
  to_cartesian_functor(lonlat_2d<T> origin) : _origin(origin) {}

  cartesian_2d<T> HOST_DEVICE operator()(lonlat_2d<T> loc)
  {
    cartesian_2d<T> t;
    t.x = lon_to_x(_origin.x - loc.x, midpoint(loc.y, _origin.y));
    t.y = lat_to_y(_origin.y - loc.y);
    return t;
  }

 private:
   lonlat_2d<T> _origin{};
};

#endif


