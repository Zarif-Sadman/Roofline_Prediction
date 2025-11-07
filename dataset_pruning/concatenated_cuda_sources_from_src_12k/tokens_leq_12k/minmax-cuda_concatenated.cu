================================================================================
PROGRAM: minmax-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: main.cu
// RELATIVE PATH: minmax-cuda/main.cu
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
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <thrust/extrema.h>
#include <thrust/execution_policy.h>
#include <thrust/device_vector.h>
#include "vec_2d.hpp"
#include "utils.hpp"

template <typename T>
struct compare
{
  HOST_DEVICE
  inline bool operator()(const vec_2d<T>& a, const vec_2d<T>& b) const
  {
    return a.x * a.x + a.y * a.y < b.x * b.x + b.y * b.y;
  }
};

template <typename T>
void eval (const T bounding_box_size, const int repeat) {

  auto const [total_points, points] = generate_points(bounding_box_size);

  printf("Total number of points: %zu\n", total_points);

  thrust::device_vector<vec_2d<T>> d_points (points);

  vec_2d<T> min_point[2] = {{}, {}}, max_point[2] = {{}, {}};

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    auto const min_point_itr = thrust::min_element(
      thrust::device, d_points.begin(), d_points.end(), compare<T>());
    min_point[0] = points[thrust::distance(d_points.begin(), min_point_itr)];

    auto const max_point_itr = thrust::max_element(
      thrust::device, d_points.begin(), d_points.end(), compare<T>());
    max_point[0] = points[thrust::distance(d_points.begin(), max_point_itr)];
  }

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of thrust:min() and thrust:max(): %f (us)\n",
         (time * 1e-3f) / repeat);

  start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    auto const point_itr = thrust::minmax_element(
      thrust::device, d_points.begin(), d_points.end(), compare<T>());

    min_point[1] = points[thrust::distance(d_points.begin(), point_itr.first)];
    max_point[1] = points[thrust::distance(d_points.begin(), point_itr.second)];
  }

  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of thrust:min_max(): %f (us)\n",
         (time * 1e-3f) / repeat);

  // Verify
  auto const min_itr = std::min_element(
    points.begin(), points.end(), compare<T>());
  auto r_min_point = points[std::distance(points.begin(), min_itr)];

  auto const max_itr = std::max_element(
    points.begin(), points.end(), compare<T>());
  auto r_max_point = points[std::distance(points.begin(), max_itr)];

  bool ok = (min_point[0] == r_min_point) && (max_point[0] == r_max_point);
  ok &= (min_point[1] == r_min_point) && (max_point[1] == r_max_point);
  printf("%s\n", ok ? "PASS" : "FAIL");
}

int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <bounding-box size> <repeat>\n", argv[0]);
    return 1;
  }
  const int size = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  eval((float)size, repeat);

  return 0; 
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: utils.hpp
// RELATIVE PATH: minmax-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////


template <typename T>
auto generate_rects(const T size)
{
  auto const phi = static_cast<T>((1 + std::sqrt(5)) * .5);

  vec_2d<T> tl{T{0}, T{0}}; // top left
  vec_2d<T> br{size, size}; // bottom right
  vec_2d<T> area = br - tl;

  std::size_t num_points = 0;
  std::vector<std::tuple<std::size_t, vec_2d<T>, vec_2d<T>>> rects{};

  do {
    switch (rects.size() % 4) {
      case 0: br.x = tl.x - (tl.x - br.x) / phi; break;
      case 1: br.y = tl.y - (tl.y - br.y) / phi; break;
      case 2: tl.x = tl.x + (br.x - tl.x) / phi; break;
      case 3: tl.y = tl.y + (br.y - tl.y) / phi; break;
    }

    area = br - tl;

    auto num_points_in_rect = static_cast<std::size_t>(std::sqrt(area.x * area.y * 1'000'000));

    rects.push_back(std::make_tuple(num_points_in_rect, tl, br));

    num_points += num_points_in_rect;
  } while (area.x > 1 && area.y > 1);

  return std::make_pair(num_points, std::move(rects));
}

/**
 * @brief Generate a random point within a window of [minXY, maxXY]
 */
template <typename T>
vec_2d<T> random_point(vec_2d<T> minXY, vec_2d<T> maxXY)
{
  auto x = minXY.x + (maxXY.x - minXY.x) * rand() / static_cast<T>(RAND_MAX);
  auto y = minXY.y + (maxXY.y - minXY.y) * rand() / static_cast<T>(RAND_MAX);
  return vec_2d<T>{x, y};
}

template <typename T>
std::pair<std::size_t, std::vector<vec_2d<T>>> generate_points(const T size)
{
  auto const [total_points, rects] = generate_rects(size);

  srand(123);
  std::size_t point_offset{0};
  std::vector<vec_2d<T>> h_points(total_points);
  for (auto const& rect : rects) {
    auto const num_points_in_rect = std::get<0>(rect);
    auto const tl                 = std::get<1>(rect);
    auto const br                 = std::get<2>(rect);
    auto points_begin             = h_points.begin() + point_offset;
    auto points_end               = points_begin + num_points_in_rect;
    std::generate(points_begin, points_end, [&]() { return random_point<T>(tl, br); });
    point_offset += num_points_in_rect;
  }
  return {total_points, h_points};
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: vec_2d.hpp
// RELATIVE PATH: minmax-cuda/vec_2d.hpp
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

#pragma once

#include <ostream>

#if defined(__NVCC__) || defined(__HIPCC__)
  #define HOST_DEVICE __host__ __device__
#else
  #define HOST_DEVICE
#endif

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
 * @brief Output stream operator for `vec_2d<T>` for human-readable formatting
 */
template <typename T>
std::ostream& operator<<(std::ostream& os, vec_2d<T> const& vec)
{
  return os << "(" << vec.x << "," << vec.y << ")";
}

/**
 * @brief Compare two 2D vectors for equality.
 */
template <typename T>
bool operator==(vec_2d<T> const& lhs, vec_2d<T> const& rhs)
{
  return (lhs.x == rhs.x) && (lhs.y == rhs.y);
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


