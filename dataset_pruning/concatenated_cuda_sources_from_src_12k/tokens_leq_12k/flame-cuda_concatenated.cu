================================================================================
PROGRAM: flame-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: flame.hpp
// RELATIVE PATH: flame-cuda/flame.hpp
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2009-2010 Christoph Schied <Christoph.Schied@uni-ulm.de>
 *
 * This file is part of flame.
 *
 * flame is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * flame is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with flame.  If not, see <http://www.gnu.org/licenses/>.
 */


#ifndef  __FLAME_HPP__
#define  __FLAME_HPP__

#define WIDTH 800
#define HEIGHT 600
#define BPP 32

#define NUM_FUNCTIONS 20
#define VARIATIONS_PER_FUNCTION 5
#define NUM_VARIATIONS 49
#define NUM_THREADS (1 << 14)
#define THREADS_PER_BLOCK 32
#define NUM_POINTS_PER_THREAD 64
#define NUM_ITERATIONS 15
#define NUM_RANDOMS (1 << 22)
#define NUM_PERMUTATIONS 2048

struct VariationParameter {
  int idx;
  float factor;
};

struct ConstMemParams {
  VariationParameter variation_parameters[NUM_FUNCTIONS][VARIATIONS_PER_FUNCTION];
  float function_colors[NUM_FUNCTIONS];
  float pre_transform_params[NUM_FUNCTIONS][6];
  float post_transform_params[NUM_FUNCTIONS][6];
  int frame_counter;
  int enable_sierpinski;
  int thread_function_mapping[NUM_FUNCTIONS];
};

struct PermSortElement
{
  int value;
  unsigned short idx;

  int operator<(const struct PermSortElement &f) const {
    return this->value < f.value;
  }
};


unsigned mersenne_twister(unsigned *mersenne_state);

float radical_inverse(unsigned int n, unsigned int base);

void check_cuda_error(const char *msg);

extern int num_samples;
extern char *random_samples;
extern int frame_counter;
extern ConstMemParams const_mem_params;
extern float function_weights[NUM_FUNCTIONS];



#endif  /*__FLAME_HPP__*/



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: iteration.cu
// RELATIVE PATH: flame-cuda/iteration.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2009-2010 Christoph Schied <Christoph.Schied@uni-ulm.de>
 *
 * This file is part of flame.
 *
 * flame is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * flame is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with flame.  If not, see <http://www.gnu.org/licenses/>.
 */


__device__ void
affine_transform(float2 &p, const float *params)
{
  float2 tmp;
  tmp.x = params[0] * p.x + params[1] * p.y + params[2];
  tmp.y = params[3] * p.x + params[4] * p.y + params[5];

  p.x = tmp.x;
  p.y = tmp.y;
}

  __device__ void
sierpinski(float2 &p, int idx)
{
  p.x = p.x / 2.0f;
  p.y = p.y / 2.0f;
  switch(idx % 3) {
    case 0:
      break;
    case 1:
      p.x += 0.5f;
      break;
    case 2:
      p.y += 0.5f;
      break;
  }
}

#undef M_PI
#define M_PI 3.1415926535f

__device__ void
iteration_fractal_flame(float2 &p, 
    float &color,
    int idx,
    int threadidx,
    const float *random_numbers,
    const ConstMemParams &params)
{

#define A params.pre_transform_params[idx][0]
#define B params.pre_transform_params[idx][1]
#define C params.pre_transform_params[idx][2]
#define D params.pre_transform_params[idx][3]
#define E params.pre_transform_params[idx][4]
#define F params.pre_transform_params[idx][5]

#define RANDOM(i) random_numbers[\
  (threadidx + (params.frame_counter << 7) * i)\
  & (NUM_RANDOMS - 1)]

  switch(params.enable_sierpinski) {
    default:
    case 0:
      break;
    case 1:
      sierpinski(p, threadidx);
      break;
    case 2:
      sierpinski(p, idx);
      break;
  }

  affine_transform(p, &params.pre_transform_params[idx][0]);

  float rad_square = p.x * p.x + p.y * p.y,
        radius     = sqrtf(rad_square),
        inv_radius = 1.0f / radius,
        theta      = atan2f(p.x, p.y),
        phi        = atan2f(p.y, p.x);

  float2 point_out;
  point_out.x = 0.0f;
  point_out.y = 0.0f;

  const VariationParameter *vp = &params.variation_parameters[idx][0];

  for(int i = 0; i < VARIATIONS_PER_FUNCTION; i++) {
    if(fabsf(vp[i].factor) < 0.01f)
      continue;
    float2 point;
    switch(vp[i].idx) {
      /* {{{ Variations */
      case 0:
        point.x = p.x;
        point.y = p.y;
        break;
      case 1:
        point.x = sinf(p.x);
        point.y = sinf(p.y);
        break;
      case 2:
        point.x = p.x / rad_square;
        point.y = p.y / rad_square;
        break;
      case 3:
        point.x = p.x * sinf(rad_square) - p.y * cosf(rad_square);
        point.y = p.x * cosf(rad_square) + p.y * sinf(rad_square);
        break;
      case 4:
        point.x = (p.x - p.y) * (p.x + p.y) * inv_radius;
        point.y = 2.0f * p.x * p.y * inv_radius;
        break;
      case 5:
        point.x = theta / M_PI;
        point.y = radius - 1.0f;
        break;
      case 6:
        point.x = radius * sinf(theta + radius);
        point.y = radius * cosf(theta - radius);
        break;
      case 7:
        point.x = radius * sinf(theta * radius);
        point.y = -radius * cosf(theta * radius);
        break;
      case 8: {
          float pi_r = M_PI * radius,
                theta_pi = theta / M_PI;
          point.x = theta_pi * sinf(pi_r);
          point.y = theta_pi * cosf(pi_r);
          break;
        }
      case 9:
        point.x = radius * (cosf(theta) + sinf(radius));
        point.y = radius * (sinf(theta) - cosf(radius));
        break;
      case 10:
        point.x = sinf(theta) / radius;
        point.y = radius * cosf(theta);
        break;
      case 11:
        point.x = sinf(theta) * cosf(radius);
        point.y = cosf(theta) * sinf(radius);
        break;
      case 12: {
           float p0 = powf(sinf(theta + radius), 3);
           float p1 = powf(sinf(theta - radius), 3);
           point.x = radius * (p0 + p1);
           point.y = radius * (p0 - p1);
           break;
         }
      case 13: {
           float sqrt_r = sqrtf(radius);
           float omega = RANDOM(0) > 0.5f ? 0.0f : M_PI;
           point.x = sqrt_r * cosf(theta / 2.0f + omega);
           point.y = sqrt_r * sinf(theta / 2.0f + omega);
           break;
         }
      case 14: {
           switch(((p.x >= 0.0f) << 1) | (p.y >= 0.0f)) {
             case 3: /* x >= 0, y >= 0 */
               point.x = p.x;
               point.y = p.y;
               break;
             case 1: /* x < 0, y >= 0 */
               point.x = 2.0f * p.x;
               point.y = p.y;
               break;
             case 2: /* x >= 0, y < 0 */
               point.x = p.x;
               point.y = p.y / 2.0f;
               break;
             case 0:
               point.x = 2.0f * p.x;
               point.y = p.y / 2.0f;
               break;
           }
           break;
         }
      case 15:
         point.x = p.x + B * sinf(p.y / (C * C));
         point.y = p.y + E * sinf(p.x / (F * F));
         break;
      case 16:
         point.x = point.y = 2.0f / (radius + 1.0f);
         point.x *= p.y;
         point.y *= p.x;
         break;
      case 17:
         point.x = p.x + C * sinf(tanf(3.0f * p.y));
         point.y = p.y + F * sinf(tanf(3.0f * p.x));
         break;
      case 18:
         point.x = point.y = expf(p.x - 1.0f);
         point.x *= cosf(M_PI * p.y);
         point.y *= sinf(M_PI * p.y);
         break;
      case 19:
         point.x = point.y = powf(radius, sinf(theta));
         point.x *= cosf(theta);
         point.y *= sinf(theta);
         break;
      case 20:
         point.x = cosf(M_PI * p.x) * coshf(p.y);
         point.y = -sinf(M_PI * p.x) * sinhf(p.y);
         break;
      case 21:
         point.x = point.y = fmodf(radius + C * C, 2.0f * C * C) - C * C
           + radius * (1.0f - C * C);
         point.x *= cosf(theta);
         point.y *= sinf(theta);
         break;
      case 22: {
           float t = M_PI * C * C;
           if(fmodf(theta + F, t) > t / 2.0f) {
             point.x = radius * cosf(theta - t / 2.0f);
             point.y = radius * sinf(theta - t / 2.0f);
           }
           else {
             point.x = radius * cosf(theta + t / 2.0f);
             point.y = radius * sinf(theta + t / 2.0f);
           }
           break;
         }
      case 23:
      case 24:
      case 25:
      case 26:
         /* TODO */
         break;

      case 27:
         point.x = point.y = 2.0f / (radius + 1.0f);
         point.x *= p.x;
         point.y *= p.y;
         break;
      case 28:
         point.x = point.y = 4.0f / (radius * radius + 4.0f);
         point.x *= p.x;
         point.y *= p.y;
         break;
      case 29:
         point.x = sinf(p.x);
         point.y = p.y;
         break;
      case 30:
         /* TODO */
         break;
      case 31: {
           float t = RANDOM(0) * 2.0f * M_PI;
           point.x = RANDOM(1) * point.x * cosf(t);
           point.y = RANDOM(1) * point.y * sinf(t);
           break;
         }
      case 32:
      case 33:
         break;
      case 34: {
           float t = RANDOM(0) * 2.0f * M_PI;
           point.x = RANDOM(1) * cosf(t);
           point.y = RANDOM(1) * sinf(t);
           break;
         }
      case 35:
      case 36:
      case 37:
      case 38:
      case 39:
      case 40:
         break;
      case 41: {
           float t = RANDOM(0) * M_PI * vp[i].factor;
           point.x = sinf(t);
           point.y = point.x * point.x / cosf(t);
           break;
         }
      case 42:
         point.x = sinf(p.x) / cosf(p.y);
         point.y = tanf(p.y);
         break;
      case 43:
         point.x = RANDOM(0) - 0.5f;
         point.y = RANDOM(1) - 0.5f;
         break;
      case 44:
         point.x = point.y = vp[i].factor * tanf(RANDOM(0) * M_PI
             * vp[i].factor) / (radius * radius);
         point.x *= cosf(p.x);
         point.y *= sinf(p.y);
         break;
      case 45: {
           float t = RANDOM(0) * radius * vp[i].factor;
           point.x = p.x * (cosf(t) + sinf(t));
           point.y = p.x * (cosf(t) - sinf(t));
           break;
         }
      case 46:
         point.x = p.x;
         point.y = 1.0f / (vp[i].factor * cosf(radius * vp[i].factor));
         break;
      case 47: {
           float f = RANDOM(0) * radius * vp[i].factor;
           float t = log10f(f * f) + cosf(f);
           point.x = p.x * t;
           point.y = t - M_PI * sinf(f);
           break;
         }
      case 48:
         point.x = point.y = fabsf(1.0f / (p.x * p.x - p.y * p.y));
         point.x *= p.x;
         point.y *= p.y;
         break;
         /* }}} end variations */
    } /* switch */

    point_out.x += vp[i].factor * point.x;
    point_out.y += vp[i].factor * point.y;

  }
  const float &col = params.function_colors[idx];

  color = (color + col) / 2.0f;

  p.x = point_out.x;
  p.y = point_out.y;

  affine_transform(p, &params.post_transform_params[idx][0]);

#undef A
#undef B
#undef C
#undef D
#undef E
#undef F
#undef RANDOM

}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: kernels.cu
// RELATIVE PATH: flame-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2009-2010 Christoph Schied <Christoph.Schied@uni-ulm.de>
 *
 * This file is part of flame.
 *
 * flame is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * flame is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with flame.  If not, see <http://www.gnu.org/licenses/>.
 */


#include "iteration.cu"

/* Each thread has a fixed assigned function and picks a random data-set by
 * indexing into the data array through a permutation array. The threads write
 * out their calculated data and read another randomly selected point by
 * indexing into another permutation array.
 *
 * This approach needs synchronization across all threads and threadblocks. To
 * achieve this, the algorithm has been split into three kernels:
 *  - initialize: initializes the iterations by selecting a random point of
 *    the set of starting points and applies one iteration
 *  - iterate: reads one point, iterates, writes out
 *  - generate points: reads iterated points and generates a bigger amount of
 *    points out of those points.
 *
 */

/* calculates the function a thread has to evaluate by using a binary search
 */
__device__ int
get_function_idx(int idx, const ConstMemParams &params)
{
  int func;
  int start = 0, end = NUM_FUNCTIONS;

  /* use warp size granularity, decreases branch divergence */
  idx &= ~31;

  for(int i = 0; i < 6; i++) {
    func = (start + end) / 2;
    if(params.thread_function_mapping[func] <= idx)
      start = func + 1;
    else
      end = func;
  }

  return func;
}

/* selects a random point out of the set of startingpoints and calculates one
 * iteration
 */
__global__ void
kernel_initialize(short2 *short_points, 
                  short *colors, 
                  const unsigned short *perms, 
                  const int perm_num,
                  float2 *start_pos,
                  const float *random_numbers,
                  const ConstMemParams params)
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  int function = get_function_idx(idx, params);


  int perm_idx = perms[NUM_THREADS * perm_num + idx];
  float2 point = start_pos[perm_idx];

  float color = 0.5f;

  iteration_fractal_flame(point, color, function, idx, random_numbers, params);

  colors[idx] = __float2half_rn(color);
  short_points[idx].x = __float2half_rn(point.x);
  short_points[idx].y = __float2half_rn(point.y);
}

/* reads one point, applies one iteration step and writes the point out */
__global__ void
kernel_iterate(short2 *short_points, 
               short *colors, 
               const unsigned short *perms,
               const int perm_num,
               const float *random_numbers,
               const ConstMemParams params)
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  int function = get_function_idx(idx, params);

  float2 point;
  float color;

  int perm_idx = perms[NUM_THREADS * perm_num + idx];

  color = __half2float(colors[perm_idx]);
  point.x = __half2float(short_points[perm_idx].x);
  point.y = __half2float(short_points[perm_idx].y);

  iteration_fractal_flame(point, color, function, idx, random_numbers, params);

  colors[perm_idx] = __float2half_rn(color);
  short_points[perm_idx].x = __float2half_rn(point.x);
  short_points[perm_idx].y = __float2half_rn(point.y);
}

/* after applying n iterations, the points converged close enough. new points
 * are created out of these converged points by applying another iteration
 * step and these new points get written into the destination VBO
 */
__global__ void
kernel_generate_points(float3 *vertices,
                       short2 *short_points, 
                       short *colors, 
                       const unsigned short *perms, 
                       const int perm_num,
                       const float *random_numbers,
                       const ConstMemParams params)
{
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  int function = get_function_idx(idx, params);

  float2 point;
  float color;

  for(int i = 0; i < NUM_POINTS_PER_THREAD; i++) {
    int perm_idx = perms[((perm_num + i) % NUM_PERMUTATIONS) *
      NUM_THREADS + idx];

    short2 _p = short_points[perm_idx];
    point.x = __half2float(_p.x);
    point.y = __half2float(_p.y);
    color = __half2float(colors[perm_idx]);

    iteration_fractal_flame(point, color, function, idx, random_numbers, params);

    vertices[idx + i * NUM_THREADS].x = point.x;
    vertices[idx + i * NUM_THREADS].y = point.y;
    vertices[idx + i * NUM_THREADS].z = color;
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: main.cu
// RELATIVE PATH: flame-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2009-2010 Christoph Schied <Christoph.Schied@uni-ulm.de>
 *
 * This file is part of flame.
 *
 * flame is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * flame is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with flame.  If not, see <http://www.gnu.org/licenses/>.
 */


#include <sys/time.h>
#include <string>
#include <iostream>
#include <fstream>
#include <cmath>
#include <algorithm>
#include <cuda.h>
#include <cuda_fp16.h>
#include "flame.hpp"

#define VARPARM(a,b) const_mem_params.variation_parameters[a][b]
#define FUNC_COLOR(a) const_mem_params.function_colors[a]
#define FUNC_WEIGHT(a) function_weights[a]
#define AFFINE_PRE(a, b) const_mem_params.pre_transform_params[a][b]
#define AFFINE_POST(a, b) const_mem_params.post_transform_params[a][b]

#include "kernels.cu"

int main(int argc, char **argv)
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  printf("reset parameters..\n");
  ConstMemParams const_mem_params;
  float function_weights[NUM_FUNCTIONS];

  memset(&const_mem_params, 0, sizeof const_mem_params);

  for(int i = 0; i < NUM_FUNCTIONS; i++) {
    function_weights[i] = 0.0f;
    const_mem_params.variation_parameters[i][0].factor = 1.0f;
    const_mem_params.pre_transform_params[i][0] = 1.0f;
    const_mem_params.pre_transform_params[i][4] = 1.0f;
    const_mem_params.post_transform_params[i][0] = 1.0f;
    const_mem_params.post_transform_params[i][4] = 1.0f;
  }

  function_weights[0] = 1.0f;

  AFFINE_PRE(0, 0) = 1.4f;
  AFFINE_PRE(0, 1) = 0.6f;

  AFFINE_PRE(1, 2) = 0.4f;

  AFFINE_PRE(2, 0) = 0.3f;
  AFFINE_PRE(2, 2) = 1.0f;

  FUNC_COLOR(0) = 1.0f;
  FUNC_COLOR(2) = 0.4f;

  FUNC_WEIGHT(1) = 0.5f;
  FUNC_WEIGHT(2) = 0.6f;

  const_mem_params.enable_sierpinski = 1;

  VARPARM(2, 0).idx = 9;
  VARPARM(0, 0).idx = 13;
  VARPARM(1, 0).idx = 5;
  VARPARM(1, 1).idx = 7;

  VARPARM(2, 0).factor = 1.0f;
  VARPARM(0, 0).factor = 1.0f;
  VARPARM(1, 0).factor = 1.0f;
  VARPARM(1, 1).factor = -0.3f;

  AFFINE_PRE(2, 2) = -1.0f;
  AFFINE_PRE(2, 5) = -1.0f;

  srand(2);
  unsigned mersenne_state[624];
  for(int i = 0; i < 624; i++) mersenne_state[i] = rand();
  for(int i = 0; i < 10000; i++) mersenne_twister(mersenne_state);

  printf("generating random numbers\n");
  float *rn_tmp = new float[NUM_RANDOMS];
  for(int i = 0; i < NUM_RANDOMS; i++)
    rn_tmp[i] = mersenne_twister(mersenne_state) * (1.0f / 4294967296.0f);

  float *random_numbers;
  cudaMalloc((void **) &random_numbers, NUM_RANDOMS * sizeof(float));
  cudaMemcpy(random_numbers, rn_tmp, NUM_RANDOMS * sizeof(float), cudaMemcpyHostToDevice);

  delete[] rn_tmp;

  printf("generating permutations\n");
  PermSortElement *to_sort = new PermSortElement[NUM_THREADS];

  unsigned short *perm_data = new unsigned short[NUM_THREADS * NUM_PERMUTATIONS];

  for(int i = 0; i < NUM_PERMUTATIONS; i++) {
    //if(!(i & 127)) printf(".");
    for(int j = 0; j < NUM_THREADS; j++) {
      to_sort[j].value = mersenne_twister(mersenne_state);
      to_sort[j].idx = j;
    }
    std::sort(to_sort, to_sort + NUM_THREADS);
    for(int j = 0; j < NUM_THREADS; j++) {
      perm_data[i * NUM_THREADS + j] = to_sort[j].idx;
    }
  }

  unsigned short *permutations;
  cudaMalloc((void **) &permutations, NUM_THREADS * NUM_PERMUTATIONS * sizeof(unsigned short));
  cudaMemcpy(permutations, perm_data, NUM_THREADS * NUM_PERMUTATIONS * sizeof(unsigned short), 
      cudaMemcpyHostToDevice);

  delete[] perm_data;

  short2 *short_points;
  cudaMalloc((void **) &short_points, NUM_THREADS * sizeof(short2));

  short *colors;
  cudaMalloc((void **) &colors, NUM_THREADS * sizeof(short));

  float2 *points_tmp = new float2[NUM_THREADS];
  for(int i = 0; i < NUM_THREADS; i++) {
    points_tmp[i].x = (float(i) / NUM_THREADS - 0.5f) * 2.0f;
    points_tmp[i].y = (radical_inverse(i, 2) - 0.5f) * 2.0f;
  }

  float2 *start_points;
  cudaMalloc((void **) &start_points, NUM_THREADS * sizeof(float2));
  cudaMemcpy(start_points, points_tmp, NUM_THREADS *
      sizeof(float2), cudaMemcpyHostToDevice);

  delete[] points_tmp;

  float3 *vertices;
  cudaMalloc((void**)&vertices, NUM_POINTS_PER_THREAD * NUM_THREADS * sizeof(float3));

  printf("entering mainloop\n");
  struct timeval tv, tv2;
  gettimeofday(&tv, NULL);

  int perm_pos = 0;
  for (int n = 0; n < repeat; n++) {
    float sum = 0.0f;
    for(int i = 0; i < NUM_FUNCTIONS; i++)
      sum += function_weights[i];

    int num_threads_sum = 0;
    for(int i = 0; i < NUM_FUNCTIONS; i++) {
      int num_threads = (function_weights[i] / sum) * (NUM_THREADS);
      const_mem_params.thread_function_mapping[i] = num_threads;
      num_threads_sum += num_threads;
    }
    const_mem_params.thread_function_mapping[0] += NUM_THREADS - num_threads_sum;

    for(int i = 1; i < NUM_FUNCTIONS; i++) {
      const_mem_params.thread_function_mapping[i] +=
        const_mem_params.thread_function_mapping[i - 1];
    }

    dim3 grid(NUM_THREADS / THREADS_PER_BLOCK, 1, 1);
    dim3 block(THREADS_PER_BLOCK, 1, 1);

    kernel_initialize<<< grid, block >>> (short_points, colors, permutations,
        perm_pos++, start_points, random_numbers, const_mem_params);
    cudaDeviceSynchronize();
    check_cuda_error("kernel_initialize");

    for(int i = 0; i < NUM_ITERATIONS; i++) {
      kernel_iterate<<< grid, block >>> (short_points, colors, permutations,
          perm_pos++, random_numbers, const_mem_params);
      perm_pos %= NUM_PERMUTATIONS;
      cudaDeviceSynchronize();
      check_cuda_error("kernel_iterate");
    }

    kernel_generate_points<<< grid, block >>> (vertices,
        short_points, colors, permutations, perm_pos++, 
        random_numbers, const_mem_params);
    cudaDeviceSynchronize();
    check_cuda_error("kernel_generate_points");

    perm_pos += NUM_POINTS_PER_THREAD - 1;
    perm_pos %= NUM_PERMUTATIONS;
  }

  gettimeofday(&tv2, NULL);
  float frametime = (tv2.tv_sec - tv.tv_sec) * 1000000 + tv2.tv_usec - tv.tv_usec;
  printf("Total frame time is %.1f us\n", frametime);

  #ifdef DUMP
  // dump vertices
  float3 *pixels = new float3[NUM_POINTS_PER_THREAD * NUM_THREADS];
  cudaMemcpy(pixels, vertices, NUM_POINTS_PER_THREAD * NUM_THREADS * sizeof(float3), cudaMemcpyDeviceToHost);

  for (int i = 0; i < NUM_POINTS_PER_THREAD * NUM_THREADS; i++)
    printf("%d x=%.1f y=%.1f color=%.1f\n", i, pixels[i].x, pixels[i].y, pixels[i].z);

  delete[] pixels;
  #endif

  cudaFree(start_points);
  cudaFree(short_points);
  cudaFree(colors);
  cudaFree(random_numbers);
  cudaFree(permutations);
  cudaFree(vertices);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: utils.cu
// RELATIVE PATH: flame-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2009-2010 Christoph Schied <Christoph.Schied@uni-ulm.de>
 *
 * This file is part of flame.
 *
 * flame is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * flame is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with flame.  If not, see <http://www.gnu.org/licenses/>.
 */


#include <cassert>
//#include <vector_types.h>
#include <iostream>
#include <cstdlib>
#include <string>
#include <fstream>
#include <vector>
#include <algorithm>
#include <cuda.h>
#include "flame.hpp"

unsigned mersenne_twister(unsigned *mersenne_state)
{
  const int N = 624;
  const int M = 397;
  const unsigned A[2] = { 0, 0x9908b0df };
  const unsigned HI = 0x80000000;
  const unsigned LO = 0x7fffffff;
  static int index = N+1;

  if (index >= N) {
    unsigned h;
    for (int k=0 ; k<N-M ; ++k) {
      h = (mersenne_state[k] & HI) | (mersenne_state[k+1] & LO);
      mersenne_state[k] = mersenne_state[k+M] ^ (h >> 1) ^ A[h & 1];
    }
    for (int k=N-M ; k<N-1 ; ++k) {
      h = (mersenne_state[k] & HI) | (mersenne_state[k+1] & LO);
      mersenne_state[k] = mersenne_state[k+(M-N)] ^ (h >> 1) ^ A[h & 1];
    }
    h = (mersenne_state[N-1] & HI) | (mersenne_state[0] & LO);
    mersenne_state[N-1] = mersenne_state[M-1] ^ (h >> 1) ^ A[h & 1];
    index = 0;
  }

  unsigned e = mersenne_state[index++];
  // tempering:
  e ^= (e >> 11);
  e ^= (e << 7) & 0x9d2c5680;
  e ^= (e << 15) & 0xefc60000;
  e ^= (e >> 18);
  return e;
}

float radical_inverse(unsigned int n, unsigned int base)
{
  float res = 0;
  float div = 1.0f / float(base);

  while(n > 0) {
    float digit = n % base;
    res = res + digit * div;
    n = ( n - digit ) / base;
    div /= (float)base;
  }

  return res;
}

void check_cuda_error(const char *msg) {
  cudaError_t err = cudaGetLastError();
  if(err != cudaSuccess) {
    fprintf(stderr, "Cuda error: %s: %s.\n", msg,
        cudaGetErrorString(err));
    exit(EXIT_FAILURE);
  }
}



