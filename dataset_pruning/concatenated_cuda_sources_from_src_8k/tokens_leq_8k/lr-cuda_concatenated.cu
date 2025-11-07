================================================================================
PROGRAM: lr-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: kernel.h
// RELATIVE PATH: lr-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#ifdef __NVCC__
inline __host__ __device__ void operator+=(float2 &a, const float2 &b)
{
    a.x += b.x;
    a.y += b.y;
}

inline __host__ __device__ void operator+=(float4 &a, const float4 &b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}
#endif

__global__
void linear_regression(
  const float2 *__restrict__ dataset,
        float4 *__restrict__ result)
{
  extern __shared__ float4 interns[];

  size_t loc_id   = threadIdx.x;
  size_t loc_size = blockDim.x; 
  size_t glob_id  = blockIdx.x * loc_size + loc_id;

  /* Initialize local buffer */
  interns[loc_id].x = dataset[glob_id].x;
  interns[loc_id].y = dataset[glob_id].y;
  interns[loc_id].z = (dataset[glob_id].x * dataset[glob_id].y);
  interns[loc_id].w = (dataset[glob_id].x * dataset[glob_id].x);
  
  __syncthreads();

  for (size_t i = (loc_size / 2), old_i = loc_size; i > 0; old_i = i, i /= 2)
  {
    if (loc_id < i) {
      // Only first half of workitems on each workgroup
      interns[loc_id] += interns[loc_id + i];
      if (loc_id == (i - 1) && old_i % 2 != 0) {
        // If there is an odd number of data
        interns[loc_id] += interns[old_i - 1];
      }
    }
    __syncthreads();
  }

  if (loc_id == 0) result[blockIdx.x] = interns[0];
}

__global__
void rsquared(
  const float2 *__restrict__ dataset,
  const float mean,
  const float2 equation, // [a0,a1]
  float2 *__restrict__ result)
{
  extern __shared__ float2 dist[];

  size_t loc_id   = threadIdx.x;
  size_t loc_size = blockDim.x; 
  size_t glob_id  = blockIdx.x * loc_size + loc_id;

  dist[loc_id].x = powf((dataset[glob_id].y - mean), 2.f);

  float y_estimated = dataset[glob_id].x * equation.y + equation.x;
  dist[loc_id].y = powf((y_estimated - mean), 2.f);

  __syncthreads();

  for (size_t i = (loc_size / 2), old_i = loc_size; i > 0; old_i = i, i /= 2)
  {
    if (loc_id < i) {
      // Only first half of workitems on each workgroup
      dist[loc_id] += dist[loc_id + i];
      if (loc_id == (i - 1) && old_i % 2 != 0) {
        // If there is an odd number of data
        dist[loc_id] += dist[old_i - 1];
      }
    }
    __syncthreads();
  }

  if (loc_id == 0) result[blockIdx.x] = dist[0];
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: linear.h
// RELATIVE PATH: lr-cuda/linear.h
////////////////////////////////////////////////////////////////////////////////

#ifndef LINEAR_H__
#define LINEAR_H__

#include <time.h>
#ifdef __NVCC__
#include <cuda.h>
#else
#include <hip/hip_runtime.h>
#endif

#define RESULT_FILENAME "assets/_results.txt"
#define TEMP_FILENAME "assets/temperature.txt"

#define TEMP_SIZE 96453
#define TEMP_WORKGROUP_SIZE 63
#define TEMP_WORKGROUP_NBR (TEMP_SIZE / TEMP_WORKGROUP_SIZE)

#define CALC_TIME (((double)(end - start)) / CLOCKS_PER_SEC) * 1000
#define START_TIME start = clock();
#define END_TIME end = clock();

#define LOG_DATASET() \
  for (int i = 0; i < DATASET_SIZE; i++) \
    printf("(%f, %f)\n", dataset[i].x, dataset[i].y);

#define LOG_DATA_T(var) printf("data_t:\n\tx: %f\n\ty: %f\n", var.x, var.y);
#define LOG_SUM_T(var) printf("sum_t:\n\tsumx: %f\n\tsumy: %f\n\tsumxy: %f\n\tsumxsq: %f\n", var.x, var.y, var.z, var.w);
#define LOG_RESULT_T(var) printf("result_t:\n\ta0: %f\n\ta1: %f\n\ttime: %f\n", var.a0, var.a1, var.time);
#define LOG_RSQUARED_T(var) printf("rsquared_t:\n\tactual: %f\n\testimated: %f\n", var.x, var.y)

/* a0 # a1 # time # rsquared */
#define WRITE_RESULT(file, result) \
  fprintf(file, "%.3f   %.3f   %3.f   %d\n", \
    result.a0, \
    result.a1, \
    result.ktime * 1e-6, \
    result.rsquared);

#define PRINT_RESULT(title, result) \
  printf("\t%s\n\t--------\n\t| Equation: y = %.3fx + %.3f\n\n", \
    title, \
    result.a1, \
    result.a0);

typedef struct {
    int repeat;
 char * filename;
 size_t size;
 size_t wg_size;
 size_t wg_count;
} linear_param_t;

typedef float2 data_t;

typedef float4 sum_t;

typedef struct {
  float a0;
  float a1;
  int rsquared;
  double ktime;  // total kernel execution time
} result_t;

typedef struct {
  result_t iterative;
  result_t parallelized;
} results_t;

typedef float2 rsquared_t;

extern clock_t start, end;

void parallelized_regression(linear_param_t *, data_t *, result_t *);
void iterative_regression(linear_param_t *, data_t *, result_t *);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: linear_iter.cu
// RELATIVE PATH: lr-cuda/linear_iter.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include "linear.h"

static void r_squared(
  linear_param_t * params,
  data_t * dataset, 
  sum_t * sumset, 
  result_t * response) 
{
  float mean = sumset->y / params->size;
  rsquared_t dist = {0.f, 0.f};
  float y_estimated = 0;

  for (size_t i = 0; i < params->size; i++) {
    dist.x += powf((dataset[i].y - mean), 2.f);
    y_estimated = dataset[i].x * response->a1 + response->a0;
    dist.y += powf((y_estimated - mean), 2.f);
  }

  // LOG_RSQUARED_T(dist);
  response->rsquared = dist.y / dist.x * 100;
}

void iterative_regression(
  linear_param_t * params, 
  data_t * dataset, 
  result_t * response) 
{
  START_TIME
  sum_t sumset = {0, 0, 0, 0};

  for (size_t i = 0; i < params->size; i++) {
    sumset.x += dataset[i].x;
    sumset.y += dataset[i].y;
    sumset.z += dataset[i].x * dataset[i].y;
    sumset.w += powf(dataset[i].x, 2.f);
  }
  
  double det = params->size * sumset.w - powf(sumset.x, 2.f);

  response->a0 = (sumset.y * sumset.w - sumset.x * sumset.z) / det;
  response->a1 = (params->size * sumset.z - sumset.x * sumset.y) / det;

  r_squared(params, dataset, &sumset, response);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: linear_par.cu
// RELATIVE PATH: lr-cuda/linear_par.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <chrono>
#include "linear.h"
#include "kernel.h"

#define local_size TEMP_WORKGROUP_SIZE 

int cpu_offset;

void linear_regressionOMP(data_t* dataset, sum_t* result, int gpu_size, int global_size)
{
  sum_t* interns = (sum_t*)malloc(sizeof(sum_t) * local_size);

  for (int group_id = (gpu_size / local_size); group_id < (global_size / local_size); group_id++) {
    for (int loc_id = local_size - 1; loc_id >= 0; loc_id--) {
      int glob_id = loc_id + group_id * local_size;
      interns[loc_id].x = dataset[glob_id].x;
      interns[loc_id].y = dataset[glob_id].y;
      interns[loc_id].z = (dataset[glob_id].x * dataset[glob_id].y);
      interns[loc_id].w = (dataset[glob_id].x * dataset[glob_id].x);
      for (int i = (local_size / 2), old_i = local_size; i > 0; old_i = i, i /= 2) {
        if (loc_id < i) {
          interns[loc_id].x += interns[loc_id + i].x;
          interns[loc_id].y += interns[loc_id + i].y;
          interns[loc_id].z += interns[loc_id + i].z;
          interns[loc_id].w += interns[loc_id + i].w;
          if (loc_id == (i - 1) && old_i % 2 != 0) {
            interns[loc_id].x += interns[old_i - 1].x;
            interns[loc_id].y += interns[old_i - 1].y;
            interns[loc_id].z += interns[old_i - 1].z;
            interns[loc_id].w += interns[old_i - 1].w;
          }
        }
      }
      if (loc_id == 0) result[group_id] = interns[0];
    }
  }

  free(interns);
}

void rsquaredOMP(
    data_t* dataset,
    float mean,
    float2 equation,  // [a0,a1]
    rsquared_t* result,
    int gpu_size,
    int global_size)
{
  rsquared_t* dist = (rsquared_t*)malloc(sizeof(rsquared_t) * local_size);

  for (int group_id = (gpu_size / local_size); group_id < (global_size / local_size); group_id++) {
    for (int loc_id = local_size - 1; loc_id >= 0; loc_id--) {
      int glob_id = loc_id + group_id * local_size;
      dist[loc_id].x = powf((dataset[glob_id].x - mean), 2.f);
      float y_estimated = dataset[glob_id].x * equation.x + equation.y;
      dist[loc_id].y = powf((y_estimated - mean), 2.f);
      for (int i = (local_size / 2), old_i = local_size; i > 0; old_i = i, i /= 2) {
        if (loc_id < i) {
          dist[loc_id].x += dist[loc_id + i].x;
          dist[loc_id].y += dist[loc_id + i].y;
          if (loc_id == (i - 1) && old_i % 2 != 0) {
            dist[loc_id].x += dist[old_i - 1].x;
            dist[loc_id].y += dist[old_i - 1].y;
          }
        }
      }
      if (loc_id == 0) {
        result[group_id] = dist[0];
      }
    }
  }

  free(dist);
}

static
void r_squared(linear_param_t *params, data_t *dataset, sum_t *linreg, result_t *response) 
{
  float mean = linreg->y / params->size;
  float2 equation = {response->a0, response->a1};
  
  const size_t wg_count = params->wg_count;
  const size_t wg_size = params->wg_size;
  const size_t size = params->size;

  rsquared_t *results = (rsquared_t*) malloc(sizeof(rsquared_t) * wg_count);

  size_t globalWorkSize = size;
  if (size % wg_size) globalWorkSize += wg_size - (size % wg_size);

  size_t cpu_global_size = cpu_offset * globalWorkSize / 100;
  if (cpu_global_size % wg_size != 0) {
      cpu_global_size = (1 + cpu_global_size / wg_size) * wg_size;
  }

  size_t gpu_global_size = globalWorkSize - cpu_global_size;

  data_t* d_dataset = NULL;
  rsquared_t* d_result = NULL;

  if (gpu_global_size > 0) {
    /* Create data buffer */
    cudaMalloc((void**)&d_dataset, sizeof(data_t) * size);
    cudaMalloc((void**)&d_result, sizeof(rsquared_t) * wg_count);
    cudaMemcpy(d_dataset, dataset, sizeof(data_t) * size, cudaMemcpyHostToDevice);

    dim3 grids (gpu_global_size / wg_size);
    dim3 blocks (wg_size);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < params->repeat; i++)
      rsquared<<<grids, blocks, wg_size * sizeof(rsquared_t)>>>(d_dataset, mean, equation, d_result);

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    response->ktime += time;
  }

  if (cpu_offset > 0) {
    rsquaredOMP(dataset, mean, equation, results, gpu_global_size, params->size);
  }

  if (gpu_global_size > 0) {
    cudaMemcpy(results, d_result, sizeof(rsquared_t) * (wg_count * (100-cpu_offset) / 100), cudaMemcpyDeviceToHost);
  }

  rsquared_t final_result = {0.f, 0.f};

  for (size_t i = 0; i < wg_count; i++) {
    final_result.x += results[i].x;
    final_result.y += results[i].y;
  }

  response->rsquared = final_result.y / final_result.x * 100;

  free(results);
  if (gpu_global_size > 0) {
    cudaFree(d_dataset);
    cudaFree(d_result);
  }
}

void parallelized_regression(linear_param_t *params, data_t *dataset, result_t *response) 
{
  const size_t size = params->size;
  const size_t wg_size = params->wg_size;
  const size_t wg_count = params->wg_count;

  /* Data and buffers */
  sum_t *results = (sum_t *) malloc(sizeof(sum_t) * wg_count);

  size_t globalWorkSize = size;
  if (size % wg_size) globalWorkSize += wg_size - (size % wg_size);

  size_t cpu_global_size;
  cpu_global_size = cpu_offset * globalWorkSize / 100;
  if (cpu_global_size % wg_size != 0) {
    cpu_global_size = (1 + cpu_global_size / wg_size) * wg_size;
  }

  size_t gpu_global_size;
  gpu_global_size = globalWorkSize - cpu_global_size;

  data_t* d_dataset = NULL;
  sum_t* d_result = NULL;
    
  if (gpu_global_size > 0) {
    /* Create data buffer */
    cudaMalloc((void**)&d_dataset, sizeof(data_t) * size);
    cudaMalloc((void**)&d_result, sizeof(sum_t) * wg_count);
    cudaMemcpy(d_dataset, dataset, sizeof(data_t) * size, cudaMemcpyHostToDevice);

    dim3 grids (gpu_global_size / wg_size);
    dim3 blocks (wg_size);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    for (int i = 0; i < params->repeat; i++)
      linear_regression<<<grids, blocks, wg_size * sizeof(sum_t)>>>(d_dataset, d_result);

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    response->ktime += time;
  }

  if (cpu_offset > 0) {
    linear_regressionOMP(dataset, results, gpu_global_size, size);
  }

  if (gpu_global_size > 0) {
    cudaMemcpy(results, d_result, sizeof(sum_t) * (wg_count * (100-cpu_offset) / 100), cudaMemcpyDeviceToHost);
  }

  /* Finalize algorithm */
  sum_t final_result = {0.f, 0.f, 0.f, 0.f};

  for (size_t i = 0; i < wg_count; i++) {
    final_result.x += results[i].x;
    final_result.y += results[i].y;
    final_result.z += results[i].z;
    final_result.w += results[i].w;
  }

  double denom = (size * final_result.w - (final_result.x * final_result.x));
  response->a0 = (final_result.y * final_result.w - final_result.x * final_result.z) / denom;
  response->a1 = (size * final_result.z - final_result.x * final_result.y) / denom;
#ifdef DEBUG
  printf("%f %f %f\n", denom, response->a0, response->a1);
#endif

  /* Deallocate resources  */
  free(results);
  if (gpu_global_size > 0) {
    cudaFree(d_dataset);
    cudaFree(d_result);
  }

  r_squared(params, dataset, &final_result, response);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: main.cu
// RELATIVE PATH: lr-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>
#include "linear.h"

double gettime() {
  struct timeval t;
  gettimeofday(&t, NULL);
  return t.tv_sec + t.tv_usec * 1e-6;
}

clock_t start;
clock_t end;

extern int cpu_offset;

/* Read file */
static void create_dataset(linear_param_t * params, data_t * dataset) {
  FILE *ptr_file = fopen(params->filename, "r");
  if (ptr_file == NULL) {
    perror("Failed to load dataset file");
    exit(1);
  }

  char *token;
  char buf[1024];

  for (size_t i = 0; i < params->size && fgets(buf, 1024, ptr_file) != NULL; i++) {
    token = strtok(buf, "\t");
    dataset[i].x = atof(token);
    token = strtok(NULL, "\t");
    dataset[i].y = atof(token);
  }

  fclose(ptr_file);
}

static void temperature_regression(results_t * results, int repeat) {
  linear_param_t params;
  params.repeat = repeat;
  params.filename = TEMP_FILENAME;
  params.size = TEMP_SIZE;
  params.wg_size = TEMP_WORKGROUP_SIZE;
  params.wg_count = TEMP_WORKGROUP_NBR;

  data_t *dataset = (data_t*) malloc (sizeof(data_t) * params.size);
  create_dataset(&params, dataset);

  results->parallelized.ktime = 0;

  parallelized_regression(&params, dataset, &results->parallelized);
  iterative_regression(&params, dataset, &results->iterative);

  free(dataset);
}

static void print_results(results_t * results) {
  PRINT_RESULT("Parallelized", results->parallelized);
  PRINT_RESULT("Iterative", results->iterative);
}

static void write_results(results_t * results, const char * restricts) {
  FILE* file = fopen(RESULT_FILENAME, restricts);
  WRITE_RESULT(file, results->parallelized);
  WRITE_RESULT(file, results->iterative);
  fclose(file);
}

int main(int argc, char* argv[]) {
  results_t results = {{0}};
  if (argc != 3) {
    printf("Usage: linear <repeat> <cpu offset>\n");
    printf("Device execution only when cpu offset is 0\n");
    printf("Host execution only when cpu offset is 100\n");
    exit(0);
  }

  int repeat = atoi(argv[1]);
  cpu_offset = atoi(argv[2]);
  printf("CPU offset: %d\n", cpu_offset);

  double starttime = gettime();

  temperature_regression(&results, repeat);

  double endtime = gettime();
  printf("Total execution time: %lf ms\n", 1000.0 * (endtime - starttime));

  printf("Average kernel execution time: %lf us\n",
         results.parallelized.ktime * 1e-3 / repeat);

  write_results(&results, "a");

  printf("\n> TEMPERATURE REGRESSION (%d)\n\n", TEMP_SIZE);
  print_results(&results);

  return 0;
}


