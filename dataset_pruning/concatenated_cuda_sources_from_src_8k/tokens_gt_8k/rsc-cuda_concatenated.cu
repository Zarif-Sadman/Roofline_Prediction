================================================================================
PROGRAM: rsc-cuda
SOURCE FILES: 7
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/7: kernel.h
// RELATIVE PATH: rsc-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include "support/common.h"

void run_cpu_threads(float *model_param_local, flowvector *flowvectors, int flowvector_count, int *random_numbers,
    int max_iter, int error_threshold, float convergence_threshold, int *g_out_id, int num_threads);

void call_RANSAC_kernel_block(int blocks, int threads, float *model_param_local, flowvector *flowvectors, 
    int flowvector_count, int max_iter, int error_threshold, float convergence_threshold,
    int *g_out_id, int *model_candidate, int *outliers_candidate, int l_mem_size);



////////////////////////////////////////////////////////////////////////////////
// FILE 2/7: main.cu
// RELATIVE PATH: rsc-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <string.h>
#include <unistd.h>
#include <thread>
#include <assert.h>
#include <chrono>
#include <cuda.h>

#include "kernel.h"
#include "support/setup.h"
#include "support/common.h"
#include "support/verify.h"

// Params ---------------------------------------------------------------------
struct Params {

    int         device;
    int         n_gpu_threads;
    int         n_gpu_blocks;
    int         n_threads;
    int         n_warmup;
    int         n_reps;
    const char *file_name;
    int         max_iter;
    int         error_threshold;
    float       convergence_threshold;

    Params(int argc, char **argv) {
        device                = 0;
        n_gpu_threads         = 256;
        n_gpu_blocks          = 64;
        n_threads             = 1;
        n_warmup              = 5;
        n_reps                = 1000;
        file_name             = "input/vectors.csv";
        max_iter              = 2000;
        error_threshold       = 3;
        convergence_threshold = 0.75;
        int opt;
        while((opt = getopt(argc, argv, "hi:g:t:w:r:f:m:e:c:")) >= 0) {
            switch(opt) {
            case 'h':
                usage();
                exit(0);
                break;
            case 'i': n_gpu_threads         = atoi(optarg); break;
            case 'g': n_gpu_blocks          = atoi(optarg); break;
            case 't': n_threads             = atoi(optarg); break;
            case 'w': n_warmup              = atoi(optarg); break;
            case 'r': n_reps                = atoi(optarg); break;
            case 'f': file_name             = optarg; break;
            case 'm': max_iter              = atoi(optarg); break;
            case 'e': error_threshold       = atoi(optarg); break;
            case 'c': convergence_threshold = atof(optarg); break;
            default:
                fprintf(stderr, "\nUnrecognized option!\n");
                usage();
                exit(0);
            }
        }
        assert(n_gpu_threads > 0 && "Invalid # of device threads!");
        assert(n_gpu_blocks > 0 && "Invalid # of device blocks!");
        assert(n_threads > 0 && "Invalid # of host threads!");
    }

    void usage() {
        fprintf(stderr,
                "\nUsage:  ./rsct [options]"
                "\n"
                "\nGeneral options:"
                "\n    -h        help"
                "\n    -i <I>    # of device threads per block (default=256)"
                "\n    -g <G>    # of device blocks (default=64)"
                "\n    -t <T>    # of host threads (default=1)"
                "\n    -w <W>    # of untimed warmup iterations (default=5)"
                "\n    -r <R>    # of timed repetition iterations (default=1000)"
                "\n"
                "\nBenchmark-specific options:"
                "\n    -f <F>    input file name (default=input/vectors.csv)"
                "\n    -m <M>    maximum # of iterations (default=2000)"
                "\n    -e <E>    error threshold (default=3)"
                "\n    -c <C>    convergence threshold (default=0.75)"
                "\n");
    }
};

// Input Data -----------------------------------------------------------------
int read_input_size(const Params &p) {
    FILE *File = NULL;
    File       = fopen(p.file_name, "r");
    if(File == NULL) {
        puts("Error opening file!");
        exit(-1);
    }

    int n;
    fscanf(File, "%d", &n);

    fclose(File);

    return n;
}

void read_input(flowvector *v, int *r, const Params &p) {

    int ic = 0;

    // Open input file
    FILE *File = NULL;
    File       = fopen(p.file_name, "r");
    if(File == NULL) {
        puts("Error opening file!");
        exit(-1);
    }

    int n;
    fscanf(File, "%d", &n);

    while(fscanf(File, "%d,%d,%d,%d", &v[ic].x, &v[ic].y, &v[ic].vx, &v[ic].vy) == 4) {
        ic++;
        if(ic > n) {
            puts("Error: inconsistent file data!");
            exit(-1);
        }
    }
    if(ic < n) {
        puts("Error: inconsistent file data!");
        exit(-1);
    }

    srand(123);
    for(int i = 0; i < 2 * p.max_iter; i++) {
        r[i] = ((int)rand()) % n;
    }
}

int main(int argc, char **argv) {

    const Params p(argc, argv);

    const int max_gpu_threads = 256;
    assert(p.n_gpu_threads <= max_gpu_threads && 
           "The thread block size is greater than the maximum thread block size that can be used on this device");

    // Allocate
    int         n_flow_vectors = read_input_size(p);
    int         candidates;
    int         best_model           = -1;
    int         best_outliers        = n_flow_vectors;
    flowvector *h_flow_vector_array  = (flowvector *)malloc(n_flow_vectors * sizeof(flowvector));
    int *       h_random_numbers     = (int *)malloc(2 * p.max_iter * sizeof(int));
    int *       h_model_candidate    = (int *)malloc(p.max_iter * sizeof(int));
    int *       h_outliers_candidate = (int *)malloc(p.max_iter * sizeof(int));
    float *     h_model_param_local  = (float *)malloc(4 * p.max_iter * sizeof(float));
    int *       h_g_out_id           = (int *)malloc(sizeof(int));

    ALLOC_ERR(h_flow_vector_array, h_random_numbers, h_model_candidate, h_outliers_candidate, h_model_param_local, 
        h_g_out_id);

    // Initialize flow vector and random numbers
    read_input(h_flow_vector_array, h_random_numbers, p);

    flowvector *     d_flow_vector_array;
    cudaMalloc((void**)&d_flow_vector_array, n_flow_vectors * sizeof(flowvector));
    int *            d_model_candidate;
    cudaMalloc((void**)&d_model_candidate, p.max_iter * sizeof(int));
    int *            d_outliers_candidate;
    cudaMalloc((void**)&d_outliers_candidate, p.max_iter * sizeof(int));
    float *          d_model_param_local;
    cudaMalloc((void**)&d_model_param_local, 4 * p.max_iter * sizeof(float));
    int *d_g_out_id;
    cudaMalloc((void**)&d_g_out_id, sizeof(int));

    // Copy to device
    cudaMemcpy(d_flow_vector_array, h_flow_vector_array, n_flow_vectors * sizeof(flowvector), cudaMemcpyHostToDevice);
    cudaMemcpy(d_model_candidate, h_model_candidate, p.max_iter * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_outliers_candidate, h_outliers_candidate, p.max_iter * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_model_param_local, h_model_param_local, 4 * p.max_iter * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_g_out_id, h_g_out_id, sizeof(int), cudaMemcpyHostToDevice);

    auto start = std::chrono::steady_clock::now();

    for(int rep = 0; rep < p.n_warmup + p.n_reps; rep++) {

        // Reset
        memset((void *)h_model_candidate, 0, p.max_iter * sizeof(int));
        memset((void *)h_outliers_candidate, 0, p.max_iter * sizeof(int));
        memset((void *)h_model_param_local, 0, 4 * p.max_iter * sizeof(float));
        h_g_out_id[0] = 0;

        cudaMemcpy(d_model_candidate, h_model_candidate, p.max_iter * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_outliers_candidate, h_outliers_candidate, p.max_iter * sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_model_param_local, h_model_param_local, 4 * p.max_iter * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_g_out_id, h_g_out_id, sizeof(int), cudaMemcpyHostToDevice);

        // Launch CPU threads
        std::thread main_thread(run_cpu_threads, h_model_param_local, h_flow_vector_array, n_flow_vectors,
            h_random_numbers, p.max_iter, p.error_threshold, p.convergence_threshold, h_g_out_id, p.n_threads);
        main_thread.join();

        cudaMemcpy(d_model_param_local, h_model_param_local, 4 * p.max_iter * sizeof(float), cudaMemcpyHostToDevice);
        
        // Launch GPU threads
        // Kernel launch

        call_RANSAC_kernel_block(p.n_gpu_blocks, p.n_gpu_threads, d_model_param_local, d_flow_vector_array, 
            n_flow_vectors, p.max_iter, p.error_threshold, p.convergence_threshold, 
            d_g_out_id, d_model_candidate, d_outliers_candidate, sizeof(int));
        
        cudaMemcpy(&candidates, d_g_out_id, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_model_candidate, d_model_candidate, candidates * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_outliers_candidate, d_outliers_candidate, candidates * sizeof(int), cudaMemcpyDeviceToHost);

        // Post-processing (chooses the best model among the candidates)
        for(int i = 0; i < candidates; i++) {
            if(h_outliers_candidate[i] < best_outliers) {
                best_outliers = h_outliers_candidate[i];
                best_model    = h_model_candidate[i];
            }
        }
    }

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Total task execution time for %d iterations: %f (ms)\n", p.n_reps + p.n_warmup, time * 1e-6f);

    printf("Best model (test) %d\n", best_model);

    // Verify answer
    verify(h_flow_vector_array, n_flow_vectors, h_random_numbers, p.max_iter, p.error_threshold,
           p.convergence_threshold, candidates, best_outliers);

    // Free memory
    free(h_model_candidate);
    free(h_outliers_candidate);
    free(h_model_param_local);
    free(h_g_out_id);
    free(h_flow_vector_array);
    free(h_random_numbers);

    cudaFree(d_model_candidate);
    cudaFree(d_outliers_candidate);
    cudaFree(d_model_param_local);
    cudaFree(d_g_out_id);
    cudaFree(d_flow_vector_array);

    return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/7: model_eval.cu
// RELATIVE PATH: rsc-cuda/model_eval.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <cuda.h>
#include "support/common.h"  // flowvector

__global__
void RANSAC_kernel_block(const float *__restrict__ model_param_local,
                         const flowvector *__restrict__ flowvectors,
                         int flowvector_count,
                         int max_iter,
                         int error_threshold,
                         float convergence_threshold,
                         int *__restrict__ g_out_id,
                         int *__restrict__ model_candidate,
                         int *__restrict__ outliers_candidate) {

  extern __shared__ int l_mem[];
  int* outlier_block_count = l_mem;

  const int tx         = threadIdx.x;
  const int bx         = blockIdx.x;
  const int num_blocks = gridDim.x;

  float vx_error, vy_error;
  int   outlier_local_count = 0;

  // Each block performs one iteration
  for(int loop_count = bx; loop_count < max_iter; loop_count += num_blocks) {

    // xc=model_param_sh[0], yc=model_param_sh[1], D=model_param_sh[2], R=model_param_sh[3]
    const float *model_param = &model_param_local [4 * loop_count];

    // Wait until CPU computes F-o-F model
    if(tx == 0) {
      outlier_block_count[0] = 0;
    }
    __syncthreads();

    if(model_param[0] == -2011)
      continue;

    // Reset local outlier counter
    outlier_local_count = 0;

    // Compute number of outliers
    for(int i = tx; i < flowvector_count; i += blockDim.x) {
      flowvector fvreg = flowvectors[i]; // x, y, vx, vy
      vx_error         = fvreg.x + ((int)((fvreg.x - model_param[0]) * model_param[2]) -
                         (int)((fvreg.y - model_param[1]) * model_param[3])) - fvreg.vx;
      vy_error = fvreg.y + ((int)((fvreg.y - model_param[1]) * model_param[2]) +
                 (int)((fvreg.x - model_param[0]) * model_param[3])) - fvreg.vy;
      if((fabs(vx_error) >= error_threshold) || (fabs(vy_error) >= error_threshold)) {
        outlier_local_count++;
      }
    }

    atomicAdd(outlier_block_count, outlier_local_count);

    __syncthreads();

    if(tx == 0) {
      // Compare to threshold
      if(outlier_block_count[0] < flowvector_count * convergence_threshold) {
        int index                 = atomicAdd(g_out_id, 1);
        model_candidate[index]    = loop_count;
        outliers_candidate[index] = outlier_block_count[0];
      }
    }
  }
}

void call_RANSAC_kernel_block(int blocks, int threads, float *model_param_local, flowvector *flowvectors, 
    int flowvector_count, int max_iter, int error_threshold, float convergence_threshold,
    int *g_out_id, int *model_candidate, int *outliers_candidate, int l_mem_size){
  dim3 dimGrid(blocks);
  dim3 dimBlock(threads);
  RANSAC_kernel_block<<<dimGrid, dimBlock, l_mem_size>>>(model_param_local, flowvectors, 
      flowvector_count, max_iter, error_threshold, convergence_threshold,
      g_out_id, model_candidate, outliers_candidate);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/7: model_fitting.cpp
// RELATIVE PATH: rsc-cuda/model_fitting.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <math.h>
#include <thread>
#include <vector>
#include <algorithm>
#include "kernel.h"

// Function to generate model parameters for first order flow (xc, yc, D and R)
int gen_model_param(int x1, int y1, int vx1, int vy1, int x2, int y2, int vx2, int vy2, float *model_param) {
  float temp;
  // xc -> model_param[0], yc -> model_param[1], D -> model_param[2], R -> model_param[3]
  temp = (float)((vx1 * (vx1 - (2 * vx2))) + (vx2 * vx2) + (vy1 * vy1) - (vy2 * ((2 * vy1) - vy2)));
  if(temp == 0) { // Check to prevent division by zero
    return (0);
  }
  model_param[0] = (((vx1 * ((-vx2 * x1) + (vx1 * x2) - (vx2 * x2) + (vy2 * y1) - (vy2 * y2))) +
        (vy1 * ((-vy2 * x1) + (vy1 * x2) - (vy2 * x2) - (vx2 * y1) + (vx2 * y2))) +
        (x1 * ((vy2 * vy2) + (vx2 * vx2)))) /
      temp);
  model_param[1] = (((vx2 * ((vy1 * x1) - (vy1 * x2) - (vx1 * y1) + (vx2 * y1) - (vx1 * y2))) +
        (vy2 * ((-vx1 * x1) + (vx1 * x2) - (vy1 * y1) + (vy2 * y1) - (vy1 * y2))) +
        (y2 * ((vx1 * vx1) + (vy1 * vy1)))) /
      temp);

  temp = (float)((x1 * (x1 - (2 * x2))) + (x2 * x2) + (y1 * (y1 - (2 * y2))) + (y2 * y2));
  if(temp == 0) { // Check to prevent division by zero
    return (0);
  }
  model_param[2] = ((((x1 - x2) * (vx1 - vx2)) + ((y1 - y2) * (vy1 - vy2))) / temp);
  model_param[3] = ((((x1 - x2) * (vy1 - vy2)) + ((y2 - y1) * (vx1 - vx2))) / temp);
  return (1);
}

// CPU threads--------------------------------------------------------------------------------------
void run_cpu_threads(float *model_param_local, flowvector *flowvectors, int flowvector_count, int *random_numbers,
    int max_iter, int error_threshold, float convergence_threshold, int *g_out_id, int num_threads) {

  std::vector<std::thread> cpu_threads;
  for(int k = 0; k < num_threads; k++) {
    cpu_threads.push_back(std::thread([=]() {

          flowvector fv[2];

          // Each thread performs one iteration
          for(int loop_count = k; loop_count < max_iter; loop_count += num_threads) {
          // Obtain model parameters for First Order Flow - gen_firstOrderFlow_model
          float *model_param =
          &model_param_local
          [4 * loop_count]; // xc=model_param[0], yc=model_param[1], D=model_param[2], R=model_param[3]
          // Select two random flow vectors
          int rand_num = random_numbers[loop_count * 2 + 0];
          fv[0]        = flowvectors[rand_num];
          rand_num     = random_numbers[loop_count * 2 + 1];
          fv[1]        = flowvectors[rand_num];

          int ret = 0;
          int vx1 = fv[0].vx - fv[0].x;
          int vy1 = fv[0].vy - fv[0].y;
          int vx2 = fv[1].vx - fv[1].x;
          int vy2 = fv[1].vy - fv[1].y;

          // Function to generate model parameters according to F-o-F (xc, yc, D and R)
          ret = gen_model_param(fv[0].x, fv[0].y, vx1, vy1, fv[1].x, fv[1].y, vx2, vy2, model_param);
          if(ret == 0)
            model_param[0] = -2011;

          if(model_param[0] == -2011)
            continue;
          }

    }));
  }
  std::for_each(cpu_threads.begin(), cpu_threads.end(), [](std::thread &t) { t.join(); });
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/7: common.h
// RELATIVE PATH: support/common.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#ifndef _COMMON_H_
#define _COMMON_H_

typedef struct {
    int x;
    int y;
    int vx;
    int vy;
} flowvector;

#define PRINT 0

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/7: setup.h
// RELATIVE PATH: support/setup.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include <fstream>

// Allocation error checking
#define ERR_1(v1)                                                                                                      \
    if(v1 == NULL) {                                                                                                   \
        fprintf(stderr, "Allocation error at %s, %d\n", __FILE__, __LINE__);                                           \
        exit(-1);                                                                                                      \
    }
#define ERR_2(v1,v2) ERR_1(v1) ERR_1(v2)
#define ERR_3(v1,v2,v3) ERR_2(v1,v2) ERR_1(v3)
#define ERR_4(v1,v2,v3,v4) ERR_3(v1,v2,v3) ERR_1(v4)
#define ERR_5(v1,v2,v3,v4,v5) ERR_4(v1,v2,v3,v4) ERR_1(v5)
#define ERR_6(v1,v2,v3,v4,v5,v6) ERR_5(v1,v2,v3,v4,v5) ERR_1(v6)
#define GET_ERR_MACRO(_1,_2,_3,_4,_5,_6,NAME,...) NAME
#define ALLOC_ERR(...) GET_ERR_MACRO(__VA_ARGS__,ERR_6,ERR_5,ERR_4,ERR_3,ERR_2,ERR_1)(__VA_ARGS__)



////////////////////////////////////////////////////////////////////////////////
// FILE 7/7: verify.h
// RELATIVE PATH: support/verify.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2016 University of Cordoba and University of Illinois
 * All rights reserved.
 *
 * Developed by:    IMPACT Research Group
 *                  University of Cordoba and University of Illinois
 *                  http://impact.crhc.illinois.edu/
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * with the Software without restriction, including without limitation the 
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 *      > Redistributions of source code must retain the above copyright notice,
 *        this list of conditions and the following disclaimers.
 *      > Redistributions in binary form must reproduce the above copyright
 *        notice, this list of conditions and the following disclaimers in the
 *        documentation and/or other materials provided with the distribution.
 *      > Neither the names of IMPACT Research Group, University of Cordoba, 
 *        University of Illinois nor the names of its contributors may be used 
 *        to endorse or promote products derived from this Software without 
 *        specific prior written permission.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE 
 * CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS WITH
 * THE SOFTWARE.
 *
 */

#include "common.h"
#include <math.h>

inline void compare_output(int count1, int count2, int outliers1, int outliers2) {
  if(count1 != count2) {
    printf("Test failed (counts mismatch)\n");
  } else if(outliers1 != outliers2) {
    printf("Test failed (outliers mismatch)\n");
  } else {
    printf("Test Passed\n");
  }
}

// Sequential implementation for comparison purposes
// Function to compute new set of motion vectors based on the first order flow model
inline void gen_firstOrderFlow_vectors(
    float *model_param, int flow_vector_count, flowvector *flow_vector_array, flowvector *ego_vector_array) {
  float temp_x, temp_y;
  // Compute new set of motion vectors for each point specified in the flow_vector_array
  for(int i = 0; i < flow_vector_count; i++) {
    temp_x                 = ((float)(flow_vector_array[i].x)) - model_param[0];
    temp_y                 = ((float)(flow_vector_array[i].y)) - model_param[1];
    ego_vector_array[i].x  = flow_vector_array[i].x;
    ego_vector_array[i].y  = flow_vector_array[i].y;
    ego_vector_array[i].vx = flow_vector_array[i].x + ((temp_x * model_param[2]) - (temp_y * model_param[3]));
    ego_vector_array[i].vy = flow_vector_array[i].y + ((temp_y * model_param[2]) + (temp_x * model_param[3]));
  }
}

// Compare to better model
inline void choose_better_model(flowvector *flow_vector_array, flowvector *ego_vector_array, int flow_vector_count,
    float *model_param, int *model_candidate, int *outliers_candidate, int *count_candidates, int error_threshold,
    float convergence_threshold, int iter) {
  int   outlier_count = 0;
  float vx_error, vy_error;

  // This loop calculates the no of outliers
  for(int i = 0; i < flow_vector_count; i++) {
    //vx1      = flow_vector_array[i].vx - flow_vector_array[i].x;
    //vy1      = flow_vector_array[i].vy - flow_vector_array[i].y;
    vx_error = flow_vector_array[i].x + ((int)((flow_vector_array[i].x - model_param[0]) * model_param[2]) -
        (int)((flow_vector_array[i].y - model_param[1]) * model_param[3])) -
      flow_vector_array[i].vx;
    vy_error = flow_vector_array[i].y + ((int)((flow_vector_array[i].y - model_param[1]) * model_param[2]) +
        (int)((flow_vector_array[i].x - model_param[0]) * model_param[3])) -
      flow_vector_array[i].vy;

    if((fabs(vx_error) < error_threshold) && (fabs(vy_error) < error_threshold)) {
      ego_vector_array[i].x  = 0;
      ego_vector_array[i].y  = 0;
      ego_vector_array[i].vx = 0;
      ego_vector_array[i].vy = 0;
    } else {
      outlier_count++;
      ego_vector_array[i].vx = ego_vector_array[i].x + vx_error;
      ego_vector_array[i].vy = ego_vector_array[i].y + vy_error;
    }
  }

  // Compare to threshold
  if(outlier_count < flow_vector_count * convergence_threshold) {
    int ind                 = count_candidates[0]++;
    model_candidate[ind]    = iter;
    outliers_candidate[ind] = outlier_count;
  }
}

// Function to generate model parameters for first order flow (xc, yc, D and R)
inline int gen_model_param(int x1, int y1, int vx1, int vy1, int x2, int y2, int vx2, int vy2, float *model_param) {
  float temp;
  // xc -> model_param[0], yc -> model_param[1], D -> model_param[2], R -> model_param[3]
  temp = (float)((vx1 * (vx1 - (2 * vx2))) + (vx2 * vx2) + (vy1 * vy1) - (vy2 * ((2 * vy1) - vy2)));
  if(temp == 0) { // Check to prevent division by zero
    return (0);
  }
  model_param[0] = (((vx1 * ((-vx2 * x1) + (vx1 * x2) - (vx2 * x2) + (vy2 * y1) - (vy2 * y2))) +
        (vy1 * ((-vy2 * x1) + (vy1 * x2) - (vy2 * x2) - (vx2 * y1) + (vx2 * y2))) +
        (x1 * ((vy2 * vy2) + (vx2 * vx2)))) /
      temp);
  model_param[1] = (((vx2 * ((vy1 * x1) - (vy1 * x2) - (vx1 * y1) + (vx2 * y1) - (vx1 * y2))) +
        (vy2 * ((-vx1 * x1) + (vx1 * x2) - (vy1 * y1) + (vy2 * y1) - (vy1 * y2))) +
        (y2 * ((vx1 * vx1) + (vy1 * vy1)))) /
      temp);

  temp = (float)((x1 * (x1 - (2 * x2))) + (x2 * x2) + (y1 * (y1 - (2 * y2))) + (y2 * y2));
  if(temp == 0) { // Check to prevent division by zero
    return (0);
  }
  model_param[2] = ((((x1 - x2) * (vx1 - vx2)) + ((y1 - y2) * (vy1 - vy2))) / temp);
  model_param[3] = ((((x1 - x2) * (vy1 - vy2)) + ((y2 - y1) * (vx1 - vx2))) / temp);
  return (1);
}

// Generate F-o-F model
inline int gen_firstOrderFlow_model(
    int flow_vector_count, flowvector *flow_vector_array, float *model_param, int *random_numbers, int iter) {
  int   rand_num;
  int   x1, x2, y1, y2, vx1, vx2, vy1, vy2;
  int   ret;

  // Select two motion vectors at random
  rand_num = random_numbers[iter * 2];
  x1       = flow_vector_array[rand_num].x;
  y1       = flow_vector_array[rand_num].y;
  vx1      = flow_vector_array[rand_num].vx - flow_vector_array[rand_num].x;
  vy1      = flow_vector_array[rand_num].vy - flow_vector_array[rand_num].y;

  rand_num = random_numbers[iter * 2 + 1];
  x2       = flow_vector_array[rand_num].x;
  y2       = flow_vector_array[rand_num].y;
  vx2      = flow_vector_array[rand_num].vx - flow_vector_array[rand_num].x;
  vy2      = flow_vector_array[rand_num].vy - flow_vector_array[rand_num].y;

  // Function to generate model parameters according to first order flow (xc, yc, D and R)
  ret = gen_model_param(x1, y1, vx1, vy1, x2, y2, vx2, vy2, model_param);
  return (ret);
}

// Estimate egomotion using RANSAC
inline int estimate_ego_motion_first_order_flow(flowvector *flow_vector_array, int size_flow_vector_array,
    int *model_candidate, int *outliers_candidate, int *count_candidates, int *random_numbers, int max_iter,
    int error_threshold, float convergence_threshold) {
  int iter = 0;
  int ret;
  if(size_flow_vector_array == 0) {
    return (0);
  }

  // Allocate memory to store newly generated vectors
  flowvector ego_vector_array[size_flow_vector_array];
  *count_candidates = 0;

  for(iter = 0; iter < max_iter; iter++) {
    float model_param_seq[4];
    // Obtain model parameters for First Order Flow
    ret =
      gen_firstOrderFlow_model(size_flow_vector_array, flow_vector_array, model_param_seq, random_numbers, iter);
    if(ret == 0) {
      continue;
    }
    // Compute motion vectors at every point of optical flow using First Order Flow equations
    gen_firstOrderFlow_vectors(model_param_seq, size_flow_vector_array, flow_vector_array, ego_vector_array);
    // Decide if the new model is better than the previous model
    choose_better_model(flow_vector_array, ego_vector_array, size_flow_vector_array, model_param_seq,
        model_candidate, outliers_candidate, count_candidates, error_threshold, convergence_threshold, iter);
  }

  return (1);
}

inline void verify(flowvector *flow_vector_array, int size_flow_vector_array, int *random_numbers, int max_iter,
    int error_threshold, float convergence_threshold, int candidates, int b_outliers) {

  int *model_candidate    = (int *)malloc(max_iter * sizeof(int));
  int *outliers_candidate = (int *)malloc(max_iter * sizeof(int));
  int  count_candidates   = 0;
  estimate_ego_motion_first_order_flow(flow_vector_array, size_flow_vector_array, model_candidate, outliers_candidate,
      &count_candidates, random_numbers, max_iter, error_threshold, convergence_threshold);
  // Post-processing (chooses the best model among the candidates)
  int best_model    = -1;
  int best_outliers = size_flow_vector_array;
  for(int i = 0; i < count_candidates; i++) {
    if(outliers_candidate[i] < best_outliers) {
      best_outliers = outliers_candidate[i];
      best_model    = model_candidate[i];
    }
  }
  printf("Best model (reference) %d\n", best_model);
  compare_output(candidates, count_candidates, best_outliers, b_outliers);
  free(model_candidate);
  free(outliers_candidate);
}


