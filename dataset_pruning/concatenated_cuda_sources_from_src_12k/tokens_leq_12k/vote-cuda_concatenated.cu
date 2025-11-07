================================================================================
PROGRAM: vote-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernels.h
// RELATIVE PATH: vote-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

#ifndef SIMPLEVOTE_KERNEL_CU
#define SIMPLEVOTE_KERNEL_CU

#define MASK 0xffffffff

////////////////////////////////////////////////////////////////////////////////
// Vote Any/All intrinsic kernel function tests are supported only by CUDA
// capable devices that are CUDA hardware that has SM1.2 or later
// Vote Functions (refer to section 4.4.5 in the CUDA Programming Guide)
////////////////////////////////////////////////////////////////////////////////

// Kernel #1 tests the across-the-warp vote(any) intrinsic.
// If ANY one of the threads (within the warp) of the predicated condition
// returns a non-zero value, then all threads within this warp will return a
// non-zero value
__global__ void VoteAnyKernel1(const unsigned int *input, unsigned int *result,
                               int repeat) {
  int tx = threadIdx.x;
  for (int i = 0; i < repeat; i++)
    result[tx] = __any_sync(MASK, input[tx]);
}

// Kernel #2 tests the across-the-warp vote(all) intrinsic.
// If ALL of the threads (within the warp) of the predicated condition returns
// a non-zero value, then all threads within this warp will return a non-zero
// value
__global__ void VoteAllKernel2(const unsigned int *input, unsigned int *result,
                               int repeat) {
  int tx = threadIdx.x;
  for (int i = 0; i < repeat; i++)
    result[tx] = __all_sync(MASK, input[tx]);
}

// Kernel #3 is a directed test for the across-the-warp vote(all) intrinsic.
// This kernel will test for conditions across warps, and within half warps
__global__ void VoteAnyKernel3(bool *info, int warp_size, int repeat) {
  int tx = threadIdx.x;
  for (int i = 0; i < repeat; i++) {
    bool *offs = info + (tx * 3);

    // The following should hold true for the second and third warp
    *offs = __any_sync(MASK, (tx >= (warp_size * 3) / 2));

    // The following should hold true for the "upper half" of the second warp,
    // and all of the third warp
    *(offs + 1) = (tx >= (warp_size * 3) / 2 ? true : false);

    // The following should hold true for the third warp only
    if (__all_sync(MASK, (tx >= (warp_size * 3) / 2))) {
      *(offs + 2) = true;
    }
  }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: vote-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <assert.h>
#include <stdio.h>
#include <chrono>
#include <cuda.h>
#include "reference.h"
#include "kernels.h"

int main(int argc, char **argv) {
  if (argc != 3) {
    printf("Usage: %s <warp_size> <repeat>\n", argv[0]);
    return 1;
  }
  const int warp_size = atoi(argv[1]);
  const int repeat = atoi(argv[2]);

  bool *dinfo = NULL, *hinfo = NULL;
  unsigned int *h_input, *h_result;
  unsigned int *d_input, *d_result;

  int error_count[3] = {0, 0, 0};

  h_input = (unsigned int *)malloc(VOTE_DATA_GROUP * warp_size *
                                   sizeof(unsigned int));
  h_result = (unsigned int *)malloc(VOTE_DATA_GROUP * warp_size *
                                    sizeof(unsigned int));
  genVoteTestPattern(h_input, VOTE_DATA_GROUP * warp_size);

  cudaMalloc((void**)&d_input,
             VOTE_DATA_GROUP * warp_size * sizeof(unsigned int));
  cudaMalloc((void**)&d_result,
             VOTE_DATA_GROUP * warp_size * sizeof(unsigned int));
  cudaMemcpy(d_input, h_input,
             VOTE_DATA_GROUP * warp_size * sizeof(unsigned int),
             cudaMemcpyHostToDevice);

  dim3 gridBlock(1);
  dim3 threadBlock(VOTE_DATA_GROUP * warp_size);

  // Start of Vote Any Test Kernel #1
  printf("\tRunning <<Vote.Any>> kernel1 ...\n");

  // Warmup
  VoteAnyKernel1<<<gridBlock, threadBlock>>>(d_input, d_result, repeat);
  cudaDeviceSynchronize();

  auto start = std::chrono::steady_clock::now();

  VoteAnyKernel1<<<gridBlock, threadBlock>>>(d_input, d_result, repeat);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("\tkernel execution time: %f (s)\n", time * 1e-9f);

  cudaMemcpy(h_result, d_result,
             VOTE_DATA_GROUP * warp_size * sizeof(unsigned int),
             cudaMemcpyDeviceToHost);

  error_count[0] += checkResultsVoteAnyKernel1(
      h_result, VOTE_DATA_GROUP * warp_size, warp_size);

  // Start of Vote All Test Kernel #2
  printf("\tRunning <<Vote.All>> kernel2 ...\n");

  // Warmup
  VoteAllKernel2<<<gridBlock, threadBlock>>>(d_input, d_result, repeat);
  cudaDeviceSynchronize();

  start = std::chrono::steady_clock::now();

  VoteAllKernel2<<<gridBlock, threadBlock>>>(d_input, d_result, repeat);

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("\tkernel execution time: %f (s)\n", time * 1e-9f);

  cudaMemcpy(h_result, d_result,
             VOTE_DATA_GROUP * warp_size * sizeof(unsigned int),
             cudaMemcpyDeviceToHost);

  error_count[1] += checkResultsVoteAllKernel2(
      h_result, VOTE_DATA_GROUP * warp_size, warp_size);

  // Second Vote Kernel Test #3 (both Any/All)
  cudaMalloc((void**)&dinfo, warp_size * 3 * 3 * sizeof(bool));

  // Warmup
  VoteAnyKernel3<<<1, warp_size * 3>>>(dinfo, warp_size, repeat);
  cudaDeviceSynchronize();

  cudaMemset(dinfo, 0, warp_size * 3 * 3 * sizeof(bool));

  printf("\tRunning <<Vote.Any>> kernel3 ...\n");

  start = std::chrono::steady_clock::now();

  VoteAnyKernel3<<<1, warp_size * 3>>>(dinfo, warp_size, repeat);

  cudaDeviceSynchronize();
  end = std::chrono::steady_clock::now();
  time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("\tkernel execution time: %f (s)\n", time * 1e-9f);

  hinfo = (bool*) malloc (warp_size * 3 * 3 * sizeof(bool));
  cudaMemcpy(hinfo, dinfo, warp_size * 3 * 3 * sizeof(bool),
             cudaMemcpyDeviceToHost);

  error_count[2] = checkResultsVoteAnyKernel3(hinfo, warp_size * 3);

  cudaFree(d_input);
  cudaFree(d_result);
  cudaFree(dinfo);

  free(h_input);
  free(h_result);
  free(hinfo);

  return (error_count[0] == 0 && error_count[1] == 0 && error_count[2] == 0)
             ? EXIT_SUCCESS
             : EXIT_FAILURE;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: reference.h
// RELATIVE PATH: vote-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////

// Global types and parameters
#define VOTE_DATA_GROUP 4

#ifndef MAX
#define MAX(a, b) (a > b ? a : b)
#endif

// Generate the test pattern for Tests 1 and 2
void genVoteTestPattern(unsigned int *VOTE_PATTERN, int size) {
  // For testing VOTE.Any (all of these threads will return 0)
  for (int i = 0; i < size / 4; i++) {
    VOTE_PATTERN[i] = 0x00000000;
  }

  // For testing VOTE.Any (1/2 these threads will return 1)
  for (int i = 2 * size / 8; i < 4 * size / 8; i++) {
    VOTE_PATTERN[i] = (i & 0x01) ? i : 0;
  }

  // For testing VOTE.all (1/2 of these threads will return 0)
  for (int i = 2 * size / 4; i < 3 * size / 4; i++) {
    VOTE_PATTERN[i] = (i & 0x01) ? 0 : i;
  }

  // For testing VOTE.all (all of these threads will return 1)
  for (int i = 3 * size / 4; i < 4 * size / 4; i++) {
    VOTE_PATTERN[i] = 0xffffffff;
  }
}

int checkErrors1(unsigned int *h_result, int start, int end, int warp_size,
                 const char *voteType) {
  int i, sum = 0;

  for (sum = 0, i = start; i < end; i++) {
    sum += h_result[i];
  }

  if (sum > 0) {
    printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);

    for (i = start; i < end; i++) {
      printf("%d", h_result[i]);
    }

    printf("%d values FAILED\n", sum);
  }

  return (sum > 0);
}

int checkErrors2(unsigned int *h_result, int start, int end, int warp_size,
                 const char *voteType) {
  int i, sum = 0;

  for (sum = 0, i = start; i < end; i++) {
    sum += h_result[i];
  }

  if (sum != warp_size) {
    printf("\t<%s>[%d - %d] = ", voteType, start, end - 1);

    for (i = start; i < end; i++) {
      printf("%d", h_result[i]);
    }

    printf(" - FAILED\n");
  }

  return (sum != warp_size);
}

// Verification code for Kernel #1
int checkResultsVoteAnyKernel1(unsigned int *h_result, int size,
                               int warp_size) {
  int error_count = 0;

  error_count += checkErrors1(h_result, 0, VOTE_DATA_GROUP * warp_size / 4,
                              warp_size, "Vote.Any");
  error_count +=
      checkErrors2(h_result, VOTE_DATA_GROUP * warp_size / 4,
                   2 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");
  error_count +=
      checkErrors2(h_result, 2 * VOTE_DATA_GROUP * warp_size / 4,
                   3 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");
  error_count +=
      checkErrors2(h_result, 3 * VOTE_DATA_GROUP * warp_size / 4,
                   4 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.Any");

  printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}

// Verification code for Kernel #2
int checkResultsVoteAllKernel2(unsigned int *h_result, int size,
                               int warp_size) {
  int error_count = 0;

  error_count += checkErrors1(h_result, 0, VOTE_DATA_GROUP * warp_size / 4,
                              warp_size, "Vote.All");
  error_count +=
      checkErrors1(h_result, VOTE_DATA_GROUP * warp_size / 4,
                   2 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");
  error_count +=
      checkErrors1(h_result, 2 * VOTE_DATA_GROUP * warp_size / 4,
                   3 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");
  error_count +=
      checkErrors2(h_result, 3 * VOTE_DATA_GROUP * warp_size / 4,
                   4 * VOTE_DATA_GROUP * warp_size / 4, warp_size, "Vote.All");

  printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}

// Verification code for Kernel #3
int checkResultsVoteAnyKernel3(bool *hinfo, int size) {
  int i, error_count = 0;

  for (i = 0; i < size * 3; i++) {
    switch (i % 3) {
      case 0:

        // First warp should be all zeros.
        if (hinfo[i] != (i >= size * 1)) {
          error_count++;
        }

        break;

      case 1:

        // First warp and half of second should be all zeros.
        if (hinfo[i] != (i >= size * 3 / 2)) {
          error_count++;
        }

        break;

      case 2:

        // First two warps should be all zeros.
        if (hinfo[i] != (i >= size * 2)) {
          error_count++;
        }

        break;
    }
  }

  printf((error_count == 0) ? "\tOK\n" : "\tERROR\n");
  return error_count;
}


