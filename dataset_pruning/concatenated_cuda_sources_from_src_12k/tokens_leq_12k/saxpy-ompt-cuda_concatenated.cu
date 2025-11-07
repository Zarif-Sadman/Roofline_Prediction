================================================================================
PROGRAM: saxpy-ompt-cuda
SOURCE FILES: 9
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/9: asaxpy.c
// RELATIVE PATH: saxpy-ompt-cuda/asaxpy.c
////////////////////////////////////////////////////////////////////////////////

/**
 * @file asaxpy.c
 * @brief Function definition for performing the \c saxpy operation on accelerator.
 *
 * This source file contains function definition for the \c saxpy operation,
 * which is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <omp.h>
#include <cuda_runtime.h>
#include "cublas_v2.h"
#include "wtcalc.h"
#include "asaxpy.h"

void asaxpy(const int n,
            const float a,
            const float *x,
                  float *y,
            const int ial)
{
  cublasHandle_t handle;
  float alfa = a,
        *x_dev = NULL,
        *y_dev = NULL;
  struct timespec rt[2];
  int m = (n >> 4);

  switch (ial) {
    case 0:
/*
 * - <<<2^7 , 2^7 >>>, auto   scheduling
 */
#pragma omp target data  device(0) map(to:a, n, x[0:n]) map(tofrom:y[0:n])
{
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp target teams distribute parallel for device(0) \
  num_teams(128) num_threads(128) dist_schedule(static, 128) shared(a, n, x, y)
  for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
}
    break;
    case 1:
/*
 * - <<<2^16, 2^10>>>, manual scheduling
 */
#pragma omp target data  device(0) \
  map(to:a, n, x[0:n]) map(tofrom:y[0:n])
{
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp target teams distribute parallel for device(0) \
  num_teams(65536) num_threads(1024) dist_schedule(static, 1024) shared(a, n, x, y)
  for (int i = 0; i < n; ++i) {
    y[i] = a * x[i] + y[i];
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
}
    break;
    case 2:
/*
 * - <<<2^15, 2^7 >>>, manual scheduling, 16x loop unrolling (2^15*2^7*16==2^26)
 */
#pragma omp target data  device(0) \
  map(to:a, m, x[0:n]) map(tofrom:y[0:n])
{
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp target teams distribute parallel for device(0) \
  num_teams(65536/2) num_threads(128) dist_schedule(static, 128) shared(a, m, x, y)
  for (int i = 0; i < m; ++i) {
    y[i          ] = a * x[i          ] + y[i          ];
    y[i +       m] = a * x[i +       m] + y[i +       m];
    y[i + 0x2 * m] = a * x[i + 0x2 * m] + y[i + 0x2 * m];
    y[i + 0x3 * m] = a * x[i + 0x3 * m] + y[i + 0x3 * m];
    y[i + 0x4 * m] = a * x[i + 0x4 * m] + y[i + 0x4 * m];
    y[i + 0x5 * m] = a * x[i + 0x5 * m] + y[i + 0x5 * m];
    y[i + 0x6 * m] = a * x[i + 0x6 * m] + y[i + 0x6 * m];
    y[i + 0x7 * m] = a * x[i + 0x7 * m] + y[i + 0x7 * m];
    y[i + 0x8 * m] = a * x[i + 0x8 * m] + y[i + 0x8 * m];
    y[i + 0x9 * m] = a * x[i + 0x9 * m] + y[i + 0x9 * m];
    y[i + 0xa * m] = a * x[i + 0xa * m] + y[i + 0xa * m];
    y[i + 0xb * m] = a * x[i + 0xb * m] + y[i + 0xb * m];
    y[i + 0xc * m] = a * x[i + 0xc * m] + y[i + 0xc * m];
    y[i + 0xd * m] = a * x[i + 0xd * m] + y[i + 0xd * m];
    y[i + 0xe * m] = a * x[i + 0xe * m] + y[i + 0xe * m];
    y[i + 0xf * m] = a * x[i + 0xf * m] + y[i + 0xf * m];
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
}
    break;
    case 3:
/*
 * - <<<2^12, 2^7 >>>, auto   scheduling, 16x loop unrolling
 */
#pragma omp target data  device(0) \
  map(to:a, m, x[0:n]) map(tofrom:y[0:n])
{
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp target teams distribute parallel for device(0) \
  num_teams(4096) num_threads(128) dist_schedule(static, 128) shared(a, m, x, y)
  for (int i = 0; i < m; ++i) {
    y[i          ] = a * x[i          ] + y[i          ];
    y[i +       m] = a * x[i +       m] + y[i +       m];
    y[i + 0x2 * m] = a * x[i + 0x2 * m] + y[i + 0x2 * m];
    y[i + 0x3 * m] = a * x[i + 0x3 * m] + y[i + 0x3 * m];
    y[i + 0x4 * m] = a * x[i + 0x4 * m] + y[i + 0x4 * m];
    y[i + 0x5 * m] = a * x[i + 0x5 * m] + y[i + 0x5 * m];
    y[i + 0x6 * m] = a * x[i + 0x6 * m] + y[i + 0x6 * m];
    y[i + 0x7 * m] = a * x[i + 0x7 * m] + y[i + 0x7 * m];
    y[i + 0x8 * m] = a * x[i + 0x8 * m] + y[i + 0x8 * m];
    y[i + 0x9 * m] = a * x[i + 0x9 * m] + y[i + 0x9 * m];
    y[i + 0xa * m] = a * x[i + 0xa * m] + y[i + 0xa * m];
    y[i + 0xb * m] = a * x[i + 0xb * m] + y[i + 0xb * m];
    y[i + 0xc * m] = a * x[i + 0xc * m] + y[i + 0xc * m];
    y[i + 0xd * m] = a * x[i + 0xd * m] + y[i + 0xd * m];
    y[i + 0xe * m] = a * x[i + 0xe * m] + y[i + 0xe * m];
    y[i + 0xf * m] = a * x[i + 0xf * m] + y[i + 0xf * m];
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
}
    break;
    case 4:
/*
 * - <<<2^16, 2^9>>>:
 *     * de-linearize the vector (convert the vector to matrix)
 *     * collapse the ji-loop
 *     * 2x i-loop unrolling
 */
#pragma omp target data  device(0) \
  map(to:a, x[0:n]) map(tofrom:y[0:n])
{
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp target teams distribute parallel for device(0) \
    num_teams(65536) thread_limit(512) dist_schedule(static, 512) \
    collapse(2) shared(a, x, y)
  for (int j = 0; j < 65536; ++j) {
    for (int i = 0; i < 512; ++i) { /* 2x i-loop unrolling */
      y[j * 1024 + i      ] += a * x[j * 1024 + i      ];
      y[j * 1024 + i + 512] += a * x[j * 1024 + i + 512];
    }
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
}
      break;

    default:

/*
 * cublasSaxpy in CUBLAS
 */
  if (CUBLAS_STATUS_SUCCESS != cublasCreate(&handle)) {
    printf("error: initialization (CUBLAS)\n");
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  if (cudaSuccess != cudaMalloc((void **) &x_dev, sizeof(*x) * n) ||
      cudaSuccess != cudaMalloc((void **) &y_dev, sizeof(*y) * n)) {
    printf("error: memory allocation (CUDA)\n");
    cudaFree(x_dev); cudaFree(y_dev);
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  if (CUBLAS_STATUS_SUCCESS != cublasSetVector(n, sizeof(*x), x, 1, x_dev, 1) ||
      CUBLAS_STATUS_SUCCESS != cublasSetVector(n, sizeof(*y), y, 1, y_dev, 1)) {
    printf("error: host --> accl (CUBLAS)\n");
    cudaFree(x_dev); cudaFree(y_dev);
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  clock_gettime(CLOCK_REALTIME, rt + 0);
  if (CUBLAS_STATUS_SUCCESS != cublasSaxpy(handle, n, &alfa, x_dev, 1, y_dev, 1)) {
    printf("error: cublasSaxpy (CUBLAS)\n");
    cudaFree(x_dev); cudaFree(y_dev);
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  if (cudaSuccess != cudaDeviceSynchronize()) {
    printf("error: device synchronization (CUDA)\n");
    cudaFree(x_dev); cudaFree(y_dev);
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
  if (CUBLAS_STATUS_SUCCESS != cublasGetVector(n, sizeof(*y), y_dev, 1, y, 1)) {
    printf("error: accl --> host (CUBLAS)\n");
    cudaFree(x_dev); cudaFree(y_dev);
    cublasDestroy(handle);
    exit(EXIT_FAILURE);
  }
  cudaFree(x_dev); cudaFree(y_dev);
  cublasDestroy(handle);
      break;
  } /* end switch (ial) */

  if (wtcalc >= 0.0) {
    wtcalc += (rt[1].tv_sec - rt[0].tv_sec) + 1.0e-9 * (rt[1].tv_nsec - rt[0].tv_nsec);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/9: asaxpy.h
// RELATIVE PATH: saxpy-ompt-cuda/asaxpy.h
////////////////////////////////////////////////////////////////////////////////

/**
 * @file asaxpy.h
 * @brief Function prototype for performing the \c saxpy operation on accelerator.
 *
 * This header file contains function prototype for the \c saxpy operation,
 * which is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#ifdef __cplusplus
extern "C" {
#endif

#ifndef ASAXY_H
#define ASAXY_H

void asaxpy(const int n,
            const float a,
            const float *x,
                  float *y,
            const int ial);
/**<
 * @brief Performs the \c saxpy operation on accelerator.
 *
 * The \c saxpy operation is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @param n   The number of elements in \p x and \p y.
 * @param a   The scalar for multiplication.
 * @param x   The vector \p x in \c saxpy.
 * @param y   The vector \p y in \c saxpy.
 * @param ial The ial-th implementation.
 *
 * @return \c void.
 */

#endif

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/9: check1ns.c
// RELATIVE PATH: saxpy-ompt-cuda/check1ns.c
////////////////////////////////////////////////////////////////////////////////

/**
 * @file check1ns.c
 * @brief Function definition for checking 1 ns time resolution on the system.
 *
 * This source file contains function definition for checking 1 ns time
 * resolution on the system.
 *
 * @author Xin Wu (PC²)
 * @date 07.01.2020
 * @copyright CC BY-SA 2.0
 */

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "check1ns.h"

void check1ns(void)
{
  struct timespec res;

  if (0 != clock_getres(CLOCK_REALTIME, &res)) {
    printf("error: clock_getres\n");
    exit(EXIT_FAILURE);
  }
  assert(1l == res.tv_nsec);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/9: check1ns.h
// RELATIVE PATH: saxpy-ompt-cuda/check1ns.h
////////////////////////////////////////////////////////////////////////////////

/**
 * @file check1ns.h
 * @brief Function prototype for checking 1 ns time resolution on the system.
 *
 * This header file contains function prototype for checking 1 ns time
 * resolution on the system.
 *
 * @author Xin Wu (PC²)
 * @date 07.01.2020
 * @copyright CC BY-SA 2.0
 */

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CHECK1NS_H
#define CHECK1NS_H

void check1ns(void);
/**<
 * @brief Check whether 1 ns time resolution is available on the system.
 *
 * We need 1 ns time resolution. If it's available, program continues normally.
 * Otherwise, program terminates.
 *
 * @return \c void.
 */

#endif

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/9: hsaxpy.c
// RELATIVE PATH: saxpy-ompt-cuda/hsaxpy.c
////////////////////////////////////////////////////////////////////////////////

/**
 * @file hsaxpy.c
 * @brief Function definition for performing the \c saxpy operation on host.
 *
 * This source file contains function definition for the \c saxpy operation,
 * which is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "wtcalc.h"
#include "hsaxpy.h"

void hsaxpy(const int n,
            const float a,
            const float *x,
                  float *y)
{
  struct timespec rt[2];

/*
 * - naive implementation
 */
  clock_gettime(CLOCK_REALTIME, rt + 0);
  #pragma omp parallel for simd schedule(simd:static) \
  default(none) shared(a, n, x, y)
  for (int i = 0; i < n; i++) {
    y[i] = a * x[i] + y[i];
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
  if (wtcalc >= 0.0) {
    wtcalc += (rt[1].tv_sec - rt[0].tv_sec) + 1.0e-9 * (rt[1].tv_nsec - rt[0].tv_nsec);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/9: hsaxpy.h
// RELATIVE PATH: saxpy-ompt-cuda/hsaxpy.h
////////////////////////////////////////////////////////////////////////////////

/**
 * @file hsaxpy.h
 * @brief Function prototype for performing the \c saxpy operation on host.
 *
 * This header file contains function prototype for the \c saxpy operation,
 * which is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#ifdef __cplusplus
extern "C" {
#endif

#ifndef HSAXY_H
#define HSAXY_H

void hsaxpy(const int n,
            const float a,
            const float *x,
                  float *y);
/**<
 * @brief Performs the \c saxpy operation on host.
 *
 * The \c saxpy operation is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 *
 * @param n   The number of elements in \p x and \p y.
 * @param a   The scalar for multiplication.
 * @param x   The vector \p x in \c saxpy.
 * @param y   The vector \p y in \c saxpy.
 * @param ial The ial-th implementation.
 *
 * @return \c void.
 */

#endif

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/9: saxpy.c
// RELATIVE PATH: saxpy-ompt-cuda/saxpy.c
////////////////////////////////////////////////////////////////////////////////

/**
 * @file saxpy.c
 *
 * @mainpage saxpy
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 *
 * saxpy performs the \c saxpy operation on host as well as accelerator.
 * The performance (in MB/s) for different implementations is also compared.
 *
 * The \c saxpy operation is defined as:
 *
 * y := a * x + y
 *
 * where:
 *
 * - a is a scalar.
 * - x and y are single-precision vectors each with n elements.
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include "hsaxpy.h"
#include "asaxpy.h"
#include "check1ns.h"
#include "wtcalc.h"

#define TWO26 (1 << 26)
#define NLUP  (32)

/**
 * @brief Main entry point for saxpy.
 */
int main(int argc, char *argv[])
{
  int    i, n,
         iret,
         ial;
  size_t nbytes;
  float  a = 2.0f,
         *x, *y,
         *yhost,
         *yaccl,
         maxabserr;
  struct timespec rt[2];
  double wt; // walltime

  /*
   * We need 1 ns time resolution.
   */
  check1ns();
  printf("The system supports 1 ns time resolution\n");
  /*
   * check the number of accelerators
   */
  if (0 == omp_get_num_devices()) {
    printf("No accelerator found ... exit\n");
    exit(EXIT_FAILURE);
  }
  /*
   * preparation
   */
  n      = TWO26;
  nbytes = sizeof(float) * n;
  iret   = 0;
  if (NULL == (x     = (float *) malloc(nbytes))) iret = -1;
  if (NULL == (y     = (float *) malloc(nbytes))) iret = -1;
  if (NULL == (yhost = (float *) malloc(nbytes))) iret = -1;
  if (NULL == (yaccl = (float *) malloc(nbytes))) iret = -1;
  if (0 != iret) {
    printf("error: memory allocation\n");
    free(x);     free(y);
    free(yhost); free(yaccl);
    exit(EXIT_FAILURE);
  }
  #pragma omp parallel for default(none) \
  shared(a, x, y, yhost, yaccl, n) private(i)
  for (i = 0; i < n; ++i) {
    x[i]     = rand() % 32 / 32.0f;
    y[i]     = rand() % 32 / 32.0f;
    yhost[i] = a * x[i] + y[i]; // yhost will be used as reference value
    yaccl[i] = 0.0f;
  }
  printf("total size of x and y is %9.1f MB\n", 2.0 * nbytes / (1 << 20));
  printf("tests are averaged over %2d loops\n", NLUP);
  /*
   * saxpy on host
   */
  /*
   * See hsaxpy.c for details:
   */
  memcpy(yaccl, y, nbytes);
  wtcalc = -1.0;
  // skip 1st run for timing
  hsaxpy(n, a, x, yaccl);
  // check yaccl
  maxabserr = -1.0f;
  for (i = 0; i < n; ++i) {
    maxabserr = fabsf(yaccl[i] - yhost[i]) > maxabserr?
                fabsf(yaccl[i] - yhost[i]) : maxabserr;
  }
  // skip 2nd run for timing
  hsaxpy(n, a, x, yaccl);
  // timing : start
  wtcalc = 0.0;
  clock_gettime(CLOCK_REALTIME, rt + 0);
  for (int ilup = 0; ilup < 1; ++ilup) {
    hsaxpy(n, a, x, yaccl);
  }
  clock_gettime(CLOCK_REALTIME, rt + 1);
  wt=(rt[1].tv_sec - rt[0].tv_sec) + 1.0e-9 * (rt[1].tv_nsec - rt[0].tv_nsec);
  printf("saxpy on host: %9.1f MB/s %9.1f MB/s maxabserr = %9.1f\n",
         3.0 * nbytes / ((1 << 20) * wt),
         3.0 * nbytes / ((1 << 20) * wtcalc), maxabserr);
  
  /*
   * saxpy on accl
   */
  for (ial = 0; ial < 6; ++ial) {
    /*
     * See asaxpy.c for details:
     *
     * ial:
     *
     * 0: <<<2^7 , 2^7 >>>, auto   scheduling
     * 1: <<<2^16, 2^10>>>, manual scheduling
     * 2: <<<2^15, 2^7 >>>, manual scheduling, 16x loop unrolling (2^15*2^7*16==2^26)
     * 3: <<<2^12, 2^7 >>>, auto   scheduling, 16x loop unrolling
     * 4: de-linearize the vector and then collapse the ji-loop.
     * otherwise: cublasSaxpy in CUBLAS
     */
    memcpy(yaccl, y, nbytes);
    wtcalc = -1.0;
    // skip 1st run for timing
    asaxpy(n, a, x, yaccl, ial);
    // check yaccl
    maxabserr = -1.0f;
    for (i = 0; i < n; ++i) {
      maxabserr = fabsf(yaccl[i] - yhost[i]) > maxabserr?
                  fabsf(yaccl[i] - yhost[i]) : maxabserr;
    }
    // skip 2nd run for timing
    asaxpy(n, a, x, yaccl, ial);
    // timing : start
    wtcalc = 0.0;
    clock_gettime(CLOCK_REALTIME, rt + 0);
    for (int ilup = 0; ilup < NLUP; ++ilup) {
      asaxpy(n, a, x, yaccl, ial);
    }
    clock_gettime(CLOCK_REALTIME, rt + 1);
    wt=(rt[1].tv_sec - rt[0].tv_sec) + 1.0e-9 * (rt[1].tv_nsec - rt[0].tv_nsec);
    printf("saxpy on accl (impl. %d)\ntotal: %9.1f MB/s kernel: %9.1f MB/s maxabserr = %9.1f\n\n",
        ial, NLUP * 3.0 * nbytes / ((1 << 20) * wt),
             NLUP * 3.0 * nbytes / ((1 << 20) * wtcalc), maxabserr);
  }
  /*
   * release memory
   */
  free(x);     free(y);
  free(yhost); free(yaccl);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/9: wtcalc.c
// RELATIVE PATH: saxpy-ompt-cuda/wtcalc.c
////////////////////////////////////////////////////////////////////////////////

/**
 * @file wtcalc.c
 *
 * @brief Global variable for walltime of the calculation kernel.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#include "wtcalc.h"

double wtcalc;



////////////////////////////////////////////////////////////////////////////////
// FILE 9/9: wtcalc.h
// RELATIVE PATH: saxpy-ompt-cuda/wtcalc.h
////////////////////////////////////////////////////////////////////////////////

/**
 * @file wtcalc.h
 *
 * @brief Global variable for walltime of the calculation kernel.
 *
 * @author Xin Wu (PC²)
 * @date 05.04.2020
 * @copyright CC BY-SA 2.0
 */

#ifdef __cplusplus
extern "C" {
#endif

#ifndef WATCALC_H
#define WATCALC_H

/*
 * wtcalc: walltime for the calculation kernel
 *
 * - wtcalc  < 0.0: reset and disable the timer
 * - wtcalc == 0.0:            enable the timer
 */
extern double wtcalc;

#endif

#ifdef __cplusplus
}
#endif


