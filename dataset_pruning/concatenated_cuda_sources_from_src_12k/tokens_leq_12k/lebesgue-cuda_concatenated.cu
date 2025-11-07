================================================================================
PROGRAM: lebesgue-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: lebesgue-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <cuda.h>

// double-precision atomic max
__device__ __forceinline__
double atomicMax(double *address, double val)
{
  unsigned long long ret = __double_as_longlong(*address);
  while(val > __longlong_as_double(ret))
  {
    unsigned long long old = ret;
    if((ret = atomicCAS((unsigned long long *)address, old, __double_as_longlong(val))) == old)
      break;
  }
  return __longlong_as_double(ret);
}

__global__
void kernel (double *__restrict__ lmax,
             double *__restrict__ linterp,
             const double *__restrict__ xfun, 
             const double *__restrict__ x,
             const int n, const int nfun) 
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= nfun) return;
  for (int i = 0; i < n; i++ )
    linterp[i*nfun+j] = 1.0;

  for (int i1 = 0; i1 < n; i1++ )
    for (int i2 = 0; i2 < n; i2++ )
      if ( i1 != i2 )
        linterp[i1*nfun+j] = linterp[i1*nfun+j] * ( xfun[j] - x[i2] ) / ( x[i1] - x[i2] );

  double t = 0.0;
  for (int i = 0; i < n; i++ )
    t += fabs ( linterp[i*nfun+j] );

  atomicMax(lmax, t);
}

double lebesgue_function ( int n, double x[], int nfun, double xfun[] )
{
  double lmax = 0.0;

  double *d_max, *d_interp, *d_xfun, *d_x;
  cudaMalloc((void**)&d_max, sizeof ( double ) );
  cudaMemcpy(d_max, &lmax, sizeof ( double ), cudaMemcpyHostToDevice );

  cudaMalloc((void**)&d_interp, n * nfun * sizeof ( double ) );

  cudaMalloc((void**)&d_x, n * sizeof ( double ) );
  cudaMemcpy(d_x, x, n * sizeof ( double ), cudaMemcpyHostToDevice );

  cudaMalloc((void**)&d_xfun, nfun * sizeof ( double ) );
  cudaMemcpy(d_xfun, xfun, nfun * sizeof ( double ), cudaMemcpyHostToDevice );

  dim3 grids ((nfun + 255)/256);
  dim3 blocks (256);

  kernel<<<grids, blocks>>> (d_max, d_interp, d_xfun, d_x, n, nfun);
  cudaMemcpy(&lmax, d_max, sizeof ( double ), cudaMemcpyDeviceToHost );

  cudaFree(d_max);
  cudaFree(d_interp);
  cudaFree(d_xfun);
  cudaFree(d_x);
  return lmax;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: lebesgue.h
// RELATIVE PATH: lebesgue-cuda/lebesgue.h
////////////////////////////////////////////////////////////////////////////////

double *chebyshev1 ( int n );
double *chebyshev2 ( int n );
double *chebyshev3 ( int n );
double *chebyshev4 ( int n );
double *equidistant1 ( int n );
double *equidistant2 ( int n );
double *equidistant3 ( int n );
double *fejer1 ( int n );
double *fejer2 ( int n );
double lebesgue_constant ( int n, double x[], int nfun, double xfun[] );
double lebesgue_function ( int n, double x[], int nfun, double xfun[] );
double *r8vec_linspace_new ( int n, double a, double b );
double r8vec_max ( int n, double r8vec[] );
void r8vec_print ( int n, double a[], const char *title );
void timestamp ( );



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: main.cpp
// RELATIVE PATH: lebesgue-cuda/main.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include <chrono>
#include "lebesgue.h"

//
// The expected test results are shown in 
// https://people.math.sc.edu/Burkardt/c_src/lebesgue/lebesgue_test.txt
// 

void test01 ( int nfun  )
{
  //char label[] = "Chebyshev1 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST01:\n" );
  printf ( "  Analyze Chebyshev1 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = chebyshev1 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l,
    "  Chebyshev1 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = chebyshev1 ( n );
  r8vec_print ( n, x, "  Chebyshev1 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test02 ( int nfun  )
{
  //char label[] = "Chebyshev2 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST02:\n" );
  printf ( "  Analyze Chebyshev2 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = chebyshev2 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l,
    "  Chebyshev2 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = chebyshev2 ( n );
  r8vec_print ( n, x, "  Chebyshev2 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test03 ( int nfun  )
{
  // char label[] = "Chebyshev3 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST03:\n" );
  printf ( "  Analyze Chebyshev3 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = chebyshev3 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l, 
    "  Chebyshev3 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = chebyshev3 ( n );
  r8vec_print ( n, x, "  Chebyshev3 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test04 ( int nfun  )
{
  //char label[] = "Chebyshev4 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST04:\n" );
  printf ( "  Analyze Chebyshev4 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = chebyshev4 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l, 
    "  Chebyshev4 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = chebyshev4 ( n );
  r8vec_print ( n, x, "  Chebyshev4 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test05 ( int nfun  )
{
  //char label[] = "Equidistant1 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST05:\n" );
  printf ( "  Analyze Equidistant1 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = equidistant1 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l, 
    "  Equidistant1 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = equidistant1 ( n );
  r8vec_print ( n, x, "  Equidistant1 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test06 ( int nfun  )
{
  //char label[] = "Equidistant2 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST06:\n" );
  printf ( "  Analyze Equidistant2 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = equidistant2 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l, 
    "  Equidistant2 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = equidistant2 ( n );
  r8vec_print ( n, x, "  Equidistant2 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test07 ( int nfun  )
{
  //char label[] = "Equidistant3 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST07:\n" );
  printf ( "  Analyze Equidistant3 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = equidistant3 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l,
    "  Equidistant3 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = equidistant3 ( n );
  r8vec_print ( n, x, "  Equidistant3 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test08 ( int nfun  )
{
  //char label[] = "Fejer1 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST08:\n" );
  printf ( "  Analyze Fejer1 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = fejer1 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l,
    "  Fejer1 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = fejer1 ( n );
  r8vec_print ( n, x, "  Fejer1 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

void test09 ( int nfun  )
{
  //char label[] = "Fejer2 points for N = 11";
  double *l;
  int n;
  int n_max = 11;
  double *x;
  double *xfun;

  printf ( "\n" );
  printf ( "LEBESGUE_TEST09:\n" );
  printf ( "  Analyze Fejer2 points.\n" );

  xfun = r8vec_linspace_new ( nfun, -1.0, +1.0 );

  l = ( double * ) malloc ( n_max * sizeof ( double ) );

  float total_time = 0.f;

  for ( n = 1; n <= n_max; n++ )
  {
    x = fejer2 ( n );

    auto start = std::chrono::steady_clock::now();

    l[n-1] = lebesgue_constant ( n, x, nfun, xfun );

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;

    free ( x );
  }
  printf ( "  Total kernel execution time %f (s)\n", total_time * 1e-9f);

  r8vec_print ( n_max, l,
    "  Fejer2 Lebesgue constants for N = 1 to 11:" );
/*
  Examine one case more closely.
*/
  n = 11;
  x = fejer2 ( n );
  r8vec_print ( n, x, "  Fejer2 points for N = 11" );

  free ( l );
  free ( x );
  free ( xfun );
}

int main (int argc, char* argv[] )
{
  if (argc != 3) {
    printf("Usage: %s <number of points in an interval> <repeat>\n", argv[0]);
    return 1;
  }
  int nfun = atoi(argv[1]);
  int repeat = atoi(argv[2]);

  printf ( "\n" );
  printf ( "LEBESGUE_TEST\n" );

  for (int i = 0; i < repeat; i++) {
    timestamp ( );

    test01 ( nfun );
    test02 ( nfun );
    test03 ( nfun );
    test04 ( nfun );
    test05 ( nfun );
    test06 ( nfun );
    test07 ( nfun );
    test08 ( nfun );
    test09 ( nfun );

    timestamp ( );
  }

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.cpp
// RELATIVE PATH: lebesgue-cuda/utils.cpp
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <time.h>
#include "lebesgue.h"

// Type 1 Chebyshev points.
double *chebyshev1 ( int n )
{
  double angle;
  int i;
  const double r8_pi = 3.141592653589793;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    angle = r8_pi * ( double ) ( 2 * i + 1 ) / ( double ) ( 2 * n );
    x[i] = cos ( angle );
  }
  return x;
}

// Type 2 Chebyshev points.
double *chebyshev2 ( int n )
{
  double angle;
  int i;
  const double r8_pi = 3.141592653589793;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  if ( n == 1 )
  {
    x[0] = 0.0;
  }
  else
  {
    for ( i = 0; i < n; i++ )
    {
      angle = r8_pi * ( double ) ( n - i - 1 ) / ( double ) ( n - 1 );
      x[i] = cos ( angle );
    }
  }

  return x;
}

// the Type 3 Chebyshev points.
double *chebyshev3 ( int n )
{
  double angle;
  int i;
  const double r8_pi = 3.141592653589793;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    angle = r8_pi * ( double ) ( 2 * n - 2 * i - 1 ) 
      / ( double ) ( 2 * n         + 1 );
    x[i] = cos ( angle );
  }

  return x;
}

// the Type 4 Chebyshev points.
double *chebyshev4 ( int n )
{
  double angle;
  int i;
  const double r8_pi = 3.141592653589793;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    angle = r8_pi * ( double ) ( 2 * n - 2 * i )
      / ( double ) ( 2 * n + 1 );
    x[i] = cos ( angle );
  }

  return x;
}

// Type 1 Equidistant points.
double *equidistant1 ( int n )
{
  int i;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    x[i] = ( double ) ( - n + 1 + 2 * i ) / ( double ) ( n + 1 );
  }

  return x;
}

// Type 2 Equidistant points.
double *equidistant2 ( int n )
{
  int i;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  if ( n == 1 )
  {
    x[0] = 0.0;
  }
  else
  {
    for ( i = 0; i < n; i++ )
    {
      x[i] = ( double ) ( - n + 1 + 2 * i ) / ( double ) ( n - 1 );
    }
  }

  return x;
}

// Type 3 Equidistant points.
double *equidistant3 ( int n )
{
  int i;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    x[i] = ( double ) ( - n + 1 + 2 * i ) / ( double ) ( n );
  }

  return x;
}

// the Type 1 Fejer points.
double *fejer1 ( int n )
{
  int i;
  const double r8_pi = 3.141592653589793;
  double theta;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    theta = r8_pi * ( double ) ( 2 * n - 1 - 2 * i ) 
      / ( double ) ( 2 * n );
    x[i] = cos ( theta );
  }
  return x;
}

// the Type 2 Fejer points.
double *fejer2 ( int n )
{
  int i;
  const double r8_pi = 3.141592653589793;
  double theta;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  for ( i = 0; i < n; i++ )
  {
    theta = r8_pi * ( double ) ( n - i ) 
      / ( double ) ( n + 1 );
    x[i] = cos ( theta );
  }

  return x;
}


/* estimates the Lebesgue constant for a set of points.
  Parameters:
  Input, the number of interpolation points.
  Input, interpolation points.
  Input, the number of evaluation points.
  Input, evaluation points.
  Output, an estimate of the Lebesgue constant for the points.
*/
double lebesgue_constant ( int n, double x[], int nfun, double xfun[] )

{
  double lmax = 0.0;

  // lmax is always 1 when n = 1
  if (n > 1)
    lmax = lebesgue_function ( n, x, nfun, xfun );
  else
    lmax = 1.0;

  return lmax;
}
   

/* create a vector of linearly spaced values.

    An R8VEC is a vector of R8's.

    4 points evenly spaced between 0 and 12 will yield 0, 4, 8, 12.
 
    In other words, the interval is divided into N-1 even subintervals,
    and the endpoints of intervals are used as the points.

  Parameters:

    Input, the number of entries in the vector.

    Input, first and last entries.

    Output, a vector of linearly spaced data.
*/
double *r8vec_linspace_new ( int n, double a, double b )

{
  int i;
  double *x;

  x = ( double * ) malloc ( n * sizeof ( double ) );

  if ( n == 1 )
  {
    x[0] = ( a + b ) / 2.0;
  }
  else
  {
    for ( i = 0; i < n; i++ )
    {
      x[i] = ( ( double ) ( n - 1 - i ) * a 
             + ( double ) (         i ) * b ) 
             / ( double ) ( n - 1     );
    }
  }
  return x;
}

void r8vec_print ( int n, double a[], const char *title )
{
  int i;

  fprintf ( stdout, "\n" );
  fprintf ( stdout, "%s\n", title );
  fprintf ( stdout, "\n" );
  for ( i = 0; i < n; i++ )
  {
    fprintf ( stdout, "  %8d: %14g\n", i, a[i] );
  }

  return;
}

void timestamp ( )
{
# define TIME_SIZE 40

  static char time_buffer[TIME_SIZE];
  const struct tm *tm;
  time_t now;

  now = time ( NULL );
  tm = localtime ( &now );

  strftime ( time_buffer, TIME_SIZE, "%d %B %Y %I:%M:%S %p", tm );

  fprintf ( stdout, "%s\n", time_buffer );

  return;
# undef TIME_SIZE
}



