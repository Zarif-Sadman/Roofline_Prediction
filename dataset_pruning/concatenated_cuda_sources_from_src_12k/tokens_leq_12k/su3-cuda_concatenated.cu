================================================================================
PROGRAM: su3-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: lattice.hpp
// RELATIVE PATH: su3-cuda/lattice.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _LATTICE_HPP
#define _LATTICE_HPP
// Adapted from lattice.h in MILC version 7

#if defined(USE_OPENCL)  || defined(MILC_COMPLEX)
#  include "su3.h"
#else
#  include "su3.hpp"
#endif

#define EVEN 0x02
#define ODD  0x01

// The lattice is an array of sites
typedef struct {
	su3_matrix link[4];  // the fundamental gauge field
	int x,y,z,t;         // coordinates of this site
	int index;           // my index in the array
	char parity;         // is it even or odd?
#if (PRECISION==1)
        int pad[2];          // pad out to 64 byte alignment
#else
        int pad[10];         // pad out to 64 byte alignment
#endif
} site __attribute__ ((aligned));

#endif // _LATTICE_HPP



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: mat_nn_cuda.hpp
// RELATIVE PATH: su3-cuda/mat_nn_cuda.hpp
////////////////////////////////////////////////////////////////////////////////

// Cuda implementation
#include <cuda_runtime.h>

#define CUCHECK(err, s) \
  if (err != cudaSuccess) { \
        printf("%s (error code %d:%s)!\n", s, err, cudaGetErrorString(err)); \
        exit(EXIT_FAILURE); \
  }

#define THREADS_PER_SITE 36

//*******************  m_mat_nn.c  (in su3.a) ****************************
//  void mult_su3_nn( su3_matrix *a,*b,*c )
//  matrix multiply, no adjoints 
//  C  <-  A*B	
__global__ void k_mat_nn(
  const site*       __restrict__ a,
  const su3_matrix* __restrict__ b,
        site*       __restrict__ c,
  int               total_sites)
{
  int id = blockDim.x * blockIdx.x + threadIdx.x;
  int i = id/36;

  if (i < total_sites) {
    int j = (id%36)/9;
    int k = (id%9)/3;
    int l = id%3;
    Complx cc = {0.0, 0.0};
    for (int m=0;m<3;m++)
#ifdef MILC_COMPLEX
      CMULSUM(a[i].link[j].e[k][m], b[j].e[m][l], cc);
#else
      cc += a[i].link[j].e[k][m] * b[j].e[m][l];
#endif
    c[i].link[j].e[k][l] = cc;

  }
}


#ifdef MILC_COMPLEX
double su3_mat_nn(const std::vector<site> &a, const std::vector<su3_matrix> &b, std::vector<site> &c, 
#else
double su3_mat_nn(thrust::host_vector<site> &a, thrust::host_vector<su3_matrix> &b, thrust::host_vector<site> &c, 
#endif
              size_t total_sites, int iterations, int threadsPerBlock, int use_device)
{
  int blocksPerGrid;
  int size_a = sizeof(site) * total_sites;
  int size_b = sizeof(su3_matrix) * 4;
  int size_c = sizeof(site) * total_sites;

  if (threadsPerBlock == 0)
    threadsPerBlock = THREADS_PER_SITE;

  // Declare target storage and copy A and B
  cudaError_t cuErr;
  site *d_a, *d_c;
  su3_matrix *d_b;
  cuErr = cudaMalloc((void **)&d_a, size_a);
  CUCHECK(cuErr, "Unable to allocate array d_a");
  cuErr = cudaMalloc((void **)&d_b, size_b);
  CUCHECK(cuErr, "Unable to allocate array d_b");
  cuErr = cudaMalloc((void **)&d_c, size_c);
  CUCHECK(cuErr, "Unable to allocate array d_c");
  cudaMemcpy(d_a, a.data(), size_a, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b.data(), size_b, cudaMemcpyHostToDevice);

  blocksPerGrid = total_sites;

  if (verbose >= 1) {
    printf("Number of blocks set to %d\n", blocksPerGrid);
    printf("Threads per block set to %d\n", threadsPerBlock);
  }

  // benchmark loop
  auto tstart = Clock::now();
  for (int iters=0; iters<iterations+warmups; ++iters) {
    if (iters == warmups) {
      cudaDeviceSynchronize();
      tstart = Clock::now();
    }
    k_mat_nn<<<blocksPerGrid, threadsPerBlock>>>(d_a, d_b, d_c, total_sites);
  }
  cudaDeviceSynchronize();
  double ttotal = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-tstart).count();
  CUCHECK(cudaGetLastError(), "k_mat_nn kernel Failed");

  // copy data back from device
  cudaMemcpy(c.data(), d_c, size_c, cudaMemcpyDeviceToHost);

  // Deallocate
  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_c);

  return (ttotal /= 1.0e6);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: su3.h
// RELATIVE PATH: su3-cuda/su3.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _SU3_H
#define _SU3_H
/* Adapted from su3.h in MILC version 7 */

/* generic precision complex number definition */
/* specific for float complex */
typedef struct {   
  float real;
  float imag; 
} fcomplex;  

/* specific for double complex */
typedef struct {
   double real;
   double imag;
} dcomplex;

typedef struct { fcomplex e[3][3]; } fsu3_matrix;
typedef struct { fcomplex c[3]; } fsu3_vector;

typedef struct { dcomplex e[3][3]; } dsu3_matrix;
typedef struct { dcomplex c[3]; } dsu3_vector;

#if (PRECISION==1)
  #define su3_matrix    fsu3_matrix
  #define su3_vector    fsu3_vector
  #define Real          float
  #define Complx        fcomplex
#else
  #define su3_matrix    dsu3_matrix
  #define su3_vector    dsu3_vector
  #define Real          double
  #define Complx        dcomplex
#endif  /* PRECISION */

/*  c += a * b */
#define CMULSUM(a,b,c) { (c).real += (a).real*(b).real - (a).imag*(b).imag; \
                         (c).imag += (a).real*(b).imag + (a).imag*(b).real; }
/*  c = a * b */
#define CMUL(a,b,c) { (c).real = (a).real*(b).real - (a).imag*(b).imag; \
                      (c).imag = (a).real*(b).imag + (a).imag*(b).real; }
/*  a += b    */
#define CSUM(a,b) { (a).real += (b).real; (a).imag += (b).imag; }

#endif  /* _SU3_H */




////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: su3.hpp
// RELATIVE PATH: su3-cuda/su3.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _SU3_HPP
#define _SU3_HPP
// Adapted from su3.h in MILC version 7

#include <thrust/complex.h>
struct fsu3_matrix { thrust::complex<float> e[3][3]; } ;
struct fsu3_vector { thrust::complex<float> c[3]; } ;
struct dsu3_matrix { thrust::complex<double> e[3][3]; } ;
struct dsu3_vector { thrust::complex<double> c[3]; } ;


#if (PRECISION==1)
  #define su3_matrix    fsu3_matrix
  #define su3_vector    fsu3_vector
  #define Real          float
  #define Complx        thrust::complex<float>
#else
  #define su3_matrix    dsu3_matrix
  #define su3_vector    dsu3_vector
  #define Real          double
  #define Complx        thrust::complex<double>
#endif  // PRECISION

#endif  // _SU3_HPP




////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: su3_nn_bench.cu
// RELATIVE PATH: su3-cuda/su3_nn_bench.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/resource.h>
#include <math.h>
#include <vector>
#include <iostream>
#include <string>
#include <cassert>
#include <cmath>
#include <complex>
#include <chrono>
typedef std::chrono::system_clock Clock;

#ifndef ITERATIONS
#  define ITERATIONS 100
#endif
#ifndef LDIM
#  define LDIM 32       // Lattice size = LDIM^4
#endif
#ifndef PRECISION
#  define PRECISION 1  // 1->single, 2->double
#endif

// Global variables
unsigned int verbose=1;
int          warmups=1;
// global argc and argv for parsing model specific parameters 
int  g_argc;
char **g_argv;

#include "lattice.hpp"

#ifndef MILC_COMPLEX
template<class T>
bool almost_equal(thrust::complex<T> x, thrust::complex<T> y, double tol)
{
  if (std::isnan(x.real()) || std::isnan(x.imag())
  ||  std::isnan(y.real()) || std::isnan(y.imag()) )
	  return (0);
  return thrust::abs( x - y ) < tol ;
}
#else
template<class T>
bool almost_equal(T x, T y, double tol)
{
  if (std::isnan(x) || std::isnan(y))
	  return (0);
  return std::abs( x - y ) < tol ;
}

// std::isnan() lacks complex support, so need a complex template
template<class T>
bool almost_equal(std::complex<T> x, std::complex<T> y, double tol)
{
  if (std::isnan(x.real()) || std::isnan(x.imag())
  ||  std::isnan(y.real()) || std::isnan(y.imag()) )
	  return (0);
  return std::abs( x - y ) < tol ;
}
#endif

// initializes su3_matrix to a given value
void init_link(su3_matrix *s, Complx val) {
  for(int j=0; j<4; ++j) for(int k=0; k<3; ++k) for(int l=0; l<3; ++l) {
    s[j].e[k][l] = val;
  }
}

// initializes a lattice site 
void make_lattice(site *s, size_t n, Complx val) {
  int nx=n;
  int ny=n;
  int nz=n;
  int nt=n;
  for(int t=0;t<nt;t++) {
    int i=t*nz*ny*nx;
    for(int z=0;z<nz;z++)for(int y=0;y<ny;y++)for(int x=0;x<nx;x++,i++){
      s[i].x=x; s[i].y=y; s[i].z=z; s[i].t=t;
      s[i].index = x+nx*(y+ny*(z+nz*t));
      if( (x+y+z+t)%2 == 0)
        s[i].parity=EVEN;
      else
        s[i].parity=ODD;
      init_link(&s[i].link[0], val);
    }
  }
}

// Include the programming model specific function for su3_mat_nn()
#ifdef USE_THRUST
#include <thrust/host_vector.h>
#endif
#include "mat_nn_cuda.hpp"

// Main
int main(int argc, char **argv)
{
  int iterations = ITERATIONS;
  size_t ldim = LDIM;
  int threads_per_group = 128; // nominally works well across implementations
  int device = -1;             // Let implementation choose the device

  int opt;
  g_argc = argc;
  g_argv = argv;
  // parse command line for parameters
	// the options list must include flags used by the various
  //   su3_mat_nn() implementations internally,
  //   as getopt rearrages the order of arguments and
  //   can screw things up for unknown options
  while ((opt=getopt(argc, argv, ":hi:l:t:v:d:w:n:")) != -1) {
    switch (opt) {
    case 'i':
      iterations = atoi(optarg);
      break;
    case 'l':
      ldim = atoi(optarg);
      break;
    case 't':
      threads_per_group = atoi(optarg);
      break;
    case 'v':
      verbose = atoi(optarg);
      break;
    case 'd':
      device = atoi(optarg);
      break;
    case 'w':
      warmups = atoi(optarg);
      break;
    case 'h':
      fprintf(stderr, "Usage: %s [-i iterations] [-l lattice dimension] \
[-t threads per workgroup] [-d device] [-v verbosity level [0,1,2,3]] [-w warmups]\n", argv[0]);
      exit (1);
    }
  }

  // allocate and initialize the working lattices and B su3 matrices
  size_t total_sites = ldim*ldim*ldim*ldim;
#ifdef MILC_COMPLEX
  std::vector<site> a(total_sites);
  std::vector<su3_matrix> b(4);
  std::vector<site> c(total_sites);
#else
  thrust::host_vector<site> a(total_sites);
  thrust::host_vector<su3_matrix> b(4);
  thrust::host_vector<site> c(total_sites);
#endif

  // initialize the lattices
  make_lattice(a.data(), ldim, Complx{1.0,0.0});
  init_link(b.data(), Complx{1.0/3.0,0.0});

  if (verbose >= 1) {
    printf("Number of sites = %zu^4\n", ldim);
    printf("Executing %d iterations with %d warmups\n", iterations, warmups);
    if (threads_per_group != 0)
      printf("Threads per group = %d\n", threads_per_group);
  }

  // benchmark call
  const double ttotal = su3_mat_nn(a, b, c, total_sites, iterations, threads_per_group, device);
  if (verbose >= 1)
    printf("Total kernel execution time = %f (s)\n", ttotal);

  // calculate flops/s, etc.
  // each matrix multiply is (3*3)*4*(12 mult + 12 add) = 4*(108 mult + 108 add) = 4*216 ops
  const double tflop = (double)iterations * total_sites * 864.0;
  printf("Total GFLOP/s = %.3f\n", tflop / ttotal / 1.0e9);

  const double memory_usage = (double)sizeof(site)*(a.capacity()+c.capacity())+sizeof(su3_matrix)*b.capacity();
  printf("Total GByte/s (GPU memory)  = %.3f\n", iterations * memory_usage / ttotal / 1.0e9);
  fflush(stdout);

  // Verification of the result
  for (size_t i=0;i<total_sites;++i) for(int j=0;j<4;++j)  for(int k=0;k<3;++k)  for(int l=0;l<3;++l) {
    Complx cc = {0.0, 0.0};
    for(int m=0;m<3;m++) {
      #ifdef MILC_COMPLEX
        CMULSUM( a[i].link[j].e[k][m], b[j].e[m][l], cc)
      #else
        cc += a[i].link[j].e[k][m] * b[j].e[m][l];
      #endif
    }

    #ifdef MILC_COMPLEX
       assert(almost_equal(c[i].link[j].e[k][l].real, cc.real, 1E-6));
       assert(almost_equal(c[i].link[j].e[k][l].imag, cc.imag, 1E-6));
    #else
       assert(almost_equal(c[i].link[j].e[k][l], cc, 1E-6));
    #endif
  }

  // check memory usage
  if (verbose >= 2) {
    printf("Total allocation for matrices = %.3f MiB\n", memory_usage / 1048576.0);
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
      printf("Approximate memory usage = %.3f MiB\n", (float)usage.ru_maxrss/1024.0);
  }
}


