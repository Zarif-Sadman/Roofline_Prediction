================================================================================
PROGRAM: dslash-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: dslash.cu
// RELATIVE PATH: dslash-cuda/dslash.cu
////////////////////////////////////////////////////////////////////////////////

/******* dslash for improved KS fermions ****/

/* A stand-alone single-node validation of the GPU implementation */

#include "dslash.h"

//--------------------------------------------------------------------------------

static void make_temp_source_pointers(su3_vector **fwdsrc[4], su3_vector **bcksrc[4], 
                                      su3_vector **fwd3src[4], su3_vector **bck3src[4])
{
  for(int dir = 0; dir < 4; dir++){
    fwdsrc[dir] = (su3_vector **)malloc(sizeof(su3_vector *)*sites_on_node);
    bcksrc[dir] = (su3_vector **)malloc(sizeof(su3_vector *)*sites_on_node);
    fwd3src[dir] = (su3_vector **)malloc(sizeof(su3_vector *)*sites_on_node);
    bck3src[dir] = (su3_vector **)malloc(sizeof(su3_vector *)*sites_on_node);
    if (fwdsrc[dir] == NULL || bcksrc[dir] == NULL || fwd3src[dir] == NULL 
        || bck3src[dir] == NULL){
      std::cout << "Unable to allocate validation memory " << std::endl;
      exit(1);
    }
  }
}

//--------------------------------------------------------------------------------

static void destroy_temp_source_pointers(su3_vector **fwdsrc[4], su3_vector **bcksrc[4], 
                                         su3_vector **fwd3src[4], su3_vector **bck3src[4])
{
  for(int dir = 0; dir < 4; dir++){
    free(fwdsrc[dir]);
    free(bcksrc[dir]);
    free(fwd3src[dir]);
    free(bck3src[dir]);
  }
}

//--------------------------------------------------------------------------------

void dslash_fn_field(su3_vector *src, su3_vector *dst,
                     int parity, su3_matrix *fat, su3_matrix *lng,
                     su3_matrix *fatbck, su3_matrix *lngbck )
{
  su3_vector **fwdsrc[4], **bcksrc[4], **fwd3src[4], **bck3src[4];

  make_temp_source_pointers(fwdsrc, bcksrc, fwd3src, bck3src);

  // Set up gathers 

  for(int x = 0; x < nx; x++)
    for(int y = 0; y < ny; y++)
      for(int z = 0; z < nz; z++)
        for(int t = 0; t < nt; t++)
        {
          size_t i = node_index(x,y,z,t);
          fwdsrc[0][i]  = src + node_index(x+1,y,z,t);
          bcksrc[0][i]  = src + node_index(x-1,y,z,t);
          fwdsrc[1][i]  = src + node_index(x,y+1,z,t);
          bcksrc[1][i]  = src + node_index(x,y-1,z,t);
          fwdsrc[2][i]  = src + node_index(x,y,z+1,t);
          bcksrc[2][i]  = src + node_index(x,y,z-1,t);
          fwdsrc[3][i]  = src + node_index(x,y,z,t+1);
          bcksrc[3][i]  = src + node_index(x,y,z,t-1);
          fwd3src[0][i] = src + node_index(x+3,y,z,t);
          bck3src[0][i] = src + node_index(x-3,y,z,t);
          fwd3src[1][i] = src + node_index(x,y+3,z,t);
          bck3src[1][i] = src + node_index(x,y-3,z,t);
          fwd3src[2][i] = src + node_index(x,y,z+3,t);
          bck3src[2][i] = src + node_index(x,y,z-3,t);
          fwd3src[3][i] = src + node_index(x,y,z,t+3);
          bck3src[3][i] = src + node_index(x,y,z,t-3);
        }

  // Even parity only for now

#pragma omp parallel for
  for(size_t i = 0; i < even_sites_on_node; i++){
    su3_vector tvec;
    mult_su3_mat_vec_sum_4dir( fat + 4*i,
                               fwdsrc[XUP][i], fwdsrc[YUP][i], 
                               fwdsrc[ZUP][i], fwdsrc[TUP][i], 
                               dst + i);
    mult_su3_mat_vec_sum_4dir( lng + 4*i,
                               fwd3src[XUP][i], fwd3src[YUP][i], 
                               fwd3src[ZUP][i], fwd3src[TUP][i], 
                               &tvec );
    add_su3_vector(dst + i, &tvec, dst + i);
  }

#pragma omp parallel for
  for(size_t i = 0; i < even_sites_on_node; i++){
    su3_vector tvec;

    mult_su3_mat_vec_sum_4dir( fatbck + 4*i,
                               bcksrc[XUP][i], bcksrc[YUP][i], 
                               bcksrc[ZUP][i], bcksrc[TUP][i], 
                               &tvec);
    sub_su3_vector(dst + i, &tvec, dst + i);
    mult_su3_mat_vec_sum_4dir( lngbck + 4*i,
                               bck3src[XUP][i], bck3src[YUP][i], 
                               bck3src[ZUP][i], bck3src[TUP][i], 
                               &tvec);
    sub_su3_vector(dst + i, &tvec, dst + i );
  }

  destroy_temp_source_pointers(fwdsrc, bcksrc, fwd3src, bck3src);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: dslash.h
// RELATIVE PATH: dslash-cuda/dslash.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _DSLASH_H
#define _DSLASH_H

#include <iostream>
#include <vector>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <unistd.h>
#include <sys/resource.h>
#include <math.h>
#include <chrono>
#include <cuda.h>

extern size_t sites_on_node;
extern size_t even_sites_on_node;
extern std::vector<int> squaresize;
extern unsigned int verbose;
extern size_t       warmups;


#ifndef ITERATIONS
#  define ITERATIONS 100
#endif

#ifndef PRECISION
#  define PRECISION 2  // 1->single, 2->double
#endif

#ifndef LDIM
#  define LDIM 32       // Lattice size = LDIM^4
#endif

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
  #define EPISON        2E-5
#else
  #define su3_matrix    dsu3_matrix
  #define su3_vector    dsu3_vector
  #define Real          double
  #define Complx        dcomplex
  #define EPISON        2E-6
#endif  /* PRECISION */

/*  c = a + b */
#define CADD(a,b,c)    { (c).real = (a).real + (b).real;  \
                         (c).imag = (a).imag + (b).imag; }
/*  c = a - b */
#define CSUB(a,b,c)    { (c).real = (a).real - (b).real;  \
                         (c).imag = (a).imag - (b).imag; }
/*  c += a * b */
#define CMULSUM(a,b,c) { (c).real += (a).real*(b).real - (a).imag*(b).imag; \
                         (c).imag += (a).real*(b).imag + (a).imag*(b).real; }
/*  c = a * b */
#define CMUL(a,b,c)    { (c).real = (a).real*(b).real - (a).imag*(b).imag; \
                         (c).imag = (a).real*(b).imag + (a).imag*(b).real; }
/*  a += b    */
#define CSUM(a,b)      { (a).real += (b).real; (a).imag += (b).imag; }
/*   b = a*   */
#define CONJG(a,b)     { (b).real = (a).real; (b).imag = -(a).imag; }

//--------------------------------------------------------------------------------
__device__
inline void su3_adjoint( const su3_matrix *a, su3_matrix *b ){
  int i,j;
  for(i=0;i<3;i++)for(j=0;j<3;j++){
      CONJG( a->e[j][i], b->e[i][j] );
    }
}
//--------------------------------------------------------------------------------
__host__ __device__
inline void mult_su3_mat_vec( const su3_matrix *a, const su3_vector *b, 
			      su3_vector *c  ){
  int i,j;
  for(i=0;i<3;i++){
    Complx x = {0.0, 0.0};
    for(j=0;j<3;j++){
      CMULSUM( a->e[i][j] , b->c[j] , x );
    }
    c->c[i] = x;
  }
}
//--------------------------------------------------------------------------------
__host__ __device__
inline void mult_su3_mat_vec_sum( const su3_matrix *a, const su3_vector *b, 
				  su3_vector *c ){
  int i,j;
  for(i=0;i<3;i++){
    Complx x = {0.0, 0.0};
    for(j=0;j<3;j++){
      CMULSUM( a->e[i][j] , b->c[j] , x );
    }
    c->c[i].real += x.real;
    c->c[i].imag += x.imag;
  }
}
//--------------------------------------------------------------------------------
inline void mult_su3_mat_vec_sum_4dir( su3_matrix *a, su3_vector *b0,
       su3_vector *b1, su3_vector *b2, su3_vector *b3, 
       su3_vector *c  ){
    mult_su3_mat_vec(       a,b0,c );
    mult_su3_mat_vec_sum( ++a,b1,c );
    mult_su3_mat_vec_sum( ++a,b2,c );
    mult_su3_mat_vec_sum( ++a,b3,c );
}
//--------------------------------------------------------------------------------
__host__ __device__
inline void add_su3_vector( const su3_vector *a, const su3_vector *b, su3_vector *c ){
  int i;
  for(i=0;i<3;i++){
    CADD( a->c[i], b->c[i], c->c[i] );
  }
}
//--------------------------------------------------------------------------------
__host__ __device__
inline void sub_su3_vector( const su3_vector *a, const su3_vector *b, su3_vector *c ){
  int i;
  for(i=0;i<3;i++){
    CSUB( a->c[i], b->c[i], c->c[i] );
  }
}
//--------------------------------------------------------------------------------
#include <stdio.h>

inline void dumpmat( su3_matrix *m ){
  int i,j;
  for(i=0;i<3;i++){
	  for(j=0;j<3;j++)
      printf("(%.2e,%.2e)\t", m->e[i][j].real,m->e[i][j].imag);
	  printf("\n");
  }
  printf("\n");
}

static int nx = LDIM;
static int ny = LDIM;
static int nz = LDIM;
static int nt = LDIM;

#define XUP 0
#define YUP 1
#define ZUP 2
#define TUP 3

//--------------------------------------------------------------------------------
inline size_t node_index(const int x, const int y, const int z, const int t) 
{
  size_t i;
  int xr,yr,zr,tr;
  xr = (x+nx)%squaresize[XUP]; yr = (y+ny)%squaresize[YUP];
  zr = (z+nz)%squaresize[ZUP]; tr = (t+nt)%squaresize[TUP];
  i = xr + squaresize[XUP]*( yr + squaresize[YUP]*( zr + squaresize[ZUP]*tr));
  if( (x+y+z+t)%2==0 ){	/* even site */
    return( i/2 );
  }
  else {
    return( (i + sites_on_node)/2 );
  }
}

//--------------------------------------------------------------------------------
// Set the indices for gathers from neighbors
inline void set_neighbors( size_t *fwd, size_t *bck, 
			   size_t *fwd3, size_t *bck3 )
{
  for(int x = 0; x < nx; x++)
    for(int y = 0; y < ny; y++)
      for(int z = 0; z < nz; z++)
	for(int t = 0; t < nt; t++)
	  {
            int i = node_index(x,y,z,t);
	    fwd[4*i+0]  = node_index(x+1,y,z,t);
	    bck[4*i+0]  = node_index(x-1,y,z,t);
	    fwd[4*i+1]  = node_index(x,y+1,z,t);
	    bck[4*i+1]  = node_index(x,y-1,z,t);
	    fwd[4*i+2]  = node_index(x,y,z+1,t);
	    bck[4*i+2]  = node_index(x,y,z-1,t);
	    fwd[4*i+3]  = node_index(x,y,z,t+1);
	    bck[4*i+3]  = node_index(x,y,z,t-1);
	    fwd3[4*i+0] = node_index(x+3,y,z,t);
	    bck3[4*i+0] = node_index(x-3,y,z,t);
	    fwd3[4*i+1] = node_index(x,y+3,z,t);
	    bck3[4*i+1] = node_index(x,y-3,z,t);
	    fwd3[4*i+2] = node_index(x,y,z+3,t);
	    bck3[4*i+2] = node_index(x,y,z-3,t);
	    fwd3[4*i+3] = node_index(x,y,z,t+3);
	    bck3[4*i+3] = node_index(x,y,z,t-3);
	  }
}

// Used for validation
void dslash_fn_field(su3_vector *src, su3_vector *dst,
		     int parity, su3_matrix *fat, su3_matrix *lng,
		     su3_matrix *fatbck, su3_matrix *lngbck );

double dslash_fn(
  const std::vector<su3_vector> &src, 
        std::vector<su3_vector> &dst,
  const std::vector<su3_matrix> &fat,
  const std::vector<su3_matrix> &lng,
        std::vector<su3_matrix> &fatbck,
        std::vector<su3_matrix> &lngbck,
  size_t *fwd, size_t *bck, size_t *fwd3, size_t *bck3,    
  const size_t iterations,
  size_t wgsize );

typedef std::chrono::system_clock Clock;


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: kernels.cu
// RELATIVE PATH: dslash-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

#include "dslash.h"

__global__ void make_back(
    const su3_matrix*__restrict__ d_fat,
    const su3_matrix*__restrict__ d_lng,
    const size_t*__restrict__ d_bck, 
    const size_t*__restrict__ d_bck3,
          su3_matrix*__restrict__ d_fatbck,
          su3_matrix*__restrict__ d_lngbck,
    const int total_even_sites)
{
  size_t mySite = blockIdx.x * blockDim.x + threadIdx.x;
  if (mySite < total_even_sites) {
    for(int dir = 0; dir < 4; dir++) {
      su3_adjoint( d_fat + 4*d_bck[4*mySite+dir]+dir, 
          d_fatbck + 4*mySite+dir );
      su3_adjoint( d_lng + 4*d_bck3[4*mySite+dir]+dir, 
          d_lngbck + 4*mySite+dir );
    }
  }
}

__global__ void dslash (
    const su3_matrix*__restrict__ d_fat,
    const su3_matrix*__restrict__ d_lng,
    const su3_matrix*__restrict__ d_fatbck,
    const su3_matrix*__restrict__ d_lngbck,
    const su3_vector*__restrict__ d_src,
          su3_vector*__restrict__ d_dst,
    const size_t*__restrict__ d_fwd,
    const size_t*__restrict__ d_bck,
    const size_t*__restrict__ d_fwd3,
    const size_t*__restrict__ d_bck3,
    const int total_even_sites)
{
  size_t mySite = blockIdx.x * blockDim.x + threadIdx.x;
  if (mySite < total_even_sites) {
    su3_vector v;
    for (size_t k=0; k<4; ++k) {
      auto a = d_fat + mySite*4 + k;
      auto b = d_src + d_fwd[4*mySite + k];
      if (k == 0)
        mult_su3_mat_vec(a, b, &d_dst[mySite]);
      else 
        mult_su3_mat_vec_sum(a, b, &d_dst[mySite]);
    }
    for (size_t k=0; k<4; ++k) {
      auto a = d_lng + mySite*4 + k;
      auto b = d_src + d_fwd3[4*mySite + k];
      if (k == 0) 
        mult_su3_mat_vec(a, b, &v);
      else
        mult_su3_mat_vec_sum(a, b, &v);
    }
    add_su3_vector(&d_dst[mySite], &v, &d_dst[mySite]);
    for (size_t k=0; k<4; ++k) {
      auto a = d_fatbck + mySite*4 + k;
      auto b = d_src + d_bck[4*mySite + k];
      if (k == 0) 
        mult_su3_mat_vec(a, b, &v);
      else
        mult_su3_mat_vec_sum(a, b, &v);
    }
    sub_su3_vector(&d_dst[mySite], &v, &d_dst[mySite]);
    for (size_t k=0; k<4; ++k) {
      auto a = d_lngbck + mySite*4 + k;
      auto b = d_src + d_bck3[4*mySite + k];
      if (k == 0) 
        mult_su3_mat_vec(a, b, &v);
      else
        mult_su3_mat_vec_sum(a, b, &v);
    }
    sub_su3_vector(&d_dst[mySite], &v, &d_dst[mySite]);
  } // end of if mySite
}

double dslash_fn(
    const std::vector<su3_vector> &src, 
    std::vector<su3_vector> &dst,
    const std::vector<su3_matrix> &fat,
    const std::vector<su3_matrix> &lng,
    std::vector<su3_matrix> &fatbck,
    std::vector<su3_matrix> &lngbck,
    size_t *fwd, size_t *bck, size_t *fwd3, size_t *bck3,    
    const size_t iterations,
    size_t wgsize )
{ 

  // Set the loop and work-group parameters
  size_t total_sites = sites_on_node; 
  size_t total_even_sites = even_sites_on_node;

  auto copy_start = Clock::now();

  // allocate device memory
  su3_vector* d_src;
  cudaMalloc((void**)&d_src, total_sites * 1 * sizeof(su3_vector));
  cudaMemcpy(d_src, src.data(), total_sites * 1 * sizeof(su3_vector), cudaMemcpyHostToDevice);

  su3_matrix* d_fat;
  cudaMalloc((void**)&d_fat, total_sites * 4 * sizeof(su3_matrix));
  cudaMemcpy(d_fat, fat.data(), total_sites * 4 * sizeof(su3_matrix), cudaMemcpyHostToDevice);

  su3_matrix* d_lng;
  cudaMalloc((void**)&d_lng, total_sites * 4 * sizeof(su3_matrix));
  cudaMemcpy(d_lng, lng.data(), total_sites * 4 * sizeof(su3_matrix), cudaMemcpyHostToDevice);

  su3_vector* d_dst;
  cudaMalloc((void**)&d_dst, total_sites * 1 * sizeof(su3_vector));

  su3_matrix* d_fatbck;
  cudaMalloc((void**)&d_fatbck, total_sites * 4 * sizeof(su3_matrix));

  su3_matrix* d_lngbck;
  cudaMalloc((void**)&d_lngbck, total_sites * 4 * sizeof(su3_matrix));

  size_t* d_fwd;
  cudaMalloc((void**)&d_fwd, total_sites * 4 * sizeof(size_t));
  cudaMemcpy(d_fwd, fwd, total_sites * 4 * sizeof(size_t), cudaMemcpyHostToDevice);

  size_t* d_bck;
  cudaMalloc((void**)&d_bck, total_sites * 4 * sizeof(size_t));
  cudaMemcpy(d_bck, bck, total_sites * 4 * sizeof(size_t), cudaMemcpyHostToDevice);

  size_t* d_fwd3;
  cudaMalloc((void**)&d_fwd3, total_sites * 4 * sizeof(size_t));
  cudaMemcpy(d_fwd3, fwd3, total_sites * 4 * sizeof(size_t), cudaMemcpyHostToDevice);

  size_t* d_bck3;
  cudaMalloc((void**)&d_bck3, total_sites * 4 * sizeof(size_t));
  cudaMemcpy(d_bck3, bck3, total_sites * 4 * sizeof(size_t), cudaMemcpyHostToDevice);

  // allocate offsets for device gathers and copy to shared buffers

  double copy_time = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-copy_start).count();
  if (verbose > 1) {
    std::cout << "Time to offload input data = " << copy_time/1.0e6 << " secs\n";
    std::cout << std::flush;
  }

  // Create backward links on the device
  size_t total_wi = total_even_sites;
  if (verbose > 1) {
    std::cout << "Creating backward links"  << std::endl;
    std::cout << "Setting number of work items " << total_wi << std::endl;
    std::cout << "Setting workgroup size to " << 1 << std::endl;
  }
  auto back_start = Clock::now();

  make_back<<<total_wi, 1>>>(d_fat, d_lng, d_bck, d_bck3, d_fatbck, d_lngbck, total_even_sites);

  cudaDeviceSynchronize();
  double back_time = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-back_start).count();
  if (verbose > 1) {
    std::cout << "Time to create back links = " << back_time/1.0e6 << " secs\n";
    std::cout << std::flush;
  }

  // Dslash benchmark loop
  total_wi = total_even_sites;
  if (verbose > 0) {
    std::cout << "Running dslash loop" << std::endl;
    std::cout << "Setting number of work items to " << total_wi << std::endl;
    std::cout << "Setting workgroup size to " << wgsize << std::endl;
  }
  auto tstart = Clock::now();
  for (size_t iters=0; iters<iterations+warmups; ++iters) {
    if (iters == warmups) {
      cudaDeviceSynchronize();
      tstart = Clock::now();
    } 
    // Dslash kernel
    dim3 grid ((total_wi + wgsize - 1) / wgsize);
    dim3 block (wgsize);
    dslash<<<grid, block>>>(d_fat, d_lng, d_fatbck, d_lngbck, d_src, d_dst, 
                            d_fwd, d_bck, d_fwd3, d_bck3, total_even_sites);

    cudaDeviceSynchronize();
  } // end of iteration loop
  double ttotal = std::chrono::duration_cast<std::chrono::microseconds>(
      Clock::now()-tstart).count();

  // Move the result back to the host
  copy_start = Clock::now();

  cudaMemcpy(dst.data(), d_dst, total_sites * 1 * sizeof(su3_vector), cudaMemcpyDeviceToHost);
  cudaMemcpy(fatbck.data(), d_fatbck, total_sites * 4 * sizeof(su3_matrix), cudaMemcpyDeviceToHost);
  cudaMemcpy(lngbck.data(), d_lngbck, total_sites * 4 * sizeof(su3_matrix), cudaMemcpyDeviceToHost);

  copy_time = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-copy_start).count();
  if (verbose > 1) {
    std::cout << "Time to offload backward links = " << copy_time/1.0e6 << " secs\n";
    std::cout << std::flush;
  }

  cudaFree(d_src);
  cudaFree(d_fat);
  cudaFree(d_lng);
  cudaFree(d_dst);
  cudaFree(d_fatbck);
  cudaFree(d_lngbck);
  cudaFree(d_fwd);
  cudaFree(d_bck);
  cudaFree(d_fwd3);
  cudaFree(d_bck3);

  return (ttotal /= 1.0e6);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: main.cu
// RELATIVE PATH: dslash-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include "dslash.h"

// Global variables
std::vector<int> squaresize(4, LDIM);
size_t sites_on_node = LDIM*LDIM*LDIM*LDIM;
size_t even_sites_on_node = sites_on_node/2;
unsigned int verbose=1;
size_t       warmups=1;

//--------------------------------------------------------------------------------
#include <cassert>
  template<class T>
bool almost_equal(T x, T y, double tol)
{
  return std::abs( x - y ) < tol ;
}

//--------------------------------------------------------------------------------
#include <random>
std::random_device rd;  //Will be used to obtain a seed for the random number engine
std::mt19937 gen(rd()); //Standard mersenne_twister_engine seeded with rd()s
std::uniform_real_distribution<> dis(-1.f, 1.f);

//--------------------------------------------------------------------------------
// initializes su3_matrix
void init_mat(su3_matrix *s) {
  Real r=dis(gen);
  Real i=dis(gen);
  for(int k=0; k<3; ++k){
    for(int l=0; l<3; ++l) {
      s->e[k][l].real=r;
      s->e[k][l].imag=i;
    }
  }
}

//--------------------------------------------------------------------------------
// initializes su3_vector
void init_vec(su3_vector *s) {
  Real r=dis(gen);
  Real i=dis(gen);
  for(int k=0; k<3; ++k) {
    s->c[k].real=r;
    s->c[k].imag=i;
  }
}

//--------------------------------------------------------------------------------
// initialize lattice data
void make_data(su3_vector *src,  su3_matrix *fat, su3_matrix *lng, size_t n) {
  for(size_t i=0;i<n;i++) {
    init_vec(src + i);
    for(int dir=0;dir<4;dir++){
      init_mat(fat + 4*i + dir);
      init_mat(lng + 4*i + dir);
    }
  }
}

//--------------------------------------------------------------------------------
int main(int argc, char **argv)
{

  if(argc < 2){
    std::cerr << "Usage <workgroup size>" << std::endl;
    exit(1);
  }

  size_t workgroup_size = atoi(argv[1]);

  size_t iterations = ITERATIONS;
  size_t ldim = LDIM;

  // allocate and initialize the working lattices, matrices, and vectors
  size_t total_sites = sites_on_node;
  std::vector<su3_vector> src(total_sites);
  std::vector<su3_vector> dst(total_sites);
  std::vector<su3_matrix> fat(total_sites*4);
  std::vector<su3_matrix> lng(total_sites*4);
  std::vector<su3_matrix> fatbck(total_sites*4);
  std::vector<su3_matrix> lngbck(total_sites*4);

  size_t *fwd = (size_t *)malloc(sizeof(size_t)*total_sites*4);
  size_t *bck = (size_t *)malloc(sizeof(size_t)*total_sites*4);
  size_t *fwd3 = (size_t *)malloc(sizeof(size_t)*total_sites*4);
  size_t *bck3 = (size_t *)malloc(sizeof(size_t)*total_sites*4);

  // Set up neighbor gather mapping indices
  set_neighbors( fwd, bck, fwd3, bck3 );

  // initialize the data
  make_data(src.data(), fat.data(), lng.data(), total_sites);

  if (verbose > 0) {
    std::cout << "Number of sites = " << ldim << "^4" << std::endl;
    std::cout << "Executing " << iterations << " iterations with " << warmups << " warmups" << std::endl;
    if (workgroup_size != 0)
      std::cout << "Threads per group = " << workgroup_size << std::endl;
    std::cout << std::flush;
  }
  // benchmark call
  const double ttotal = dslash_fn(src, dst, fat, lng, fatbck, lngbck, 
      fwd, bck, fwd3, bck3, 
      iterations, workgroup_size);
  if (verbose > 0)
    std::cout << "Total execution time = " << ttotal << " secs" << std::endl;

  // Validation
  std::vector<su3_vector> chkdst(total_sites);
  if (verbose > 0) {
    std::cout << "Validating the result" << std::endl << std::flush;
  }
  dslash_fn_field(src.data(), chkdst.data(), 1, fat.data(), lng.data(), 
      fatbck.data(), lngbck.data());
  for(size_t i = 0; i < even_sites_on_node; i++){
    for(int k = 0; k < 3; k++){
#ifdef DEBUG
      std::cout << i << " " << k << " " << dst[i].c[k].real << " " << chkdst[i].c[k].real << " " <<
        dst[i].c[k].imag << " " << chkdst[i].c[k].imag << std::endl;
#endif
      assert(almost_equal<Real>(dst[i].c[k].real, chkdst[i].c[k].real, EPISON));
      assert(almost_equal<Real>(dst[i].c[k].imag, chkdst[i].c[k].imag, EPISON));
    }
  }

  // calculate flops/s, etc.
  // each matrix vector multiply is 3*(12 mult + 12 add) = (36 mult + 36 add) = 72 ops
  // sixteen mat vec operations per site 16*72 = 1152
  // plus 15 complex sums = 1152+30 = 1182 ops per site
  const double tflop = (double)iterations * even_sites_on_node * 1182;
  std::cout << "Total GFLOP/s = " << tflop / ttotal / 1.0e9 << std::endl;

  // calculate ideal, per site, data movement for the dslash kernel
  const double memory_usage = (double)even_sites_on_node *
    (sizeof(su3_matrix)*4*4   // 4 su3_matrix reads, per direction
     +sizeof(su3_vector)*16    // 16 su3_vector reads
     +sizeof(size_t)*16        // 16 indirect address reads
     +sizeof(su3_vector));     // 1 su3_vector write
  std::cout << "Total GByte/s (GPU memory) = " << iterations * memory_usage / ttotal / 1.0e9 << std::endl;

  // check memory usage
  if (verbose > 0) {
    const double memory_allocated = (double)total_sites *
      (sizeof(su3_matrix)*4*4   // 4 su3_matrices, each 4x total_sites in size
       +sizeof(su3_vector)*2     // 2 su3_vectors
       +sizeof(size_t)*4*4);     // 4 index arrays with 4 directional dimensions each
    std::cout << "Total allocation for matrices = " << memory_allocated / 1048576.0 << std::endl;
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage) == 0)
      std::cout << "Approximate memory usage = " << usage.ru_maxrss/1024.0 << std::endl;
  }

  free(fwd);
  free(bck);
  free(fwd3);
  free(bck3);
  return 0;
}


