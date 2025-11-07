================================================================================
PROGRAM: minimod-cuda
SOURCE FILES: 10
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/10: constants.cu
// RELATIVE PATH: minimod-cuda/constants.cu
////////////////////////////////////////////////////////////////////////////////

#include "constants.h"

// Constants
const float _fmax = 25.0f;
const float vmin = 1500.f;
const float vmax = 4500.f;
const float cfl = 0.8f;



////////////////////////////////////////////////////////////////////////////////
// FILE 2/10: constants.h
// RELATIVE PATH: minimod-cuda/constants.h
////////////////////////////////////////////////////////////////////////////////

#ifndef CONSTANTS_H
#define CONSTANTS_H

#define POW2(x) ((x)*(x))
#define IDX3(i,j,k)((llint)((i + lx) * ldimy + j + ly) * (llint)ldimz + k + lz)
#define IDX3_grid(i, j, k, grid) (((i + grid.lx) * grid.ldimy + j + grid.ly) * grid.ldimz + k + grid.lz)

extern const float _fmax;
extern const float vmin;
extern const float vmax;
extern const float cfl;

typedef long long int llint;
typedef unsigned int uint;

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/10: data_setup.cu
// RELATIVE PATH: minimod-cuda/data_setup.cu
////////////////////////////////////////////////////////////////////////////////

#include <float.h>
#include <math.h>
#include "data_setup.h"

void target_init(struct grid_t grid, uint nsteps,
                 const float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ phi,
                 const float *__restrict__ eta, const float *__restrict__ coefx, const float *__restrict__ coefy,
                 const float *__restrict__ coefz, const float *__restrict__ vp, const float *__restrict__ source)
{
    // Nothing needed
}

void target_finalize(struct grid_t grid, uint nsteps,
                     const float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ phi,
                     const float *__restrict__ eta, const float *__restrict__ coefx, const float *__restrict__ coefy,
                     const float *__restrict__ coefz, const float *__restrict__ vp, const float *__restrict__ source)
{
    // Nothing needed
}

void kernel_add_source(struct grid_t grid,
                       float *__restrict__ u, const float *__restrict__ source, llint istep,
                       llint sx, llint sy, llint sz)
{
    // Nothing needed
}

void find_min_max_u(struct grid_t grid,
                    const float *__restrict__ u, float *__restrict__ min_u, float *__restrict__ max_u)
{
    const llint nx = grid.nx;
    const llint ny = grid.ny;
    const llint nz = grid.nz;
    const llint lx = grid.lx;
    const llint ly = grid.ly;
    const llint lz = grid.lz;

    llint u_size = (nx + 2 * lx) * (ny + 2 * ly) * (nz + 2 * lz);

   float min_val = FLT_MAX;
   #pragma omp parallel for reduction(min: min_val)
   for (llint i = 0; i < u_size; i++) {
     min_val = fmin(u[i], min_val);
   }
   *min_u = min_val;

   float max_val = FLT_MIN;
   #pragma omp parallel for reduction(max: max_val)
   for (llint i = 0; i < u_size; i++) {
     max_val = fmax(u[i], max_val);
   }
   *max_u = max_val;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/10: data_setup.h
// RELATIVE PATH: minimod-cuda/data_setup.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DATA_SETUP_H
#define DATA_SETUP_H

#include "constants.h"
#include "grid.h"

void target_init(struct grid_t grid, uint nsteps,
                 const float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ phi,
                 const float *__restrict__ eta, const float *__restrict__ coefx, const float *__restrict__ coefy,
                 const float *__restrict__ coefz, const float *__restrict__ vp, const float *__restrict__ source);

void target(uint nsteps, double *time_kernel,
            struct grid_t grid,
            llint sx, llint sy, llint sz,
            float hdx_2, float hdy_2, float hdz_2,
            const float *__restrict__ coefx, const float *__restrict__ coefy, const float *__restrict__ coefz,
            float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ vp,
            const float *__restrict__ phi, const float *__restrict__ eta, const float *__restrict__ source);

void target_finalize(struct grid_t grid, uint nsteps,
                     const float *__restrict__ u, const float *__restrict__ v, const float *__restrict__ phi,
                     const float *__restrict__ eta, const float *__restrict__ coefx, const float *__restrict__ coefy,
                     const float *__restrict__ coefz, const float *__restrict__ vp, const float *__restrict__ source);

void kernel_add_source(struct grid_t grid,
                       float *__restrict__ u, const float *__restrict__ source, llint istep,
                       llint sx, llint sy, llint sz);

void find_min_max_u(struct grid_t grid,
                    const float *__restrict__ u, float *__restrict__ min_u, float *__restrict__ max_u);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/10: grid.cu
// RELATIVE PATH: minimod-cuda/grid.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <cuda.h>
#include "grid.h"
#include "constants.h"

struct grid_t init_grid(llint nx, llint ny, llint nz, llint tsx, llint tsy)
{
    struct grid_t grid;
    grid.nx = nx; grid.ny = ny; grid.nz = nz;
    grid.dx = 20;  grid.dy = 20;  grid.dz = 20;
    grid.lx = 4; grid.ly = 4; grid.lz = 4;
    grid.ntaperx = 3; grid.ntapery = 3; grid.ntaperz = 3;

    // extending x-dim with extra two radius just so that boundary checking can be eliminated from the implementation
    grid.ldimx = nx + 4 * grid.lx;
    grid.ldimy = ny + 2 * grid.ly;
    // Padding the Z dimension to align on 128B, for grid size of 1000, this is effectively 1024
    grid.ldimz = ((nz + 2 * grid.lz + 31) / 32) * 32;

    printf("ldimx: %lld, ldimy: %lld, ldimz: %lld\n", grid.ldimx, grid.ldimy, grid.ldimz);

    const float lambdamax = vmax/_fmax;
    grid.ndampx = grid.ntaperx * lambdamax / grid.dx;
    grid.ndampy = grid.ntapery * lambdamax / grid.dy;
    grid.ndampz = grid.ntaperz * lambdamax / grid.dz;

    grid.x1 = 0;
    grid.x2 = grid.ndampx;
    grid.x3 = grid.ndampx;
    grid.x4 = grid.nx-grid.ndampx;
    grid.x5 = grid.nx-grid.ndampx;
    grid.x6 = grid.nx;

    grid.y1 = 0;
    grid.y2 = grid.ndampy;
    grid.y3 = grid.ndampy;
    grid.y4 = grid.ny-grid.ndampy;
    grid.y5 = grid.ny-grid.ndampy;
    grid.y6 = grid.ny;

    grid.z1 = 0;
    grid.z2 = grid.ndampz;
    grid.z3 = grid.ndampz;
    grid.z4 = grid.nz-grid.ndampz;
    grid.z5 = grid.nz-grid.ndampz;
    grid.z6 = grid.nz;

    grid.tsx = tsx;
    grid.tsy = tsy;
    grid.ntx = nx/tsx;
    grid.nty = ny/tsy;

    printf("ndamp = %lld %lld %lld\n", grid.ndampx, grid.ndampy, grid.ndampz);
    return grid;
}

// Lead padding needed to align element (0,0,ndampz) on 128B cache line
size_t getLeadpad (struct grid_t grid)
{
  int align32 = (grid.lz + grid.ndampz) & 31;
  return (align32 ? 32 - align32 : 0);
}

// Useful size of the grid, in bytes
size_t gridSize (struct grid_t grid)
{
  size_t size = grid.ldimx * grid.ldimy * grid.ldimz * sizeof (float);
  return size;
}

// Device grid, with lead padding
float * allocateDeviceGrid (struct grid_t grid)
{
  int leadpad = getLeadpad(grid);
  size_t size = gridSize(grid) + leadpad * sizeof (float);
  float *ptr;
  if (cudaMalloc ((void **)&ptr, size) != cudaSuccess) {
      fprintf(stderr, "cudaMalloc failed!");
      return NULL;
  }
  return (ptr + leadpad);
}

void freeDeviceGrid (float *ptr, struct grid_t grid)
{
  int leadpad = getLeadpad(grid);
  cudaFree (ptr - leadpad);
}

// Host grid, with lead padding
float * allocateHostGrid (struct grid_t grid)
{
  int leadpad = getLeadpad(grid);
  size_t size = gridSize(grid) + leadpad * sizeof (float);
  float *ptr;
  if (cudaMallocHost ((void **)&ptr, size) != cudaSuccess) {
      fprintf(stderr, "cudaMallocHost failed!");
      return NULL;
  }
  return (ptr + leadpad);
}

void freeHostGrid (float *ptr, struct grid_t grid)
{
  int leadpad = getLeadpad(grid);
  cudaFreeHost (ptr - leadpad);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/10: grid.h
// RELATIVE PATH: minimod-cuda/grid.h
////////////////////////////////////////////////////////////////////////////////

#ifndef GRID_H
#define GRID_H

#include "constants.h"

struct grid_t {
    llint ntaperx, ntapery, ntaperz;
    llint ndampx, ndampy, ndampz;
    llint nx, ny, nz;
    llint ldimx, ldimy, ldimz;
    llint dx, dy, dz;
    llint x1, x2, x3, x4, x5, x6;
    llint y1, y2, y3, y4, y5, y6;
    llint z1, z2, z3, z4, z5, z6;
    llint lx, ly, lz;
    // These parameters are used only for tasks
    llint ntx, nty, tsx, tsy;
};

struct grid_t init_grid(llint nx, llint ny, llint nz, llint tsx, llint tsy);

// Allocate or release a grid on GPU
float * allocateDeviceGrid (struct grid_t grid);
void freeDeviceGrid (float *ptr, struct grid_t grid);

// Allocate or release a grid on host
float * allocateHostGrid (struct grid_t grid);
void freeHostGrid (float *ptr, struct grid_t grid);

// Useful size of the grid, in bytes
size_t gridSize (struct grid_t grid);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/10: main.cu
// RELATIVE PATH: minimod-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "constants.h"
#include "grid.h"
#include "pml.h"
#include "data_setup.h"

void init_coef(float dx, float *__restrict__ coefx)
{
  float dx2 = dx*dx;
  coefx[0] = -205.f/72.f/dx2;
  coefx[1] = 8.f/5.f/dx2;
  coefx[2] = -1.f/5.f/dx2;
  coefx[3] = 8.f/315.f/dx2;
  coefx[4] = -1.f/560.f/dx2;
}

float compute_dt_sch(const float *coefx, const float *coefy, const float *coefz)
{

  float ftmp = 0.f;
  ftmp += fabsf(coefx[0]) + fabsf(coefy[0]) + fabsf(coefz[0]);
  for (uint i = 1; i < 5; i++) {
    ftmp += 2.f*fabsf(coefx[i]);
    ftmp += 2.f*fabsf(coefy[i]);
    ftmp += 2.f*fabsf(coefz[i]);
  }
  return 2.f*cfl/(sqrtf(ftmp)*vmax);
}

void gaussian_source(uint nt, float dt, float *__restrict__ source)
{
  const float sigma = 0.6f*_fmax;
  const float tau = 1.0f;
  const float scale = 8.0f;

  for (uint it = 1; it <= nt; ++it) {
    float t = dt*(it-1);
    source[it-1] = -2.f*scale*sigma
      *(sigma-2.f*sigma*scale*POW2(sigma*t-tau))
      *expf(-scale*POW2(sigma*t-tau));
  }
}

void write_io(struct grid_t grid, const float *u, uint istep)
{
    char filename_buf[32];
    snprintf(filename_buf, sizeof(filename_buf), "snapshot.it%u.n%llu.raw", istep, grid.nz);
    FILE *snapshot_file = fopen(filename_buf, "wb");
    for (llint i = 0; i < grid.nx; ++i) {
        for (llint j = 0; j < grid.ny; ++j) {
            fwrite(&u[IDX3_grid(i,j,0,grid)], sizeof(float), grid.nz, snapshot_file);
        }
    }
    /* Clean up */
    fclose(snapshot_file);
}


int main(int argc, char *argv[])
{
  llint nx = 100, ny = 100, nz = 100;
  /* Task size (supported targets only) */
  llint tsx = 10, tsy = 10;
  uint nsteps = 1;
  uint niters = 1;
  bool disable_warm_up_iter = true;
  bool finalio = false;

  /* Process arguments */
  if( argc == 1 )
    printf( "Usage:\n ./main --grid N --nsteps M --finalio\nUsing default values, no IO.\n\n" );
  for (int i = 1; i < argc; ++i) {
    if (strcmp(argv[i],"--grid") == 0) {
      ++i;
      nx = strtoll(argv[i],NULL,10);
      ny = nx;
      nz = nx;
    }
    else if (strcmp(argv[i],"--tsize") == 0) {
      ++i;
      tsx = strtoll(argv[i],NULL,10);
      tsy = tsx;
      printf("tsx, tsy = %lld, %lld\n", tsx, tsy);
    }
    else if (strcmp(argv[i],"--nsteps") == 0) {
      ++i;
      nsteps = strtoll(argv[i],NULL,10);
      printf("nsteps = %d\n", nsteps);
    }
    else if (strcmp(argv[i],"--niters") == 0) {
      ++i;
      niters = strtoll(argv[i],NULL,10);
      printf("niters = %d\n", niters);
    }
    else if (strcmp(argv[i],"--warm-up") == 0) {
      disable_warm_up_iter = false;
      printf("warm up iteration is enabled\n");
    }
    else if (strcmp(argv[i],"--finalio") == 0) {
      finalio = true;
      printf("writing final wavefile is enabled\n");
    }
  }

  double total_kernel_time = 0.0;
  double total_modeling_time = 0.0;
  bool warm_up_iter = !disable_warm_up_iter;

  for (uint iiter = 0; iiter < (disable_warm_up_iter ? niters : niters+1); iiter++) {

    const struct grid_t grid = init_grid(nx,ny,nz,tsx,tsy);

    printf("grid = %lld %lld %lld\n", grid.nx, grid.ny, grid.nz);

    const llint sx = nx/2, sy = ny/2, sz = nz/2;

    float *u = allocateHostGrid (grid);
    float *v = allocateHostGrid (grid);
    float *phi = allocateHostGrid (grid);
    float *eta = allocateHostGrid (grid);
    float *vp = allocateHostGrid (grid);

    // Wave field initialization
    memset (u, 0, gridSize (grid));
    memset (v, 0, gridSize (grid));

    float *source = (float*) malloc(sizeof(float)*nsteps);

    float coefx[5], coefy[5], coefz[5];
    init_coef(grid.dx, coefx);
    init_coef(grid.dy, coefy);
    init_coef(grid.dz, coefz);

    const float dt_sch = compute_dt_sch(coefx, coefy, coefz);
    // Init vp and phi
    const float vp_all = POW2(2000.f*dt_sch);
    for (llint i = 0; i < nx; ++i) {
      for (llint j = 0; j < ny; ++j) {
        for (llint k = 0; k < nz; ++k) {
          phi[IDX3_grid(i,j,k,grid)] = 0.f;
          vp[IDX3_grid(i,j,k,grid)] = vp_all;
        }
      }
    }
    (void) gaussian_source(nsteps,dt_sch,source);
    // Init PML
    init_eta(grid, dt_sch, eta);

    const float hdx_2 = 1.f / (4.f * POW2(grid.dx));
    const float hdy_2 = 1.f / (4.f * POW2(grid.dy));
    const float hdz_2 = 1.f / (4.f * POW2(grid.dz));

    target_init(grid,nsteps,u,v,phi,eta,coefx,coefy,coefz,vp,source);

    // Time loop
    struct timespec start_m, end_m;
    clock_gettime(CLOCK_REALTIME, &start_m);

    double kernel_time;

    target(nsteps, &kernel_time,
           grid,
           sx, sy, sz,
           hdx_2, hdy_2, hdz_2,
           coefx, coefy, coefz,
           u, v, vp,
           phi, eta, source);

    if (warm_up_iter) {
      kernel_time = 0;
    }

    clock_gettime(CLOCK_REALTIME, &end_m);
    if (!warm_up_iter) {
      total_modeling_time += (end_m.tv_sec  - start_m.tv_sec) +
                             (double)(end_m.tv_nsec - start_m.tv_nsec) / 1.0e9;
      total_kernel_time += kernel_time;
    }

    float min_u, max_u;
    find_min_max_u(grid, u, &min_u, &max_u);

    printf("Checksum: min_u,  max_u = %f, %f\n", min_u, max_u);

    if( finalio ) write_io(grid, u, nsteps);

    target_finalize(grid,nsteps,u,v,phi,eta,coefx,coefy,coefz,vp,source);
    freeHostGrid(u, grid);
    freeHostGrid(v, grid);
    freeHostGrid(phi, grid);
    freeHostGrid(eta, grid);
    freeHostGrid(vp, grid);
    free(source);

    warm_up_iter = false;
  }

  printf("Average kernel time per iteration: %g s\n", total_kernel_time / niters);
  printf("Average modeling time per iteration: %g s\n", total_modeling_time / niters);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/10: minimig.cu
// RELATIVE PATH: minimod-cuda/minimig.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <float.h>
#include <math.h>
#include <time.h>
#include <cuda.h>
#include "constants.h"
#include "grid.h"

#define R 4
#define NDIM 8

__global__ void target_inner_3d_kernel(
    llint nx, llint ny, llint nz, int ldimx, int ldimy, int ldimz,
    llint x3, llint x4, llint y3, llint y4, llint z3, llint z4,
    llint lx, llint ly, llint lz,
    float hdx_2, float hdy_2, float hdz_2,
    float coef0,
    float coefx_1, float coefx_2, float coefx_3, float coefx_4,
    float coefy_1, float coefy_2, float coefy_3, float coefy_4,
    float coefz_1, float coefz_2, float coefz_3, float coefz_4,
    const float *__restrict__ u, float *__restrict__ v, const float *__restrict__ vp,
    const float *__restrict__ phi, const float *__restrict__ eta)
{
  __shared__ float s_u[NDIM+2*R][NDIM+2*R][NDIM+2*R];

  const llint i0 = x3 + blockIdx.z * blockDim.z;
  const llint j0 = y3 + blockIdx.y * blockDim.y;
  const llint k0 = z3 + blockIdx.x * blockDim.x;
  
  const int ti = threadIdx.z;
  const int tj = threadIdx.y;
  const int tk = threadIdx.x;

  const llint i = i0 + ti;
  const llint j = j0 + tj;
  const llint k = k0 + tk;

  s_u[ti][tj][tk] = 0.f;

  if (ti < 2*R && tj < 2*R && tk< 2*R)
    s_u[NDIM+ti][NDIM+tj][NDIM+tk] = 0.f;

  __syncthreads();

  const llint sui = ti + R;
  const llint suj = tj + R;
  const llint suk = tk + R;

  const int z_side = ti / R;
  s_u[ti+z_side*NDIM][suj][suk] = u[IDX3(i+(z_side*2-1)*R,j,k)];
  const int y_side = tj / R;
  s_u[sui][tj+y_side*NDIM][suk] = u[IDX3(i,j+(y_side*2-1)*R,k)];
  s_u[sui][suj][tk] = u[IDX3(i,j,k-R)];
  s_u[sui][suj][tk+NDIM] = u[IDX3(i,j,k+R)];

  __syncthreads();

  if (i > x4-1 || j > y4-1 || k > z4-1) { return; }

  float lap = coef0 * s_u[sui][suj][suk] + 
            coefx_1 * (s_u[sui+1][suj][suk] + s_u[sui-1][suj][suk]) +
            coefy_1 * (s_u[sui][suj+1][suk] + s_u[sui][suj-1][suk]) +
            coefz_1 * (s_u[sui][suj][suk+1] + s_u[sui][suj][suk-1]) +
            coefx_2 * (s_u[sui+2][suj][suk] + s_u[sui-2][suj][suk]) +
            coefy_2 * (s_u[sui][suj+2][suk] + s_u[sui][suj-2][suk]) +
            coefz_2 * (s_u[sui][suj][suk+2] + s_u[sui][suj][suk-2]) +
            coefx_3 * (s_u[sui+3][suj][suk] + s_u[sui-3][suj][suk]) +
            coefy_3 * (s_u[sui][suj+3][suk] + s_u[sui][suj-3][suk]) +
            coefz_3 * (s_u[sui][suj][suk+3] + s_u[sui][suj][suk-3]) +
            coefx_4 * (s_u[sui+4][suj][suk] + s_u[sui-4][suj][suk]) +
            coefy_4 * (s_u[sui][suj+4][suk] + s_u[sui][suj-4][suk]) +
            coefz_4 * (s_u[sui][suj][suk+4] + s_u[sui][suj][suk-4]);
  v[IDX3(i,j,k)] = 2.f * s_u[sui][suj][suk] + vp[IDX3(i,j,k)] * lap - v[IDX3(i,j,k)];
}

__global__ void target_pml_3d_kernel(
    llint nx, llint ny, llint nz, int ldimx, int ldimy, int ldimz,
    llint x3, llint x4, llint y3, llint y4, llint z3, llint z4,
    llint lx, llint ly, llint lz,
    float hdx_2, float hdy_2, float hdz_2,
    float coef0,
    float coefx_1, float coefx_2, float coefx_3, float coefx_4,
    float coefy_1, float coefy_2, float coefy_3, float coefy_4,
    float coefz_1, float coefz_2, float coefz_3, float coefz_4,
    const float *__restrict__ u, float *__restrict__ v, const float *__restrict__ vp,
    float *__restrict__ phi, const float *__restrict__ eta)
{
  __shared__ float s_u[NDIM+2*R][NDIM+2*R][NDIM+2*R];

  const llint i0 = x3 + blockIdx.z * blockDim.z;
  const llint j0 = y3 + blockIdx.y * blockDim.y;
  const llint k0 = z3 + blockIdx.x * blockDim.x;

  const int ti = threadIdx.z;
  const int tj = threadIdx.y;
  const int tk = threadIdx.x;

  const llint i = i0 + ti;
  const llint j = j0 + tj;
  const llint k = k0 + tk;

  s_u[ti][tj][tk] = 0.f;

  if (ti < 2*R && tj < 2*R && tk< 2*R)
    s_u[NDIM+ti][NDIM+tj][NDIM+tk] = 0.f;

  __syncthreads();

  const llint sui = ti + R;
  const llint suj = tj + R;
  const llint suk = tk + R;

  const int z_side = ti / R;
  s_u[ti+z_side*NDIM][suj][suk] = u[IDX3(i+(z_side*2-1)*R,j,k)];
  const int y_side = tj / R;
  s_u[sui][tj+y_side*NDIM][suk] = u[IDX3(i,j+(y_side*2-1)*R,k)];
  s_u[sui][suj][tk] = u[IDX3(i,j,k-R)];
  s_u[sui][suj][tk+NDIM] = u[IDX3(i,j,k+R)];

  __syncthreads();

  if (i > x4-1 || j > y4-1 || k > z4-1) { return; }

  float lap = coef0 * s_u[sui][suj][suk] + 
            coefx_1 * (s_u[sui+1][suj][suk] + s_u[sui-1][suj][suk]) +
            coefy_1 * (s_u[sui][suj+1][suk] + s_u[sui][suj-1][suk]) +
            coefz_1 * (s_u[sui][suj][suk+1] + s_u[sui][suj][suk-1]) +
            coefx_2 * (s_u[sui+2][suj][suk] + s_u[sui-2][suj][suk]) +
            coefy_2 * (s_u[sui][suj+2][suk] + s_u[sui][suj-2][suk]) +
            coefz_2 * (s_u[sui][suj][suk+2] + s_u[sui][suj][suk-2]) +
            coefx_3 * (s_u[sui+3][suj][suk] + s_u[sui-3][suj][suk]) +
            coefy_3 * (s_u[sui][suj+3][suk] + s_u[sui][suj-3][suk]) +
            coefz_3 * (s_u[sui][suj][suk+3] + s_u[sui][suj][suk-3]) +
            coefx_4 * (s_u[sui+4][suj][suk] + s_u[sui-4][suj][suk]) +
            coefy_4 * (s_u[sui][suj+4][suk] + s_u[sui][suj-4][suk]) +
            coefz_4 * (s_u[sui][suj][suk+4] + s_u[sui][suj][suk-4]);

  const float s_eta_c = eta[IDX3(i,j,k)];

  v[IDX3(i,j,k)] = ((2.f*s_eta_c + 2.f - s_eta_c*s_eta_c)*s_u[sui][suj][suk] + 
      	    (vp[IDX3(i,j,k)] * (lap + phi[IDX3(i,j,k)]) - v[IDX3(i,j,k)])) / 
          (2.f*s_eta_c+1.f);

  phi[IDX3(i,j,k)] = 
   (phi[IDX3(i,j,k)] - 
   ((eta[IDX3(i+1,j,k)]-eta[IDX3(i-1,j,k)]) * 
   (s_u[sui+1][suj][suk]-s_u[sui-1][suj][suk]) * hdx_2 + 
   (eta[IDX3(i,j+1,k)]-eta[IDX3(i,j-1,k)]) *
   (s_u[sui][suj+1][suk]-s_u[sui][suj-1][suk]) * hdy_2 +
   (eta[IDX3(i,j,k+1)]-eta[IDX3(i,j,k-1)]) *
   (s_u[sui][suj][suk+1]-s_u[sui][suj][suk-1]) * hdz_2)) / (1.f + s_eta_c);
}

__global__ void kernel_add_source_kernel(float *g_u, llint idx, float source) {
    g_u[idx] += source;
}

void target(uint nsteps, double *time_kernel,
            const struct grid_t grid,
            llint sx, llint sy, llint sz,
            float hdx_2, float hdy_2, float hdz_2,
            const float *__restrict__ coefx,
            const float *__restrict__ coefy,
            const float *__restrict__ coefz,
                  float *__restrict__ u,
            const float *__restrict__ v,
            const float *__restrict__ vp,
            const float *__restrict__ phi,
            const float *__restrict__ eta,
            const float *__restrict__ source) 
{
  struct timespec start, end;

  float *d_u = allocateDeviceGrid(grid);
  float *d_v = allocateDeviceGrid(grid);
  float *d_phi = allocateDeviceGrid(grid);
  float *d_eta = allocateDeviceGrid(grid);
  float *d_vp = allocateDeviceGrid(grid);

  cudaMemset (d_u, 0, gridSize(grid));
  cudaMemset (d_v, 0, gridSize(grid));
  cudaMemcpy(d_vp, vp, gridSize(grid), cudaMemcpyHostToDevice);
  cudaMemcpy(d_phi, phi, gridSize(grid), cudaMemcpyHostToDevice);
  cudaMemcpy(d_eta, eta, gridSize(grid), cudaMemcpyHostToDevice);

  const llint xmin = 0; const llint xmax = grid.nx;
  const llint ymin = 0; const llint ymax = grid.ny;

  dim3 threadsPerBlock(NDIM, NDIM, NDIM);

  #ifdef DEBUG
  const uint npo = 100;
  #endif

  cudaDeviceSynchronize();
  clock_gettime(CLOCK_REALTIME, &start);

  for (uint istep = 1; istep <= nsteps; ++istep) {

      dim3 n_block_front(
          (grid.z2-grid.z1+NDIM-1) / NDIM,
          (grid.ny+NDIM-1) / NDIM,
          (grid.nx+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_front, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          xmin,xmax,ymin,ymax,grid.z1,grid.z2,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_top(
          (grid.z4-grid.z3+NDIM-1) / NDIM,
          (grid.y2-grid.y1+NDIM-1) / NDIM,
          (grid.nx+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_top, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          xmin,xmax,grid.y1,grid.y2,grid.z3,grid.z4,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_left(
          (grid.z4-grid.z3+NDIM-1) / NDIM,
          (grid.y4-grid.y3+NDIM-1) / NDIM,
          (grid.x2-grid.x1+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_left, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          grid.x1,grid.x2,grid.y3,grid.y4,grid.z3,grid.z4,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_center(
          (grid.z4-grid.z3+NDIM-1) / NDIM,
          (grid.y4-grid.y3+NDIM-1) / NDIM,
          (grid.x4-grid.x3+NDIM-1) / NDIM);
      target_inner_3d_kernel<<<n_block_center, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          grid.x3,grid.x4,grid.y3,grid.y4,grid.z3,grid.z4,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_right(
          (grid.z4-grid.z3+NDIM-1) / NDIM,
          (grid.y4-grid.y3+NDIM-1) / NDIM,
          (grid.x6-grid.x5+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_right, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          grid.x5,grid.x6,grid.y3,grid.y4,grid.z3,grid.z4,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_bottom(
          (grid.z4-grid.z3+NDIM-1) / NDIM,
          (grid.y6-grid.y5+NDIM-1) / NDIM,
          (grid.nx+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_bottom, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          xmin,xmax,grid.y5,grid.y6,grid.z3,grid.z4,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      dim3 n_block_back(
          (grid.z6-grid.z5+NDIM-1) / NDIM,
          (grid.ny+NDIM-1) / NDIM,
          (grid.nx+NDIM-1) / NDIM);
      target_pml_3d_kernel<<<n_block_back, threadsPerBlock>>>(
          grid.nx,grid.ny,grid.nz,
          grid.ldimx, grid.ldimy, grid.ldimz,
          xmin,xmax,ymin,ymax,grid.z5,grid.z6,
          grid.lx,grid.ly,grid.lz,
          hdx_2, hdy_2, hdz_2,
          coefx[0]+coefy[0]+coefz[0],
          coefx[1], coefx[2], coefx[3], coefx[4],
          coefy[1], coefy[2], coefy[3], coefy[4],
          coefz[1], coefz[2], coefz[3], coefz[4],
          d_u, d_v, d_vp,
          d_phi, d_eta);

      kernel_add_source_kernel<<<1, 1>>>(d_v, IDX3_grid(sx,sy,sz,grid), source[istep]);

      float *t = d_u;
      d_u = d_v;
      d_v = t;

      // Print out
      #ifdef DEBUG
      if (istep % npo == 0) printf("time step %u / %u\n", istep, nsteps);
      #endif
  }

  cudaDeviceSynchronize();
  clock_gettime(CLOCK_REALTIME, &end);
  *time_kernel = (end.tv_sec  - start.tv_sec) +
                 (double)(end.tv_nsec - start.tv_nsec) / 1.0e9;

  cudaMemcpy(u, d_u, gridSize(grid), cudaMemcpyDeviceToHost);

  freeDeviceGrid(d_u, grid);
  freeDeviceGrid(d_v, grid);
  freeDeviceGrid(d_vp, grid);
  freeDeviceGrid(d_phi, grid);
  freeDeviceGrid(d_eta, grid);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/10: pml.cu
// RELATIVE PATH: minimod-cuda/pml.cu
////////////////////////////////////////////////////////////////////////////////

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include "pml.h"
#include "constants.h"

/**
 * @param profile has dimension [i_min,i_max]
 */
void pml_profile_init(float *profile, llint i_min, llint i_max, llint n_first, llint n_last,
                      float scale)
{
    llint n = i_max-i_min+1;
    llint shift = i_min-1;

    llint first_beg = 1 + shift;
    llint first_end = n_first + shift;
    llint last_beg  = n - n_last+1 + shift;
    llint last_end  = n + shift;

    for (llint i = i_min; i <= i_max; ++i) {
        profile[i] = 0.f;
    }

    float tmp = scale / POW2(first_end-first_beg+1);
    for (llint i = 1; i <= first_end-first_beg+1; ++i) {
        profile[first_end-i+1] = POW2(i)*tmp;
    }

    for (llint i = 1; i <= last_end-last_beg+1; ++i) {
        profile[last_beg+i-1] = POW2(i)*tmp;
    }
}

void pml_profile_extend(llint ldimy, llint ldimz, llint lx, llint ly, int lz,
                        float *eta, const float *etax, const float *etay, const float *etaz,
                        llint xbeg, llint xend, llint ybeg, llint yend, llint zbeg, llint zend)
{
    const llint n_ghost = 1;
    for (llint ix = xbeg-n_ghost; ix <= xend+n_ghost; ++ix) {
        for (llint iy = ybeg-n_ghost; iy <= yend+n_ghost; ++iy) {
            for (llint iz = zbeg-n_ghost; iz <= zend+n_ghost; ++iz) {
                eta[IDX3(ix,iy,iz)] = etax[ix] + etay[iy] + etaz[iz];
            }
        }
    }
}

void pml_profile_extend_all(llint ldimy, llint ldimz, llint lx, llint ly, int lz,
                            float *eta, const float *etax, const float *etay, const float *etaz,
                            llint xmin, llint xmax, llint ymin, llint ymax,
                            llint x1, llint x2, llint x5, llint x6,
                            llint y1, llint y2, llint y3, llint y4, llint y5, llint y6,
                            llint z1, llint z2, llint z3, llint z4, llint z5, llint z6)
{
    // Top.
    if (z1 != -1)
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,xmin,xmax,ymin,ymax,z1,z2);
    // Bottom.
    if (z5 != -5)
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,xmin,xmax,ymin,ymax,z5,z6);
    // Front.
    if ((y1!=-1) && (z3!=-3))
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,xmin,xmax,y1,y2,z3,z4);
    // Back.
    if ((y6!=-6) && (z3!=-3))
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,xmin,xmax,y5,y6,z3,z4);
    // Left.
    if ((x1!=-1) && (y3!=-3) && (z3!=-3))
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,x1,x2,y3,y4,z3,z4);
    // Right.
    if ((x6!=-6) && (y3!=-3) && (z3!=-3))
    pml_profile_extend(ldimy,ldimz,lx,ly,lz,eta,etax,etay,etaz,x5,x6,y3,y4,z3,z4);
}

void init_eta(struct grid_t grid, float dt_sch, float *eta)
{
    for (llint i = -1; i < grid.nx+1; ++i) {
        for (llint j = -1; j < grid.ny+1; ++j) {
            for (llint k = -1; k < grid.nz+1; ++k) {
                eta[IDX3_grid(i,j,k,grid)] = 0.f;
            }
        }
    }

    /* etax */
    float param = dt_sch * 3.f * vmax * logf(1000.f)/(2.f*grid.ndampx*grid.dx);
    float *etax = (float*) malloc(sizeof(float)*(grid.nx+2));
    pml_profile_init(etax, 0, grid.nx+1, grid.ndampx, grid.ndampx, param);

    /* etay */
    param = dt_sch*3.f*vmax*logf(1000.f)/(2.f*grid.ndampy*grid.dy);
    float *etay = (float*) malloc(sizeof(float)*(grid.ny+2));
    pml_profile_init(etay, 0, grid.ny+1, grid.ndampy, grid.ndampy, param);

    /* etaz */
    param = dt_sch*3.f*vmax*logf(1000.f)/(2.f*grid.ndampz*grid.dz);
    float *etaz = (float*) malloc(sizeof(float)*(grid.nz+2));
    pml_profile_init(etaz, 0, grid.nz+1, grid.ndampz, grid.ndampz, param);

    (void)pml_profile_extend_all(grid.ldimy, grid.ldimz, grid.lx, grid.ly, grid.lz,
                eta, etax, etay, etaz,
                1, grid.nx, 1, grid.ny,
                grid.x1+1, grid.x2, grid.x5+1, grid.x6,
                grid.y1+1, grid.y2, grid.y3+1, grid.y4, grid.y5+1, grid.y6,
                grid.z1+1, grid.z2, grid.z3+1, grid.z4, grid.z5+1, grid.z6);

    free(etax);
    free(etay);
    free(etaz);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/10: pml.h
// RELATIVE PATH: minimod-cuda/pml.h
////////////////////////////////////////////////////////////////////////////////

#ifndef PML_H
#define PML_H

#include "constants.h"
#include "grid.h"

void init_eta(struct grid_t grid, float dt_sch, float *eta);

#endif


