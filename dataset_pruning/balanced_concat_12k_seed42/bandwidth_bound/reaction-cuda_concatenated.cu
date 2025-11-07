================================================================================
PROGRAM: reaction-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: kernels.cu
// RELATIVE PATH: reaction-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

/**
 * @brief      Calculate Gray-Scott reaction rate
 */
__global__ void reaction_gray_scott(
    const float *__restrict__ fx,
    const float *__restrict__ fy,
    float *__restrict__ drx,
    float *__restrict__ dry,
    const unsigned int ncells,
    const float d_c1,
    const float d_c2)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for(int i = index; i < ncells; i += stride) {
    float r = fx[i] * fy[i] * fy[i];
    drx[i] = -r + d_c1 * (1.f - fx[i]);
    dry[i] = r - (d_c1 + d_c2) * fy[i];
  }
}

/**
 * @brief      Calculate second derivative in x direction with periodic boundary conditions
 */
__global__ void derivative_x2_pbc(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my,
    const unsigned int pencils)
{
  const int offset = 1;
  extern __shared__ float s_f[]; // 2-wide halo

  int i   = threadIdx.x;
  int j   = blockIdx.x * blockDim.y + threadIdx.y;
  int k   = blockIdx.y;
  int si  = i + offset;  // local i for shared memory access + halo offset
  int sj  = threadIdx.y; // local j for shared memory access

  int globalIdx = k * mx * my + j * mx + i;

  s_f[sj * (mx + 2 * offset) + si] = f[globalIdx];

  __syncthreads();

  // fill in periodic images in shared memory array
  if (i < offset) {
    s_f[sj * (mx + 2 * offset) + si - offset]  = s_f[sj * (mx + 2 * offset) + si + mx - offset];
    s_f[sj * (mx + 2 * offset) + si + mx] = s_f[sj * (mx + 2 * offset) + si];
  }

  __syncthreads();

  df[globalIdx] = s_f[sj * (mx + 2 * offset) + si + 1] - 2.f * s_f[sj * (mx + 2 * offset) + si] + s_f[sj * (mx + 2 * offset) + si - 1];
}

/**
 * @brief      Calculate second derivative in x direction with zero-flux boundary conditions
 */
__global__ void derivative_x2_zeroflux(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my)
{
  extern __shared__ float s_f[];

  int i   = threadIdx.x;
  int j   = blockIdx.x * blockDim.y + threadIdx.y;
  int k   = blockIdx.y;
  int sj  = threadIdx.y; // local j for shared memory access

  int globalIdx = k * mx * my + j * mx + i;

  s_f[sj * mx + i] = f[globalIdx];

  __syncthreads();

  if(i == 0) {
    df[globalIdx] = s_f[sj * mx + i + 1] - s_f[sj * mx + i];
  } else if(i == (mx - 1)) {
    df[globalIdx] = s_f[sj * mx + i - 1] - s_f[sj * mx + i];
  } else {
    df[globalIdx] = s_f[sj * mx + i + 1] - 2.f * s_f[sj * mx + i] + s_f[sj * mx + i - 1];
  }
}

/**
 * @brief      Calculate second derivative in y direction with periodic boundary conditions
 */
__global__ void derivative_y2_pbc(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my,
    const unsigned int pencils)
{
  const int offset = 1;
  extern __shared__ float s_f[]; // 2-wide halo

  int i  = blockIdx.x * blockDim.x + threadIdx.x;
  int j  = threadIdx.y;
  int k  = blockIdx.y;
  int si = threadIdx.x;
  int sj = j + offset;

  int globalIdx = k * mx * my + j * mx + i;

  s_f[sj * pencils + si] = f[globalIdx];

  __syncthreads();

  // fill in periodic images in shared memory array
  if (j < offset) {
    s_f[(sj - offset) * pencils + si]  = s_f[(sj + my - offset) * pencils + si];
    s_f[(sj + my) * pencils + si] = s_f[sj * pencils + si];
  }

  __syncthreads();

  df[globalIdx] = s_f[(sj+1) * pencils + si] - 2.f * s_f[sj * pencils + si] + s_f[(sj-1) * pencils + si];
}

/**
 * @brief      Calculate second derivative in y direction with zero-flux  boundary conditions
 */
__global__ void derivative_y2_zeroflux(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my,
    const unsigned int pencils)
{
  extern __shared__ float s_f[];

  int i  = blockIdx.x * blockDim.x + threadIdx.x;
  int j  = threadIdx.y;
  int k  = blockIdx.y;
  int si = threadIdx.x;

  int globalIdx = k * mx * my + j * mx + i;

  s_f[j * pencils + si] = f[globalIdx];

  __syncthreads();

  if(j == 0) {
    df[globalIdx] = s_f[(j+1) * pencils + si] - s_f[j * pencils + si];
  } else if(j == (my - 1)) {
    df[globalIdx] = s_f[(j-1) * pencils + si] - s_f[j * pencils + si];
  } else {
    df[globalIdx] = s_f[(j+1) * pencils + si] - 2.f * s_f[j * pencils + si] + s_f[(j-1) * pencils + si];
  }
}

/**
 * @brief      Calculate second derivative in z direction with periodic boundary conditions
 */
__global__ void derivative_z2_pbc(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my,
    const unsigned int mz,
    const unsigned int pencils)
{
  const int offset = 1;
  extern __shared__ float s_f[]; // 2-wide halo

  int i  = blockIdx.x * blockDim.x + threadIdx.x;
  int j  = blockIdx.y;
  int k  = threadIdx.y;
  int si = threadIdx.x;
  int sk = k + offset; // halo offset

  int globalIdx = k * mx * my + j * mx + i;

  s_f[sk * pencils + si] = f[globalIdx];

  __syncthreads();

  // fill in periodic images in shared memory array
  if (k < offset) {
    s_f[(sk - offset) * pencils + si]  = s_f[(sk + mz - offset) * pencils + si];
    s_f[(sk + mz) * pencils + si] = s_f[sk * pencils + si];
  }

  __syncthreads();

  df[globalIdx] = s_f[(sk+1) * pencils + si] - 2.f * s_f[sk * pencils + si] + s_f[(sk-1) * pencils + si];
}

/**
 * @brief      Calculate second derivative in z direction with zero-flux boundary conditions
 */
__global__ void derivative_z2_zeroflux(
    const float *__restrict__ f,
    float *__restrict__ df,
    const unsigned int mx,
    const unsigned int my,
    const unsigned int mz,
    const unsigned int pencils)
{
  extern __shared__ float s_f[]; // 2-wide halo

  int i  = blockIdx.x * blockDim.x + threadIdx.x;
  int j  = blockIdx.y;
  int k  = threadIdx.y;
  int si = threadIdx.x;

  int globalIdx = k * mx * my + j * mx + i;

  s_f[k * pencils + si] = f[globalIdx];

  __syncthreads();

  if(k == 0) {
    df[globalIdx] = s_f[(k+1) * pencils + si] - s_f[k * pencils + si];
  } else if(k == (mz - 1)) {
    df[globalIdx] = s_f[(k-1) * pencils + si] - s_f[k * pencils + si];
  } else {
    df[globalIdx] = s_f[(k+1) * pencils + si] - 2.f * s_f[k * pencils + si] + s_f[(k-1) * pencils + si];
  }
}

/**
 * @brief      Construct the Laplacian for a component 
 */
__global__ void construct_laplacian(
    float *__restrict__ df,
    const float *__restrict__ dfx,
    const float *__restrict__ dfy,
    const float *__restrict__ dfz,
    const unsigned int ncells,
    const float d_diffcon)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for(int i = index; i < ncells; i += stride) {
    df[i] = d_diffcon * (dfx[i] + dfy[i] + dfz[i]);
  }
}

/**
 * @brief      Perform time-step integration
 *
 * @param      x     pointer to concentration of A
 * @param      y     pointer to concentration of B
 * @param[in]  ddx   diffusion of component A
 * @param[in]  ddy   diffusion of component B
 * @param[in]  drx   reaction of component A
 * @param[in]  dry   reaction of component B
 */
__global__ void update(
    float *__restrict__ x,
    float *__restrict__ y,
    const float *__restrict__ ddx,
    const float *__restrict__ ddy,
    const float *__restrict__ drx,
    const float *__restrict__ dry,
    const unsigned int ncells,
    const float d_dt)
{
  int index = blockIdx.x * blockDim.x + threadIdx.x;
  int stride = blockDim.x * gridDim.x;

  for(int i = index; i < ncells; i += stride) {
    x[i] += (ddx[i] + drx[i]) * d_dt;
    y[i] += (ddy[i] + dry[i]) * d_dt;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: reaction-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <random>
#include <new>
#include <cuda.h>
#include "util.h"
#include "kernels.cu"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <timesteps>\n", argv[0]);
    return 1;
  }
  unsigned int timesteps = atoi(argv[1]);

  unsigned int mx = 128;
  unsigned int my = 128;
  unsigned int mz = 128;
  unsigned int ncells = mx * my * mz;
  unsigned int pencils = 2;
  bool zeroflux = true;

  // reaction settings of kinetic system
  float Da = 0.16;            // diffusion constant of A
  float Db = 0.08;            // diffusion constant of B
  float dt = 0.25;            // temporal discretization
  float dx = 0.5;             // spatial discretization

  // generalized kinetic parameters
  float c1 = 0.0392;
  float c2 = 0.0649;

  printf("Starting time-integration\n");
  // build initial concentrations
  printf("Constructing initial concentrations...\n");
  // concentration of components A and B
  float* a = new float[ncells];
  float* b = new float[ncells];

  build_input_central_cube(ncells, mx, my, mz, a, b, 1.0f, 0.0f, 0.5f, 0.25f, 0.05f);

  // device variables
  float *d_a, *d_b, *d_dx2, *d_dy2, *d_dz2, *d_ra, *d_rb, *d_da, *d_db;

  const int bytes = ncells * sizeof(float);
  cudaMalloc((void**)&d_a, bytes);
  cudaMalloc((void**)&d_b, bytes);
  cudaMalloc((void**)&d_dx2, bytes);
  cudaMalloc((void**)&d_dy2, bytes);
  cudaMalloc((void**)&d_dz2, bytes);
  cudaMalloc((void**)&d_ra, bytes);
  cudaMalloc((void**)&d_rb, bytes);
  cudaMalloc((void**)&d_da, bytes);
  cudaMalloc((void**)&d_db, bytes);

  // copy data to device
  cudaMemcpy(d_a, a, bytes, cudaMemcpyHostToDevice);
  cudaMemcpy(d_b, b, bytes, cudaMemcpyHostToDevice);
  cudaMemset(d_dx2, 0, bytes);
  cudaMemset(d_dy2, 0, bytes);
  cudaMemset(d_dz2, 0, bytes);
  cudaMemset(d_ra, 0, bytes);
  cudaMemset(d_rb, 0, bytes);
  cudaMemset(d_da, 0, bytes);
  cudaMemset(d_db, 0, bytes);

  // set constants
  float diffcon_a = Da / (dx * dx);
  float diffcon_b = Db / (dx * dx);

  dim3 gridx(my / pencils, mz, 1);
  dim3 blockx(mx, pencils, 1);
  dim3 gridy(mx / pencils, mz, 1);
  dim3 blocky(pencils, my, 1);
  dim3 gridz(mx / pencils, my, 1);
  dim3 blockz(pencils, mz, 1);
  unsigned int block = mx;
  unsigned int grid = (ncells + mx - 1) / mx;

  unsigned shared_mem_size = 0;
  if(zeroflux) {
    shared_mem_size = pencils * mx * sizeof(float);
  } else {
    shared_mem_size = pencils * (mx + 2) * sizeof(float);
  }

  // keep track of time
  cudaDeviceSynchronize();
  auto start = std::chrono::system_clock::now();

  for(unsigned int t=0; t<timesteps; t++) {

    // calculate laplacian for A
    if(zeroflux) {
      // x2 derivative
      derivative_x2_zeroflux<<<gridx,blockx,shared_mem_size>>>(d_a, d_dx2, mx, my);

      // y2 derivative
      derivative_y2_zeroflux<<<gridy,blocky,shared_mem_size>>>(d_a, d_dy2, mx, my, pencils);

      // z2 derivative
      derivative_z2_zeroflux<<<gridz,blockz,shared_mem_size>>>(d_a, d_dz2, mx, my, mz, pencils);
    } else {
      // x2 derivative
      derivative_x2_pbc<<<gridx,blockx,shared_mem_size>>>(d_a, d_dx2, mx, my, pencils);

      // y2 derivative
      derivative_y2_pbc<<<gridy,blocky,shared_mem_size>>>(d_a, d_dy2, mx, my, pencils);

      // z2 derivative
      derivative_z2_pbc<<<gridz,blockz,shared_mem_size>>>(d_a, d_dz2, mx, my, mz, pencils);
    }

    // sum all three derivative components
    construct_laplacian<<<grid,block>>>(d_da, d_dx2, d_dy2, d_dz2, ncells, diffcon_a);

    // calculate laplacian for B
    if(zeroflux) {
      // x2 derivative
      derivative_x2_zeroflux<<<gridx,blockx,shared_mem_size>>>(d_b, d_dx2, mx, my);

      // y2 derivative
      derivative_y2_zeroflux<<<gridy,blocky,shared_mem_size>>>(d_b, d_dy2, mx, my, pencils);

      // z2 derivative
      derivative_z2_zeroflux<<<gridz,blockz,shared_mem_size>>>(d_b, d_dz2, mx, my, mz, pencils);
    } else {
      // x2 derivative
      derivative_x2_pbc<<<gridx,blockx,shared_mem_size>>>(d_b, d_dx2, mx, my, pencils);

      // y2 derivative
      derivative_y2_pbc<<<gridy,blocky,shared_mem_size>>>(d_b, d_dy2, mx, my, pencils);

      // z2 derivative
      derivative_z2_pbc<<<gridz,blockz,shared_mem_size>>>(d_b, d_dz2, mx, my, mz, pencils);
    }

    // sum all three derivative components
    construct_laplacian<<<grid,block>>>(d_db, d_dx2, d_dy2, d_dz2, ncells, diffcon_b);

    // calculate reaction
    reaction_gray_scott<<<grid,block>>>(d_a, d_b, d_ra, d_rb, ncells, c1, c2);

    // update
    update<<<grid,block>>>(d_a, d_b, d_da, d_db, d_ra, d_rb, ncells, dt);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::system_clock::now();
  std::chrono::duration<double> elapsed_seconds = end-start;
  printf("timesteps: %d\n", timesteps);
  printf("Total kernel execution time:     %12.3f s\n\n", elapsed_seconds.count());

  // copy results back
  cudaMemcpy(a, d_a, bytes, cudaMemcpyDeviceToHost);
  cudaMemcpy(b, d_b, bytes, cudaMemcpyDeviceToHost);

  // output lowest and highest values
  stats(a, b, ncells);

  cudaFree(d_a);
  cudaFree(d_b);
  cudaFree(d_ra);
  cudaFree(d_rb);
  cudaFree(d_da);
  cudaFree(d_db);
  cudaFree(d_dx2);
  cudaFree(d_dy2);
  cudaFree(d_dz2);

  delete [] a;
  delete [] b;
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: util.h
// RELATIVE PATH: reaction-cuda/util.h
////////////////////////////////////////////////////////////////////////////////

static float uniform_dist() {
  static std::mt19937 rng(123);
  static std::uniform_real_distribution<> nd(0.0, 1.0);
  return nd(rng);
}

/**
 * @brief      Build random input
 *
 * @param      a      Concentration of a
 * @param      b      Concentration of b
 * @param[in]  a0     initial value a
 * @param[in]  b0     initial value b
 * @param[in]  ca     central concentration for a
 * @param[in]  cb     central concentration for b
 * @param[in]  delta  perturbation strength
 */
void build_input_central_cube(
    unsigned int ncells, unsigned int mx, unsigned int my, unsigned int mz, 
    float* a, float* b, float a0, float b0, float ca, float cb, float delta) 
{
  // initialize with random data
  for(unsigned int i=0; i < ncells; i++) {
    a[i] = a0 + uniform_dist() * delta;
    b[i] = b0 + uniform_dist() * delta;
  }

  const unsigned int cbsz = 5;
  for(unsigned int z=mz/2-cbsz; z<mz/2+cbsz; z++) {
    for(unsigned int y=my/2-cbsz; y<my/2+cbsz; y++) {
      for(unsigned int x=mx/2-cbsz; x<mx/2+cbsz; x++) {
        a[z * mx * my + y * mx + x] = ca  + uniform_dist() * delta;
        b[z * mx * my + y * mx + x] = cb  + uniform_dist() * delta;
      }
    }
  }
}

// output lowest and highest values
void stats(const float *a, const float *b, unsigned int ncells) {
  float minValueA = 100.0;
  float minValueB = 100.0;
  float maxValueA = 0.0;
  float maxValueB = 0.0;
  for(unsigned int i=0; i<ncells; i++) {
    minValueA = std::min(minValueA, a[i]);
    minValueB = std::min(minValueB, b[i]);
  }

  for(unsigned int i=0; i<ncells; i++) {
    maxValueA = std::max(maxValueA, a[i]);
    maxValueB = std::max(maxValueB, b[i]);
  }
  printf("  Components A | B \n");
  printf("  Min = %12.6f | %12.6f\n", minValueA, minValueB);
  printf("  Max = %12.6f | %12.6f\n", maxValueA, maxValueB);
}


