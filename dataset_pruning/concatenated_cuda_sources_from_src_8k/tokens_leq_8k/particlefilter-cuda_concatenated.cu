================================================================================
PROGRAM: particlefilter-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: kernel_find_index.h
// RELATIVE PATH: particlefilter-cuda/kernel_find_index.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
kernel_find_index (
    const float*__restrict__ arrayX,
    const float*__restrict__ arrayY,
    const float*__restrict__ CDF,
    const float*__restrict__ u,
          float*__restrict__ xj,
          float*__restrict__ yj,
    const int Nparticles)
{
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if(i < Nparticles){
    int index = -1;
    int x;

    for(x = 0; x < Nparticles; x++){
      if(CDF[x] >= u[i]){
        index = x;
        break;
      }
    }
    if(index == -1){
      index = Nparticles-1;
    }

    xj[i] = arrayX[index];
    yj[i] = arrayY[index];
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: kernel_likelihood.h
// RELATIVE PATH: particlefilter-cuda/kernel_likelihood.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
kernel_likelihood (
    float*__restrict__ arrayX, 
    float*__restrict__ arrayY, 
    const float*__restrict__ xj,
    const float*__restrict__ yj,
    int*__restrict__ ind,
    const int*__restrict__ objxy,
    float*__restrict__ likelihood,
    const unsigned char*__restrict__ I,
    float*__restrict__ weights,
    int*__restrict__ seed,
    float*__restrict__ partial_sums,
    const int Nparticles,
    const int countOnes,
    const int IszY,
    const int Nfr,
    const int k,
    const int max_size)
{
  __shared__ float weights_local[BLOCK_SIZE];

  int block_id = blockIdx.x; 
  int thread_id = threadIdx.x;
  int i = block_id * blockDim.x + thread_id;
  int y;
  int indX, indY;
  float u, v;

  if(i < Nparticles){
    arrayX[i] = xj[i]; 
    arrayY[i] = yj[i]; 

    weights[i] = 1.0f / ((float) (Nparticles)); 
    seed[i] = (A*seed[i] + C) % M;
    u = fabsf(seed[i]/((float)M));
    seed[i] = (A*seed[i] + C) % M;
    v = fabsf(seed[i]/((float)M));
    arrayX[i] += 1.0f + 5.0f*(sqrtf(-2.0f*logf(u))*cosf(2.0f*PI*v));

    seed[i] = (A*seed[i] + C) % M;
    u = fabsf(seed[i]/((float)M));
    seed[i] = (A*seed[i] + C) % M;
    v = fabsf(seed[i]/((float)M));
    arrayY[i] += -2.0f + 2.0f*(sqrtf(-2.0f*logf(u))*cosf(2.0f*PI*v));
  }

  __syncthreads();


  if(i < Nparticles)
  {
    for(y = 0; y < countOnes; y++){

      int iX = arrayX[i];
      int iY = arrayY[i];
      int rnd_iX = (arrayX[i] - iX) < .5f ? iX : iX++;
      int rnd_iY = (arrayY[i] - iY) < .5f ? iY : iY++;
      indX = rnd_iX + objxy[y*2 + 1];
      indY = rnd_iY + objxy[y*2];

      ind[i*countOnes + y] = abs(indX*IszY*Nfr + indY*Nfr + k);
      if(ind[i*countOnes + y] >= max_size)
        ind[i*countOnes + y] = 0;
    }
    float likelihoodSum = 0.0f;
    for(int x = 0; x < countOnes; x++)
      likelihoodSum += ((I[ind[i*countOnes + x]] - 100) * (I[ind[i*countOnes + x]] - 100) -
          (I[ind[i*countOnes + x]] - 228) * (I[ind[i*countOnes + x]] - 228)) / 50.0f;
    likelihood[i] = likelihoodSum/countOnes-SCALE_FACTOR;

    weights[i] = weights[i] * expf(likelihood[i]); //Donnie Newell - added the missing exponential function call

  }

  weights_local[thread_id] = (i < Nparticles) ? weights[i] : 0.f;

  __syncthreads();

  for(unsigned int s=BLOCK_SIZE/2; s>0; s>>=1)
  {
    if(thread_id < s)
    {
      weights_local[thread_id] += weights_local[thread_id + s];
    }
    __syncthreads();
  }
  if(thread_id == 0)
  {
    partial_sums[block_id] = weights_local[0];
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: kernel_normalize_weights.h
// RELATIVE PATH: particlefilter-cuda/kernel_normalize_weights.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
kernel_normalize_weights (
    float* __restrict__ weights,
    const float* __restrict__ partial_sums,
    float* __restrict__ CDF,
    float* __restrict__ u,
    int* __restrict__ seed,
    const int Nparticles )
{
  __shared__ float u1;
  __shared__ float sumWeights;
  int local_id = threadIdx.x;
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  if(0 == local_id)
    sumWeights = partial_sums[0];
  __syncthreads();
  if(i < Nparticles) {
    weights[i] = weights[i]/sumWeights;
  }
  __syncthreads();
  if(i == 0) {
    CDF[0] = weights[0];
    for(int x = 1; x < Nparticles; x++){
      CDF[x] = weights[x] + CDF[x-1];
    }

    seed[i] = (A*seed[i] + C) % M;
    float p = fabsf(seed[i]/((float)M));
    seed[i] = (A*seed[i] + C) % M;
    float q = fabsf(seed[i]/((float)M));
    u[0] = (1.0f/((float)(Nparticles))) * 
      (sqrtf(-2.0f*log(p))*cosf(2.0f*PI*q));
    // do this to allow all threads in all blocks to use the same u1
  }
  __syncthreads();
  if(0 == local_id)
    u1 = u[0];

  __syncthreads();
  if(i < Nparticles)
  {
    u[i] = u1 + i/((float)(Nparticles));
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: kernel_sum.h
// RELATIVE PATH: particlefilter-cuda/kernel_sum.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
kernel_sum (float* partial_sums, const int Nparticles)
{
  int x;
  float sum = 0;
  int num_blocks = (Nparticles + BLOCK_SIZE - 1) / BLOCK_SIZE;
  for (x = 0; x < num_blocks; x++) {
    sum += partial_sums[x];
  }
  partial_sums[0] = sum;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: main.cu
// RELATIVE PATH: particlefilter-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <unistd.h>
#include <fcntl.h>
#include <float.h>
#include <time.h>
#include <sys/time.h>
#include <iostream>
#include <cuda.h>

#define BLOCK_X 16
#define BLOCK_Y 16
#define PI 3.1415926535897932f
#define A 1103515245
#define C 12345
#define M INT_MAX
#define SCALE_FACTOR 300.0f

#ifndef BLOCK_SIZE
#define BLOCK_SIZE 256
#endif

#include "kernel_find_index.h"
#include "kernel_likelihood.h"
#include "kernel_normalize_weights.h"
#include "kernel_sum.h"

#ifndef FLT_MAX
#define FLT_MAX 3.40282347e+38
#endif


/*****************************
 * Returns a long int representing the time
 *****************************/
long long get_time() {
  struct timeval tv;
  gettimeofday(&tv, NULL);
  return (tv.tv_sec * 1000000) +tv.tv_usec;
}

/* Returns the number of seconds elapsed between the two specified times */
float elapsed_time(long long start_time, long long end_time) {
  return (float) (end_time - start_time) / (1000 * 1000);
}

/**
 * Generates a uniformly distributed random number using the provided seed and GCC's settings for the Linear Congruential Generator (LCG)
 * @see http://en.wikipedia.org/wiki/Linear_congruential_generator
 * @note This function is thread-safe
 * @param seed The seed array
 * @param index The specific index of the seed to be advanced
 * @return a uniformly distributed number [0, 1)
 */
float randu(int * seed, int index) {
  int num = A * seed[index] + C;
  seed[index] = num % M;
  return fabs(seed[index] / ((float) M));
}

/**
 * Generates a normally distributed random number using the Box-Muller transformation
 * @note This function is thread-safe
 * @param seed The seed array
 * @param index The specific index of the seed to be advanced
 * @return a float representing random number generated using the Box-Muller algorithm
 * @see http://en.wikipedia.org/wiki/Normal_distribution, section computing value for normal random distribution
 */
float randn(int * seed, int index) {
  /*Box-Muller algorithm*/
  float u = randu(seed, index);
  float v = randu(seed, index);
  float cosine = cos(2 * PI * v);
  float rt = -2 * log(u);
  return sqrt(rt) * cosine;
}

/**
 * Takes in a float and returns an integer that approximates to that float
 * @return if the mantissa < .5 => return value < input value; else return value > input value
 */
float roundFloat(float value) {
  int newValue = (int) (value);
  if (value - newValue < .5)
    return newValue;
  else
    return newValue++;
}

/**
 * Set values of the 3D array to a newValue if that value is equal to the testValue
 * @param testValue The value to be replaced
 * @param newValue The value to replace testValue with
 * @param array3D The image vector
 * @param dimX The x dimension of the frame
 * @param dimY The y dimension of the frame
 * @param dimZ The number of frames
 */
void setIf(int testValue, int newValue, unsigned char * array3D, int * dimX, int * dimY, int * dimZ) {
  int x, y, z;
  for (x = 0; x < *dimX; x++) {
    for (y = 0; y < *dimY; y++) {
      for (z = 0; z < *dimZ; z++) {
        if (array3D[x * *dimY * *dimZ + y * *dimZ + z] == testValue)
          array3D[x * *dimY * *dimZ + y * *dimZ + z] = newValue;
      }
    }
  }
}

/**
 * Sets values of 3D matrix using randomly generated numbers from a normal distribution
 * @param array3D The video to be modified
 * @param dimX The x dimension of the frame
 * @param dimY The y dimension of the frame
 * @param dimZ The number of frames
 * @param seed The seed array
 */
void addNoise(unsigned char * array3D, int * dimX, int * dimY, int * dimZ, int * seed) {
  int x, y, z;
  for (x = 0; x < *dimX; x++) {
    for (y = 0; y < *dimY; y++) {
      for (z = 0; z < *dimZ; z++) {
        array3D[x * *dimY * *dimZ + y * *dimZ + z] = array3D[x * *dimY * *dimZ + y * *dimZ + z] + (unsigned char) (5 * randn(seed, 0));
      }
    }
  }
}

/**
 * Fills a radius x radius matrix representing the disk
 * @param disk The pointer to the disk to be made
 * @param radius  The radius of the disk to be made
 */
void strelDisk(int * disk, int radius) {
  int diameter = radius * 2 - 1;
  int x, y;
  for (x = 0; x < diameter; x++) {
    for (y = 0; y < diameter; y++) {
      float distance = sqrt(pow((float) (x - radius + 1), 2) + pow((float) (y - radius + 1), 2));
      if (distance < radius)
        disk[x * diameter + y] = 1;
      else
        disk[x * diameter + y] = 0;
    }
  }
}

/**
 * Dilates the provided video
 * @param matrix The video to be dilated
 * @param posX The x location of the pixel to be dilated
 * @param posY The y location of the pixel to be dilated
 * @param poxZ The z location of the pixel to be dilated
 * @param dimX The x dimension of the frame
 * @param dimY The y dimension of the frame
 * @param dimZ The number of frames
 * @param error The error radius
 */
void dilate_matrix(unsigned char * matrix, int posX, int posY, int posZ, int dimX, int dimY, int dimZ, int error) {
  int startX = posX - error;
  while (startX < 0)
    startX++;
  int startY = posY - error;
  while (startY < 0)
    startY++;
  int endX = posX + error;
  while (endX > dimX)
    endX--;
  int endY = posY + error;
  while (endY > dimY)
    endY--;
  int x, y;
  for (x = startX; x < endX; x++) {
    for (y = startY; y < endY; y++) {
      float distance = sqrt(pow((float) (x - posX), 2) + pow((float) (y - posY), 2));
      if (distance < error)
        matrix[x * dimY * dimZ + y * dimZ + posZ] = 1;
    }
  }
}

/**
 * Dilates the target matrix using the radius as a guide
 * @param matrix The reference matrix
 * @param dimX The x dimension of the video
 * @param dimY The y dimension of the video
 * @param dimZ The z dimension of the video
 * @param error The error radius to be dilated
 * @param newMatrix The target matrix
 */
void imdilate_disk(unsigned char * matrix, int dimX, int dimY, int dimZ, int error, unsigned char * newMatrix) {
  int x, y, z;
  for (z = 0; z < dimZ; z++) {
    for (x = 0; x < dimX; x++) {
      for (y = 0; y < dimY; y++) {
        if (matrix[x * dimY * dimZ + y * dimZ + z] == 1) {
          dilate_matrix(newMatrix, x, y, z, dimX, dimY, dimZ, error);
        }
      }
    }
  }
}

/**
 * Fills a 2D array describing the offsets of the disk object
 * @param se The disk object
 * @param numOnes The number of ones in the disk
 * @param neighbors The array that will contain the offsets
 * @param radius The radius used for dilation
 */
void getneighbors(int * se, int numOnes, int * neighbors, int radius) {
  int x, y;
  int neighY = 0;
  int center = radius - 1;
  int diameter = radius * 2 - 1;
  for (x = 0; x < diameter; x++) {
    for (y = 0; y < diameter; y++) {
      if (se[x * diameter + y]) {
        neighbors[neighY * 2] = (int) (y - center);
        neighbors[neighY * 2 + 1] = (int) (x - center);
        neighY++;
      }
    }
  }
}

/**
 * The synthetic video sequence we will work with here is composed of a
 * single moving object, circular in shape (fixed radius)
 * The motion here is a linear motion
 * the foreground intensity and the backgrounf intensity is known
 * the image is corrupted with zero mean Gaussian noise
 * @param I The video itsef
 * @param IszX The x dimension of the video
 * @param IszY The y dimension of the video
 * @param Nfr The number of frames of the video
 * @param seed The seed array used for number generation
 */
void videoSequence(unsigned char * I, int IszX, int IszY, int Nfr, int * seed) {
  int k;
  int max_size = IszX * IszY * Nfr;
  /*get object centers*/
  int x0 = (int) roundFloat(IszY / 2.0);
  int y0 = (int) roundFloat(IszX / 2.0);
  I[x0 * IszY * Nfr + y0 * Nfr + 0] = 1;

  /*move point*/
  int xk, yk, pos;
  for (k = 1; k < Nfr; k++) {
    xk = abs(x0 + (k - 1));
    yk = abs(y0 - 2 * (k - 1));
    pos = yk * IszY * Nfr + xk * Nfr + k;
    if (pos >= max_size)
      pos = 0;
    I[pos] = 1;
  }

  /*dilate matrix*/
  unsigned char * newMatrix = (unsigned char *) calloc(IszX * IszY * Nfr, sizeof(unsigned char));
  imdilate_disk(I, IszX, IszY, Nfr, 5, newMatrix);
  int x, y;
  for (x = 0; x < IszX; x++) {
    for (y = 0; y < IszY; y++) {
      for (k = 0; k < Nfr; k++) {
        I[x * IszY * Nfr + y * Nfr + k] = newMatrix[x * IszY * Nfr + y * Nfr + k];
      }
    }
  }
  free(newMatrix);

  /*define background, add noise*/
  setIf(0, 100, I, &IszX, &IszY, &Nfr);
  setIf(1, 228, I, &IszX, &IszY, &Nfr);
  /*add noise*/
  addNoise(I, &IszX, &IszY, &Nfr, seed);

}

/**
 * Finds the first element in the CDF that is greater than or equal to the provided value and returns that index
 * @note This function uses sequential search
 * @param CDF The CDF
 * @param lengthCDF The length of CDF
 * @param value The value to be found
 * @return The index of value in the CDF; if value is never found, returns the last index
 */
int findIndex(float * CDF, int lengthCDF, float value) {
  int index = -1;
  int x;
  for (x = 0; x < lengthCDF; x++) {
    if (CDF[x] >= value) {
      index = x;
      break;
    }
  }
  if (index == -1) {
    return lengthCDF - 1;
  }
  return index;
}

/**
 * The implementation of the particle filter using OpenMP for many frames
 * @see http://openmp.org/wp/
 * @note This function is designed to work with a video of several frames. In addition, it references a provided MATLAB function which takes the video, the objxy matrix and the x and y arrays as arguments and returns the likelihoods
 * @param I The video to be run
 * @param IszX The x dimension of the video
 * @param IszY The y dimension of the video
 * @param Nfr The number of frames
 * @param seed The seed array used for random number generation
 * @param Nparticles The number of particles to be used
 */
int particleFilter(unsigned char * I, int IszX, int IszY, int Nfr, int * seed, int Nparticles) {
  int max_size = IszX * IszY*Nfr;
  //original particle centroid
  float xe = roundFloat(IszY / 2.0);
  float ye = roundFloat(IszX / 2.0);

  //expected object locations, compared to center
  int radius = 5;
  int diameter = radius * 2 - 1;
  int * disk = (int*) calloc(diameter * diameter, sizeof (int));
  strelDisk(disk, radius);
  int countOnes = 0;
  int x, y;
  for (x = 0; x < diameter; x++) {
    for (y = 0; y < diameter; y++) {
      if (disk[x * diameter + y] == 1)
        countOnes++;
    }
  }
  int * objxy = (int *) calloc(countOnes * 2, sizeof(int));
  getneighbors(disk, countOnes, objxy, radius);

  //initial weights are all equal (1/Nparticles)
  float * weights = (float *) calloc(Nparticles, sizeof(float));
  for (x = 0; x < Nparticles; x++) {
    weights[x] = 1 / ((float) (Nparticles));
  }
  /****************************************************************
   **************   B E G I N   A L L O C A T E *******************
   ****************************************************************/
  float * likelihood = (float *) calloc(Nparticles + 1, sizeof (float));
  float * arrayX = (float *) calloc(Nparticles, sizeof (float));
  float * arrayY = (float *) calloc(Nparticles, sizeof (float));
  float * xj = (float *) calloc(Nparticles, sizeof (float));
  float * yj = (float *) calloc(Nparticles, sizeof (float));
  float * CDF = (float *) calloc(Nparticles, sizeof(float));

  //GPU copies of arrays
  int * ind = (int*) calloc(countOnes * Nparticles, sizeof(int));
  float * u = (float *) calloc(Nparticles, sizeof(float));

  //Donnie - this loop is different because in this kernel, arrayX and arrayY
  //  are set equal to xj before every iteration, so effectively, arrayX and
  //  arrayY will be set to xe and ye before the first iteration.
  for (x = 0; x < Nparticles; x++) {
    xj[x] = xe;
    yj[x] = ye;
  }

  long long offload_start = get_time();

  int num_blocks = (Nparticles + BLOCK_SIZE - 1) / BLOCK_SIZE;
#ifdef DEBUG
  printf("BLOCK_SIZE=%d \n",BLOCK_SIZE);
#endif

  float* likelihood_GPU;
  float* arrayX_GPU;
  float* arrayY_GPU;
  float* xj_GPU;
  float* yj_GPU;
  float* CDF_GPU;
  float* partial_sums_GPU;
  float* u_GPU;
  int* objxy_GPU;
  int* ind_GPU;
  int* seed_GPU;
  float* weights_GPU;
  unsigned char* I_GPU;

  cudaMalloc((void**)&likelihood_GPU, (Nparticles + 1)*sizeof(float));

  cudaMalloc((void**)&arrayX_GPU, Nparticles*sizeof(float));
  cudaMalloc((void**)&arrayY_GPU, Nparticles*sizeof(float));
  cudaMalloc((void**)&xj_GPU, Nparticles*sizeof(float));
  cudaMalloc((void**)&yj_GPU, Nparticles*sizeof(float));
  cudaMemcpy(xj_GPU, xj, Nparticles*sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(yj_GPU, yj, Nparticles*sizeof(float), cudaMemcpyHostToDevice);
  cudaMalloc((void**)&CDF_GPU, Nparticles*sizeof(float));
  cudaMalloc((void**)&u_GPU, Nparticles*sizeof(float));
  //cudaMemcpy(u_GPU, u, Nparticles*sizeof(float), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&ind_GPU, countOnes*Nparticles*sizeof(int));
  //cudaMemcpy(ind_GPU, ind, countOnes*Nparticles*sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&weights_GPU, Nparticles*sizeof(float));
  // memory copy is not needed, because all the weights are updated first before 
  // they are read in the likelihood kernel. 
  // Just be consistent with the original cuda version 
  cudaMemcpy(weights_GPU, weights, Nparticles*sizeof(float), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&I_GPU, IszX * IszY * Nfr * sizeof(unsigned char));
  cudaMemcpy(I_GPU, I, IszX * IszY * Nfr * sizeof(unsigned char), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&seed_GPU, Nparticles*sizeof(int));
  cudaMemcpy(seed_GPU, seed, Nparticles*sizeof(int), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&partial_sums_GPU, (Nparticles+1)*sizeof(float));
  //cudaMemcpy(partial_sums_GPU, likelihood, (Nparticles+1)*sizeof(float), cudaMemcpyHostToDevice);

  cudaMalloc((void**)&objxy_GPU, 2*countOnes*sizeof(int));
  cudaMemcpy(objxy_GPU, objxy, 2*countOnes*sizeof(int), cudaMemcpyHostToDevice);

  cudaDeviceSynchronize();
  long long start = get_time();
  
  for (int k = 1; k < Nfr; k++) {
    /****************** L I K E L I H O O D ************************************/
    kernel_likelihood<<<num_blocks, BLOCK_SIZE>>>(
        arrayX_GPU, arrayY_GPU, xj_GPU, yj_GPU, ind_GPU,
        objxy_GPU, likelihood_GPU, I_GPU, weights_GPU, seed_GPU, partial_sums_GPU,
        Nparticles, countOnes, IszY, Nfr, k, max_size);

#ifdef DEBUG
    float * sum = (float *) calloc(Nparticles + 1, sizeof (float));
    cudaMemcpy(sum, partial_sums_GPU, (Nparticles+1)*sizeof(float), cudaMemcpyDeviceToHost);
    for (int i = 0; i < Nparticles+1; i++)
      printf("%f ", sum[i]);
    printf("\n");
#endif

    kernel_sum<<<1, 1>>>(partial_sums_GPU, Nparticles);

#ifdef DEBUG
    // this shows the sum of all partial_sum results
    cudaMemcpy(sum, partial_sums_GPU, sizeof(float), cudaMemcpyDeviceToHost);
    printf("kernel sum: frame=%d partial_sums[0]=%f\n", k, sum[0]);
    free(sum);
#endif

    kernel_normalize_weights<<<num_blocks, BLOCK_SIZE>>>(
        weights_GPU,
        partial_sums_GPU,
        CDF_GPU,
        u_GPU,
        seed_GPU,
        Nparticles );

    kernel_find_index<<<num_blocks, BLOCK_SIZE>>>(
        arrayX_GPU,
        arrayY_GPU,
        CDF_GPU,
        u_GPU,
        xj_GPU,
        yj_GPU,
        Nparticles );
  } //end loop

  cudaDeviceSynchronize();
  long long end = get_time();
  printf("Average execution time of kernels: %f (s)\n",
         elapsed_time(start, end) / (Nfr-1));

  cudaMemcpy(arrayX, arrayX_GPU, Nparticles*sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(arrayY, arrayY_GPU, Nparticles*sizeof(float), cudaMemcpyDeviceToHost);
  cudaMemcpy(weights, weights_GPU, Nparticles*sizeof(float), cudaMemcpyDeviceToHost);

  cudaFree(likelihood_GPU);
  cudaFree(arrayX_GPU);
  cudaFree(arrayY_GPU);
  cudaFree(xj_GPU);
  cudaFree(yj_GPU);
  cudaFree(CDF_GPU);
  cudaFree(partial_sums_GPU);
  cudaFree(objxy_GPU);
  cudaFree(u_GPU);
  cudaFree(ind_GPU);
  cudaFree(seed_GPU);
  cudaFree(weights_GPU);
  cudaFree(I_GPU);

  long long offload_end = get_time();
  printf("Device offloading time: %f (s)\n", elapsed_time(offload_start, offload_end));

  xe = 0;
  ye = 0;
  // estimate the object location by expected values
  for (x = 0; x < Nparticles; x++) {
    xe += arrayX[x] * weights[x];
    ye += arrayY[x] * weights[x];
  }
  float distance = sqrt(pow((float) (xe - (int) roundFloat(IszY / 2.0)), 2) + pow((float) (ye - (int) roundFloat(IszX / 2.0)), 2));

  //Output results
  FILE *fid;
  fid=fopen("output.txt", "w+");
  if( fid == NULL ){
    printf( "The file was not opened for writing\n" );
    return -1;
  }
  fprintf(fid, "XE: %f\n", xe);
  fprintf(fid, "YE: %f\n", ye);
  fprintf(fid, "distance: %f\n", distance);
  fclose(fid);

  //free regular memory
  free(likelihood);
  free(arrayX);
  free(arrayY);
  free(xj);
  free(yj);
  free(CDF);
  free(ind);
  free(u);
  return 0;
}

int main(int argc, char * argv[]) {

  const char* usage = "./main -x <dimX> -y <dimY> -z <Nfr> -np <Nparticles>";
  //check number of arguments
  if (argc != 9) {
    printf("%s\n", usage);
    return 0;
  }
  //check args deliminators
  if (strcmp(argv[1], "-x") || strcmp(argv[3], "-y") || strcmp(argv[5], "-z") || strcmp(argv[7], "-np")) {
    printf("%s\n", usage);
    return 0;
  }

  int IszX, IszY, Nfr, Nparticles;

  //converting a string to a integer
  if (sscanf(argv[2], "%d", &IszX) == EOF) {
    printf("ERROR: dimX input is incorrect");
    return 0;
  }

  if (IszX <= 0) {
    printf("dimX must be > 0\n");
    return 0;
  }

  //converting a string to a integer
  if (sscanf(argv[4], "%d", &IszY) == EOF) {
    printf("ERROR: dimY input is incorrect");
    return 0;
  }

  if (IszY <= 0) {
    printf("dimY must be > 0\n");
    return 0;
  }

  //converting a string to a integer
  if (sscanf(argv[6], "%d", &Nfr) == EOF) {
    printf("ERROR: Number of frames input is incorrect");
    return 0;
  }

  if (Nfr <= 0) {
    printf("number of frames must be > 0\n");
    return 0;
  }

  //converting a string to a integer
  if (sscanf(argv[8], "%d", &Nparticles) == EOF) {
    printf("ERROR: Number of particles input is incorrect");
    return 0;
  }

  if (Nparticles <= 0) {
    printf("Number of particles must be > 0\n");
    return 0;
  }

#ifdef DEBUG
  printf("dimX=%d dimY=%d Nfr=%d Nparticles=%d\n", 
      IszX, IszY, Nfr, Nparticles);
#endif

  //establish seed
  int * seed = (int *) calloc(Nparticles, sizeof(int));
  int i;
  for (i = 0; i < Nparticles; i++)
    seed[i] = i+1;

  //calloc matrix
  unsigned char * I = (unsigned char *) calloc(IszX * IszY * Nfr, sizeof(unsigned char));
  long long start = get_time();

  //call video sequence
  videoSequence(I, IszX, IszY, Nfr, seed);
  long long endVideoSequence = get_time();
  printf("VIDEO SEQUENCE TOOK %f (s)\n", elapsed_time(start, endVideoSequence));

  //call particle filter
  particleFilter(I, IszX, IszY, Nfr, seed, Nparticles);
  long long endParticleFilter = get_time();
  printf("PARTICLE FILTER TOOK %f (s)\n", elapsed_time(endVideoSequence, endParticleFilter));

  printf("ENTIRE PROGRAM TOOK %f (s)\n", elapsed_time(start, endParticleFilter));

  free(seed);
  free(I);
  return 0;
}


