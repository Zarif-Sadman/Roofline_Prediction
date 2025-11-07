================================================================================
PROGRAM: eigenvalue-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: kernels.cu
// RELATIVE PATH: eigenvalue-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

/**********************************************************************
  Copyright 2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

    Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
    Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

__device__
float calNumEigenValuesLessThan(
   const float x, 
   const uint width, 
   const float *__restrict__ diagonal, 
   const float *__restrict__ offDiagonal)
{
  uint count = 0;

  float prev_diff = (diagonal[0] - x);
  count += (prev_diff < 0)? 1 : 0;
  for(uint i = 1; i < width ; i += 1)
  {
    float diff = (diagonal[i] - x) - ((offDiagonal[i-1] * offDiagonal[i-1]) / prev_diff);

    count += (diff < 0) ? 1 : 0;
    prev_diff = diff;
  }
  return count;
}

__global__
void calNumEigenValueInterval(
    uint  *__restrict__ numEigenIntervals,
    const float *__restrict__ eigenIntervals,
    const float *__restrict__ diagonal, 
    const float *__restrict__ offDiagonal,
    const uint     width)
{
  uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  uint lowerId = 2 * gid; 
  uint upperId = lowerId + 1;
  float lowerLimit = eigenIntervals[lowerId];
  float upperLimit = eigenIntervals[upperId];
  uint lower = calNumEigenValuesLessThan(lowerLimit, width, diagonal, offDiagonal);
  uint upper = calNumEigenValuesLessThan(upperLimit, width, diagonal, offDiagonal);
  numEigenIntervals[gid] = upper - lower;
}

__global__
void recalculateEigenIntervals(
          float *__restrict__ newEigenIntervals,
    const float *__restrict__ eigenIntervals,
    const uint  *__restrict__ numEigenIntervals,
    const float *__restrict__ diagonal,
    const float *__restrict__ offDiagonal,
    const    uint    width,  
    const    float   tolerance)
{
  uint gid = blockIdx.x * blockDim.x + threadIdx.x;
  uint lowerId = 2 * gid; 
  uint upperId = lowerId + 1;
  uint currentIndex = gid;

  uint index = 0;
  while(currentIndex >= numEigenIntervals[index])
  {
    currentIndex -= numEigenIntervals[index];
    ++index;
  }

  uint lId = 2 * index;
  uint uId = lId + 1;

  /* if the number of eigenvalues in the interval is just 1 */
  if(numEigenIntervals[index] == 1)
  {
    float midValue = (eigenIntervals[uId] + eigenIntervals[lId])/2;
    float n        = calNumEigenValuesLessThan(midValue, width, diagonal, offDiagonal);
    n -= calNumEigenValuesLessThan(eigenIntervals[lId], width, diagonal, offDiagonal);

    /* check if the interval size is less than tolerance levels */
    if(eigenIntervals[uId] - eigenIntervals[lId] < tolerance)
    {
      newEigenIntervals[lowerId] = eigenIntervals[lId];
      newEigenIntervals[upperId] = eigenIntervals[uId];
    }
    else if(n == 0) /* if the eigenvalue lies in the right half of the interval */
    {
      newEigenIntervals[lowerId] = midValue;
      newEigenIntervals[upperId] = eigenIntervals[uId];
    }
    else           /* if the eigenvalue lies in the left half of the interval */
    {
      newEigenIntervals[lowerId] = eigenIntervals[lId];
      newEigenIntervals[upperId] = midValue;
    }
  }
  /* split the intervals into equal intervals of size divisionWidth */
  else /* (numEigenIntervals[index] > 1) */
  {
    float divisionWidth = (eigenIntervals[uId] - eigenIntervals[lId]) / numEigenIntervals[index];
    newEigenIntervals[lowerId] = eigenIntervals[lId] + divisionWidth * currentIndex;
    newEigenIntervals[upperId] = newEigenIntervals[lowerId] + divisionWidth;
  }  
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: main.cu
// RELATIVE PATH: eigenvalue-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/**********************************************************************
  Copyright 2013 Advanced Micro Devices, Inc. All rights reserved.

  Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:

  Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
  Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or
  other materials provided with the distribution.

  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
  WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY
  DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS
  OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
  NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 ********************************************************************/

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>
#include <cuda.h>

#include "reference.h"
#include "utils.cu"
#include "kernels.cu"

void runKernels(
    const float *diagonalBuffer,
           uint *numEigenValuesIntervalBuffer,
    const float *offDiagonalBuffer,
    float **eigenIntervalBuffer,

    // reset the eigenvalue intervals buffer
    float **eigenIntervals,

    const int length,
    const float tolerance,
    // index of the two eigenInterval buffers
    uint &in )
{
  dim3 grid (length/256);
  dim3 block (256);

  for (int i = 0; i < 2; i++)
    cudaMemcpy(eigenIntervalBuffer[i], eigenIntervals[i], length*2*sizeof(float),
               cudaMemcpyHostToDevice);

  in = 0;
  while (isComplete(eigenIntervals[in], length, tolerance)) {

    calNumEigenValueInterval<<<grid, block>>>(
            numEigenValuesIntervalBuffer,
            eigenIntervalBuffer[in],
            diagonalBuffer,
            offDiagonalBuffer,
            length);

    recalculateEigenIntervals<<<grid, block>>>(
          eigenIntervalBuffer[1-in],
          eigenIntervalBuffer[in],
          numEigenValuesIntervalBuffer,
          diagonalBuffer,
          offDiagonalBuffer,
          length,
          tolerance);

    in = 1 - in;

    cudaMemcpy(eigenIntervals[in], eigenIntervalBuffer[in], length*2*sizeof(float),
               cudaMemcpyDeviceToHost);
  }
}

int main(int argc, char * argv[])
{
  if (argc != 3) {
    printf("Usage: %s <length of the diagonal of the square matrix> <repeat>\n", argv[0]);
    return 1;
  }

  // Length of the diagonal of the square matrix
  int length = atoi(argv[1]);
  // Number of iterations for kernel execution
  int iterations = atoi(argv[2]);
  // Seed value for random number generation 
  uint seed = 123;
  float tolerance;
  // diagonal elements of the matrix
  float *diagonal;
  // off-diagonal elements of the matrix
  float *offDiagonal;
  // calculated eigen values of the matrix
  float *eigenIntervals[2];
  // index to one of the two eigen interval buffers
  uint  in;
  // eigen values using reference implementation
  float *verificationEigenIntervals[2];
  // index to one of the two eigen interval arrays
  uint   verificationIn;

  // allocate memory for diagonal elements of the matrix  of size lengthxlength

  if(isPowerOf2(length))
  {
    length = roundToPowerOf2(length);
  }

  if(length < 256)
  {
    length = 256;
  }

  uint diagonalSizeBytes = length * sizeof(float);
  diagonal = (float *) malloc(diagonalSizeBytes);
  CHECK_ALLOCATION(diagonal, "Failed to allocate host memory. (diagonal)");

  // allocate memory for offdiagonal elements of the matrix of length (length-1)
  uint offDiagonalSizeBytes = (length - 1) * sizeof(float);
  offDiagonal = (float *) malloc(offDiagonalSizeBytes);
  CHECK_ALLOCATION(offDiagonal, "Failed to allocate host memory. (offDiagonal)");

  /*
   * allocate memory to store the eigenvalue intervals interleaved with upperbound followed
   * by the lower bound interleaved
   * An array of two is used for using it for two different passes
   */
  uint eigenIntervalsSizeBytes = (2*length) * sizeof(float);
  for(int i = 0; i < 2; ++i)
  {
    eigenIntervals[i] = (float *) malloc(eigenIntervalsSizeBytes);
    CHECK_ALLOCATION(eigenIntervals[i],
        "Failed to allocate host memory. (eigenIntervals)");
  }

  // random initialisation of input using a seed
  fillRandom<float>(diagonal   , length  , 1, 0, 255, seed);
  fillRandom<float>(offDiagonal, length-1, 1, 0, 255, seed+10);

  // calculate the upperbound and the lowerbound of the eigenvalues of the matrix
  float lowerLimit;
  float upperLimit;
  computeGerschgorinInterval(&lowerLimit, &upperLimit, diagonal, offDiagonal, length);

  // initialize the eigenvalue intervals
  eigenIntervals[0][0]= lowerLimit;
  eigenIntervals[0][1]= upperLimit;

  // the following intervals have no eigenvalues
  for (int i = 2 ; i < 2*length ; i++)
  {
    eigenIntervals[0][i] = upperLimit;
  }

  tolerance = 0.001f;
  /*
   * Unless quiet mode has been enabled, print the INPUT array.
   */
#ifdef DEBUG
    printArray<float>("Diagonal", diagonal, length, 1);
    printArray<float>("offDiagonal", offDiagonal, length-1, 1);
#endif

  // store the diagonal elements of the matrix
  float *diagonalBuffer;
  cudaMalloc((void**)&diagonalBuffer, sizeof(float) * length);
  cudaMemcpy(diagonalBuffer, diagonal, sizeof(float) * length, cudaMemcpyHostToDevice); 

  // store the number of eigenvalues in each interval
  uint *numEigenValuesIntervalBuffer;
  cudaMalloc((void**)&numEigenValuesIntervalBuffer, sizeof(uint) * length);

  // store the offDiagonal elements of the matrix
  float *offDiagonalBuffer;
  cudaMalloc((void**)&offDiagonalBuffer, sizeof(float) * (length-1));
  cudaMemcpy(offDiagonalBuffer, offDiagonal, sizeof(float) * (length-1), cudaMemcpyHostToDevice); 

  // store the eigenvalue intervals
  float *eigenIntervalBuffer[2];
  for(int i = 0 ; i < 2 ; ++ i)
  {
    cudaMalloc((void**)&(eigenIntervalBuffer[i]), sizeof(float) * (length * 2));
  }

  // Warm up
  for(int i = 0; i < 2 && iterations != 1; i++)
  {
    // Arguments are set and execution call is enqueued on command buffer
    runKernels(
        diagonalBuffer,
        numEigenValuesIntervalBuffer,
        offDiagonalBuffer,
        eigenIntervalBuffer,
        eigenIntervals,   // reset eigenIntervals
        length,
        tolerance,
        in);
  }

  std::cout << "Executing kernel for " << iterations
            << " iterations" << std::endl;
  std::cout << "-------------------------------------------" << std::endl;
  
  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
  
  for(int i = 0; i < iterations; i++)
  {
    runKernels(
        diagonalBuffer,
        numEigenValuesIntervalBuffer,
        offDiagonalBuffer,
        eigenIntervalBuffer,
        eigenIntervals,   // reset eigenIntervals
        length,
        tolerance,
        in);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Average kernel execution time " << (time * 1e-3f) / iterations << " (us)\n";

  // Verify results
  for(int i = 0 ; i < 2; ++i)
  {
    verificationEigenIntervals[i] = (float *) malloc(eigenIntervalsSizeBytes);

    if(verificationEigenIntervals[i] == NULL)
    {
      error("Failed to allocate host memory. (verificationEigenIntervals)");
      return 1;
    }
  }

  computeGerschgorinInterval(&lowerLimit, &upperLimit, diagonal, offDiagonal, length);

  verificationIn = 0;
  verificationEigenIntervals[verificationIn][0]= lowerLimit;
  verificationEigenIntervals[verificationIn][1]= upperLimit;

  for(int i = 2 ; i < 2*length ; i++)
  {
    verificationEigenIntervals[verificationIn][i] = upperLimit;
  }

  while(isComplete(verificationEigenIntervals[verificationIn], length, tolerance))
  {
    eigenValueCPUReference(diagonal,offDiagonal, length,
        verificationEigenIntervals[verificationIn],
        verificationEigenIntervals[1-verificationIn],
        tolerance);
    verificationIn = 1 - verificationIn;
  }

  // select the buffers for comparison
  if(compare(eigenIntervals[in], 
             verificationEigenIntervals[verificationIn], 2*length))
  {
    std::cout<<"PASS\n" << std::endl;
  }
  else
  {
    std::cout<<"FAIL\n" << std::endl;
  }

  // release program resources
  cudaFree(diagonalBuffer);
  cudaFree(offDiagonalBuffer);
  cudaFree(numEigenValuesIntervalBuffer);
  cudaFree(eigenIntervalBuffer[0]);
  cudaFree(eigenIntervalBuffer[1]);
  free(diagonal);
  free(offDiagonal);
  free(eigenIntervals[0]);
  free(eigenIntervals[1]);
  free(verificationEigenIntervals[0]);
  free(verificationEigenIntervals[1]);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: reference.cu
// RELATIVE PATH: eigenvalue-cuda/reference.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * function to calculate the number of eigenvalues less than (x) for a tridiagonal symmetric matrix
 */

#include <math.h>

uint calNumEigenValuesLessThan(const float *diagonal,
                               const float *offDiagonal,
                               const uint  length,
                               const float x)
{
  uint count = 0;

  float prev_diff = (diagonal[0] - x);
  count += (prev_diff < 0)? 1 : 0;
  for(uint i = 1; i < length; i += 1)
  {
    float diff = (diagonal[i] - x) - ((offDiagonal[i-1] *
          offDiagonal[i-1])/prev_diff);

    count += (diff < 0)? 1 : 0;
    prev_diff = diff;
  }
  return count;
}
/*
 * Calculates the eigenvalues of a tridiagonal symmetrix matrix
 */
uint eigenValueCPUReference(float * diagonal,
                            float * offDiagonal,
                            uint    length,
                            float * eigenIntervals,
                            float * newEigenIntervals,
                            float tolerance)
{
  uint offset = 0;
  for(uint i =0; i < length; ++i)
  {
    uint lid = 2*i;
    uint uid = lid + 1;

    uint eigenValuesLessLowerBound = calNumEigenValuesLessThan(diagonal,
        offDiagonal, length, eigenIntervals[lid]);
    uint eigenValuesLessUpperBound = calNumEigenValuesLessThan(diagonal,
        offDiagonal, length, eigenIntervals[uid]);

    uint numSubIntervals = eigenValuesLessUpperBound - eigenValuesLessLowerBound;

    if(numSubIntervals > 1)
    {
      float avgSubIntervalWidth = (eigenIntervals[uid] -
          eigenIntervals[lid])/numSubIntervals;

      for(uint j=0; j < numSubIntervals; ++j)
      {
        uint newLid = 2* (offset+j);
        uint newUid = newLid + 1;

        newEigenIntervals[newLid] = eigenIntervals[lid]       + j * avgSubIntervalWidth;
        newEigenIntervals[newUid] = newEigenIntervals[newLid] +     avgSubIntervalWidth;
      }
    }
    else if(numSubIntervals == 1)
    {
      float lowerBound = eigenIntervals[lid];
      float upperBound = eigenIntervals[uid];

      float mid        = (lowerBound + upperBound)/2;

      uint newLid = 2* offset;
      uint newUid = newLid + 1;

      if(upperBound - lowerBound < tolerance)
      {
        newEigenIntervals[newLid] = lowerBound;
        newEigenIntervals[newUid] = upperBound;
      }
      else if(calNumEigenValuesLessThan(diagonal,offDiagonal, length,
            mid) == eigenValuesLessUpperBound)
      {
        newEigenIntervals[newLid] = lowerBound;
        newEigenIntervals[newUid] = mid;
      }
      else
      {
        newEigenIntervals[newLid] = mid;
        newEigenIntervals[newUid] = upperBound;
      }
    }
    offset += numSubIntervals;
  }
  return offset;
}

/*
 * Checks if the difference between lowerlimit and upperlimit of all intervals is below
 * tolerance levels
 */
int isComplete(float * eigenIntervals, const int length, const float tolerance)
{
  for(int i=0; i< length; i++)
  {
    uint lid = 2*i;
    uint uid = lid + 1;
    if(eigenIntervals[uid] - eigenIntervals[lid] >= tolerance)
    {
      return 1;
    }
  }
  return 0;
}

/*
 * function to calculate the gerschgorin interval(lowerbound and upperbound of the eigenvalues)
 *                                              of a tridiagonal symmetric matrix
 */
void computeGerschgorinInterval(float * lLimit,
                                float * uLimit,
                                const float * diagonal,
                                const float * offDiagonal,
                                const uint length)
{

  float lowerLimit = diagonal[0] - fabs(offDiagonal[0]);
  float upperLimit = diagonal[0] + fabs(offDiagonal[0]);

  for(uint i = 1; i < length-1; ++i)
  {
    float r =  fabs(offDiagonal[i-1]) + fabs(offDiagonal[i]);
    lowerLimit = (lowerLimit > (diagonal[i] - r))? (diagonal[i] - r): lowerLimit;
    upperLimit = (upperLimit < (diagonal[i] + r))? (diagonal[i] + r): upperLimit;
  }

  lowerLimit = (lowerLimit > (diagonal[length-1] - fabs(offDiagonal[length-2])))?
    (diagonal[length-1] - fabs(offDiagonal[length-2])): lowerLimit;
  upperLimit = (upperLimit < (diagonal[length-1] + fabs(offDiagonal[length-2])))?
    (diagonal[length-1] + fabs(offDiagonal[length-2])): upperLimit;

  *lLimit = lowerLimit;
  *uLimit = upperLimit;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: reference.h
// RELATIVE PATH: eigenvalue-cuda/reference.h
////////////////////////////////////////////////////////////////////////////////


uint calNumEigenValuesLessThan(const float *diagonal,
                               const float *offDiagonal,
                               const uint  length,
                               const float x);

uint eigenValueCPUReference(float * diagonal,
                            float * offDiagonal,
                            uint    length,
                            float * eigenIntervals,
                            float * newEigenIntervals,
                            float tolerance);

int isComplete(float * eigenIntervals, const int length, const float tolerance);

void computeGerschgorinInterval(float * lLimit,
                                float * uLimit,
                                const float * diagonal,
                                const float * offDiagonal,
                                const uint  length);



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: utils.cu
// RELATIVE PATH: eigenvalue-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

static void error(std::string errorMsg)
{
  std::cout<<"Error: "<<errorMsg<<std::endl;
}

template<typename T>
int isPowerOf2(T val)
{
  long long _val = val;
  if((_val & (-_val))-_val == 0 && _val != 0)
    return 0;
  else
    return 1;
}

template<typename T>
T roundToPowerOf2(T val)
{
  int bytes = sizeof(T);
  val--;
  for(int i = 0; i < bytes; i++)
    val |= val >> (1<<i);
  val++;
  return val;
}


template<typename T>
int fillRandom(
    T * arrayPtr,
    const int width,
    const int height,
    const T rangeMin,
    const T rangeMax,
    unsigned int seed=123)
{
  if(!arrayPtr)
  {
    error("Cannot fill array. NULL pointer.");
    return 1;
  }
  if(!seed)
  {
    seed = (unsigned int)time(NULL);
  }
  srand(seed);
  double range = double(rangeMax - rangeMin) + 1.0;
  /* random initialisation of input */
  for(int i = 0; i < height; i++)
    for(int j = 0; j < width; j++)
    {
      int index = i*width + j;
      arrayPtr[index] = rangeMin + T(range*rand()/(RAND_MAX + 1.0));
    }
  return 0;
}


#ifdef DEBUG
template<typename T>
void printArray(
    const std::string header,
    const T * data,
    const int width,
    const int height)
{
  std::cout<<"\n"<<header<<"\n";
  for(int i = 0; i < height; i++)
  {
    for(int j = 0; j < width; j++)
    {
      std::cout<<data[i*width+j]<<" ";
    }
    std::cout<<"\n";
  }
  std::cout<<"\n";
}
#endif

static bool compare(const float *refData, const float *data,
                    const int length, const float epsilon = 1e-6f)
{
  float error = 0.0f;
  float ref = 0.0f;
  for(int i = 1; i < length; ++i)
  {
    float diff = refData[i] - data[i];
    error += diff * diff;
    ref += refData[i] * refData[i];
  }
  float normRef =::sqrtf((float) ref);
  if (::fabs((float) ref) < 1e-7f)
  {
    return false;
  }
  float normError = ::sqrtf((float) error);
  error = normError / normRef;
  return error < epsilon;
}




#define CHECK_ALLOCATION(actual, msg) \
  if(actual == NULL) \
{ \
  error(msg); \
  std::cout << "Location : " << __FILE__ << ":" << __LINE__<< std::endl; \
  return 1; \
}




