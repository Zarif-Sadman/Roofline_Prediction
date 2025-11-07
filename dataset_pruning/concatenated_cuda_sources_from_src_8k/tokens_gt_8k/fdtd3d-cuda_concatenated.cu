================================================================================
PROGRAM: fdtd3d-cuda
SOURCE FILES: 10
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/10: FDTD3dGPU.cu
// RELATIVE PATH: fdtd3d-cuda/FDTD3dGPU.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <iostream>
#include <algorithm>
#include <chrono>
#include <cuda.h>
#include "FDTD3dGPU.h"
#include "shrUtils.h"

__global__ void finite_difference(
        float*__restrict__ output,
  const float*__restrict__ input,
  const float*__restrict__ coef, 
  const int dimx, const int dimy, const int dimz,
  const int padding)
{
  bool valid = true;
  const int gtidx = blockIdx.x * blockDim.x + threadIdx.x;
  const int gtidy = blockIdx.y * blockDim.y + threadIdx.y;
  const int ltidx = threadIdx.x;
  const int ltidy = threadIdx.y;
  const int workx = blockDim.x;
  const int worky = blockDim.y;

  const int stride_y = dimx + 2 * k_radius_default;
  const int stride_z = stride_y * (dimy + 2 * k_radius_default);

  __shared__ float tile[k_blockDimMaxY + 2 * k_radius_default][k_blockDimMaxX + 2 * k_radius_default];

  int inputIndex  = 0;
  int outputIndex = 0;

  // Advance inputIndex to start of inner volume
  inputIndex += k_radius_default * stride_y + k_radius_default + padding;

  // Advance inputIndex to target element
  inputIndex += gtidy * stride_y + gtidx;

  float infront[k_radius_default];
  float behind[k_radius_default];
  float current;

  const int tx = ltidx + k_radius_default;
  const int ty = ltidy + k_radius_default;

  if (gtidx >= dimx) valid = false;
  if (gtidy >= dimy) valid = false;

  // For simplicity we assume that the global size is equal to the actual
  // problem size; since the global size must be a multiple of the local size
  // this means the problem size must be a multiple of the local size (or
  // padded to meet this constraint).
  // Preload the "infront" and "behind" data
  for (int i = k_radius_default - 2 ; i >= 0 ; i--)
  {
    behind[i] = input[inputIndex];
    inputIndex += stride_z;
  }

  current = input[inputIndex];
  outputIndex = inputIndex;
  inputIndex += stride_z;

  for (int i = 0 ; i < k_radius_default ; i++)
  {
    infront[i] = input[inputIndex];
    inputIndex += stride_z;
  }

  // Step through the xy-planes
  for (int iz = 0 ; iz < dimz ; iz++)
  {
    // Advance the slice (move the thread-front)
    for (int i = k_radius_default - 1 ; i > 0 ; i--)
      behind[i] = behind[i - 1];
    behind[0] = current;
    current = infront[0];
    for (int i = 0 ; i < k_radius_default - 1 ; i++)
      infront[i] = infront[i + 1];
    infront[k_radius_default - 1] = input[inputIndex];

    inputIndex  += stride_z;
    outputIndex += stride_z;
    __syncthreads();

      // Note that for the work items on the boundary of the problem, the
      // supplied index when reading the halo (below) may wrap to the
      // previous/next row or even the previous/next xy-plane. This is
      // acceptable since a) we disable the output write for these work
      // items and b) there is at least one xy-plane before/after the
      // current plane, so the access will be within bounds.

      // Update the data slice in the local tile
      // Halo above & below
      if (ltidy < k_radius_default)
      {
        tile[ltidy][tx]                  = input[outputIndex - k_radius_default * stride_y];
        tile[ltidy + worky + k_radius_default][tx] = input[outputIndex + worky * stride_y];
      }
    // Halo left & right
    if (ltidx < k_radius_default)
    {
      tile[ty][ltidx]                  = input[outputIndex - k_radius_default];
      tile[ty][ltidx + workx + k_radius_default] = input[outputIndex + workx];
    }
    tile[ty][tx] = current;
    __syncthreads();

      // Compute the output value
      float value = coef[0] * current;
    for (int i = 1 ; i <= k_radius_default ; i++)
    {
      value += coef[i] * (infront[i-1] + behind[i-1] + tile[ty - i][tx] + 
          tile[ty + i][tx] + tile[ty][tx - i] + tile[ty][tx + i]);
    }

    // Store the output value
    if (valid) output[outputIndex] = value;
  }
}

bool fdtdGPU(float *output, const float *input, const float *coeff, 
    const int dimx, const int dimy, const int dimz, const int radius, 
    const int timesteps, const int argc, const char **argv)
{
  bool ok = true;
  const int         outerDimx  = dimx + 2 * radius;
  const int         outerDimy  = dimy + 2 * radius;
  const int         outerDimz  = dimz + 2 * radius;
  const size_t      volumeSize = outerDimx * outerDimy * outerDimz;
  size_t            gridSize[2];
  size_t            blockSize[2];

  // Ensure that the inner data starts on a 128B boundary
  const int padding = (128 / sizeof(float)) - radius;
  const size_t paddedVolumeSize = volumeSize + padding;


  // Create memory buffer objects
  float* bufferOut; 
  cudaMalloc((void**)&bufferOut, paddedVolumeSize * sizeof(float));

  float* bufferIn; 
  cudaMalloc((void**)&bufferIn, paddedVolumeSize * sizeof(float));

  float* bufferCoef; 
  cudaMalloc((void**)&bufferCoef, (radius+1) * sizeof(float));
  cudaMemcpy(bufferCoef, coeff, (radius+1) * sizeof(float), cudaMemcpyHostToDevice);

  // Set the maximum work group size
  size_t maxWorkSize = 256;

  // Set the work group size
  blockSize[0] = k_localWorkX;  
  blockSize[1] = maxWorkSize / k_localWorkX;
  gridSize[0] = (unsigned int)ceil((float)dimx / blockSize[0]);
  gridSize[1] = (unsigned int)ceil((float)dimy / blockSize[1]);
  shrLog(" set block size to %dx%d\n", blockSize[0], blockSize[1]);
  shrLog(" set grid size to %dx%d\n", gridSize[0], gridSize[1]);
  dim3 grid (gridSize[0], gridSize[1]);
  dim3 block (blockSize[0], blockSize[1]);

  // Copy the input to the device input buffer 
  // offset = padding * 4, bytes = volumeSize * 4
  cudaMemcpy(bufferIn + padding, input, volumeSize * sizeof(float), cudaMemcpyHostToDevice);

  // Copy the input to the device output buffer (actually only need the halo)
  cudaMemcpy(bufferOut + padding, input, volumeSize * sizeof(float), cudaMemcpyHostToDevice);

  // Execute the FDTD
  shrLog(" GPU FDTD loop\n");

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int it = 0 ; it < timesteps ; it++)
  {
    // Launch the kernel
    finite_difference<<<grid, block>>>(bufferOut, bufferIn, bufferCoef, dimx, dimy, dimz, padding);

    // Toggle the buffers
    float* tmp = bufferIn;
    bufferIn = bufferOut;
    bufferOut = tmp;
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (s)\n", (time * 1e-9f) / timesteps);

  // Read the result back, result is in bufferSrc (after final toggle)
  cudaMemcpy(output, bufferIn + padding, volumeSize * sizeof(float), cudaMemcpyDeviceToHost);
  cudaFree(bufferIn);
  cudaFree(bufferOut);
  cudaFree(bufferCoef);
  return ok;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/10: FDTD3dGPU.h
// RELATIVE PATH: fdtd3d-cuda/FDTD3dGPU.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#ifndef _FDTD3DGPU_H_
#define _FDTD3DGPU_H_

#include <cstddef>
#if defined(_WIN32) && defined(_MSC_VER)
typedef unsigned __int64 memsize_t;
#else
#include <stdint.h>
typedef uint64_t memsize_t;
#endif

// default value used for global memory  
#define MEMORY_SIZE 134217728

// default values used for shared memory  
#define k_blockDimMaxY 16
#define k_blockDimMaxX 32


// The values are set to give reasonable performance, they can be changed
// but note that setting an excessively large work group size can result in
// build failure due to insufficient local memory, even though it would be
// clamped before execution. This is because the maximum work group size
// cannot be determined before the build.
#define k_localWorkX    32
#define k_localWorkY    8
#define k_localWorkMin  128
#define k_localWorkMax  1024

// The values are set to give reasonable runtimes, they can
// be changed but note that running very large dimensions can
// take a very long time and you should avoid running on your
// primary display in this case.
#define k_dim_min           96
#define k_dim_max           376
#define k_dim_qa            248

// Note that the maximum radius is defined here as 4 since the
// minimum work group height is 4, if you have a larger work
// group then you can increase the radius accordingly.
#define k_radius_min        2
#define k_radius_max        4
#define k_radius_default    4

// The values are set to give reasonable runtimes, they can
// be changed but note that running a very large number of
// timesteps can take a very long time and you should avoid
// running on your primary display in this case.
#define k_timesteps_min     1
#define k_timesteps_max     10
#define k_timesteps_default 5

bool fdtdGPU(float *output, const float *input, const float *coeff, const int dimx, const int dimy, const int dimz, const int radius, const int timesteps, const int argc, const char **argv);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/10: FDTD3dReference.cu
// RELATIVE PATH: fdtd3d-cuda/FDTD3dReference.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */


#include "shrUtils.h"
#include "FDTD3dReference.h"

void generateRandomData(float *data, const int dimx, const int dimy, const int dimz, const float lowerBound, const float upperBound)
{
  srand(0);

  for (int iz = 0 ; iz < dimz ; iz++)
  {
    for (int iy = 0 ; iy < dimy ; iy++)
    {
      for (int ix = 0 ; ix < dimx ; ix++)
      {
        *data = (float)(lowerBound + ((float)rand() / (float)RAND_MAX) * (upperBound - lowerBound));
        ++data;
      }
    }
  }
}

void generatePatternData(float *data, const int dimx, const int dimy, const int dimz, const float lowerBound, const float upperBound)
{
  for (int iz = 0 ; iz < dimz ; iz++)
  {
    for (int iy = 0 ; iy < dimy ; iy++)
    {
      for (int ix = 0 ; ix < dimx ; ix++)
      {
        *data = (float)(lowerBound + ((float)iz / (float)dimz) * (upperBound - lowerBound));
        ++data;
      }
    }
  }
}

bool fdtdReference(float *output, const float *input, const float *coeff, const int dimx, const int dimy, const int dimz, const int radius, const int timesteps)
{
  bool ok = true;
  const int     outerDimx    = dimx + 2 * radius;
  const int     outerDimy    = dimy + 2 * radius;
  const int     outerDimz    = dimz + 2 * radius;
  const size_t  volumeSize   = outerDimx * outerDimy * outerDimz;
  const int     stride_y     = outerDimx;
  const int     stride_z     = stride_y * outerDimy;
  float        *intermediate = 0;
  const float  *bufsrc       = 0;
  float        *bufdst       = 0;
  float        *bufdstnext   = 0;

  // Allocate temporary buffer
  if (ok)
  {
    shrLog(" calloc intermediate\n");
    if ((intermediate = (float *)calloc(volumeSize, sizeof(float))) == NULL)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -3000, STDERROR);
      shrLog("Insufficient memory for calloc intermediate, please try a smaller volume (use --help for syntax).\n");
      ok = false;
    }
  }

  // Decide which buffer to use first (result should end up in output)
  if (ok)
  {
    if ((timesteps % 2) == 0)
    {
      bufsrc     = input;
      bufdst     = intermediate;
      bufdstnext = output;
    }
    else
    {
      bufsrc     = input;
      bufdst     = output;
      bufdstnext = intermediate;
    }
  }

  // Run the FDTD (naive method)
  if (ok)
  {
    shrLog(" Host FDTD loop\n");
    for (int it = 0 ; it < timesteps ; it++)
    {
      shrLog("\tt = %d\n", it);
      const float *src = bufsrc;
      float *dst       = bufdst;
      for (int iz = -radius ; iz < dimz + radius ; iz++)
      {
        for (int iy = -radius ; iy < dimy + radius ; iy++)
        {
          for (int ix = -radius ; ix < dimx + radius ; ix++)
          {
            if (ix >= 0 && ix < dimx && iy >= 0 && iy < dimy && iz >= 0 && iz < dimz)
            {
              float value = (*src) * coeff[0];
              for(int ir = 1 ; ir <= radius ; ir++)
              {
                value += coeff[ir] * (*(src + ir) + *(src - ir));                       // horizontal
                value += coeff[ir] * (*(src + ir * stride_y) + *(src - ir * stride_y)); // vertical
                value += coeff[ir] * (*(src + ir * stride_z) + *(src - ir * stride_z)); // in front & behind
              }
              *dst = value;
            }
            else
            {
              *dst = *src;
            }
            ++dst;
            ++src;
          }
        }
      }
      // Rotate buffers
      float *tmp = bufdst;
      bufdst     = bufdstnext;
      bufdstnext = tmp;
      bufsrc = (const float *)tmp;
    }
    shrLog("\n");
  }

  if (intermediate)
    free(intermediate);

  return ok;
}

bool compareData(const float *output, const float *reference, const int dimx, const int dimy, const int dimz, const int radius, const float tolerance)
{
  bool ok = true;

  for (int iz = -radius ; iz < dimz + radius ; iz++)
  {
    for (int iy = -radius ; iy < dimy + radius ; iy++)
    {
      for (int ix = -radius ; ix < dimx + radius ; ix++)
      {
        if (ix >= 0 && ix < dimx && iy >= 0 && iy < dimy && iz >= 0 && iz < dimz)
        {
          // Determine the absolute difference
          float difference = abs(*reference - *output);
          float error;

          // Determine the relative error
          if (*reference != 0)
            error = difference / *reference;
          else
            error = difference;

          // Check the error is within the tolerance
          if (error > tolerance)
          {
            ok = false;
            shrLog("Data error at point (%d,%d,%d)\t%f instead of %f\n", ix, iy, iz, *output, *reference);
            return ok;
          }
        }
        ++output;
        ++reference;
      }
    }
  }

  return ok;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/10: FDTD3dReference.h
// RELATIVE PATH: fdtd3d-cuda/FDTD3dReference.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#ifndef _FDTD3DREFERENCE_H_
#define _FDTD3DREFERENCE_H_

void generateRandomData(float *data, const int dimx, const int dimy, const int dimz, const float lowerBound, const float upperBound);
void generatePatternData(float *data, const int dimx, const int dimy, const int dimz, const float lowerBound, const float upperBound);
bool fdtdReference(float *output, const float *input, const float *coeff, const int dimx, const int dimy, const int dimz, const int radius, const int timesteps);
bool compareData(const float *output, const float *reference, const int dimx, const int dimy, const int dimz, const int radius, const float tolerance=0.0001f);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/10: cmd_arg_reader.cu
// RELATIVE PATH: fdtd3d-cuda/cmd_arg_reader.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

#include <vector>
#include "cmd_arg_reader.h"

// internal unnamed namespace

namespace 
{
  // types, internal (class, enum, struct, union, typedef)

  // variables, internal

} // namespace {

// variables, exported

/*static*/ CmdArgReader* CmdArgReader::self;
/*static*/ char** CmdArgReader::rargv;
/*static*/ int CmdArgReader::rargc;

// functions, exported

////////////////////////////////////////////////////////////////////////////////
//! Public construction interface
//! @return a handle to the class instance
//! @param argc number of command line arguments (as given to main())
//! @param argv command line argument string (as given to main())
////////////////////////////////////////////////////////////////////////////////
  /*static*/ void
CmdArgReader::init( const int argc, const char** argv) 
{  
  if ( NULL != self) 
  {
    return;
  }

  // command line arguments 
  if (( 0 == argc) || ( 0 == argv)) 
  {
    LOGIC_EXCEPTION( "No command line arguments given.");
  }

  self = new CmdArgReader();

  self->createArgsMaps( argc, argv);

  rargc = argc;
  rargv = const_cast<char**>( argv);
}

////////////////////////////////////////////////////////////////////////////////
//! Constructor, default
////////////////////////////////////////////////////////////////////////////////
CmdArgReader::CmdArgReader() :
  args(),
  unprocessed(),
  iter(),
  iter_unprocessed()
{  }

////////////////////////////////////////////////////////////////////////////////
//! Destructor
////////////////////////////////////////////////////////////////////////////////
CmdArgReader::~CmdArgReader() 
{
  for( iter = args.begin(); iter != args.end(); ++iter) 
  {
    if( *(iter->second.first) == typeid( int)) 
    {
      delete static_cast<int*>( iter->second.second);
      break;
    }
    else if( *(iter->second.first) == typeid( bool)) 
    {
      delete static_cast<bool*>( iter->second.second);
      break;
    }
    else if( *(iter->second.first) == typeid( std::string)) 
    {
      delete static_cast<std::string*>( iter->second.second);
      break;
    }
    else if( *(iter->second.first) == typeid( std::vector< std::string>) ) 
    {
      delete static_cast< std::vector< std::string>* >( iter->second.second);
      break;
    }
    else if( *(iter->second.first) == typeid( std::vector<int>) ) 
    {
      delete static_cast< std::vector<int>* >( iter->second.second);
      break;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////
//! Read args as token value pair into map for better processing (Even the 
//! values remain strings until the parameter values is requested by the
//! program.)
//! @param argc the argument count (as given to 'main')
//! @param argv the char* array containing the command line arguments
////////////////////////////////////////////////////////////////////////////////
void
CmdArgReader::createArgsMaps( const int argc, const char** argv) {

  std::string token;
  std::string val_str;

  std::map< std::string, std::string> args;

  std::string::size_type pos;
  std::string arg;
  for( int i=1; i<argc; ++i) 
  {
    arg = argv[i];

    // check if valid command line argument: all arguments begin with - or --
    if (arg[0] != '-') 
    {
      RUNTIME_EXCEPTION("Invalid command line argument.");
    }

    int numDashes = (arg[1] == '-' ? 2 : 1);

    // check if only flag or if a value is given
    if ( (pos = arg.find( '=')) == std::string::npos) 
    {  
      unprocessed[ std::string( arg, numDashes, arg.length()-numDashes)] = "FLAG";                                  
    }
    else 
    {
      unprocessed[ std::string( arg, numDashes, pos-numDashes)] = 
        std::string( arg, pos+1, arg.length()-1);
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 6/10: cmd_arg_reader.h
// RELATIVE PATH: fdtd3d-cuda/cmd_arg_reader.h
////////////////////////////////////////////////////////////////////////////////

/*
* Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
*
* Please refer to the NVIDIA end user license agreement (EULA) associated
* with this source code for terms and conditions that govern your use of
* this software. Any use, reproduction, disclosure, or distribution of
* this software and related documentation outside the terms of the EULA
* is strictly prohibited.
*
*/

/* CUda UTility Library */

#ifndef _CMDARGREADER_H_
#define _CMDARGREADER_H_

// includes, system
#include <map>
#include <iostream>
#include <sstream>
#include <algorithm>
#include <typeinfo>
#include "exception.h"


//! Preprocessed command line arguments
//! @note Lazy evaluation: The arguments are converted from strings to
//!       the correct data type upon request. Converted values are stored 
//!       in an additonal map so that no additional conversion is
//!       necessary. Arrays of command line arguments are stored in 
//!       std::vectors 
//! @note Usage: 
//!          const std::string* file = 
//!                       CmdArgReader::getArg< std::string>( "model")
//!          const std::vector< std::string>* files = 
//!          CmdArgReader::getArg< std::vector< std::string> >( "model")
//! @note All command line arguments begin with '--' followed by the token; 
//!   token and value are seperated by '='; example --samples=50
//! @note Arrays have the form --model=[one.obj,two.obj,three.obj] 
//!       (without whitespaces)

//! Command line argument parser
class CmdArgReader 
{
    template<class> friend class TestCmdArgReader;

protected:

    //! @param self handle to the only instance of this class
    static  CmdArgReader*  self;

public:

    //! Public construction interface
    //! @return a handle to the class instance
    //! @param argc number of command line arguments (as given to main())
    //! @param argv command line argument string (as given to main())
    static void  init( const int argc, const char** argv);

public:

    //! Get the value of the command line argument with given name
    //! @return A const handle to the requested argument.
    //! If the argument does not exist or if it 
    //!  is not from type T NULL is returned
    //! @param name the name of the requested argument
    //! @note T the type of the argument requested
    template<class T>
        static inline const T* getArg( const std::string& name);

    //! Check if a command line argument with the given name exists
    //! @return  true if a command line argument with name \a name exists,
    //!          otherwise false
    //! @param name  name of the command line argument in question
    static inline bool existArg( const std::string& name);

    //! Get the original / raw argc program argument
    static inline int& getRArgc();

    //! Get the original / raw argv program argument
    static inline char**& getRArgv();

public:

    //! Destructor
    ~CmdArgReader();

protected:

    //! Constructor, default
    CmdArgReader();

private:

    // private helper functions

    //! Get the value of the command line argument with given name
    //! @note Private helper function for 'getArg' to work on the members
    //! @return A const handle to the requested argument. If the argument
    //!         does not exist or if it  is not from type T a NULL pointer
    //!         is returned.
    //! @param name the name of the requested argument
    //! @note T the type of the argument requested
    template<class T>
        inline const T* getArgHelper( const std::string& name);

    //! Check if a command line argument with name \a name exists
    //! @return true if a command line argument of name \a name exists, 
    //!         otherwise false
    //! @param name the name of the requested argument
    inline bool existArgHelper( const std::string& name) const;

    //! Read args as token value pair into map for better processing
    //!  (Even the values remain strings until the parameter values is 
    //!   requested by the program.)
    //! @param argc the argument count (as given to 'main')
    //! @param argv the char* array containing the command line arguments
    void  createArgsMaps( const int argc, const char** argv);

    //! Helper for "casting" the strings from the map with the unprocessed 
    //! values to the correct 
    //!  data type.
    //! @return true if conversion succeeded, otherwise false
    //! @param element the value as string
    //! @param val the value as type T
    template<class T>
        static inline bool convertToT( const std::string& element, T& val);

public:

    // typedefs internal

    //! container for a processed command line argument
    //! typeid is used to easily be able to decide if a re-requested token-value
    //! pair match the type of the first conversion
    typedef std::pair< const std::type_info*, void*>  ValType;
    //! map of already converted values
    typedef std::map< std::string, ValType >          ArgsMap;
    //! iterator for the map of already converted values
    typedef ArgsMap::iterator                         ArgsMapIter;
    typedef ArgsMap::const_iterator                   ConstArgsMapIter;

    //! map of unprocessed (means unconverted) token-value pairs
    typedef std::map< std::string, std::string>            UnpMap;
    //! iterator for the map of unprocessed (means unconverted) token-value pairs
    typedef std::map< std::string, std::string>::iterator  UnpMapIter;

private:

#ifdef _WIN32
#  pragma warning( disable: 4251)
#endif

    //! rargc original value of argc
    static  int  rargc;

    //! rargv contains command line arguments in raw format
    static char**  rargv;

    //! args Map containing the already converted token-value pairs
    ArgsMap     args;

    //! args Map containing the unprocessed / unconverted token-value pairs
    UnpMap     unprocessed;

    //! iter Iterator for the map with the already converted token-value 
    //!  pairs (to avoid frequent reallocation)
    ArgsMapIter iter;

    //! iter Iterator for the map with the unconverted token-value 
    //!  pairs (to avoid frequent reallocation)
    UnpMapIter iter_unprocessed;

#ifdef _WIN32
#  pragma warning( default: 4251)
#endif

private:

    //! Constructor, copy (not implemented)
    CmdArgReader( const CmdArgReader&);

    //! Assignment operator (not implemented)
    CmdArgReader& operator=( const CmdArgReader&);
};

// variables, exported (extern)

// functions, inlined (inline)

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line argument arrays
//! @note This function is used each type for which no template specialization
//!  exist (which will cause errors if the type does not fulfill the std::vector
//!  interface).
////////////////////////////////////////////////////////////////////////////////
template<class T>
/*static*/ inline bool
CmdArgReader::convertToT( const std::string& element, T& val)
{
    // preallocate storage
    val.resize( std::count( element.begin(), element.end(), ',') + 1);

    unsigned int i = 0;
    std::string::size_type pos_start = 1;  // leave array prefix '['
    std::string::size_type pos_end = 0;

    // do for all elements of the comma seperated list
    while( std::string::npos != ( pos_end = element.find(',', pos_end+1)) ) 
    {
        // convert each element by the appropriate function
        if ( ! convertToT< typename T::value_type >( 
            std::string( element, pos_start, pos_end - pos_start), val[i])) 
        {
            return false;
        }

        pos_start = pos_end + 1;
        ++i;
    }

    std::string tmp1(  element, pos_start, element.length() - pos_start - 1);

    // process last element (leave array postfix ']')
    if ( ! convertToT< typename T::value_type >( std::string( element,
        pos_start,
        element.length() - pos_start - 1),
        val[i])) 
    {
        return false;
    }

    // possible to process all elements?
    return true;
}

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line arguments of type int
////////////////////////////////////////////////////////////////////////////////
template<>
inline bool
CmdArgReader::convertToT<int>( const std::string& element, int& val) 
{
    std::istringstream ios( element);
    ios >> val;

    bool ret_val = false;
    if ( ios.eof()) 
    {
        ret_val = true;
    }

    return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line arguments of type float
////////////////////////////////////////////////////////////////////////////////
template<>
inline bool
CmdArgReader::convertToT<float>( const std::string& element, float& val) 
{
    std::istringstream ios( element);
    ios >> val;

    bool ret_val = false;
    if ( ios.eof()) 
    {
        ret_val = true;
    }

    return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line arguments of type double
////////////////////////////////////////////////////////////////////////////////
template<>
inline bool
CmdArgReader::convertToT<double>( const std::string& element, double& val) 
{
    std::istringstream ios( element);
    ios >> val;

    bool ret_val = false;
    if ( ios.eof()) 
    {
        ret_val = true;
    }

    return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line arguments of type string
////////////////////////////////////////////////////////////////////////////////
template<>
inline bool
CmdArgReader::convertToT<std::string>( const std::string& element, 
                                      std::string& val)
{
    val = element;
    return true;
}

////////////////////////////////////////////////////////////////////////////////
//! Conversion function for command line arguments of type bool
////////////////////////////////////////////////////////////////////////////////
template<>
inline bool
CmdArgReader::convertToT<bool>( const std::string& element, bool& val) 
{
    // check if value is given as string-type { true | false }
    if ( "true" == element) 
    {
        val = true;
        return true;
    }
    else if ( "false" == element) 
    {
        val = false;
        return true;
    }
    // check if argument is given as integer { 0 | 1 }
    else 
    {
        int tmp;
        if ( convertToT<int>( element, tmp)) 
        {
            if ( 1 == tmp) 
            {
                val = true;
                return true;
            }
            else if ( 0 == tmp) 
            {
                val = false;
                return true;
            }
        }
    }

    return false;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the value of the command line argument with given name
//! @return A const handle to the requested argument. If the argument does
//!  not exist or if it is not from type T NULL is returned
//! @param T the type of the argument requested
//! @param name the name of the requested argument
////////////////////////////////////////////////////////////////////////////////
template<class T>
/*static*/ const T*
CmdArgReader::getArg( const std::string& name) 
{
    if( ! self) 
    {
        RUNTIME_EXCEPTION("CmdArgReader::getArg(): CmdArgReader not initialized.");
        return NULL;
    }

    return self->getArgHelper<T>( name);
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a command line argument with the given name exists
//! @return  true if a command line argument with name \a name exists,
//!          otherwise false
//! @param name  name of the command line argument in question
////////////////////////////////////////////////////////////////////////////////
/*static*/ inline bool 
CmdArgReader::existArg( const std::string& name) 
{
    if( ! self) 
    {
        RUNTIME_EXCEPTION("CmdArgReader::getArg(): CmdArgReader not initialized.");
        return false;
    }

    return self->existArgHelper( name);
}

////////////////////////////////////////////////////////////////////////////////
//! @brief Get the value of the command line argument with given name
//! @return A const handle to the requested argument. If the argument does
//!  not exist or if it is not from type T NULL is returned
//! @param T the type of the argument requested
//! @param name the name of the requested argument
////////////////////////////////////////////////////////////////////////////////
template<class T>
const T*
CmdArgReader::getArgHelper( const std::string& name) 
{
    // check if argument already processed and stored in correct type
    if ( args.end() != (iter = args.find( name))) 
    {
        if ( (*(iter->second.first)) == typeid( T) ) 
        {
            return (T*) iter->second.second;
        }
    }
    else 
    {
        T* tmp = new T;

        // check the array with unprocessed values
        if ( unprocessed.end() != (iter_unprocessed = unprocessed.find( name))) 
        {
            // try to "cast" the string to the type requested
            if ( convertToT< T >( iter_unprocessed->second, *tmp)) 
            {
                // add the token element pair to map of already converted values
                args[name] = std::make_pair( &(typeid( T)), (void*) tmp);

                return tmp;
            }
        }

        // not used while not inserted into the map -> cleanup
        delete tmp;
    }

    // failed, argument not available
    return NULL;
}

////////////////////////////////////////////////////////////////////////////////
//! Check if a command line argument with name \a name exists
//! @return true if a command line argument of name \a name exists, 
//!         otherwise false
//! @param name the name of the requested argument
////////////////////////////////////////////////////////////////////////////////
inline bool
CmdArgReader::existArgHelper( const std::string& name) const 
{
    bool ret_val = false;

    // check if argument already processed and stored in correct type
    if( args.end() != args.find( name)) 
    {
        ret_val = true;
    }
    else 
    {

        // check the array with unprocessed values
        if ( unprocessed.end() != unprocessed.find( name)) 
        {
            ret_val = true; 
        }
    }

    return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the original / raw argc program argument
////////////////////////////////////////////////////////////////////////////////
/*static*/ inline int&
CmdArgReader::getRArgc() 
{
    if( ! self) 
    {
        RUNTIME_EXCEPTION("CmdArgReader::getRArgc(): CmdArgReader not initialized.");
    }

    return rargc;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the original / raw argv program argument
////////////////////////////////////////////////////////////////////////////////
/*static*/ inline char**&
CmdArgReader::getRArgv() 
{
    if( ! self) 
    {
        RUNTIME_EXCEPTION("CmdArgReader::getRArgc(): CmdArgReader not initialized.");
    }

    return rargv;
}

// functions, exported (extern)

#endif // #ifndef _CMDARGREADER_H_




////////////////////////////////////////////////////////////////////////////////
// FILE 7/10: exception.h
// RELATIVE PATH: fdtd3d-cuda/exception.h
////////////////////////////////////////////////////////////////////////////////

/*
* Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
*
* Please refer to the NVIDIA end user license agreement (EULA) associated
* with this source code for terms and conditions that govern your use of
* this software. Any use, reproduction, disclosure, or distribution of
* this software and related documentation outside the terms of the EULA
* is strictly prohibited.
*
*/

/* CUda UTility Library */
#ifndef _EXCEPTION_H_
#define _EXCEPTION_H_

// includes, system
#include <exception>
#include <stdexcept>
#include <iostream>
#include <stdlib.h>

//! Exception wrapper.
//! @param Std_Exception Exception out of namespace std for easy typing.
template<class Std_Exception>
class Exception : public Std_Exception 
{
public:

    //! @brief Static construction interface
    //! @return Alwayss throws ( Located_Exception<Exception>)
    //! @param file file in which the Exception occurs
    //! @param line line in which the Exception occurs
    //! @param detailed details on the code fragment causing the Exception
    static void throw_it( const char* file, 
                          const int line,
                          const char* detailed = "-" );  

    //! Static construction interface
    //! @return Alwayss throws ( Located_Exception<Exception>)
    //! @param file file in which the Exception occurs
    //! @param line line in which the Exception occurs
    //! @param detailed details on the code fragment causing the Exception
    static void throw_it( const char* file, 
                          const int line,      
                          const std::string& detailed);  

    //! Destructor
    virtual ~Exception() throw(); 

private:

    //! Constructor, default (private)
    Exception(); 

    //! Constructor, standard
    //! @param str string returned by what()
    Exception( const std::string& str); 

};

////////////////////////////////////////////////////////////////////////////////
//! Exception handler function for arbitrary exceptions
//! @param ex exception to handle
////////////////////////////////////////////////////////////////////////////////
template<class Exception_Typ>
inline void
handleException( const Exception_Typ& ex) 
{
    std::cerr << ex.what() << std::endl;

    exit( EXIT_FAILURE);
}

//! Convenience macros

//! Exception caused by dynamic program behavior, e.g. file does not exist
#define RUNTIME_EXCEPTION( msg) \
    Exception<std::runtime_error>::throw_it( __FILE__, __LINE__, msg)

//! Logic exception in program, e.g. an assert failed
#define LOGIC_EXCEPTION( msg) \
    Exception<std::logic_error>::throw_it( __FILE__, __LINE__, msg)

//! Out of range exception
#define RANGE_EXCEPTION( msg) \
    Exception<std::range_error>::throw_it( __FILE__, __LINE__, msg)

////////////////////////////////////////////////////////////////////////////////
//! Implementation

// includes, system
#include <sstream>

////////////////////////////////////////////////////////////////////////////////
//! Static construction interface.
//! @param  Exception causing code fragment (file and line) and detailed infos.
////////////////////////////////////////////////////////////////////////////////
/*static*/ template<class Std_Exception>
void
Exception<Std_Exception>::
throw_it( const char* file, const int line, const char* detailed) 
{
    std::stringstream s;

    // Quiet heavy-weight but exceptions are not for 
    // performance / release versions
    s << "Exception in file '" << file << "' in line " << line << "\n"
      << "Detailed description: " << detailed << "\n";

    throw Exception( s.str());
}

////////////////////////////////////////////////////////////////////////////////
//! Static construction interface.
//! @param  Exception causing code fragment (file and line) and detailed infos.
////////////////////////////////////////////////////////////////////////////////
/*static*/ template<class Std_Exception>
void
Exception<Std_Exception>::
throw_it( const char* file, const int line, const std::string& msg) 
{
    throw_it( file, line, msg.c_str());
}

////////////////////////////////////////////////////////////////////////////////
//! Constructor, default (private).
////////////////////////////////////////////////////////////////////////////////
template<class Std_Exception>
Exception<Std_Exception>::Exception() :
 Exception("Unknown Exception.\n")
{ }

////////////////////////////////////////////////////////////////////////////////
//! Constructor, standard (private).
//! String returned by what().
////////////////////////////////////////////////////////////////////////////////
template<class Std_Exception>
Exception<Std_Exception>::Exception( const std::string& s) :
 Std_Exception( s)
{ }   

////////////////////////////////////////////////////////////////////////////////
//! Destructor
////////////////////////////////////////////////////////////////////////////////
template<class Std_Exception>
Exception<Std_Exception>::~Exception() throw() { }

// functions, exported

#endif // #ifndef _EXCEPTION_H_




////////////////////////////////////////////////////////////////////////////////
// FILE 8/10: main.cu
// RELATIVE PATH: fdtd3d-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */


#include <iostream>
#include <iomanip>
#include "FDTD3dReference.h"
#include "FDTD3dGPU.h"
#include "shrUtils.h"
#include "cmd_arg_reader.h"

// Forward declarations
bool runTest(int argc, const char **argv);
void showHelp(const int argc, const char **argv);

int main(int argc, char **argv)
{
  // Check help flag
  if (shrCheckCmdLineFlag(argc, (const char **)argv, "help")) {
    shrLog("Displaying help on console\n");
    showHelp(argc, (const char **)argv);
    return 0;
  } 
  // Execute
  bool bTestResult = runTest(argc, (const char **)argv);

  // Finish
  if (bTestResult == true)
    printf("PASS\n");
  else
    printf("FAIL\n");

  return 0;
}

void showHelp(const int argc, const char **argv)
{
  if (argc > 0)
    std::cout << std::endl << argv[0] << std::endl;
  std::cout << std::endl << "Syntax:" << std::endl;
  std::cout << std::left;
  std::cout << "    " << std::setw(20) << "--dimx=<N>" << "Specify number of elements in x direction (excluding halo)" << std::endl;
  std::cout << "    " << std::setw(20) << "--dimy=<N>" << "Specify number of elements in y direction (excluding halo)" << std::endl;
  std::cout << "    " << std::setw(20) << "--dimz=<N>" << "Specify number of elements in z direction (excluding halo)" << std::endl;
  std::cout << "    " << std::setw(20) << "--radius=<N>" << "Specify radius of stencil" << std::endl;
  std::cout << "    " << std::setw(20) << "--timesteps=<N>" << "Specify number of timesteps" << std::endl;
  std::cout << "    " << std::setw(20) << "--noprompt" << "Skip prompt before exit" << std::endl;
  std::cout << std::endl;
}

bool runTest(int argc, const char **argv)
{
  bool ok = true;

  float *host_output;
  float *device_output;
  float *input;
  float *coeff;

  int defaultDim;
  int dimx;
  int dimy;
  int dimz;
  int outerDimx;
  int outerDimy;
  int outerDimz;
  int radius;
  int timesteps;
  size_t volumeSize;
  memsize_t memsize = MEMORY_SIZE;

  const float lowerBound = 0.0f;
  const float upperBound = 1.0f;

  // Determine default dimensions
  if (ok)
  {
    // We can never use all the memory so to keep things simple we aim to
    // use around half the total memory
    memsize /= 2;

    // Most of our memory use is taken up by the input and output buffers -
    // two buffers of equal size - and for simplicity the volume is a cube:
    //   dim = floor( (N/2)^(1/3) )
    defaultDim = (int)floor(pow((memsize / (2.0 * sizeof(float))), 1.0/3.0));

    // By default, make the volume edge size an integer multiple of 128B to
    // improve performance by coalescing memory accesses, in a real
    // application it would make sense to pad the lines accordingly
    int roundTarget = 128 / sizeof(float);
    defaultDim = defaultDim / roundTarget * roundTarget;
    defaultDim -= k_radius_default * 2;

    // Check dimension is valid
    if (defaultDim < k_dim_min)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -1000, STDERROR);
      shrLog("\tinsufficient device memory (maximum volume on device is %d, must be between %d and %d).\n", defaultDim, k_dim_min, k_dim_max);
      ok = false;
    }

    else if (defaultDim > k_dim_max)
    {
      defaultDim = k_dim_max;
    }
  }

  // For QA testing, override default volume size
  if (ok)
  {
    if (shrCheckCmdLineFlag(argc, argv, "qatest"))
    {
      defaultDim = MIN(defaultDim, k_dim_qa);
    }
  }

  // Parse command line arguments
  if (ok)
  {
    char *dim = 0;
    if (shrGetCmdLineArgumentstr(argc, argv, "dimx", &dim))
    {
      dimx = (int)atoi(dim);
      if (dimx < k_dim_min || dimx > k_dim_max)
      {
        shrLogEx(LOGBOTH | ERRORMSG, -1001, STDERROR);
        shrLog("\tdimx out of range (%d requested, must be between %d and %d), see header files for details.\n", dimx, k_dim_min, k_dim_max);
        ok = false;
      }
    }
    else
    {
      dimx = defaultDim;
    }
    if (shrGetCmdLineArgumentstr(argc, argv, "dimy", &dim))
    {
      dimy = (int)atoi(dim);
      if (dimy < k_dim_min || dimy > k_dim_max)
      {
        shrLogEx(LOGBOTH | ERRORMSG, -1002, STDERROR);
        shrLog("\tdimy out of range (%d requested, must be between %d and %d), see header files for details.\n", dimy, k_dim_min, k_dim_max);
        ok = false;
      }
    }
    else
    {
      dimy = defaultDim;
    }
    if (shrGetCmdLineArgumentstr(argc, argv, "dimz", &dim))
    {
      dimz = (int)atoi(dim);
      if (dimz < k_dim_min || dimz > k_dim_max)
      {
        shrLogEx(LOGBOTH | ERRORMSG, -1003, STDERROR);
        shrLog("\tdimz out of range (%d requested, must be between %d and %d), see header files for details.\n", dimz, k_dim_min, k_dim_max);
        ok = false;
      }
    }
    else
    {
      dimz = defaultDim;
    }

    radius = k_radius_default;

    if (shrGetCmdLineArgumentstr(argc, argv, "timesteps", &dim))
    {
      timesteps = (int)atoi(dim);
      if (timesteps < k_timesteps_min || radius >= k_timesteps_max)
      {
        shrLogEx(LOGBOTH | ERRORMSG, -1005, STDERROR);
        shrLog("\ttimesteps out of range (%d requested, must be between %d and %d), see header files for details.\n", timesteps, k_timesteps_min, k_timesteps_max);
        ok = false;
      }
    }
    else
    {
      timesteps = k_timesteps_default;
    }
    if (dim)
      free(dim);
  }

  // Determine volume size
  if (ok)
  {
    outerDimx = dimx + 2 * radius;
    outerDimy = dimy + 2 * radius;
    outerDimz = dimz + 2 * radius;
    volumeSize = outerDimx * outerDimy * outerDimz;
  }

  // Allocate memory
  if (ok)
  {
    shrLog(" calloc host_output\n");
    if ((host_output = (float *)calloc(volumeSize, sizeof(float))) == NULL)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -1006, STDERROR);
      shrLog("\tInsufficient memory for host_output calloc, please try a smaller volume (use --help for syntax).\n");
      ok = false;
    }
  }
  if (ok)
  {
    shrLog(" malloc input\n");
    if ((input = (float *)malloc(volumeSize * sizeof(float))) == NULL)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -1007, STDERROR);
      shrLog("\tInsufficient memory for input malloc, please try a smaller volume (use --help for syntax).\n");
      ok = false;
    }
  }
  if (ok)
  {
    shrLog(" malloc coeff\n");
    if ((coeff = (float *)malloc((radius + 1) * sizeof(float))) == NULL)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -1008, STDERROR);
      shrLog("\tInsufficient memory for coeff malloc, please try a smaller volume (use --help for syntax).\n");
      ok = false;
    }
  }

  // Create coefficients
  if (ok)
  {
    for (int i = 0 ; i <= radius ; i++)
    {
      coeff[i] = 0.1f;
    }
  }

  // Generate data
  if (ok)
  {
    shrLog(" generateRandomData\n\n");
    generateRandomData(input, outerDimx, outerDimy, outerDimz, lowerBound, upperBound);
  }

  if (ok)
  {
    shrLog("FDTD on %d x %d x %d volume with symmetric filter radius %d for %d timesteps...\n\n", dimx, dimy, dimz, radius, timesteps);
  }

  // Execute on the host
  if (ok)
  {
    shrLog("fdtdReference...\n");
    ok = fdtdReference(host_output, input, coeff, dimx, dimy, dimz, radius, timesteps);
    shrLog("fdtdReference complete\n");
  }

  // Allocate memory
  if (ok)
  {
    shrLog(" calloc device_output\n");
    if ((device_output = (float *)calloc(volumeSize, sizeof(float))) == NULL)
    {
      shrLogEx(LOGBOTH | ERRORMSG, -1009, STDERROR);
      shrLog("\tInsufficient memory for device output calloc, please try a smaller volume (use --help for syntax).\n");
      ok = false;
    }
  }

  // Execute on the device
  if (ok)
  {
    shrLog("fdtdGPU...\n");
    ok = fdtdGPU(device_output, input, coeff, dimx, dimy, dimz, radius, timesteps, argc, argv);
    shrLog("fdtdGPU complete\n");
  }

  // Compare the results
  if (ok)
  {
    float tolerance = 0.0001f;
    shrLog("\nCompareData (tolerance %f)...\n", tolerance);
    ok = compareData(device_output, host_output, dimx, dimy, dimz, radius, tolerance);
  }

  if (ok)
  {
    if (input) free(input);
    if (coeff) free(coeff);
    if (host_output) free(host_output);
    if (device_output) free(device_output);
  }
  return ok;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/10: shrUtils.cu
// RELATIVE PATH: fdtd3d-cuda/shrUtils.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 *
 * Please refer to the NVIDIA end user license agreement (EULA) associated
 * with this source code for terms and conditions that govern your use of
 * this software. Any use, reproduction, disclosure, or distribution of
 * this software and related documentation outside the terms of the EULA
 * is strictly prohibited.
 *
 */

// *********************************************************************
// Generic Utilities for NVIDIA GPU Computing SDK 
// *********************************************************************

// includes
#include <stdio.h>
#include <string.h>
#include <iostream>
#include <string>
#include <vector>
#include <fstream>
#include <stdio.h>
#include "shrUtils.h"
#include "cmd_arg_reader.h"

using namespace std;

// size of PGM file header 
const unsigned int PGMHeaderSize = 0x40;
#define MIN_EPSILON_ERROR 1e-3f

// Deallocate memory allocated within shrUtils
// *********************************************************************
void shrFree(void* ptr) 
{
  if( NULL != ptr) free( ptr);
}

// Helper function to init data arrays 
// *********************************************************************
void shrFillArray(float* pfData, int iSize)
{
  int i; 
  const float fScale = 1.0f / (float)RAND_MAX;
  for (i = 0; i < iSize; ++i) 
  {
    pfData[i] = fScale * rand();
  }
}

// Helper function to print data arrays 
// *********************************************************************
void shrPrintArray(float* pfData, int iSize)
{
  int i;
  for (i = 0; i < iSize; ++i) 
  {
    shrLog("%d: %.3f\n", i, pfData[i]);
  }
}


// Optional LogFileName Override function
// *********************************************************************
char* cLogFilePathAndName = NULL;
void shrSetLogFileName (const char* cOverRideName)
{
  if( cLogFilePathAndName != NULL ) {
    free(cLogFilePathAndName);
  }
  cLogFilePathAndName = (char*) malloc(strlen(cOverRideName) + 1);
#ifdef WIN32
  strcpy_s(cLogFilePathAndName, strlen(cOverRideName) + 1, cOverRideName);
#else
  strcpy(cLogFilePathAndName, cOverRideName);
#endif
  return;
}

// Function to log standardized information to console, file or both
// *********************************************************************
static int shrLogV(int iLogMode, int iErrNum, const char* cFormatString, va_list vaArgList)
{
  static FILE* pFileStream0 = NULL;
  static FILE* pFileStream1 = NULL;
  size_t szNumWritten = 0;
  char cFileMode [3];

  // if the sample log file is closed and the call includes a "write-to-file", open file for writing
  if ((pFileStream0 == NULL) && (iLogMode & LOGFILE))
  {
    // if the default filename has not been overriden, set to default
    if (cLogFilePathAndName == NULL)
    {
      shrSetLogFileName(DEFAULTLOGFILE); 
    }

#ifdef _WIN32   // Windows version
    // set the file mode
    if (iLogMode & APPENDMODE)  // append to prexisting file contents
    {
      sprintf_s (cFileMode, 3, "a+");  
    }
    else                        // replace prexisting file contents
    {
      sprintf_s (cFileMode, 3, "w"); 
    }

    // open the individual sample log file in the requested mode
    errno_t err = fopen_s(&pFileStream0, cLogFilePathAndName, cFileMode);

    // if error on attempt to open, be sure the file is null or close it, then return negative error code            
    if (err != 0)
    {
      if (pFileStream0)
      {
        fclose (pFileStream0);
      }
      iLogMode = LOGCONSOLE; // if we can't open a file, we will still output to the console window
    }
#else           // Linux & Mac version
    // set the file mode
    if (iLogMode & APPENDMODE)  // append to prexisting file contents
    {
      sprintf (cFileMode, "a+");  
    }
    else                        // replace prexisting file contents
    {
      sprintf (cFileMode, "w"); 
    }

    // open the file in the requested mode
    if ((pFileStream0 = fopen(cLogFilePathAndName, cFileMode)) == 0)
    {
      // if error on attempt to open, be sure the file is null or close it, then return negative error code
      if (pFileStream0)
      {
        fclose (pFileStream0);
      }
      iLogMode = LOGCONSOLE; // if we can't open a file, we will still output to the console window
    }
#endif
  }

  // if the master log file is closed and the call incudes a "write-to-file" and MASTER, open master logfile file for writing
  if ((pFileStream1 == NULL) && (iLogMode & LOGFILE) && (iLogMode & MASTER))
  {
#ifdef _WIN32   // Windows version
    // open the master log file in append mode
    errno_t err = fopen_s(&pFileStream1, MASTERLOGFILE, "a+");

    // if error on attempt to open, be sure the file is null or close it, then return negative error code
    if (err != 0)
    {
      if (pFileStream1)
      {
        fclose (pFileStream1);
        pFileStream1 = NULL;
      }
      iLogMode = LOGCONSOLE;  // Force to LOGCONSOLE only since the file stream is invalid
      //        return -err;
    }
#else           // Linux & Mac version

    // open the file in the requested mode
    if ((pFileStream1 = fopen(MASTERLOGFILE, "a+")) == 0)
    {
      // if error on attempt to open, be sure the file is null or close it, then return negative error code
      if (pFileStream1)
      {
        fclose (pFileStream1);
        pFileStream1 = NULL;
      }
      iLogMode = LOGCONSOLE;  // Force to LOGCONSOLE only since the file stream is invalid
      //              return -1;
    }
#endif

    // If master log file length has become excessive, empty/reopen
    if (iLogMode != LOGCONSOLE)
    {
      fseek(pFileStream1, 0L, SEEK_END);            
      if (ftell(pFileStream1) > 50000L)
      {
        fclose (pFileStream1);
#ifdef _WIN32   // Windows version
        fopen_s(&pFileStream1, MASTERLOGFILE, "w");
#else
        pFileStream1 = fopen(MASTERLOGFILE, "w");
#endif
      }
    }
  }

  // Handle special Error Message code
  if (iLogMode & ERRORMSG)  
  {   
    // print string to console if flagged
    if (iLogMode & LOGCONSOLE) 
    {
      szNumWritten = printf ("\n !!! Error # %i at ", iErrNum);                           // console 
    }
    // print string to file if flagged
    if (iLogMode & LOGFILE) 
    {
      szNumWritten = fprintf (pFileStream0, "\n !!! Error # %i at ", iErrNum);            // sample log file
    }
  }

  // Vars used for variable argument processing
  const char*     pStr; 
  const char*     cArg;
  int             iArg;
  double          dArg;
  unsigned int    uiArg;
  std::string sFormatSpec;
  const std::string sFormatChars = " -+#0123456789.dioufnpcsXxEeGgAa";
  const std::string sTypeChars = "dioufnpcsXxEeGgAa";
  char cType = 'c';

  // Start at the head of the string and scan to the null at the end
  for (pStr = cFormatString; *pStr; ++pStr)
  {
    // Check if the current character is not a formatting specifier ('%') 
    if (*pStr != '%')
    {
      // character is not '%', so print it verbatim to console and/or files as flagged
      if (iLogMode & LOGCONSOLE) 
      {
        szNumWritten = putc(*pStr, stdout);                                             // console 
      }
      if (iLogMode & LOGFILE)    
      {
        szNumWritten  = putc(*pStr, pFileStream0);                                      // sample log file
        if (iLogMode & MASTER)                          
        {
          szNumWritten = putc(*pStr, pFileStream1);                                   // master log file
        }
      }
    } 
    else 
    {
      // character is '%', so skip over it and read the full format specifier for the argument
      ++pStr;
      sFormatSpec = '%';

      // special handling for string of %%%%
      bool bRepeater = (*pStr == '%');
      if (bRepeater)
      {
        cType = '%';
      }

      // chars after the '%' are part of format if on list of constants... scan until that isn't true or NULL is found
      while (pStr && ((sFormatChars.find(*pStr) != string::npos) || bRepeater))    
      {
        sFormatSpec += *pStr;

        // If the char is a type specifier, trap it and stop scanning
        // (a type specifier char is always the last in the format except for string of %%%)
        if (sTypeChars.find(*pStr) != string::npos)    
        {
          cType = *pStr;
          break;                                      
        }

        // Special handling for string of %%%
        // If a string of %%% was started and then it ends, break (There won't be a typical type specifier)
        if (bRepeater && (*pStr != '%'))
        {
          break;
        }

        pStr++;
      }

      // Now handle the arg according to type 
      switch (cType)
      {
        case '%':   // special handling for string of %%%%
          {
            if (iLogMode & LOGCONSOLE) 
            {
              szNumWritten = printf(sFormatSpec.c_str());                             // console 
            }
            if (iLogMode & LOGFILE)
            {
              szNumWritten = fprintf (pFileStream0, sFormatSpec.c_str());             // sample log file
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = fprintf(pFileStream1, sFormatSpec.c_str());         // master log file
              }
            }
            continue;
          }
        case 'c':   // single byte char
        case 's':   // string of single byte chars
          {
            // Set cArg as the next value in list and print to console and/or files if flagged
            cArg = va_arg(vaArgList, char*);
            if (iLogMode & LOGCONSOLE) 
            {
              szNumWritten = printf(sFormatSpec.c_str(), cArg);                       // console 
            }
            if (iLogMode & LOGFILE)
            {
              szNumWritten = fprintf (pFileStream0, sFormatSpec.c_str(), cArg);       // sample log file
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = fprintf(pFileStream1, sFormatSpec.c_str(), cArg);   // master log file
              }
            }
            continue;
          }
        case 'd':   // signed decimal integer 
        case 'i':   // signed decimal integer 
          {
            // set iArg as the next value in list and print to console and/or files if flagged
            iArg = va_arg(vaArgList, int);
            if (iLogMode & LOGCONSOLE) 
            {
              szNumWritten = printf(sFormatSpec.c_str(), iArg);                       // console 
            }
            if (iLogMode & LOGFILE)
            {
              szNumWritten = fprintf (pFileStream0, sFormatSpec.c_str(), iArg);       // sample log file  
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = fprintf(pFileStream1, sFormatSpec.c_str(), iArg);   // master log file
              }
            }
            continue;
          }
        case 'u':   // unsigned decimal integer 
        case 'o':   // unsigned octal integer 
        case 'x':   // unsigned hexadecimal integer using "abcdef"
        case 'X':   // unsigned hexadecimal integer using "ABCDEF"
          {
            // set uiArg as the next value in list and print to console and/or files if flagged
            uiArg = va_arg(vaArgList, unsigned int);
            if (iLogMode & LOGCONSOLE)                                                  
            {
              szNumWritten = printf(sFormatSpec.c_str(), uiArg);                      // console 
            }
            if (iLogMode & LOGFILE)
            {
              szNumWritten = fprintf (pFileStream0, sFormatSpec.c_str(), uiArg);      // sample log file
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = fprintf(pFileStream1, sFormatSpec.c_str(), uiArg);  // master log file
              }
            }
            continue;
          }
        case 'f':   // float/double
        case 'e':   // scientific double/float
        case 'E':   // scientific double/float
        case 'g':   // scientific double/float
        case 'G':   // scientific double/float
        case 'a':   // signed hexadecimal double precision float
        case 'A':   // signed hexadecimal double precision float
          {
            // set dArg as the next value in list and print to console and/or files if flagged
            dArg = va_arg(vaArgList, double);
            if (iLogMode & LOGCONSOLE) 
            {
              szNumWritten = printf(sFormatSpec.c_str(), dArg);                       // console 
            }
            if (iLogMode & LOGFILE)
            {
              szNumWritten = fprintf (pFileStream0, sFormatSpec.c_str(), dArg);       // sample log file
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = fprintf(pFileStream1, sFormatSpec.c_str(), dArg);   // master log file
              }
            }
            continue;
          }
        default: 
          {
            // print arg of unknown/unsupported type to console and/or file if flagged
            if (iLogMode & LOGCONSOLE)                          // console 
            {
              szNumWritten = putc(*pStr, stdout);
            }
            if (iLogMode & LOGFILE)    
            {
              szNumWritten  = putc(*pStr, pFileStream0);      // sample log file
              if (iLogMode & MASTER)                          
              {
                szNumWritten  = putc(*pStr, pFileStream1);  // master log file
              }
            }
          }
      }
    }
  }

  // end the sample log with a horizontal line if closing
  if (iLogMode & CLOSELOG) 
  {
    if (iLogMode & LOGCONSOLE) 
    {
      printf(HDASHLINE);
    }
    if (iLogMode & LOGFILE)
    {
      fprintf(pFileStream0, HDASHLINE);
    }
  }

  // flush console and/or file buffers if updated
  if (iLogMode & LOGCONSOLE) 
  {
    fflush(stdout);
  }
  if (iLogMode & LOGFILE)
  {
    fflush (pFileStream0);

    // if the master log file has been updated, flush it too
    if (iLogMode & MASTER)
    {
      fflush (pFileStream1);
    }
  }

  // If the log file is open and the caller requests "close file", then close and NULL file handle
  if ((pFileStream0) && (iLogMode & CLOSELOG))
  {
    fclose (pFileStream0);
    pFileStream0 = NULL;
  }
  if ((pFileStream1) && (iLogMode & CLOSELOG))
  {
    fclose (pFileStream1);
    pFileStream1 = NULL;
  }

  // return error code or OK 
  if (iLogMode & ERRORMSG)
  {
    return iErrNum;
  }
  else 
  {
    return 0;
  }
}

// Function to log standardized information to console, file or both
// *********************************************************************
int shrLogEx(int iLogMode = LOGCONSOLE, int iErrNum = 0, const char* cFormatString = "", ...)
{
  va_list vaArgList;

  // Prepare variable agument list 
  va_start(vaArgList, cFormatString);
  int ret = shrLogV(iLogMode, iErrNum, cFormatString, vaArgList);

  // end variable argument handler
  va_end(vaArgList);

  return ret;
}

// Function to log standardized information to console, file or both
// *********************************************************************
int shrLog(const char* cFormatString = "", ...)
{
  va_list vaArgList;

  // Prepare variable agument list 
  va_start(vaArgList, cFormatString);
  int ret = shrLogV(LOGBOTH, 0, cFormatString, vaArgList);

  // end variable argument handler
  va_end(vaArgList);

  return ret;
}

//////////////////////////////////////////////////////////////////////////////
//! Find the path for a file assuming that
//! files are found in the searchPath.
//!
//! @return the path if succeeded, otherwise 0
//! @param filename         name of the file
//! @param executable_path  optional absolute path of the executable
//////////////////////////////////////////////////////////////////////////////
char* shrFindFilePath(const char* filename, const char* executable_path) 
{
  // <executable_name> defines a variable that is replaced with the name of the executable

  // Typical relative search paths to locate needed companion files (e.g. sample input data, or JIT source files)
  // The origin for the relative search may be the .exe file, a .bat file launching an .exe, a browser .exe launching the .exe or .bat, etc
  const char* searchPath[] = 
  {
    "./",                                       // same dir 
    "./data/",                                  // "/data/" subdir 
    "./src/",                                   // "/src/" subdir
    "./src/<executable_name>/data/",            // "/src/<executable_name>/data/" subdir 
    "./inc/",                                   // "/inc/" subdir
    "../",                                      // up 1 in tree 
    "../data/",                                 // up 1 in tree, "/data/" subdir 
    "../src/",                                  // up 1 in tree, "/src/" subdir 
    "../inc/",                                  // up 1 in tree, "/inc/" subdir 
    "../OpenCL/src/<executable_name>/",         // up 1 in tree, "/OpenCL/src/<executable_name>/" subdir 
    "../OpenCL/src/<executable_name>/data/",    // up 1 in tree, "/OpenCL/src/<executable_name>/data/" subdir 
    "../OpenCL/src/<executable_name>/src/",     // up 1 in tree, "/OpenCL/src/<executable_name>/src/" subdir 
    "../OpenCL/src/<executable_name>/inc/",     // up 1 in tree, "/OpenCL/src/<executable_name>/inc/" subdir 
    "../C/src/<executable_name>/",              // up 1 in tree, "/C/src/<executable_name>/" subdir 
    "../C/src/<executable_name>/data/",         // up 1 in tree, "/C/src/<executable_name>/data/" subdir 
    "../C/src/<executable_name>/src/",          // up 1 in tree, "/C/src/<executable_name>/src/" subdir 
    "../C/src/<executable_name>/inc/",          // up 1 in tree, "/C/src/<executable_name>/inc/" subdir 
    "../DirectCompute/src/<executable_name>/",      // up 1 in tree, "/DirectCompute/src/<executable_name>/" subdir 
    "../DirectCompute/src/<executable_name>/data/", // up 1 in tree, "/DirectCompute/src/<executable_name>/data/" subdir 
    "../DirectCompute/src/<executable_name>/src/",  // up 1 in tree, "/DirectCompute/src/<executable_name>/src/" subdir 
    "../DirectCompute/src/<executable_name>/inc/",  // up 1 in tree, "/DirectCompute/src/<executable_name>/inc/" subdir 
    "../../",                                   // up 2 in tree 
    "../../data/",                              // up 2 in tree, "/data/" subdir 
    "../../src/",                               // up 2 in tree, "/src/" subdir 
    "../../inc/",                               // up 2 in tree, "/inc/" subdir 
    "../../../",                                // up 3 in tree 
    "../../../src/<executable_name>/",          // up 3 in tree, "/src/<executable_name>/" subdir 
    "../../../src/<executable_name>/data/",     // up 3 in tree, "/src/<executable_name>/data/" subdir 
    "../../../src/<executable_name>/src/",      // up 3 in tree, "/src/<executable_name>/src/" subdir 
    "../../../src/<executable_name>/inc/",      // up 3 in tree, "/src/<executable_name>/inc/" subdir 
    "../../../sandbox/<executable_name>/",      // up 3 in tree, "/sandbox/<executable_name>/" subdir
    "../../../sandbox/<executable_name>/data/", // up 3 in tree, "/sandbox/<executable_name>/data/" subdir
    "../../../sandbox/<executable_name>/src/",  // up 3 in tree, "/sandbox/<executable_name>/src/" subdir
    "../../../sandbox/<executable_name>/inc/"   // up 3 in tree, "/sandbox/<executable_name>/inc/" subdir
  };

  // Extract the executable name
  std::string executable_name;
  if (executable_path != 0) 
  {
    executable_name = std::string(executable_path);

#ifdef _WIN32        
    // Windows path delimiter
    size_t delimiter_pos = executable_name.find_last_of('\\');        
    executable_name.erase(0, delimiter_pos + 1);

    if (executable_name.rfind(".exe") != string::npos)
    {
      // we strip .exe, only if the .exe is found
      executable_name.resize(executable_name.size() - 4);        
    }
#else
    // Linux & OSX path delimiter
    size_t delimiter_pos = executable_name.find_last_of('/');        
    executable_name.erase(0,delimiter_pos+1);
#endif

  }

  // Loop over all search paths and return the first hit
  for( unsigned int i = 0; i < sizeof(searchPath)/sizeof(char*); ++i )
  {
    std::string path(searchPath[i]);        
    size_t executable_name_pos = path.find("<executable_name>");

    // If there is executable_name variable in the searchPath 
    // replace it with the value
    if(executable_name_pos != std::string::npos)
    {
      if(executable_path != 0) 
      {
        path.replace(executable_name_pos, strlen("<executable_name>"), executable_name);

      } 
      else 
      {
        // Skip this path entry if no executable argument is given
        continue;
      }
    }

    // Test if the file exists
    path.append(filename);
    std::fstream fh(path.c_str(), std::fstream::in);
    if (fh.good())
    {
      // File found
      // returning an allocated array here for backwards compatibility reasons
      char* file_path = (char*) malloc(path.length() + 1);
#ifdef _WIN32  
      strcpy_s(file_path, path.length() + 1, path.c_str());
#else
      strcpy(file_path, path.c_str());
#endif                
      return file_path;
    }
  }    

  // File not found
  return 0;
}

//////////////////////////////////////////////////////////////////////////////
//! Read file \filename and return the data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//////////////////////////////////////////////////////////////////////////////
template<class T>
  shrBOOL
shrReadFile( const char* filename, T** data, unsigned int* len, bool verbose) 
{
  // check input arguments
  ARGCHECK(NULL != filename);
  ARGCHECK(NULL != len);

  // intermediate storage for the data read
  std::vector<T>  data_read;

  // open file for reading
  std::fstream fh( filename, std::fstream::in);
  // check if filestream is valid
  if(!fh.good()) 
  {
    if (verbose)
      std::cerr << "shrReadFile() : Opening file failed." << std::endl;
    return shrFALSE;
  }

  // read all data elements 
  T token;
  while( fh.good()) 
  {
    fh >> token;   
    data_read.push_back( token);
  }

  // the last element is read twice
  data_read.pop_back();

  // check if reading result is consistent
  if( ! fh.eof()) 
  {
    if (verbose)
      std::cerr << "WARNING : readData() : reading file might have failed." 
        << std::endl;
  }

  fh.close();

  // check if the given handle is already initialized
  if( NULL != *data) 
  {
    if( *len != data_read.size()) 
    {
      std::cerr << "shrReadFile() : Initialized memory given but "
        << "size  mismatch with signal read "
        << "(data read / data init = " << (unsigned int)data_read.size()
        <<  " / " << *len << ")" << std::endl;

      return shrFALSE;
    }
  }
  else 
  {
    // allocate storage for the data read
    *data = (T*) malloc( sizeof(T) * data_read.size());
    // store signal size
    *len = static_cast<unsigned int>( data_read.size());
  }

  // copy data
  memcpy( *data, &data_read.front(), sizeof(T) * data_read.size());

  return shrTRUE;
}

//////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename 
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
//////////////////////////////////////////////////////////////////////////////
template<class T>
  shrBOOL
shrWriteFile( const char* filename, const T* data, unsigned int len,
    const T epsilon, bool verbose) 
{
  ARGCHECK(NULL != filename);
  ARGCHECK(NULL != data);

  // open file for writing
  std::fstream fh( filename, std::fstream::out);
  // check if filestream is valid
  if(!fh.good()) 
  {
    if (verbose)
      std::cerr << "shrWriteFile() : Opening file failed." << std::endl;
    return shrFALSE;
  }

  // first write epsilon
  fh << "# " << epsilon << "\n";

  // write data
  for( unsigned int i = 0; (i < len) && (fh.good()); ++i) 
  {
    fh << data[i] << ' ';
  }

  // Check if writing succeeded
  if( ! fh.good()) 
  {
    if (verbose)
      std::cerr << "shrWriteFile() : Writing file failed." << std::endl;
    return shrFALSE;
  }

  // file ends with nl
  fh << std::endl;

  return shrTRUE;
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg single precision floating point data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFilef( const char* filename, float** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg double precision floating point data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFiled( const char* filename, double** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg integer data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFilei( const char* filename, int** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg unsigned integer data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFileui( const char* filename, unsigned int** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg char / byte data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFileb( const char* filename, char** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Read file \filename containg unsigned char / byte data 
//! @return shrTRUEif reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrReadFileub( const char* filename, unsigned char** data, unsigned int* len, bool verbose) 
{
  return shrReadFile( filename, data, len, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for single precision floating point data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFilef( const char* filename, const float* data, unsigned int len,
    const float epsilon, bool verbose) 
{
  return shrWriteFile( filename, data, len, epsilon, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for double precision floating point data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFiled( const char* filename, const double* data, unsigned int len,
    const double epsilon, bool verbose) 
{
  return shrWriteFile( filename, data, len, epsilon, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for integer data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFilei( const char* filename, const int* data, unsigned int len, bool verbose) 
{
  return shrWriteFile( filename, data, len, 0, verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for unsigned integer data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFileui( const char* filename,const unsigned int* data,unsigned int len, bool verbose)
{
  return shrWriteFile( filename, data, len, static_cast<unsigned int>(0), verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for byte / char data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFileb( const char* filename, const char* data, unsigned int len, bool verbose) 
{  
  return shrWriteFile( filename, data, len, static_cast<char>(0), verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for byte / char data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFileub( const char* filename, const unsigned char* data, 
    unsigned int len, bool verbose) 
{  
  return shrWriteFile( filename, data, len, static_cast<unsigned char>(0), verbose);
}

////////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename for unsigned byte / char data
//! @return shrTRUEif writing the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrWriteFileb( const char* filename,const unsigned char* data,unsigned int len, bool verbose)
{
  return shrWriteFile( filename, data, len, static_cast<unsigned char>(0), verbose);
}

//////////////////////////////////////////////////////////////////////////////
//! Load PGM or PPM file
//! @note if data == NULL then the necessary memory is allocated in the 
//!       function and w and h are initialized to the size of the image
//! @return shrTRUE if the file loading succeeded, otherwise shrFALSE
//! @param file        name of the file to load
//! @param data        handle to the memory for the image file data
//! @param w        width of the image
//! @param h        height of the image
//! @param channels number of channels in image
//////////////////////////////////////////////////////////////////////////////
shrBOOL loadPPM(const char* file, unsigned char** data, 
    unsigned int *w, unsigned int *h, unsigned int *channels) 
{
  FILE* fp = 0;

#ifdef _WIN32
  // open the file for binary read
  errno_t err;
  if ((err = fopen_s(&fp, file, "rb")) != 0)
#else
    // open the file for binary read
    if ((fp = fopen(file, "rb")) == 0)
#endif
    {
      // if error on attempt to open, be sure the file is null or close it, then return negative error code
      if (fp)
      {
        fclose (fp);
      }
      std::cerr << "loadPPM() : Failed to open file: " << file << std::endl;
      return shrFALSE;
    }

  // check header
  char header[PGMHeaderSize];
  if ((fgets( header, PGMHeaderSize, fp) == NULL) && ferror(fp))
  {
    if (fp)
    {
      fclose (fp);
    }
    std::cerr << "loadPPM() : File is not a valid PPM or PGM image" << std::endl;
    *channels = 0;
    return shrFALSE;
  }

  if (strncmp(header, "P5", 2) == 0)
  {
    *channels = 1;
  }
  else if (strncmp(header, "P6", 2) == 0)
  {
    *channels = 3;
  }
  else
  {
    std::cerr << "loadPPM() : File is not a PPM or PGM image" << std::endl;
    *channels = 0;
    return shrFALSE;
  }

  // parse header, read maxval, width and height
  unsigned int width = 0;
  unsigned int height = 0;
  unsigned int maxval = 0;
  unsigned int i = 0;
  while(i < 3) 
  {
    if ((fgets(header, PGMHeaderSize, fp) == NULL) && ferror(fp))
    {
      if (fp)
      {
        fclose (fp);
      }
      std::cerr << "loadPPM() : File is not a valid PPM or PGM image" << std::endl;
      return shrFALSE;
    }
    if(header[0] == '#') continue;

#ifdef _WIN32
    if(i == 0) 
    {
      i += sscanf_s(header, "%u %u %u", &width, &height, &maxval);
    }
    else if (i == 1) 
    {
      i += sscanf_s(header, "%u %u", &height, &maxval);
    }
    else if (i == 2) 
    {
      i += sscanf_s(header, "%u", &maxval);
    }
#else
    if(i == 0) 
    {
      i += sscanf(header, "%u %u %u", &width, &height, &maxval);
    }
    else if (i == 1) 
    {
      i += sscanf(header, "%u %u", &height, &maxval);
    }
    else if (i == 2) 
    {
      i += sscanf(header, "%u", &maxval);
    }
#endif
  }

  // check if given handle for the data is initialized
  if(NULL != *data) 
  {
    if (*w != width || *h != height) 
    {
      fclose(fp);
      std::cerr << "loadPPM() : Invalid image dimensions." << std::endl;
      return shrFALSE;
    }
  } 
  else 
  {
    *data = (unsigned char*)malloc( sizeof(unsigned char) * width * height * *channels);
    *w = width;
    *h = height;
  }

  // read and close file
  if (fread(*data, sizeof(unsigned char), width * height * *channels, fp) != width * height * *channels)
  {
    fclose(fp);
    std::cerr << "loadPPM() : Invalid image." << std::endl;
    return shrFALSE;
  }
  fclose(fp);

  return shrTRUE;
}

//////////////////////////////////////////////////////////////////////////////
//! Write / Save PPM or PGM file
//! @note Internal usage only
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
//////////////////////////////////////////////////////////////////////////////  
shrBOOL savePPM( const char* file, unsigned char *data, 
    unsigned int w, unsigned int h, unsigned int channels) 
{
  ARGCHECK(NULL != data);
  ARGCHECK(w > 0);
  ARGCHECK(h > 0);

  std::fstream fh( file, std::fstream::out | std::fstream::binary );
  if( fh.bad()) 
  {
    std::cerr << "savePPM() : Opening file failed." << std::endl;
    return shrFALSE;
  }

  if (channels == 1)
  {
    fh << "P5\n";
  }
  else if (channels == 3) {
    fh << "P6\n";
  }
  else {
    std::cerr << "savePPM() : Invalid number of channels." << std::endl;
    return shrFALSE;
  }

  fh << w << "\n" << h << "\n" << 0xff << std::endl;

  for( unsigned int i = 0; (i < (w*h*channels)) && fh.good(); ++i) 
  {
    fh << data[i];
  }
  fh.flush();

  if( fh.bad()) 
  {
    std::cerr << "savePPM() : Writing data failed." << std::endl;
    return shrFALSE;
  } 
  fh.close();

  return shrTRUE;
}

////////////////////////////////////////////////////////////////////////////////
//! Load PPM image file (with unsigned char as data element type), padding 4th component
//! @return shrTrue if reading the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrLoadPPM4ub( const char* file, unsigned char** OutData, 
    unsigned int *w, unsigned int *h)
{
  // Load file data into a temporary buffer with automatic allocation
  unsigned char* cLocalData = 0;
  unsigned int channels;
  shrBOOL bLoadOK = loadPPM(file, &cLocalData, w, h, &channels);   // this allocates cLocalData, which must be freed later

  // If the data loaded OK from file to temporary buffer, then go ahead with padding and transfer 
  if (shrTRUE == bLoadOK)
  {
    // if the receiving buffer is null, allocate it... caller must free this 
    int size = *w * *h;
    if (*OutData == NULL)
    {
      *OutData = (unsigned char*)malloc(sizeof(unsigned char) * size * 4);
    }

    // temp pointers for incrementing
    unsigned char* cTemp = cLocalData;
    unsigned char* cOutPtr = *OutData;

    // transfer data, padding 4th element
    for(int i=0; i<size; i++) 
    {
      *cOutPtr++ = *cTemp++;
      *cOutPtr++ = *cTemp++;
      *cOutPtr++ = *cTemp++;
      *cOutPtr++ = 0;
    }

    // free temp lcoal buffer and return OK
    free(cLocalData);
    return shrTRUE;
  }
  else
  {
    // image wouldn't load
    free(cLocalData);
    return shrFALSE;
  }
}

////////////////////////////////////////////////////////////////////////////////
//! Save PPM image file (with unsigned char as data element type, padded to 4 byte)
//! @return shrTrue if reading the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrSavePPM4ub( const char* file, unsigned char *data, 
    unsigned int w, unsigned int h) 
{
  // strip 4th component
  int size = w * h;
  unsigned char *ndata = (unsigned char*) malloc( sizeof(unsigned char) * size*3);
  unsigned char *ptr = ndata;
  for(int i=0; i<size; i++) {
    *ptr++ = *data++;
    *ptr++ = *data++;
    *ptr++ = *data++;
    data++;
  }

  shrBOOL succ = savePPM(file, ndata, w, h, 3);
  free(ndata);
  return succ;
}

////////////////////////////////////////////////////////////////////////////////
//! Save PGM image file (with unsigned char as data element type)
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrSavePGMub( const char* file, unsigned char *data, 
    unsigned int w, unsigned int h) 
{
  return savePPM( file, data, w, h, 1);
}

////////////////////////////////////////////////////////////////////////////////
//! Load PGM image file (with unsigned char as data element type)
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrLoadPGMub( const char* file, unsigned char** data, 
    unsigned int *w,unsigned int *h)
{
  unsigned int channels;
  return loadPPM( file, data, w, h, &channels);
}

////////////////////////////////////////////////////////////////////////////////
//! Check if command line argument \a flag-name is given
//! @return shrTRUE if command line argument \a flag_name has been given, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param flag_name  name of command line flag
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCheckCmdLineFlag( const int argc, const char** argv, const char* flag_name) 
{
  shrBOOL ret_val = shrFALSE;

  try 
  {
    // initalize 
    CmdArgReader::init( argc, argv);

    // check if the command line argument exists
    if( CmdArgReader::existArg( flag_name)) 
    {
      ret_val = shrTRUE;
    }
  }
  catch( const std::exception& /*ex*/) 
  {    
    std::cerr << "Error when parsing command line argument string." << std::endl;
  } 

  return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type int
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrGetCmdLineArgumenti( const int argc, const char** argv, 
    const char* arg_name, int* val) 
{
  shrBOOL ret_val = shrFALSE;

  try 
  {
    // initialize
    CmdArgReader::init( argc, argv);

    // access argument
    const int* v = CmdArgReader::getArg<int>( arg_name);
    if( NULL != v) 
    {
      // assign value
      *val = *v;
      ret_val = shrTRUE;
    }    
    else {
      // fail safe
      val = NULL;
    }
  }
  catch( const std::exception& /*ex*/) 
  {    
    std::cerr << "Error when parsing command line argument string." << std::endl;
  } 

  return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type unsigned int
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrGetCmdLineArgumentu( const int argc, const char** argv, 
    const char* arg_name, unsigned int* val) 
{
  shrBOOL ret_val = shrFALSE;

  try 
  {
    // initialize
    CmdArgReader::init( argc, argv);

    // access argument
    const int* v = CmdArgReader::getArg<int>( arg_name);
    if( NULL != v) 
    {
      // assign value
      *val = *v;
      ret_val = shrTRUE;
    }    
    else {
      // fail safe
      val = NULL;
    }
  }
  catch( const std::exception& /*ex*/) 
  {    
    std::cerr << "Error when parsing command line argument string." << std::endl;
  } 

  return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type float
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrGetCmdLineArgumentf( const int argc, const char** argv, 
    const char* arg_name, float* val) 
{
  shrBOOL ret_val = shrFALSE;

  try 
  {
    // initialize
    CmdArgReader::init( argc, argv);

    // access argument
    const float* v = CmdArgReader::getArg<float>( arg_name);
    if( NULL != v) 
    {
      // assign value
      *val = *v;
      ret_val = shrTRUE;
    }
    else {
      // fail safe
      val = NULL;
    }
  }
  catch( const std::exception& /*ex*/) 
  {    
    std::cerr << "Error when parsing command line argument string." << std::endl;
  } 

  return ret_val;
}

////////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type string
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrGetCmdLineArgumentstr( const int argc, const char** argv, 
    const char* arg_name, char** val) 
{
  shrBOOL ret_val = shrFALSE;

  try 
  {
    // initialize
    CmdArgReader::init( argc, argv);

    // access argument
    const std::string* v = CmdArgReader::getArg<std::string>( arg_name);
    if( NULL != v) 
    {

      // allocate memory for the string
      *val = (char*)malloc(sizeof(char) * (v->length() + 1));

      // copy from string to c_str
#ifdef WIN32
      strcpy_s(*val, v->length() + 1, v->c_str());
#else
      strcpy(*val, v->c_str());
#endif
      ret_val = shrTRUE;
    }    
    else {
      // fail safe
      *val = NULL;
    }
  }
  catch( const std::exception& /*ex*/) 
  {    
    std::cerr << "Error when parsing command line argument string."<< 
      std::endl;
  } 

  return ret_val;

}

////////////////////////////////////////////////////////////////////////////// 
//! Compare two arrays of arbitrary type       
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
//////////////////////////////////////////////////////////////////////////////
template<class T, class S>
  shrBOOL  
compareData( const T* reference, const T* data, const unsigned int len, 
    const S epsilon, const float threshold) 
{
  ARGCHECK( epsilon >= 0);

  bool result = true;
  unsigned int error_count = 0;

  for( unsigned int i = 0; i < len; ++i) {

    T diff = reference[i] - data[i];
    bool comp = (diff <= epsilon) && (diff >= -epsilon);
    result &= comp;

    error_count += !comp;

#ifdef _DEBUG
    if( ! comp) 
    {
      std::cerr << "ERROR, i = " << i << ",\t " 
        << reference[i] << " / "
        << data[i] 
        << " (reference / data)\n";
    }
#endif
  }

  if (threshold == 0.0f) {
    return (result) ? shrTRUE : shrFALSE;
  } else {
    return (len*threshold > error_count) ? shrTRUE : shrFALSE;
  }
}

////////////////////////////////////////////////////////////////////////////// 
//! Compare two arrays of arbitrary type       
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
//////////////////////////////////////////////////////////////////////////////
template<class T, class S>
  shrBOOL  
compareDataAsFloat( const T* reference, const T* data, const unsigned int len, 
    const S epsilon) 
{
  ARGCHECK(epsilon >= 0);

  // If we set epsilon to be 0, let's set a minimum threshold
  float max_error = MAX( (float)epsilon, MIN_EPSILON_ERROR );
  int error_count = 0;
  bool result = true;

  for( unsigned int i = 0; i < len; ++i) {
    float diff = fabs((float)reference[i] - (float)data[i]);
    bool comp = (diff < max_error);
    result &= comp;

    if( ! comp) 
    {
      error_count++;
#ifdef _DEBUG
      if (error_count < 50) {
        shrLog("\n    ERROR(epsilon=%4.3f), i=%d, (ref)0x%02x / (data)0x%02x / (diff)%d\n", max_error, i, reference[i], data[i], (unsigned int)diff);
      }
#endif
    }
  }
  if (error_count) {
    shrLog("\n    Total # of errors = %d\n", error_count);
  }
  return (error_count == 0) ? shrTRUE : shrFALSE;
}

////////////////////////////////////////////////////////////////////////////// 
//! Compare two arrays of arbitrary type       
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
//! @param epsilon    threshold % of (# of bytes) for pass/fail
//////////////////////////////////////////////////////////////////////////////
template<class T, class S>
  shrBOOL  
compareDataAsFloatThreshold( const T* reference, const T* data, const unsigned int len, 
    const S epsilon, const float threshold) 
{
  ARGCHECK(epsilon >= 0);

  // If we set epsilon to be 0, let's set a minimum threshold
  float max_error = MAX( (float)epsilon, MIN_EPSILON_ERROR);
  int error_count = 0;
  bool result = true;

  for( unsigned int i = 0; i < len; ++i) {
    float diff = fabs((float)reference[i] - (float)data[i]);
    bool comp = (diff < max_error);
    result &= comp;

    if( ! comp) 
    {
      error_count++;
#ifdef _DEBUG
      if (error_count < 50) {
        shrLog("\n    ERROR(epsilon=%4.3f), i=%d, (ref)0x%02x / (data)0x%02x / (diff)%d\n", max_error, i, reference[i], data[i], (unsigned int)diff);
      }
#endif
    }
  }

  if (threshold == 0.0f) {
    if (error_count) {
      shrLog("\n    Total # of errors = %d\n", error_count);
    }
    return (error_count == 0) ? shrTRUE : shrFALSE;
  } else {

    if (error_count) {
      shrLog("\n    %.2f(%%) of bytes mismatched (count=%d)\n", (float)error_count*100/(float)len, error_count);
    }

    return ((len*threshold > error_count) ? shrTRUE : shrFALSE);
  }
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparef( const float* reference, const float* data,
    const unsigned int len ) 
{
  const float epsilon = 0.0;
  return compareData( reference, data, len, epsilon, 0.0f );
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparei( const int* reference, const int* data,
    const unsigned int len ) 
{
  const int epsilon = 0;
  return compareData( reference, data, len, epsilon, 0.0f);
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two unsigned integer arrays, with epsilon and threshold
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCompareuit( const unsigned int* reference, const unsigned int* data,
    const unsigned int len, const float epsilon, const float threshold )
{
  return compareDataAsFloatThreshold( reference, data, len, epsilon, threshold );
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCompareub( const unsigned char* reference, const unsigned char* data,
    const unsigned int len ) 
{
  const int epsilon = 0;
  return compareData( reference, data, len, epsilon, 0.0f);
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays (inc Threshold for # of pixel we can have errors)
//! @return  shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCompareubt( const unsigned char* reference, const unsigned char* data,
    const unsigned int len, const float epsilon, const float threshold ) 
{
  return compareDataAsFloatThreshold( reference, data, len, epsilon, threshold );
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays
//! @return  shrTRUE if \a reference and \a data are identical, 
//!          otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCompareube( const unsigned char* reference, const unsigned char* data,
    const unsigned int len, const float epsilon ) 
{
  return compareDataAsFloat( reference, data, len, epsilon );
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays with an epsilon tolerance for equality
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparefe( const float* reference, const float* data,
    const unsigned int len, const float epsilon ) 
{
  return compareData( reference, data, len, epsilon, 0.0f);
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays with an epsilon tolerance for equality and a 
//!     threshold for # pixel errors
//! @return  shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparefet( const float* reference, const float* data,
    const unsigned int len, const float epsilon, const float threshold ) 
{
  return compareDataAsFloatThreshold( reference, data, len, epsilon, threshold );
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays using L2-norm with an epsilon tolerance for equality
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrCompareL2fe( const float* reference, const float* data,
    const unsigned int len, const float epsilon ) 
{
  ARGCHECK(epsilon >= 0);

  float error = 0;
  float ref = 0;

  for( unsigned int i = 0; i < len; ++i) {

    float diff = reference[i] - data[i];
    error += diff * diff;
    ref += reference[i] * reference[i];
  }

  float normRef = sqrtf(ref);
  if (fabs(ref) < 1e-7) {
#ifdef _DEBUG
    std::cerr << "ERROR, reference l2-norm is 0\n";
#endif
    return shrFALSE;
  }
  float normError = sqrtf(error);
  error = normError / normRef;
  bool result = error < epsilon;
#ifdef _DEBUG
  if( ! result) 
  {
    std::cerr << "ERROR, l2-norm error " 
      << error << " is greater than epsilon " << epsilon << "\n";
  }
#endif

  return result ? shrTRUE : shrFALSE;
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two PPM image files with an epsilon tolerance for equality
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param src_file   filename for the image to be compared
//! @param data       filename for the reference data / gold image
//! @param epsilon    epsilon to use for the comparison
//! @param threshold  threshold of pixels that can still mismatch to pass (i.e. 0.15f = 15% must pass)
//! @param verboseErrors output details of image mismatch to std::cerr
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparePPM( const char *src_file, const char *ref_file, const float epsilon, const float threshold)
{
  unsigned char* src_data = NULL;
  unsigned char* ref_data = NULL;
  unsigned long error_count = 0;
  unsigned int ref_width, ref_height;
  unsigned int src_width, src_height;

  // Check sample and reference file pointers
  if (src_file == NULL || ref_file == NULL) {
    shrLog("\n> shrComparePGM: src_file or ref_file is NULL\n  Aborting comparison !!!\n\n");
    return shrFALSE;
  }
  shrLog("\n> shrComparePPM:\n    (a)rendered:  <%s>\n    (b)reference: <%s>\n", src_file, ref_file);

  // Load the ref image file
  if (shrLoadPPM4ub(ref_file, &ref_data, &ref_width, &ref_height) != shrTRUE) 
  {
    shrLog("\n    Unable to load ref image file: %s\n    Aborting comparison !!!\n\n", ref_file);
    return shrFALSE;
  }

  // Load the sample image file
  if (shrLoadPPM4ub(src_file, &src_data, &src_width, &src_height) != shrTRUE) 
  {
    shrLog("\n    Unable to load src image file: %s\n    Aborting comparison !!!\n\n", src_file);
    return shrFALSE;
  }

  // check to see if image dimensions match
  if(src_height != ref_height || src_width != ref_width)
  {
    shrLog("\n    Source and ref size mismatch (%u x %u) vs (%u x %u)\n    Aborting Comparison !!!\n\n ", 
        src_width, src_height, ref_width, ref_height);
    return shrFALSE;
  }

  // compare the images
  if (shrCompareubt(ref_data, src_data, src_width*src_height*4, epsilon, threshold ) == shrFALSE) 
  {
    error_count=1;
  }

  shrLog("    Images %s\n\n", (error_count == 0) ? "Match" : "Don't Match !!!"); 
  return (error_count == 0) ? shrTRUE : shrFALSE;  // returns true if all pixels pass
}

////////////////////////////////////////////////////////////////////////////////
//! Compare two PGM image files with an epsilon tolerance for equality
//! @return shrTRUE if \a reference and \a data are identical, otherwise shrFALSE
//! @param src_file   filename for the image to be compared
//! @param data       filename for the reference data / gold image
//! @param epsilon    epsilon to use for the comparison
//! @param threshold  threshold of pixels that can still mismatch to pass (i.e. 0.15f = 15% must pass)
////////////////////////////////////////////////////////////////////////////////
shrBOOL shrComparePGM( const char *src_file, const char *ref_file, const float epsilon, const float threshold)
{
  unsigned char* src_data = NULL;
  unsigned char* ref_data = NULL;
  unsigned long error_count = 0;
  unsigned int ref_width, ref_height;
  unsigned int src_width, src_height;

  // Check sample and reference file pointers
  if (src_file == NULL || ref_file == NULL) {
    shrLog("\n> shrComparePGM: src_file or ref_file is NULL\n  Aborting comparison !!!\n\n");
    return shrFALSE;
  }
  shrLog("\n> shrComparePGM:\n    (a)rendered:  <%s>\n    (b)reference: <%s>\n", src_file, ref_file);

  // Load the ref image file
  if (shrLoadPPM4ub(ref_file, &ref_data, &ref_width, &ref_height) != shrTRUE) 
  {
    shrLog("\n    Unable to load ref image file: %s\n    Aborting comparison !!!\n\n", ref_file);
    return shrFALSE;
  }

  // Load the sample image file
  if (shrLoadPPM4ub(src_file, &src_data, &src_width, &src_height) != shrTRUE) 
  {
    shrLog("\n    Unable to load src image file: %s\n    Aborting comparison !!!\n\n", src_file);
    return shrFALSE;
  }

  // check to see if image dimensions match
  if(src_height != ref_height || src_width != ref_width)
  {
    shrLog("\n    Source and ref size mismatch (%u x %u) vs (%u x %u)\n    Aborting Comparison !!!\n\n ", 
        src_width, src_height, ref_width, ref_height);
    return shrFALSE;
  }

  // compare the images
  if (shrCompareubt(ref_data, src_data, src_width*src_height*4, epsilon, threshold ) == shrFALSE) 
  {
    error_count=1;
  }

  shrLog("    Images %s\n\n", (error_count == 0) ? "Match" : "Don't Match !!!"); 
  return (error_count == 0) ? shrTRUE : shrFALSE;  // returns true if all pixels pass
}

// Load raw data from disk
unsigned char* shrLoadRawFile(const char* filename, size_t size)
{
  FILE *fp = NULL;
#ifdef WIN32
  errno_t err;
  if ((err = fopen_s(&fp, filename, "rb")) != 0)
#else
    if ((fp = fopen(filename, "rb")) == NULL) 
#endif
    {
      shrLog(" Error opening file '%s' !!!\n", filename);
      return 0;
    }

  unsigned char* data = (unsigned char*)malloc(size);
  size_t read = fread(data, 1, size, fp);
  fclose(fp);

  shrLog(" Read '%s', %d bytes\n", filename, read);

  return data;
}

// Round Up Division function
size_t shrRoundUp(int group_size, int global_size) 
{
  int r = global_size % group_size;
  if(r == 0) 
  {
    return global_size;
  } else 
  {
    return global_size + group_size - r;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/10: shrUtils.h
// RELATIVE PATH: fdtd3d-cuda/shrUtils.h
////////////////////////////////////////////////////////////////////////////////

/*
* Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
*
* Please refer to the NVIDIA end user license agreement (EULA) associated
* with this source code for terms and conditions that govern your use of
* this software. Any use, reproduction, disclosure, or distribution of
* this software and related documentation outside the terms of the EULA
* is strictly prohibited.
*
*/

#ifndef SHR_UTILS_H
#define SHR_UTILS_H

// *********************************************************************
// Generic utilities for NVIDIA GPU Computing SDK 
// *********************************************************************

// reminders for output window and build log
#ifdef _WIN32
    #pragma message ("Note: including windows.h")
    #pragma message ("Note: including math.h")
    #pragma message ("Note: including assert.h")
#endif

// OS dependent includes
#ifdef _WIN32
    // Headers needed for Windows
    #include <windows.h>
#else
    // Headers needed for Linux
    #include <sys/stat.h>
    #include <sys/types.h>
    #include <sys/time.h>
    #include <stdio.h>
    #include <stdlib.h>
    #include <string.h>
    #include <stdarg.h>
#endif

// Other headers needed for both Windows and Linux
#include <math.h>
#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

// Un-comment the following #define to enable profiling code in SDK apps
//#define GPU_PROFILING


// Defines and enum for use with logging functions
// *********************************************************************
#define DEFAULTLOGFILE "SdkConsoleLog.txt"
#define MASTERLOGFILE "SdkMasterLog.csv"
enum LOGMODES 
{
    LOGCONSOLE = 1, // bit to signal "log to console" 
    LOGFILE    = 2, // bit to signal "log to file" 
    LOGBOTH    = 3, // convenience union of first 2 bits to signal "log to both"
    APPENDMODE = 4, // bit to set "file append" mode instead of "replace mode" on open
    MASTER     = 8, // bit to signal master .csv log output
    ERRORMSG   = 16, // bit to signal "pre-pend Error" 
    CLOSELOG   = 32  // bit to close log file, if open, after any requested file write
};
#define HDASHLINE "-----------------------------------------------------------\n"

// Standardized boolean
enum shrBOOL
{
    shrFALSE = 0,
    shrTRUE = 1
};

// Standardized MAX, MIN and CLAMP
#define MAX(a, b) ((a > b) ? a : b)
#define MIN(a, b) ((a < b) ? a : b)
#define CLAMP(a, b, c) MIN(MAX(a, b), c)    // double sided clip of input a
#define TOPCLAMP(a, b) (a < b ? a:b)	    // single top side clip of input a

// Error and Exit Handling Macros... 
// *********************************************************************
// Full error handling macro with Cleanup() callback (if supplied)... 
// (Companion Inline Function lower on page)
#define shrCheckErrorEX(a, b, c) __shrCheckErrorEX(a, b, c, __FILE__ , __LINE__) 

// Short version without Cleanup() callback pointer
// Both Input (a) and Reference (b) are specified as args
#define shrCheckError(a, b) shrCheckErrorEX(a, b, 0) 

// Standardized Exit Macro for leaving main()... extended version
// (Companion Inline Function lower on page)
#define shrExitEX(a, b, c) __shrExitEX(a, b, c)

// Standardized Exit Macro for leaving main()... short version
// (Companion Inline Function lower on page)
#define shrEXIT(a, b)        __shrExitEX(a, b, EXIT_SUCCESS)

// Simple argument checker macro
#define ARGCHECK(a) if((a) != shrTRUE)return shrFALSE 

// Define for user-customized error handling
#define STDERROR "file %s, line %i\n\n" , __FILE__ , __LINE__

// Function to deallocate memory allocated within shrUtils
// *********************************************************************
extern "C" void shrFree(void* ptr);

// *********************************************************************
// Helper function to log standardized information to Console, to File or to both
//! Examples: shrLogEx(LOGBOTH, 0, "Function A\n"); 
//!         : shrLogEx(LOGBOTH | ERRORMSG, ciErrNum, STDERROR);
//! 
//! Automatically opens file and stores handle if needed and not done yet
//! Closes file and nulls handle on request
//! 
//! @param 0 iLogMode: LOGCONSOLE, LOGFILE, LOGBOTH, APPENDMODE, MASTER, ERRORMSG, CLOSELOG.  
//!          LOGFILE and LOGBOTH may be | 'd  with APPENDMODE to select file append mode instead of overwrite mode 
//!          LOGFILE and LOGBOTH may be | 'd  with CLOSELOG to "write and close" 
//!          First 3 options may be | 'd  with MASTER to enable independent write to master data log file
//!          First 3 options may be | 'd  with ERRORMSG to start line with standard error message
//! @param 2 dValue:    
//!          Positive val = double value for time in secs to be formatted to 6 decimals. 
//!          Negative val is an error code and this give error preformatting.
//! @param 3 cFormatString: String with formatting specifiers like printf or fprintf.  
//!          ALL printf flags, width, precision and type specifiers are supported with this exception: 
//!              Wide char type specifiers intended for wprintf (%S and %C) are NOT supported
//!              Single byte char type specifiers (%s and %c) ARE supported 
//! @param 4... variable args: like printf or fprintf.  Must match format specifer type above.  
//! @return 0 if OK, negative value on error or if error occurs or was passed in. 
// *********************************************************************
extern "C" int shrLogEx(int iLogMode, int iErrNum, const char* cFormatString, ...);

// Short version of shrLogEx defaulting to shrLogEx(LOGBOTH, 0, 
// *********************************************************************
extern "C" int shrLog(const char* cFormatString, ...);

// *********************************************************************
// Delta timer function for up to 3 independent timers using host high performance counters 
// Maintains state for 3 independent counters
//! Example: double dElapsedTime = shrDeltaTime(0);
//! 
//! @param 0 iCounterID: Which timer to check/reset. (0, 1, 2)
//! @return delta time of specified counter since last call in seconds.  Otherwise -9999.0 if error
// *********************************************************************
extern "C" double shrDeltaT(int iCounterID);

// Optional LogFileNameOverride function
// *********************************************************************
extern "C" void shrSetLogFileName (const char* cOverRideName);

// Helper function to init data arrays 
// *********************************************************************
extern "C" void shrFillArray(float* pfData, int iSize);

// Helper function to print data arrays 
// *********************************************************************
extern "C" void shrPrintArray(float* pfData, int iSize);

////////////////////////////////////////////////////////////////////////////
//! Find the path for a filename
//! @return the path if succeeded, otherwise 0
//! @param filename        name of the file
//! @param executablePath  optional absolute path of the executable
////////////////////////////////////////////////////////////////////////////
extern "C" char* shrFindFilePath(const char* filename, const char* executablePath);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing single precision floating point data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFilef( const char* filename, float** data, unsigned int* len, 
              bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing double precision floating point data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFiled( const char* filename, double** data, unsigned int* len, 
              bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing integer data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFilei( const char* filename, int** data, unsigned int* len, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing unsigned integer data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is 
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFileui( const char* filename, unsigned int** data, 
               unsigned int* len, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing char / byte data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is 
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFileb( const char* filename, char** data, unsigned int* len, 
              bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Read file \filename containing unsigned char / byte data
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param filename name of the source file
//! @param data  uninitialized pointer, returned initialized and pointing to
//!        the data read
//! @param len  number of data elements in data, -1 on error
//! @note If a NULL pointer is passed to this function and it is
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrReadFileub( const char* filename, unsigned char** data, 
               unsigned int* len, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing single precision floating point 
//! data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFilef( const char* filename, const float* data, unsigned int len,
               const float epsilon, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing double precision floating point 
//! data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
//! @param epsilon  epsilon for comparison
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFiled( const char* filename, const float* data, unsigned int len,
               const double epsilon, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing integer data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFilei( const char* filename, const int* data, unsigned int len,
               bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing unsigned integer data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFileui( const char* filename, const unsigned int* data, 
                unsigned int len, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing char / byte data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFileb( const char* filename, const char* data, unsigned int len, 
               bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Write a data file \filename containing unsigned char / byte data
//! @return shrTRUE if writing the file succeeded, otherwise shrFALSE
//! @param filename name of the file to write
//! @param data  pointer to data to write
//! @param len  number of data elements in data, -1 on error
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrWriteFileub( const char* filename, const unsigned char* data,
                unsigned int len, bool verbose = false);

////////////////////////////////////////////////////////////////////////////
//! Load PPM image file (with unsigned char as data element type), padding 
//! 4th component
//! @return shrTRUE if reading the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param OutData  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
//! 
//! Note: If *OutData is NULL this function allocates buffer that must be freed by caller
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrLoadPPM4ub(const char* file, unsigned char** OutData, 
                             unsigned int *w, unsigned int *h);

////////////////////////////////////////////////////////////////////////////
//! Save PPM image file (with unsigned char as data element type, padded to 
//! 4 bytes)
//! @return shrTRUE if saving the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrSavePPM4ub( const char* file, unsigned char *data, 
               unsigned int w, unsigned int h);

////////////////////////////////////////////////////////////////////////////////
//! Save PGM image file (with unsigned char as data element type)
//! @return shrTRUE if saving the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrSavePGMub( const char* file, unsigned char *data, 
              unsigned int w, unsigned int h); 

////////////////////////////////////////////////////////////////////////////
//! Load PGM image file (with unsigned char as data element type)
//! @return shrTRUE if saving the file succeeded, otherwise shrFALSE
//! @param file  name of the image file
//! @param data  handle to the data read
//! @param w     width of the image
//! @param h     height of the image
//! @note If a NULL pointer is passed to this function and it is initialized 
//!       within shrUtils, then free() has to be used to deallocate the memory
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrLoadPGMub( const char* file, unsigned char** data,
                  unsigned int *w,unsigned int *h);

////////////////////////////////////////////////////////////////////////////
// Command line arguments: General notes
// * All command line arguments begin with '--' followed by the token; 
//   token and value are seperated by '='; example --samples=50
// * Arrays have the form --model=[one.obj,two.obj,three.obj] 
//   (without whitespaces)
////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////
//! Check if command line argument \a flag-name is given
//! @return shrTRUE if command line argument \a flag_name has been given, 
//!         otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param flag_name  name of command line flag
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCheckCmdLineFlag( const int argc, const char** argv, 
                     const char* flag_name);

////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type int
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrGetCmdLineArgumenti( const int argc, const char** argv, 
                        const char* arg_name, int* val);

////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type unsigned int
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrGetCmdLineArgumentu( const int argc, const char** argv, 
                        const char* arg_name, unsigned int* val);

////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type float
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrGetCmdLineArgumentf( const int argc, const char** argv, 
                        const char* arg_name, float* val);

////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument of type string
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  value of the command line argument
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrGetCmdLineArgumentstr( const int argc, const char** argv, 
                          const char* arg_name, char** val);

////////////////////////////////////////////////////////////////////////////
//! Get the value of a command line argument list those element are strings
//! @return shrTRUE if command line argument \a arg_name has been given and
//!         is of the requested type, otherwise shrFALSE
//! @param argc  argc as passed to main()
//! @param argv  argv as passed to main()
//! @param arg_name  name of the command line argument
//! @param val  command line argument list
//! @param len  length of the list / number of elements
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrGetCmdLineArgumentListstr( const int argc, const char** argv, 
                              const char* arg_name, char** val, 
                              unsigned int* len);

////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparef( const float* reference, const float* data,
             const unsigned int len);

////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparei( const int* reference, const int* data, 
             const unsigned int len ); 

////////////////////////////////////////////////////////////////////////////////
//! Compare two unsigned integer arrays, with epsilon and threshold
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param threshold  tolerance % # of comparison errors (0.15f = 15%)
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCompareuit( const unsigned int* reference, const unsigned int* data,
            const unsigned int len, const float epsilon, const float threshold );

////////////////////////////////////////////////////////////////////////////
//! Compare two unsigned char arrays
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCompareub( const unsigned char* reference, const unsigned char* data,
              const unsigned int len ); 

////////////////////////////////////////////////////////////////////////////////
//! Compare two integers with a tolernance for # of byte errors
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
//! @param threshold  tolerance % # of comparison errors (0.15f = 15%)
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCompareubt( const unsigned char* reference, const unsigned char* data,
             const unsigned int len, const float epsilon, const float threshold );

////////////////////////////////////////////////////////////////////////////////
//! Compare two integer arrays witha n epsilon tolerance for equality
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCompareube( const unsigned char* reference, const unsigned char* data,
             const unsigned int len, const float epsilon );

////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays with an epsilon tolerance for equality
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparefe( const float* reference, const float* data,
              const unsigned int len, const float epsilon );

////////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays with an epsilon tolerance for equality and a 
//!     threshold for # pixel errors
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparefet( const float* reference, const float* data,
             const unsigned int len, const float epsilon, const float threshold );

////////////////////////////////////////////////////////////////////////////
//! Compare two float arrays using L2-norm with an epsilon tolerance for 
//! equality
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param reference  handle to the reference data / gold image
//! @param data       handle to the computed data
//! @param len        number of elements in reference and data
//! @param epsilon    epsilon to use for the comparison
////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrCompareL2fe( const float* reference, const float* data,
                const unsigned int len, const float epsilon );

////////////////////////////////////////////////////////////////////////////////
//! Compare two PPM image files with an epsilon tolerance for equality
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param src_file   filename for the image to be compared
//! @param data       filename for the reference data / gold image
//! @param epsilon    epsilon to use for the comparison
//! @param threshold  threshold of pixels that can still mismatch to pass (i.e. 0.15f = 15% must pass)
//! $param verboseErrors output details of image mismatch to std::err
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparePPM( const char *src_file, const char *ref_file, const float epsilon, const float threshold);

////////////////////////////////////////////////////////////////////////////////
//! Compare two PGM image files with an epsilon tolerance for equality
//! @return shrTRUEif \a reference and \a data are identical, otherwise shrFALSE
//! @param src_file   filename for the image to be compared
//! @param data       filename for the reference data / gold image
//! @param epsilon    epsilon to use for the comparison
//! @param threshold  threshold of pixels that can still mismatch to pass (i.e. 0.15f = 15% must pass)
//! $param verboseErrors output details of image mismatch to std::err
////////////////////////////////////////////////////////////////////////////////
extern "C" shrBOOL shrComparePGM( const char *src_file, const char *ref_file, const float epsilon, const float threshold);

extern "C" unsigned char* shrLoadRawFile(const char* filename, size_t size);

extern "C" size_t shrRoundUp(int group_size, int global_size);

// companion inline function for error checking and exit on error WITH Cleanup Callback (if supplied)
// *********************************************************************
inline void __shrCheckErrorEX(int iSample, int iReference, void (*pCleanup)(int), const char* cFile, const int iLine)
{
    if (iReference != iSample)
    {
        shrLogEx(LOGBOTH | ERRORMSG, iSample, "line %i , in file %s !!!\n\n" , iLine, cFile); 
        if (pCleanup != NULL)
        {
            pCleanup(EXIT_FAILURE);
        }
        else 
        {
            shrLogEx(LOGBOTH | CLOSELOG, 0, "Exiting...\n");
            exit(EXIT_FAILURE);
        }
    }
}

// Standardized Exit
// *********************************************************************
inline void __shrExitEX(int argc, const char** argv, int iExitCode)
{
#ifdef WIN32
    if (!shrCheckCmdLineFlag(argc, argv, "noprompt") && !shrCheckCmdLineFlag(argc, argv, "qatest")) 
#else 
    if (shrCheckCmdLineFlag(argc, argv, "prompt") && !shrCheckCmdLineFlag(argc, argv, "qatest")) 
#endif
    {
        shrLogEx(LOGBOTH | CLOSELOG, 0, "\nPress <Enter> to Quit...\n");                  
        getchar();                                                           
    }       
    else 
    {
        shrLogEx(LOGBOTH | CLOSELOG, 0, "%s Exiting...\n", argv[0]); 
    }
    fflush(stderr);                                                         
    exit(iExitCode);
}

#endif


