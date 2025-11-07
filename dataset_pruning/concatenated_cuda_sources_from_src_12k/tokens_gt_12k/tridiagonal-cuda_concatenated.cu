================================================================================
PROGRAM: tridiagonal-cuda
SOURCE FILES: 16
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/16: cmd_arg_reader.cu
// RELATIVE PATH: tridiagonal-cuda/cmd_arg_reader.cu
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
// FILE 2/16: cmd_arg_reader.h
// RELATIVE PATH: tridiagonal-cuda/cmd_arg_reader.h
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
// FILE 3/16: cpu_solvers.h
// RELATIVE PATH: tridiagonal-cuda/cpu_solvers.h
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
 
 /*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * CPU serial solver.
 *
 * UC Davis, Yao Zhang, 2009.
 * NVIDIA, Nikolai Sakharnykh, 2009.
 */

#ifndef _CPU_SOLVERS_
#define _CPU_SOLVERS_

#include <time.h>

void serial(float *a,float *b,float *c,float *d,float *x,int num_elements)
{
    c[num_elements-1]=0;
    c[0]=c[0]/b[0];
    d[0]=d[0]/b[0];

    for (int i = 1; i < num_elements; i++)
    {
      c[i]=c[i]/(b[i]-a[i]*c[i-1]);
      d[i]=(d[i]-d[i-1]*a[i])/(b[i]-a[i]*c[i-1]);  
    }

    x[num_elements-1]=d[num_elements-1];
	
    for (int i = num_elements-2; i >=0; i--)
    {
	  x[i]=d[i]-c[i]*x[i+1];
	}    
}

double serial_small_systems(float *a, float *b, float *c, float *d, float *x, int system_size, int num_systems)
{
	const unsigned int mem_size = sizeof(float) * num_systems * system_size;

	// duplicate c & d arrays as we'll ovewrite them in cpu solver
	float *cc = (float*)malloc(mem_size);
	float *dd = (float*)malloc(mem_size);
	memcpy(cc, c, mem_size);
	memcpy(dd, d, mem_size);

    double time_spent = 0.0;
	shrDeltaT(0);
	for (int i = 0; i < num_systems; i++)
	{
        serial(&a[i*system_size],&b[i*system_size],&cc[i*system_size],&dd[i*system_size],&x[i*system_size],system_size);
	}
    time_spent = shrDeltaT(0);

	free(cc);
	free(dd);

    return time_spent;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/16: cyclic_kernels.cu
// RELATIVE PATH: tridiagonal-cuda/cyclic_kernels.cu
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

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Device code for cyclic reduction (CR).
 *
 * Original CUDA kernel: UC Davis, Yao Zhang & John Owens, 2009
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


__global__ void cyclic_small_systems_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
    const int system_size, 
    const int num_systems, 
    const int iterations)
{
  extern __shared__ float shared[];

  int thid = threadIdx.x;
  int blid = blockIdx.x;

  int stride = 1;
  int half_size = system_size >> 1;
  int thid_num = half_size;

  float* a = shared;
  float* b = &a[system_size];
  float* c = &b[system_size];
  float* d = &c[system_size];
  float* x = &d[system_size];

  a[thid] = a_d[thid + blid * system_size];
  a[thid + thid_num] = a_d[thid + thid_num + blid * system_size];

  b[thid] = b_d[thid + blid * system_size];
  b[thid + thid_num] = b_d[thid + thid_num + blid * system_size];

  c[thid] = c_d[thid + blid * system_size];
  c[thid + thid_num] = c_d[thid + thid_num + blid * system_size];

  d[thid] = d_d[thid + blid * system_size];
  d[thid + thid_num] = d_d[thid + thid_num + blid * system_size];

  __syncthreads();

  // forward elimination
  for (int j = 0; j < iterations; j++)
  {
    __syncthreads();

    stride <<= 1;
    int delta = stride >> 1;
    if (thid < thid_num)
    { 
      int i = stride * thid + stride - 1;

      if (i == system_size - 1)
      {
#ifndef NATIVE_DIVIDE
        float tmp = a[i] / b[i-delta];
#else
        float tmp = __fdiv_rn(a[i], b[i-delta]);
#endif
        b[i] = b[i] - c[i-delta] * tmp;
        d[i] = d[i] - d[i-delta] * tmp;
        a[i] = -a[i-delta] * tmp;
        c[i] = 0;      
      }
      else
      {
#ifndef NATIVE_DIVIDE
        float tmp1 = a[i] / b[i-delta];
        float tmp2 = c[i] / b[i+delta];
#else
        float tmp1 = __fdiv_rn(a[i], b[i-delta]);
        float tmp2 = __fdiv_rn(c[i], b[i+delta]);
#endif
        b[i] = b[i] - c[i-delta] * tmp1 - a[i+delta] * tmp2;
        d[i] = d[i] - d[i-delta] * tmp1 - d[i+delta] * tmp2;
        a[i] = -a[i-delta] * tmp1;
        c[i] = -c[i+delta] * tmp2;
      }
    }
    thid_num >>= 1;
  }

  if (thid < 2)
  {
    int addr1 = stride - 1;
    int addr2 = (stride << 1) - 1;
    float tmp3 = b[addr2] * b[addr1] - c[addr1] * a[addr2];
#ifndef NATIVE_DIVIDE
    x[addr1] = (b[addr2] * d[addr1] - c[addr1] * d[addr2]) / tmp3;
    x[addr2] = (d[addr2] * b[addr1] - d[addr1] * a[addr2]) / tmp3;
#else
    x[addr1] = __fdiv_rn((b[addr2] * d[addr1] - c[addr1] * d[addr2]), tmp3);
    x[addr2] = __fdiv_rn((d[addr2] * b[addr1] - d[addr1] * a[addr2]), tmp3);
#endif
  }

  // backward substitution
  thid_num = 2;
  for (int j = 0; j < iterations; j++)
  {
    int delta = stride >> 1;
    __syncthreads();
    if (thid < thid_num)
    {
      int i = stride * thid + (stride >> 1) - 1;
#ifndef NATIVE_DIVIDE
      if (i == delta - 1)
        x[i] = (d[i] - c[i] * x[i+delta]) / b[i];
      else
        x[i] = (d[i] - a[i] * x[i-delta] - c[i] * x[i+delta]) / b[i];
#else
      if (i == delta - 1)
        x[i] = __fdiv_rn((d[i] - c[i] * x[i+delta]), b[i]);
      else
        x[i] = __fdiv_rn((d[i] - a[i] * x[i-delta] - c[i] * x[i+delta]), b[i]);
#endif
    }
    stride >>= 1;
    thid_num <<= 1;
  }

  __syncthreads();   

  x_d[thid + blid * system_size] = x[thid];
  x_d[thid + half_size + blid * system_size] = x[thid + half_size];
}

__global__ void cyclic_branch_free_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
    const int system_size, 
    const int num_systems, 
    const int iterations)
{
  extern __shared__ float shared[];

  int thid = threadIdx.x;
  int blid = blockIdx.x;

  int stride = 1;
  int half_size = system_size >> 1;
  int thid_num = half_size;

  float* a = shared;
  float* b = &a[system_size];
  float* c = &b[system_size];
  float* d = &c[system_size];
  float* x = &d[system_size];

  a[thid] = a_d[thid + blid * system_size];
  a[thid + thid_num] = a_d[thid + thid_num + blid * system_size];

  b[thid] = b_d[thid + blid * system_size];
  b[thid + thid_num] = b_d[thid + thid_num + blid * system_size];

  c[thid] = c_d[thid + blid * system_size];
  c[thid + thid_num] = c_d[thid + thid_num + blid * system_size];

  d[thid] = d_d[thid + blid * system_size];
  d[thid + thid_num] = d_d[thid + thid_num + blid * system_size];

  __syncthreads();

  // forward elimination
  for (int j = 0; j < iterations; j++)
  {
    __syncthreads();

    stride <<= 1;
    int delta = stride >> 1;
    if (thid < thid_num)
    { 
      int i = stride * thid + stride - 1;
      int iRight = i+delta;
      iRight = iRight & (system_size-1);
#ifndef NATIVE_DIVIDE
      float tmp1 = a[i] / b[i-delta];
      float tmp2 = c[i] / b[iRight];
#else
      float tmp1 = __fdiv_rn(a[i], b[i-delta]);
      float tmp2 = __fdiv_rn(c[i], b[iRight]);
#endif
      b[i] = b[i] - c[i-delta] * tmp1 - a[iRight] * tmp2;
      d[i] = d[i] - d[i-delta] * tmp1 - d[iRight] * tmp2;
      a[i] = -a[i-delta] * tmp1;
      c[i] = -c[iRight]  * tmp2;
    }

    thid_num >>= 1;
  }

  if (thid < 2)
  {
    int addr1 = stride - 1;
    int addr2 = (stride << 1) - 1;
    float tmp3 = b[addr2] * b[addr1] - c[addr1] * a[addr2];
#ifndef NATIVE_DIVIDE
    x[addr1] = (b[addr2] * d[addr1] - c[addr1] * d[addr2]) / tmp3;
    x[addr2] = (d[addr2] * b[addr1] - d[addr1] * a[addr2]) / tmp3;
#else
    x[addr1] = __fdiv_rn((b[addr2] * d[addr1] - c[addr1] * d[addr2]), tmp3);
    x[addr2] = __fdiv_rn((d[addr2] * b[addr1] - d[addr1] * a[addr2]), tmp3);
#endif
  }

  // backward substitution
  thid_num = 2;
  for (int j = 0; j < iterations; j++)
  {
    int delta = stride >> 1;
    __syncthreads();
    if (thid < thid_num)
    {
      int i = stride * thid + (stride >> 1) - 1;
#ifndef NATIVE_DIVIDE
      if (i == delta - 1)
        x[i] = (d[i] - c[i] * x[i+delta]) / b[i];
      else
        x[i] = (d[i] - a[i] * x[i-delta] - c[i] * x[i+delta]) / b[i];
#else
      if (i == delta - 1)
        x[i] = __fdiv_rn((d[i] - c[i] * x[i+delta]), b[i]);
      else
        x[i] = __fdiv_rn((d[i] - a[i] * x[i-delta] - c[i] * x[i+delta]), b[i]);
#endif
    }
    stride >>= 1;
    thid_num <<= 1;
  }

  __syncthreads();   

  x_d[thid + blid * system_size] = x[thid];
  x_d[thid + half_size + blid * system_size] = x[thid + half_size];
}




////////////////////////////////////////////////////////////////////////////////
// FILE 5/16: cyclic_small_systems.h
// RELATIVE PATH: tridiagonal-cuda/cyclic_small_systems.h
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
 * Tridiagonal solvers.
 * Host code for cyclic reduction (CR).
 *
 * NVIDIA, Nikolai Sakharnykh, 2009
 */

#ifndef _CYCLIC_SMALL_SYSTEMS_
#define _CYCLIC_SMALL_SYSTEMS_

#include <cuda.h>
#include "tridiagonal.h"
#include "cyclic_kernels.cu"

const char *cyclicKernelNames[] = { 
  "cyclic_small_systems_kernel",    // original version
  "cyclic_branch_free_kernel",      // optimized branch-free version
};  

double cyclic_small_systems(float *a, float *b, float *c, float *d, float *x, 
    int system_size, int num_systems, int id = 0)
{
  shrLog(" %s\n", cyclicKernelNames[id]);

  const unsigned int mem_size = num_systems * system_size * sizeof(float);
  float* a_d;
  cudaMalloc((void**)&a_d, mem_size);
  cudaMemcpy(a_d, a, mem_size, cudaMemcpyHostToDevice); 

  float* b_d;
  cudaMalloc((void**)&b_d, mem_size);
  cudaMemcpy(b_d, b, mem_size, cudaMemcpyHostToDevice); 

  float* c_d;
  cudaMalloc((void**)&c_d, mem_size); 
  cudaMemcpy(c_d, c, mem_size, cudaMemcpyHostToDevice);

  float* d_d;
  cudaMalloc((void**)&d_d, mem_size); 
  cudaMemcpy(d_d, d, mem_size, cudaMemcpyHostToDevice);

  float* x_d;
  cudaMalloc((void**)&x_d, mem_size); 

  size_t szGlobalWorkSize;
  size_t szLocalWorkSize;
  int iterations = log2(system_size/2);

  // set execution parameters
  szLocalWorkSize = system_size / 2;
  szGlobalWorkSize = num_systems; 

  dim3 gws (szGlobalWorkSize);
  dim3 lws (szLocalWorkSize);

  // warm up
  if (id == 0)
    cyclic_small_systems_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>(
        a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
  else
    cyclic_branch_free_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>( 
        a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);

  cudaDeviceSynchronize();

  shrLog("  looping %i times..\n", BENCH_ITERATIONS);  

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    if (id == 0)
      cyclic_small_systems_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>(
          a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
    else
      cyclic_branch_free_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>( 
          a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
  }
  cudaDeviceSynchronize();
  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  // write-back to the array x
  cudaMemcpy(x, x_d, mem_size, cudaMemcpyDeviceToHost); 

  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(c_d);
  cudaFree(d_d);
  cudaFree(x_d);
  return time;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/16: exception.h
// RELATIVE PATH: tridiagonal-cuda/exception.h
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
// FILE 7/16: file_read_write.h
// RELATIVE PATH: tridiagonal-cuda/file_read_write.h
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
 
 /*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Test-rig code by UC Davis, Yao Zhang, 2009.
 *
 * NVIDIA, Nikolai Sakharnykh, 2009.
 */

#ifndef _FILE_READ_WRITE_
#define _FILE_READ_WRITE_

void file_read_array(float *x, int system_size, const char *file_name)
{
  FILE *fp;
#ifdef _WIN32
  errno_t err;
  if ((err = fopen_s(&fp, file_name, "rt")) != 0)
#else
    if ((fp = fopen(file_name, "rt")) == NULL) 
#endif
    {
      printf("file open failed.\n");
      printf("press any key to exit.\n");
      getchar();
      exit(1);
    }
    else
    {
      for(int i=0;i<system_size;i++)
      {
#ifdef _WIN32
        fscanf_s(fp, "%f", &x[i]);
#else
        fscanf(fp, "%f", &x[i]);
#endif
      }
    }
  fclose(fp);
}

void file_write_small_systems(float *x,int num_systems,int system_size, const char *file_name)
{
  FILE *fp_output;
#ifdef _WIN32
  errno_t err;
  if ((err = fopen_s(&fp_output, file_name, "wt")) != 0)
#else
    if ((fp_output = fopen(file_name, "wt")) == NULL) 
#endif
    {
      printf("file writing failed.\n");
      printf("press any key to exit.\n");
      getchar();
      exit(1);
    }
    else
    {
      for(int i=0;i<num_systems*system_size;i++)
      {
        if (i%system_size==0) fprintf(fp_output,"***The following is the result of the equation set %d\n",i/system_size );
        fprintf(fp_output,"%f\n",x[i]);
      }
    }
  fclose(fp_output);
}

void write_timing_results_1d(double *time,int dim1,const char *file_name)
{
  FILE *fp_output;
#ifdef _WIN32
  errno_t err;
  if ((err = fopen_s(&fp_output, file_name, "wt")) != 0)
#else
    if ((fp_output = fopen(file_name, "wt")) == NULL) 
#endif
    {
      printf("file writing failed.\n");
      printf("press any key to exit.\n");
      getchar();
      exit(1);
    }
    else
    {
      for(int i=0;i<dim1;i++)
      {
        fprintf(fp_output,"%f ",time[i]);
      }

    }
  fclose(fp_output);
}

void write_timing_results(double time[][16],int dim1,int dim2,const char *file_name)
{
  FILE *fp_output;
#ifdef _WIN32
  errno_t err;
  if ((err = fopen_s(&fp_output, file_name, "wt")) != 0)
#else
    if ((fp_output = fopen(file_name, "wt")) == NULL) 
#endif
    {
      printf("file writing failed.\n");
      printf("press any key to exit.\n");
      getchar();
      exit(1);
    }
    else
    {
      for(int i=0;i<dim1;i++)
      {
        for(int j=0;j<dim2;j++)
        {
          fprintf(fp_output,"%f ",time[i][j]);
        }
        fprintf(fp_output,"\n");
      }

    }
  fclose(fp_output);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/16: main.cu
// RELATIVE PATH: tridiagonal-cuda/main.cu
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

/*
 * Tridiagonal solvers.
 * Main host code.
 *
 * This sample implements several methods to solve a bunch of small tridiagonal matrices:
 *  PCR    - parallel cyclic reduction O(N log N)
 *  CR    - original cyclic reduction O(N)
 *  Sweep  - serial one-thread-per-system gauss elimination O(N)
 *
 * Original testrig code: UC Davis, Yao Zhang & John Owens
 * Reference paper for the cyclic reduction methods on the GPU:  
 *   Yao Zhang, Jonathan Cohen, and John D. Owens. Fast Tridiagonal Solvers on the GPU. 
 *   In Proceedings of the 15th ACM SIGPLAN Symposium on Principles and Practice of Parallel Programming (PPoPP 2010), January 2010.
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include "shrUtils.h"
#include "file_read_write.h"
#include "test_gen_result_check.h"
#include "cpu_solvers.h"

bool             useLmem = false;  // select sweep_small_systems_local_kernel
bool             useVec4 = false;  // select sweep_small_systems_global_vec4_kernel
int              SWEEP_BLOCK_SIZE = 256;

// available solvers
#include "pcr_small_systems.h"
#include "cyclic_small_systems.h"
#include "sweep_small_systems.h"

////////////////////////////////////////////////////////////////////////////////
// Solve <num_systems> of <system_size> using <devCount> devices
////////////////////////////////////////////////////////////////////////////////
void run(int system_size, int num_systems)
{
  double time_spent_gpu[3];
  double time_spent_cpu[1];

  const unsigned int mem_size = sizeof(float) * num_systems * system_size;

  // allocate host arrays
  float *a = (float*)malloc(mem_size);
  float *b = (float*)malloc(mem_size);
  float *c = (float*)malloc(mem_size);
  float *d = (float*)malloc(mem_size);
  float *x1 = (float*)malloc(mem_size);
  float *x2 = (float*)malloc(mem_size);  // result

  // fill host arrays with data
  for (int i = 0; i < num_systems; i++)
    test_gen_cyclic(&a[i * system_size], &b[i * system_size], &c[i * system_size], 
                    &d[i * system_size], &x1[i * system_size], system_size, 0);

  shrLog("  Num_systems = %d, system_size = %d\n", num_systems, system_size);

  // run CPU serial solver
  time_spent_cpu[0] = serial_small_systems(a, b, c, d, x2, system_size, num_systems);

  // Log info
  shrLog("\n----- CPU  solvers -----\n");
  shrLog("  CPU Time =    %.5f s\n", time_spent_cpu[0]);
  shrLog("  Throughput =  %.4f systems/sec\n", (float)num_systems /(time_spent_cpu[0]*1000.0));

  // run GPU solvers
  shrLog("\n----- optimized GPU solvers -----\n\n");

  // pcr (base and optimized)
  time_spent_gpu[0] = pcr_small_systems(a, b, c, d, x1, system_size, num_systems, 0);
  shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-pcrsmall-base, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n",
      (1.0e-3 * (double)num_systems / time_spent_gpu[0]), time_spent_gpu[0], num_systems);
  compare_small_systems(x1, x2, system_size, num_systems);

  time_spent_gpu[0] = pcr_small_systems(a, b, c, d, x1, system_size, num_systems, 1);
  shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-pcrsmall-optimized, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n",
      (1.0e-3 * (double)num_systems / time_spent_gpu[0]), time_spent_gpu[0], num_systems);
  compare_small_systems(x1, x2, system_size, num_systems);

  // cyclic (base and optimized)
  time_spent_gpu[1] = cyclic_small_systems(a, b, c, d, x1, system_size, num_systems, 0);
  shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-cyclicsmall-base, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n", 
      (1.0e-3 * (double)num_systems / time_spent_gpu[1]), time_spent_gpu[1], num_systems);
  compare_small_systems(x1, x2, system_size, num_systems);

  time_spent_gpu[1] = cyclic_small_systems(a, b, c, d, x1, system_size, num_systems, 1);
  shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-cyclicsmall-optimized, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n", 
      (1.0e-3 * (double)num_systems / time_spent_gpu[1]), time_spent_gpu[1], num_systems);
  compare_small_systems(x1, x2, system_size, num_systems);

  // sweep 
  // Warning: reorder must be enabled for the global vec4 kernel to produce meaning results
  if (!useVec4) {
    time_spent_gpu[2] = sweep_small_systems(a, b, c, d, x1, system_size, num_systems, false);
    shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-sweepsmall-noreorder, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n",
          (1.0e-3 * (double)num_systems / time_spent_gpu[2]), time_spent_gpu[2], num_systems);
      compare_small_systems(x1, x2, system_size, num_systems);
  }

  time_spent_gpu[2] = sweep_small_systems(a, b, c, d, x1, system_size, num_systems, true);
  shrLogEx(LOGBOTH | MASTER, 0, "Tridiagonal-sweepsmall-reorder, Throughput = %.4f Systems/s, Time = %.5f s, Size = %u Systems\n",
      (1.0e-3 * (double)num_systems / time_spent_gpu[2]), time_spent_gpu[2], num_systems);
  compare_small_systems(x1, x2, system_size, num_systems);

#ifdef OUTPUT_RESULTS
  const char* gpu_data_file = "TriDiagonal_GPU.dat";
  const char* cpu_data_file = "TriDiagonal_CPU.dat";
  const char* gpu_time_file = "TriDiagonal_GPU.timing";
  const char* cpu_time_file = "TriDiagonal_CPU.timing";
  file_write_small_systems(x1, 10, system_size, gpu_data_file);
  file_write_small_systems(x2, 10, system_size, cpu_data_file);
  write_timing_results_1d(time_spent_gpu, 1, gpu_time_file);
  write_timing_results_1d(time_spent_cpu, 1, cpu_time_file);
#endif 

  // free host arrays
  free(a);
  free(b);
  free(c);
  free(d);
  free(x1);
  free(x2);
}

////////////////////////////////////////////////////////////////////////////////
// Main program
////////////////////////////////////////////////////////////////////////////////
int main(int argc, const char** argv) 
{   
  // set logfile name and start logs
  shrSetLogFileName ("oclTridiagonal.txt");
  shrLog("%s Starting...\n\n", argv[0]); 

  int num_systems = 128 * 128;
  int system_size = 128;

  if(shrCheckCmdLineFlag(argc, (const char**)argv, "num_systems"))
  {
    char* ctaList;
    char* ctaStr;
#ifdef WIN32
    char* next_token;
#endif
    shrGetCmdLineArgumentstr(argc, (const char**)argv, "num_systems", &ctaList);

#ifdef WIN32
    ctaStr = strtok_s (ctaList," ,.-", &next_token);
#else
    ctaStr = strtok (ctaList," ,.-");
#endif

    num_systems = atoi(ctaStr);
  }

// system size must be less than 128. The system size is 128 in sweep kernel
// float a[128]
  if(shrCheckCmdLineFlag(argc, (const char**)argv, "system_size"))
  {
    char* ctaList;
    char* ctaStr;
#ifdef WIN32
    char* next_token;
#endif
    shrGetCmdLineArgumentstr(argc, (const char**)argv, "system_size", &ctaList);

#ifdef WIN32
    ctaStr = strtok_s (ctaList," ,.-", &next_token);
#else
    ctaStr = strtok (ctaList," ,.-");
#endif

    // 128 is the array size in the sweep_small_systems_local_kernel
    // local memory: float a[128];
    system_size = atoi(ctaStr);
    if (system_size > 128) {
      shrLog("system size must be no more than 128\n");
      return -1;
    }
  }

  // check lmem flag
  if (shrCheckCmdLineFlag(argc, (const char**)argv, "lmem"))
    useLmem = true;

  // check vectorization flag
  if (shrCheckCmdLineFlag(argc, (const char**)argv, "vec4"))
    useVec4 = true;

  // CTA size for the sweep
  if (shrCheckCmdLineFlag(argc, (const char**)argv, "sweep-cta"))
  {
    char* ctaList;
    char* ctaStr;
#ifdef WIN32
    char* next_token;
#endif
    shrGetCmdLineArgumentstr(argc, (const char**)argv, "sweep-cta", &ctaList);

#ifdef WIN32
    ctaStr = strtok_s (ctaList," ,.-", &next_token);
#else
    ctaStr = strtok (ctaList," ,.-");
#endif

    SWEEP_BLOCK_SIZE = atoi(ctaStr);
  }
  if (useVec4) shrLog("Using CTA of size %i for Sweep\n\n", SWEEP_BLOCK_SIZE / 4);
  else shrLog("Using CTA of size %i for Sweep\n\n", SWEEP_BLOCK_SIZE);

  // run the tests on a GPU
  run(system_size, num_systems);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/16: pcr_kernels.cu
// RELATIVE PATH: tridiagonal-cuda/pcr_kernels.cu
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

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Device code for parallel cyclic reduction (PCR).
 *
 * Original CUDA kernels: UC Davis, Yao Zhang & John Owens, 2009
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


__global__ void pcr_small_systems_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
    const int system_size, 
    const int num_systems, 
    const int iterations)
{
  extern __shared__ float shared[];

  int thid = threadIdx.x;
  int blid = blockIdx.x;

  int delta = 1;

  float* a = shared;
  float* b = &a[system_size+1];
  float* c = &b[system_size+1];
  float* d = &c[system_size+1];
  float* x = &d[system_size+1];

  a[thid] = a_d[thid + blid * system_size];
  b[thid] = b_d[thid + blid * system_size];
  c[thid] = c_d[thid + blid * system_size];
  d[thid] = d_d[thid + blid * system_size];

  float aNew, bNew, cNew, dNew;

  __syncthreads();

  // parallel cyclic reduction
  for (int j = 0; j < iterations; j++)
  {
    int i = thid;

    if(i < delta)
    {
#ifndef NATIVE_DIVIDE
      float tmp2 = c[i] / b[i+delta];
#else
      float tmp2 = __fdiv_rn(c[i], b[i+delta]);
#endif
      bNew = b[i] - a[i+delta] * tmp2;
      dNew = d[i] - d[i+delta] * tmp2;
      aNew = 0;
      cNew = -c[i+delta] * tmp2;  
    }
    else if((system_size-i-1) < delta)
    {
#ifndef NATIVE_DIVIDE
      float tmp = a[i] / b[i-delta];
#else
      float tmp = __fdiv_rn(a[i], b[i-delta]);
#endif
      bNew = b[i] - c[i-delta] * tmp;
      dNew = d[i] - d[i-delta] * tmp;
      aNew = -a[i-delta] * tmp;
      cNew = 0;      
    }
    else        
    {
#ifndef NATIVE_DIVIDE
      float tmp1 = a[i] / b[i-delta];
      float tmp2 = c[i] / b[i+delta];
#else
      float tmp1 = __fdiv_rn(a[i], b[i-delta]);
      float tmp2 = __fdiv_rn(c[i], b[i+delta]);
#endif
      bNew = b[i] - c[i-delta] * tmp1 - a[i+delta] * tmp2;
      dNew = d[i] - d[i-delta] * tmp1 - d[i+delta] * tmp2;
      aNew = -a[i-delta] * tmp1;
      cNew = -c[i+delta] * tmp2;
    }

    __syncthreads();

    b[i] = bNew;
    d[i] = dNew;
    a[i] = aNew;
    c[i] = cNew;  

    delta *= 2;
    __syncthreads();
  }

  if (thid < delta)
  {
    int addr1 = thid;
    int addr2 = thid + delta;
    float tmp3 = b[addr2] * b[addr1] - c[addr1] * a[addr2];
#ifndef NATIVE_DIVIDE
    x[addr1] = (b[addr2] * d[addr1] - c[addr1] * d[addr2]) / tmp3;
    x[addr2] = (d[addr2] * b[addr1] - d[addr1] * a[addr2]) / tmp3;
#else
    x[addr1] = __fdiv_rn((b[addr2] * d[addr1] - c[addr1] * d[addr2]), tmp3);
    x[addr2] = __fdiv_rn((d[addr2] * b[addr1] - d[addr1] * a[addr2]), tmp3);
#endif
  }

  __syncthreads();

  x_d[thid + blid * system_size] = x[thid];
}

__global__ void pcr_branch_free_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
    const int system_size, 
    const int num_systems, 
    const int iterations)
{
  extern __shared__ float shared[];

  int thid = threadIdx.x;
  int blid = blockIdx.x;

  int delta = 1;

  float* a = shared;
  float* b = &a[system_size+1];
  float* c = &b[system_size+1];
  float* d = &c[system_size+1];
  float* x = &d[system_size+1];

  a[thid] = a_d[thid + blid * system_size];
  b[thid] = b_d[thid + blid * system_size];
  c[thid] = c_d[thid + blid * system_size];
  d[thid] = d_d[thid + blid * system_size];

  float aNew, bNew, cNew, dNew;

  __syncthreads();

  // parallel cyclic reduction
  for (int j = 0; j < iterations; j++)
  {
    int i = thid;

    int iRight = i+delta;
    iRight = iRight & (system_size-1);

    int iLeft = i-delta;
    iLeft = iLeft & (system_size-1);

#ifndef NATIVE_DIVIDE
    float tmp1 = a[i] / b[iLeft];
    float tmp2 = c[i] / b[iRight];
#else
    float tmp1 = __fdiv_rn(a[i], b[iLeft]);
    float tmp2 = __fdiv_rn(c[i], b[iRight]);
#endif

    bNew = b[i] - c[iLeft] * tmp1 - a[iRight] * tmp2;
    dNew = d[i] - d[iLeft] * tmp1 - d[iRight] * tmp2;
    aNew = -a[iLeft] * tmp1;
    cNew = -c[iRight] * tmp2;

    __syncthreads();

    b[i] = bNew;
    d[i] = dNew;
    a[i] = aNew;
    c[i] = cNew;  

    delta *= 2;
    __syncthreads();
  }

  if (thid < delta)
  {
    int addr1 = thid;
    int addr2 = thid + delta;
    float tmp3 = b[addr2] * b[addr1] - c[addr1] * a[addr2];
#ifndef NATIVE_DIVIDE
    x[addr1] = (b[addr2] * d[addr1] - c[addr1] * d[addr2]) / tmp3;
    x[addr2] = (d[addr2] * b[addr1] - d[addr1] * a[addr2]) / tmp3;
#else
    x[addr1] = __fdiv_rn((b[addr2] * d[addr1] - c[addr1] * d[addr2]), tmp3);
    x[addr2] = __fdiv_rn((d[addr2] * b[addr1] - d[addr1] * a[addr2]), tmp3);
#endif
  }

  __syncthreads();

  x_d[thid + blid * system_size] = x[thid];
}




////////////////////////////////////////////////////////////////////////////////
// FILE 10/16: pcr_small_systems.h
// RELATIVE PATH: tridiagonal-cuda/pcr_small_systems.h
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
 * Tridiagonal solvers.
 * Host code for parallel pcr reduction (PCR).
 *
 * NVIDIA, Nikolai Sakharnykh, 2009
 */

#ifndef _PCR_SMALL_SYSTEMS_
#define _PCR_SMALL_SYSTEMS_

#include <cuda.h>
#include "tridiagonal.h"
#include "pcr_kernels.cu"

const char *pcrKernelNames[] = { 
  "pcr_small_systems_kernel",    // original version
  "pcr_branch_free_kernel",      // optimized branch-free version
};  

double pcr_small_systems(float *a, float *b, float *c, float *d, float *x, 
    int system_size, int num_systems, int id = 0)
{
  shrLog(" %s\n", pcrKernelNames[id]);

  const unsigned int mem_size = num_systems * system_size * sizeof(float);
  float* a_d;
  cudaMalloc((void**)&a_d, mem_size);
  cudaMemcpy(a_d, a, mem_size, cudaMemcpyHostToDevice); 

  float* b_d;
  cudaMalloc((void**)&b_d, mem_size);
  cudaMemcpy(b_d, b, mem_size, cudaMemcpyHostToDevice); 

  float* c_d;
  cudaMalloc((void**)&c_d, mem_size); 
  cudaMemcpy(c_d, c, mem_size, cudaMemcpyHostToDevice);

  float* d_d;
  cudaMalloc((void**)&d_d, mem_size); 
  cudaMemcpy(d_d, d, mem_size, cudaMemcpyHostToDevice);

  float* x_d;
  cudaMalloc((void**)&x_d, mem_size); 

  size_t szGlobalWorkSize;
  size_t szLocalWorkSize;
  int iterations = log2(system_size/2);

  // set execution parameters
  szLocalWorkSize = system_size;
  szGlobalWorkSize = num_systems; 

  dim3 gws (szGlobalWorkSize);
  dim3 lws (szLocalWorkSize);

  // warm up
  if (id == 0)
    pcr_small_systems_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>(
        a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
  else
    pcr_branch_free_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>( 
        a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);

  cudaDeviceSynchronize();

  shrLog("  looping %i times..\n", BENCH_ITERATIONS);  

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    if (id == 0)
      pcr_small_systems_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>(
          a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
    else
      pcr_branch_free_kernel<<<gws, lws, (system_size+1)*5*sizeof(float)>>>( 
          a_d, b_d, c_d, d_d, x_d, system_size, num_systems, iterations);
  }
  cudaDeviceSynchronize();
  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  // write-back to the array x
  cudaMemcpy(x, x_d, mem_size, cudaMemcpyDeviceToHost); 

  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(c_d);
  cudaFree(d_d);
  cudaFree(x_d);
  return time;
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/16: shrUtils.cu
// RELATIVE PATH: tridiagonal-cuda/shrUtils.cu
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

// Helper function to return precision delta time for 3 counters since last call based upon host high performance counter
// *********************************************************************
double shrDeltaT(int iCounterID = 0)
{
  // local var for computation of microseconds since last call
  double DeltaT;

#ifdef _WIN32 // Windows version of precision host timer

  // Variables that need to retain state between calls
  static LARGE_INTEGER liOldCount[3] = { {0, 0}, {0, 0}, {0, 0} };

  // locals for new count, new freq and new time delta 
  LARGE_INTEGER liNewCount, liFreq;
  if (QueryPerformanceFrequency(&liFreq))
  {
    // Get new counter reading
    QueryPerformanceCounter(&liNewCount);

    if (iCounterID >= 0 && iCounterID <= 2) 
    {
      // Calculate time difference for timer 0.  (zero when called the first time) 
      DeltaT = liOldCount[iCounterID].LowPart ? (((double)liNewCount.QuadPart - (double)liOldCount[iCounterID].QuadPart) / (double)liFreq.QuadPart) : 0.0;
      // Reset old count to new
      liOldCount[iCounterID] = liNewCount;
    }
    else 
    {
      // Requested counter ID out of range
      DeltaT = -9999.0;
    }

    // Returns time difference in seconds sunce the last call
    return DeltaT;
  }
  else
  {
    // No high resolution performance counter
    return -9999.0;
  }
#elif defined(UNIX) // Linux version of precision host timer. See http://www.informit.com/articles/article.aspx?p=23618&seqNum=8
  static struct timeval _NewTime;  // new wall clock time (struct representation in seconds and microseconds)
  static struct timeval _OldTime[3]; // old wall clock timers 0, 1, 2 (struct representation in seconds and microseconds)

  // Get new counter reading
  gettimeofday(&_NewTime, NULL);

  if (iCounterID >= 0 && iCounterID <= 2) 
  {
    // Calculate time difference for timer (iCounterID).  (zero when called the first time) 
    DeltaT = ((double)_NewTime.tv_sec + 1.0e-6 * (double)_NewTime.tv_usec) - 
             ((double)_OldTime[iCounterID].tv_sec + 1.0e-6 * (double)_OldTime[iCounterID].tv_usec);
    // Reset old timer (iCounterID) to new timer
    _OldTime[iCounterID].tv_sec  = _NewTime.tv_sec;
    _OldTime[iCounterID].tv_usec = _NewTime.tv_usec;
  }
  else 
  {
    // Requested counterID is out of rangewith respect to available counters
    DeltaT = -9999.0;
  }

  // Returns time difference in seconds sunce the last call
  return DeltaT;

#elif defined (__APPLE__) || defined (MACOSX)
  static time_t _NewTime;
  static time_t _OldTime[3];

  _NewTime  = clock();

  if (iCounterID >= 0 && iCounterID <= 2) 
  {
    // Calculate time difference for timer (iCounterID).  (zero when called the first time) 
    DeltaT = double(_NewTime-_OldTime[iCounterID])/CLOCKS_PER_SEC;

    // Reset old time (iCounterID) to the new one
    _OldTime[iCounterID].tv_sec  = _NewTime.tv_sec;
    _OldTime[iCounterID].tv_usec = _NewTime.tv_usec;
  }
  else 
  {
    // Requested counter ID out of range
    DeltaT = -9999.0;
  }
  return DeltaT;
#else
  printf("shrDeltaT returning early\n");
#endif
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
// FILE 12/16: shrUtils.h
// RELATIVE PATH: tridiagonal-cuda/shrUtils.h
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

// Beginning of GPU Architecture definitions
inline int ConvertSMVer2Cores(int major, int minor)
{
	// Defines for GPU Architecture types (using the SM version to determine the # of cores per SM
	typedef struct {
		int SM; // 0xMm (hexidecimal notation), M = SM Major version, and m = SM minor version
		int Cores;
	} sSMtoCores;

	sSMtoCores nGpuArchCoresPerSM[] = 
	{ { 0x10,  8 }, // Tesla Generation (SM 1.0) G80 class
	  { 0x11,  8 }, // Tesla Generation (SM 1.1) G8x class
	  { 0x12,  8 }, // Tesla Generation (SM 1.2) G9x class
	  { 0x13,  8 }, // Tesla Generation (SM 1.3) GT200 class
	  { 0x20, 32 }, // Fermi Generation (SM 2.0) GF100 class
	  { 0x21, 48 }, // Fermi Generation (SM 2.1) GF10x class
	  { 0x30, 192}, // Kepler Generation (SM 3.0) GK10x class
	  { 0x35, 192}, // Kepler Generation (SM 3.5) GK11x class
	  {   -1, -1 }
	};

	int index = 0;
	while (nGpuArchCoresPerSM[index].SM != -1) {
		if (nGpuArchCoresPerSM[index].SM == ((major << 4) + minor) ) {
			return nGpuArchCoresPerSM[index].Cores;
		}
		index++;
	}
    // If we don't find the values, we default use the previous one to run properly
    printf("MapSMtoCores for SM %d.%d is undefined.  Default to use %d Cores/SM\n", major, minor, nGpuArchCoresPerSM[7].Cores);
    return nGpuArchCoresPerSM[7].Cores;
}
// end of GPU Architecture definitions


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



////////////////////////////////////////////////////////////////////////////////
// FILE 13/16: sweep_kernels.cu
// RELATIVE PATH: tridiagonal-cuda/sweep_kernels.cu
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
 * Tridiagonal solvers.
 * Device code for sweep solver (one-system-per-thread).
 * 
 * NVIDIA, Nikolai Sakharnykh, 2009
 */


// solves a bunch of tridiagonal linear systems
// much better performance when doing data reordering before
// so that all memory accesses are coalesced
__global__ void sweep_small_systems_local_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
    const int system_size, 
    const int num_systems,
    const bool reorder)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  // need to check for in-bounds because of the thread block size
  if (i >= num_systems) return;

  int stride = reorder ? num_systems: 1;
  int base_idx = reorder ? i : i * system_size;

  // local memory
  float a[128];

  float c1, c2, c3;
  float f_i, x_prev, x_next;

  // solving next system:  
  // c1 * u_i+1 + c2 * u_i + c3 * u_i-1 = f_i

  c1 = c_d[base_idx];
  c2 = b_d[base_idx];
  f_i = d_d[base_idx];

#ifndef NATIVE_DIVIDE
  a[1] = - c1 / c2;
  x_prev = f_i / c2;
#else
  a[1] = - __fdiv_rn(c1, c2);
  x_prev = __fdiv_rn(f_i, c2);
#endif

  // forward trace
  int idx = base_idx;
  x_d[base_idx] = x_prev;
  for (int k = 1; k < system_size-1; k++)
  {
    idx += stride;

    c1 = c_d[idx];
    c2 = b_d[idx];
    c3 = a_d[idx];
    f_i = d_d[idx];

    float q = (c3 * a[k] + c2);
#ifndef NATIVE_DIVIDE
    float t = 1 / q; 
#else
    float t = __frcp_rn(q);
#endif
    x_next = (f_i - c3 * x_prev) * t;
    x_d[idx] = x_prev = x_next;

    a[k+1] = - c1 * t;
  }

  idx += stride;

  c2 = b_d[idx];
  c3 = a_d[idx];
  f_i = d_d[idx];

  float q = (c3 * a[system_size-1] + c2);
#ifndef NATIVE_DIVIDE
  float t = 1 / q; 
#else
  float t = __frcp_rn(q);
#endif 
  x_next = (f_i - c3 * x_prev) * t;
  x_d[idx] = x_prev = x_next;

  // backward trace
  for (int k = system_size-2; k >= 0; k--)
  {
    idx -= stride;
    x_next = x_d[idx];
    x_next += x_prev * a[k+1];
    x_d[idx] = x_prev = x_next;
  }
}

__device__
inline int getLocalIdx(int i, int k, int num_systems)
{
  return i + num_systems * k;

  // uncomment for uncoalesced mem access
  // return k + system_size * i;
}

__global__ void sweep_small_systems_global_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
          float*__restrict__ w_d, 
    const int system_size, 
    const int num_systems,
    const bool reorder)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  // need to check for in-bounds because of the thread block size
  if (i >= num_systems) return;

  int stride = reorder ? num_systems: 1;
  int base_idx = reorder ? i : i * system_size;

  float c1, c2, c3;
  float f_i, x_prev, x_next;

  // solving next system:  
  // c1 * u_i+1 + c2 * u_i + c3 * u_i-1 = f_i

  c1 = c_d[base_idx];
  c2 = b_d[base_idx];
  f_i = d_d[base_idx];

#ifndef NATIVE_DIVIDE
  w_d[getLocalIdx(i, 1, num_systems)] = - c1 / c2;
  x_prev = f_i / c2;
#else
  w_d[getLocalIdx(i, 1, num_systems)] = __fdiv_rn(-c1, c2);
  x_prev = __fdiv_rn(f_i, c2);
#endif

  // forward trace
  int idx = base_idx;
  x_d[base_idx] = x_prev;
  for (int k = 1; k < system_size-1; k++)
  {
    idx += stride;

    c1 = c_d[idx];
    c2 = b_d[idx];
    c3 = a_d[idx];
    f_i = d_d[idx];

    float q = (c3 * w_d[getLocalIdx(i, k, num_systems)] + c2);
#ifndef NATIVE_DIVIDE
    float t = 1 / q; 
#else
    float t = __frcp_rn(q);
#endif
    x_next = (f_i - c3 * x_prev) * t;
    x_d[idx] = x_prev = x_next;

    w_d[getLocalIdx(i, k+1, num_systems)] = - c1 * t;
  }

  idx += stride;

  c2 = b_d[idx];
  c3 = a_d[idx];
  f_i = d_d[idx];

  float q = (c3 * w_d[getLocalIdx(i, system_size-1, num_systems)] + c2);
#ifndef NATIVE_DIVIDE
  float t = 1 / q; 
#else
  float t = __frcp_rn(q);
#endif 
  x_next = (f_i - c3 * x_prev) * t;
  x_d[idx] = x_prev = x_next;

  // backward trace
  for (int k = system_size-2; k >= 0; k--)
  {
    idx -= stride;
    x_next = x_d[idx];
    x_next += x_prev * w_d[getLocalIdx(i, k+1, num_systems)];
    x_d[idx] = x_prev = x_next;
  }
}

__device__
inline float4 load(const float* a, int i)
{
  return make_float4(a[i], a[i+1], a[i+2], a[i+3]);
}

__device__
inline void store(float* a, int i, float4 v)
{
  a[i] = v.x;
  a[i+1] = v.y;
  a[i+2] = v.z;
  a[i+3] = v.w;
}

inline __device__ float4 operator*(float4 a, float4 b)
{
  return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}

inline __device__ float4 operator/(float4 a, float4 b)
{
  return make_float4(a.x / b.x, a.y / b.y, a.z / b.z, a.w / b.w);
}

inline __device__ float4 operator+(float4 a, float4 b)
{
  return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}

inline __device__ float4 operator-(float4 a, float4 b)
{
  return make_float4(a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w);
}

inline __device__ float4 native_divide(float4 a, float4 b)
{
  return make_float4(
  __fdiv_rn(a.x , b.x),
  __fdiv_rn(a.y , b.y),
  __fdiv_rn(a.z , b.z),
  __fdiv_rn(a.w , b.w));
}

inline __device__ float4 native_recip(float4 a)
{
  return make_float4(
  __frcp_rn(a.x),
  __frcp_rn(a.y),
  __frcp_rn(a.z),
  __frcp_rn(a.w));
}

inline __device__ float4 operator-(float4 &a)
{
    return make_float4(-a.x, -a.y, -a.z, -a.w);
}

inline __device__ void operator+=(float4 &a, float4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}

__global__ void sweep_small_systems_global_vec4_kernel(
    const float*__restrict__ a_d, 
    const float*__restrict__ b_d, 
    const float*__restrict__ c_d, 
    const float*__restrict__ d_d, 
          float*__restrict__ x_d, 
          float*__restrict__ w_d, 
    const int system_size, 
    const int num_systems,
    const bool reorder)
{
  int j = blockIdx.x * blockDim.x + threadIdx.x;
  int i = j << 2;

  // need to check for in-bounds because of the thread block size
  if (i >= num_systems) return;

  int stride = reorder ? num_systems: 4;
  int base_idx = reorder ? i : i * system_size;

  float4 c1, c2, c3;
  float4 f_i, x_prev, x_next;

  // solving next system:  
  // c1 * u_i+1 + c2 * u_i + c3 * u_i-1 = f_i

  c1 = load(c_d, base_idx);
  c2 = load(b_d, base_idx);
  f_i = load(d_d, base_idx);

#ifndef NATIVE_DIVIDE
  store(w_d, getLocalIdx(i, 1, num_systems), - c1 / c2);
  x_prev = f_i / c2;
#else
  store(w_d, getLocalIdx(i, 1, num_systems), native_divide(-c1, c2));
  x_prev = native_divide(f_i, c2);
#endif

  // forward trace
  int idx = base_idx;
  store(x_d, base_idx, x_prev);
  for (int k = 1; k < system_size-1; k++)
  {
    idx += stride;

    c1 = load(c_d, idx);
    c2 = load(b_d, idx);
    c3 = load(a_d, idx);
    f_i = load(d_d, idx);

    float4 q = (c3 * load(w_d, getLocalIdx(i, k, num_systems)) + c2);
#ifndef NATIVE_DIVIDE
    float4 t = make_float4(1,1,1,1) / q; 
#else
    float4 t = native_recip(q);
#endif
    x_next = (f_i - c3 * x_prev) * t;
    x_prev = x_next;
    store(x_d, idx, x_prev);

    store(w_d, getLocalIdx(i, k+1, num_systems), - c1 * t);
  }

  idx += stride;

  c2 = load(b_d, idx);
  c3 = load(a_d, idx);
  f_i = load(d_d, idx);

  float4 q = (c3 * load(w_d, getLocalIdx(i, system_size-1, num_systems)) + c2);
#ifndef NATIVE_DIVIDE
  float4 t = make_float4(1,1,1,1) / q; 
#else
  float4 t = native_recip(q);
#endif 
  x_next = (f_i - c3 * x_prev) * t;
  x_prev = x_next;
  store(x_d, idx, x_prev);

  // backward trace
  for (int k = system_size-2; k >= 0; k--)
  {
    idx -= stride;
    x_next = load(x_d, idx);
    x_next += x_prev * load(w_d, getLocalIdx(i, k+1, num_systems));
    x_prev = x_next;
    store(x_d, idx, x_prev); 
  }
}

// This kernel is optimized to ensure all global reads and writes are coalesced,
// and to avoid bank conflicts in shared memory.  This kernel is up to 11x faster
// than the naive kernel below.  Note that the shared memory array is sized to 
// (BLOCK_DIM+1)*BLOCK_DIM.  This pads each row of the 2D block in shared memory 
// so that bank conflicts do not occur when threads address the array column-wise.
__global__ void transpose(
          float*__restrict__ odata, 
    const float*__restrict__ idata, 
    const int width, 
    const int height) 
{
  __shared__ float block[TRANSPOSE_BLOCK_DIM * (TRANSPOSE_BLOCK_DIM+1)];

  int blockIdxx = blockIdx.x;
  int blockIdxy = blockIdx.y;

  int threadIdxx = threadIdx.x;
  int threadIdxy = threadIdx.y;

  // evaluate coordinates and check bounds
  int i0 = __mul24(blockIdxx, BLOCK_DIM) + threadIdxx;
  int j0 = __mul24(blockIdxy, BLOCK_DIM) + threadIdxy;

  if (i0 >= width || j0 >= height) return;

  int i1 = __mul24(blockIdxy, BLOCK_DIM) + threadIdxx;
  int j1 = __mul24(blockIdxx, BLOCK_DIM) + threadIdxy;

  if (i1 >= height || j1 >= width) return;

  int idx_a = i0 + __mul24(j0, width);
  int idx_b = i1 + __mul24(j1, height);

  // read the tile from global memory into shared memory
  block[threadIdxy * (BLOCK_DIM+1) + threadIdxx] = idata[idx_a];

  __syncthreads();

  // write back to transposed array
  odata[idx_b] = block[threadIdxx * (BLOCK_DIM+1) + threadIdxy];
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/16: sweep_small_systems.h
// RELATIVE PATH: tridiagonal-cuda/sweep_small_systems.h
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

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Host code for sweep solver (one-system-per-thread).
 *
 * NVIDIA, Nikolai Sakharnykh, 2009
 */

#ifndef _SWEEP_SMALL_SYSTEMS_
#define _SWEEP_SMALL_SYSTEMS_

#include <cuda.h>
#include <algorithm>   // std::swap
#include "tridiagonal.h"
#include "sweep_kernels.cu"


const char *sweepKernelNames[] = { 
  "sweep_small_systems_local_kernel",      // use local memory for temp array
  "sweep_small_systems_global_kernel",    // use global memory for temp array
  "sweep_small_systems_global_vec4_kernel",  // use global memory abd solve 4 systems per thread
  "transpose",              // data reordering
};  

double runReorderKernel(float* d_a, float* d_t, int width, int height)
{
  size_t szGlobalWorkSize[2];
  size_t szLocalWorkSize[2];

  // set transpose kernel execution parameters
  szLocalWorkSize[0] = TRANSPOSE_BLOCK_DIM;
  szLocalWorkSize[1] = TRANSPOSE_BLOCK_DIM;
  szGlobalWorkSize[0] = shrRoundUp(TRANSPOSE_BLOCK_DIM, width) / TRANSPOSE_BLOCK_DIM;
  szGlobalWorkSize[1] = shrRoundUp(TRANSPOSE_BLOCK_DIM, height) / TRANSPOSE_BLOCK_DIM;
  dim3 gws (szGlobalWorkSize[0], szGlobalWorkSize[1]);
  dim3 lws (szLocalWorkSize[0], szLocalWorkSize[1]);

  transpose<<<gws, lws>>>(d_t, d_a, width, height);

  cudaDeviceSynchronize();

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    transpose<<<gws, lws>>>(d_t, d_a, width, height);
  }
  cudaDeviceSynchronize();

  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  return time;
}

double runSweepKernel(
    float* a_d, 
    float* b_d, 
    float* c_d, 
    float* d_d, 
    float* x_d, 
    float* t_d, 
    float* w_d, 
    int system_size, 
    int num_systems,
    bool reorder)
{
  size_t szGlobalWorkSize;
  size_t szLocalWorkSize;

  // set main kernel execution parameters
  if (useVec4) szLocalWorkSize = SWEEP_BLOCK_SIZE / 4;
  else szLocalWorkSize = SWEEP_BLOCK_SIZE;
  szGlobalWorkSize = shrRoundUp(SWEEP_BLOCK_SIZE, num_systems) / szLocalWorkSize;

  dim3 gws (szGlobalWorkSize);
  dim3 lws (szLocalWorkSize);

  // warm up
  if (useLmem) 
    sweep_small_systems_local_kernel<<<gws, lws>>> (
      a_d, b_d, c_d, d_d, x_d, system_size, num_systems, reorder);
  else if (useVec4) 
    sweep_small_systems_global_vec4_kernel<<<gws, lws>>> (
      a_d, b_d, c_d, d_d, x_d, w_d, system_size, num_systems, reorder);
  else 
    sweep_small_systems_global_kernel<<<gws, lws>>> (
      a_d, b_d, c_d, d_d, x_d, w_d, system_size, num_systems, reorder);

  cudaDeviceSynchronize();

  shrLog("  looping %i times..\n", BENCH_ITERATIONS);  

  // run computations on GPUs in parallel
  double sum_time = 0.0;
  shrDeltaT(0);
  for (int iCycles = 0; iCycles < BENCH_ITERATIONS; iCycles++)
  {
    if (useLmem) 
      sweep_small_systems_local_kernel<<<gws, lws>>> (
        a_d, b_d, c_d, d_d, x_d, system_size, num_systems, reorder);
    else if (useVec4) 
      sweep_small_systems_global_vec4_kernel<<<gws, lws>>> (
        a_d, b_d, c_d, d_d, x_d, w_d, system_size, num_systems, reorder);
    else 
      sweep_small_systems_global_kernel<<<gws, lws>>> (
        a_d, b_d, c_d, d_d, x_d, w_d, system_size, num_systems, reorder);
  }

  cudaDeviceSynchronize();
  sum_time = shrDeltaT(0);
  double time = sum_time / BENCH_ITERATIONS;

  return time;
}

double sweep_small_systems(float *a, float *b, float *c, float *d, float *x, 
    int system_size, int num_systems, bool reorder = false)
{
  if (reorder) shrLog("sweep_data_reorder_kernel\n"); 
  if (useLmem) shrLog("%s\n", sweepKernelNames[0]); 
  else if (useVec4) shrLog("%s\n", sweepKernelNames[2]); 
  else shrLog("%s\n", sweepKernelNames[1]); 

  const unsigned int mem_size = num_systems * system_size * sizeof(float);
  float* a_d;
  cudaMalloc((void**)&a_d, mem_size);
  cudaMemcpy(a_d, a, mem_size, cudaMemcpyHostToDevice); 

  float* b_d;
  cudaMalloc((void**)&b_d, mem_size);
  cudaMemcpy(b_d, b, mem_size, cudaMemcpyHostToDevice); 

  float* c_d;
  cudaMalloc((void**)&c_d, mem_size); 
  cudaMemcpy(c_d, c, mem_size, cudaMemcpyHostToDevice);

  float* d_d;
  cudaMalloc((void**)&d_d, mem_size); 
  cudaMemcpy(d_d, d, mem_size, cudaMemcpyHostToDevice);

  float* x_d;
  cudaMalloc((void**)&x_d, mem_size); 

  float* t_d;
  cudaMalloc((void**)&t_d, mem_size); 

  float* w_d;
  cudaMalloc((void**)&w_d, mem_size); 

  int workSize = num_systems;

  double reorder_time = 0.0;
  double solver_time = 0.0;

  if (reorder)
  {
    // transpose input data
    reorder_time += runReorderKernel(a_d, t_d, system_size, workSize);
    std::swap(a_d, t_d);

    reorder_time += runReorderKernel(b_d, t_d, system_size, workSize);
    std::swap(b_d, t_d);

    reorder_time += runReorderKernel(c_d, t_d, system_size, workSize);
    std::swap(c_d, t_d);

    reorder_time += runReorderKernel(d_d, t_d, system_size, workSize);
    std::swap(d_d, t_d);
  }

  // run solver
  solver_time = runSweepKernel(a_d, b_d, c_d, d_d, 
      x_d, t_d, w_d, system_size, workSize, reorder);

  if (reorder)
  {
    // transpose result back
    reorder_time += runReorderKernel(x_d, t_d, workSize, system_size);
    std::swap(x_d, t_d);
  }
  
  // copy result from device to host 
  cudaMemcpy(x, x_d, mem_size, cudaMemcpyDeviceToHost); 

  cudaFree(a_d);
  cudaFree(b_d);
  cudaFree(c_d);
  cudaFree(d_d);
  cudaFree(x_d);
  cudaFree(t_d);
  cudaFree(w_d);

  return solver_time + reorder_time;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 15/16: test_gen_result_check.h
// RELATIVE PATH: tridiagonal-cuda/test_gen_result_check.h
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

/*
 * Copyright 1993-2010 NVIDIA Corporation.  All rights reserved.
 * 
 * Tridiagonal solvers.
 * Test-rig code by UC Davis, Yao Zhang, 2009.
 *
 * NVIDIA, Nikolai Sakharnykh, 2009.
 */

#ifndef _TEST_GEN_RESULT_CHECK_
#define _TEST_GEN_RESULT_CHECK_ 

int log2(int n)
{
  int res = 0;
  while (n > 1) { n >>= 1; res++; }
  return res;
}

float rand01()
{
  return float(rand())/float(RAND_MAX);
}

void test_gen_cyclic(float *a, float *b, float *c, float *d, float *x, int system_size, int choice)
{
  //fixed value, stable (no overflow, inf, nan etc)
  if (choice==0)
  {
    for (int j = 0; j < system_size; j++)
    {
      a[j]=(float)j;
      b[j]=(float)(j+1);
      c[j]=(float)(j+1);

      d[j]=(float)(j+1);
      x[j]=0.0f;
    }
    a[0]=0.0f;
    c[system_size-1] = 0.0f;
  }

  //random
  if (choice==1)
  {
    for (int j = 0; j < system_size; j++)
    {
      b[j]=rand01();
      a[j]=rand01();
      c[j]=rand01();
      d[j]=rand01();
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;
  }

  //diagonally dominant
  if (choice==2)
  {
    for (int j = 0; j < system_size; j++)
    {
      float ratio = rand01();
      b[j]=rand01();
      a[j]=b[j]*ratio*0.5f;
      c[j]=b[j]*(1.0f-ratio)*0.5f;
      d[j]=rand01();
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;
  }

  //random not stable for cyclic reduction
  if (choice==3)
  {
    for (int j = 0; j < system_size; j++)
    {
      b[j]=(float)rand01()+3.0f;
      a[j]=(float)rand01()+3.0f;
      c[j]=(float)rand01()+3.0f;
      d[j]=(float)rand01()+3.0f;
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;

  }

  //1d wave equation, shallow water
  if (choice==4)
  {
    //the files have to be in ANSI format
    file_read_array(a, system_size, "a256.txt");
    file_read_array(b, system_size, "b256.txt");
    file_read_array(c, system_size, "c256.txt");
    file_read_array(d, system_size, "d256.txt");
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;
  }

  if (choice==5)
  {
    //the files have to be in ANSI format
    file_read_array(a, system_size, "a512.txt");
    file_read_array(b, system_size, "b512.txt");
    file_read_array(c, system_size, "c512.txt");
    file_read_array(d, system_size, "d512.txt");
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;
  }

}

void test_gen_doubling(float *a,float *b,float *c,float *d,float *x,int system_size,int choice)
{
  //fixed value, stable (no overflow, inf, nan etc)
  if (choice==0)
  {
    for (int j = 0; j < system_size; j++)
    {
      a[j]=(float)j;
      b[j]=(float)(j+1);
      c[j]=(float)(j+1);
      d[j]=(float)(j+1);
      x[j]=0.0f;
    }
    a[0] = 0.0f;
    c[system_size-1] = 1.0f;
  }

  //random
  if (choice==1)
  {
    for (int j = 0; j < system_size; j++)
    {
      b[j]=rand01();
      a[j]=rand01();
      c[j]=rand01();
      d[j]=rand01();
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 1.0f;
  }

  //diagonally dominant, not stable for doubling recursive
  if (choice==2)
  {
    for (int j = 0; j < system_size; j++)
    {
      float ratio = rand01();
      b[j]=rand01();
      a[j]=b[j]*ratio*0.5f;
      c[j]=b[j]*(1.0f-ratio)*0.5f;
      d[j]=rand01();
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 1.0f;
  }

  //stable for doubling recursive
  if (choice==3)
  {
    for (int j = 0; j < system_size; j++)
    {
      b[j]=rand01()+3.0f;
      a[j]=rand01()+3.0f;
      c[j]=rand01()+3.0f;
      d[j]=rand01()+3.0f;
      x[j]=0.0f;
    }      
    a[0] = 0.0f;
    c[system_size-1] = 1.0f;
  }

  /*1d wave equation, shallow water
  if (choice==4)
  {
    //the files have to in ANSI format
    file_read_array(a, system_size, "a256.txt");
    file_read_array(b, system_size, "b256.txt");
    file_read_array(c, system_size, "c256.txt");
    file_read_array(d, system_size, "d256.txt");
    a[0] = 0.0f;
    c[system_size-1] = 1.0f;
  }

  if (choice==5)
  {
    //the files have to be in ANSI format
    file_read_array(a, system_size, "a512.txt");
    file_read_array(b, system_size, "b512.txt");
    file_read_array(c, system_size, "c512.txt");
    file_read_array(d, system_size, "d512.txt");
    a[0] = 0.0f;
    c[system_size-1] = 0.0f;
  }
*/
}

float compare(float *x1, float *x2, int num_elements)
{
  float mean = 0.0f; //mean error
  float root = 0.0f;//root mean square error
  float max = 0.0f; //max error
  for (int i = 0; i < num_elements; i++)
  {
    root += (x1[i] - x2[i]) * (x1[i] - x2[i]);
    mean += fabs(x1[i] - x2[i]);
    if(fabs(x1[i] - x2[i])>max) max = fabs(x1[i] - x2[i]);
  }
  mean /= (float)num_elements;
  root /= (float)num_elements;
  root = sqrt(root); 
  //printf("mean=%f|root mean square=%f|max=%f\n",mean,root,max);
  //return max;
  return root;
}

void compare_small_systems(float *x1,float *x2,int system_size, int num_systems)
{
  float avg_of_all_systems =0;

  for (int i = 0; i < num_systems; i++)
  {
    float diff = compare(&x1[i * system_size], &x2[i * system_size], system_size);
    //printf("i=%d max error=%f\n",i,diff);
    //printf("i=%d root mean square error=%f\n",i,diff);

    avg_of_all_systems = avg_of_all_systems + diff;

    //if(diff>0.01)
    //printf("large error,i=%d root mean square error * 1000000 =%f\n",i,diff*1000000);
  }

  avg_of_all_systems /= (float)num_systems;
  shrLog("  err = %.4f\n\n", avg_of_all_systems * 1.0e6);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 16/16: tridiagonal.h
// RELATIVE PATH: tridiagonal-cuda/tridiagonal.h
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

#ifndef COMMON_H
#define COMMON_H

#define NATIVE_DIVIDE   // use native divide in the kernels

#define TRANSPOSE_BLOCK_DIM    16
#define BLOCK_DIM TRANSPOSE_BLOCK_DIM
#define REORDER

//#define OUTPUT_RESULTS

#ifndef BENCH_ITERATIONS
#define BENCH_ITERATIONS  1
#endif


#endif


