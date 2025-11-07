================================================================================
PROGRAM: ssim-cuda
SOURCE FILES: 16
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/16: gdt.cpp
// RELATIVE PATH: gdt/gdt.cpp
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018-2019 Ingo Wald                                            //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#include "gdt.h"
#include "math/vec.h"
#include "math/mat.h"



////////////////////////////////////////////////////////////////////////////////
// FILE 2/16: gdt.h
// RELATIVE PATH: gdt/gdt.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once


#include <stdio.h>
#include <iostream>
#include <stdexcept>
#include <memory>
#include <assert.h>
#include <string>
#include <math.h>
#ifdef __CUDA_ARCH__
#  include <math_constants.h>
#else
#  include <cmath>
#endif
#include <algorithm>
#ifdef __GNUC__
#  include <sys/time.h>
#  include <stdint.h>
#endif
#include <stdexcept>


#ifdef _WIN32
    #ifndef WIN32_LEAN_AND_MEAN
        #define WIN32_LEAN_AND_MEAN
    #endif
    #include <Windows.h>
    #ifdef min
        #undef min
    #endif
    #ifdef max
        #undef max
    #endif
#endif


#if defined(_MSC_VER)
#  define GDT_DLL_EXPORT __declspec(dllexport)
#  define GDT_DLL_IMPORT __declspec(dllimport)
#elif defined(__clang__) || defined(__GNUC__)
#  define GDT_DLL_EXPORT __attribute__((visibility("default")))
#  define GDT_DLL_IMPORT __attribute__((visibility("default")))
#else
#  define GDT_DLL_EXPORT
#  define GDT_DLL_IMPORT
#endif


#if 1
# define GDT_INTERFACE /* nothing */
#else
//#if defined(GDT_DLL_INTERFACE)
#  ifdef gdt_EXPORTS
#    define GDT_INTERFACE GDT_DLL_EXPORT
#  else
#    define GDT_INTERFACE GDT_DLL_IMPORT
#  endif
//#else
//#  define GDT_INTERFACE /*static lib*/
//#endif
#endif


// #ifndef PRINT
// # define PRINT(var) std::cout << #var << "=" << var << std::endl;
// # define PING std::cout << __FILE__ << "::" << __LINE__ << ": " << __FUNCTION__ << std::endl;
// #endif


#if defined(__CUDACC__) || defined(__HIPCC__)
# define __gdt_device   __device__
# define __gdt_host     __host__
#else
# define __gdt_device   /* ignore */
# define __gdt_host     /* ignore */
#endif


# define __both__   __gdt_host __gdt_device


#ifdef __GNUC__
  #define MAYBE_UNUSED __attribute__((unused))
#else
  #define MAYBE_UNUSED
#endif


#define GDT_NOT_IMPLEMENTED throw std::runtime_error(std::string(__PRETTY_FUNCTION__)+" not implemented")
#define GDT_TERMINAL_RED "\033[1;31m"
#define GDT_TERMINAL_GREEN "\033[1;32m"
#define GDT_TERMINAL_YELLOW "\033[1;33m"
#define GDT_TERMINAL_BLUE "\033[1;34m"
#define GDT_TERMINAL_RESET "\033[0m"
#define GDT_TERMINAL_DEFAULT GDT_TERMINAL_RESET
#define GDT_TERMINAL_BOLD "\033[1;1m"

/*! \namespace gdt GPU Developer Toolbox */
namespace gdt {

#if defined(__CUDACC__) || defined(__HIPCC__)
  using ::min;
  using ::max;
  // inline __both__ float abs(float f)      { return fabsf(f); }
  // inline __both__ double abs(double f)    { return fabs(f); }
  using std::abs;
  // inline __both__ float sin(float f) { return ::sinf(f); }
  // inline __both__ double sin(double f) { return ::sin(f); }
  // inline __both__ float cos(float f) { return ::cosf(f); }
  // inline __both__ double cos(double f) { return ::cos(f); }

  // using ::saturate;
  inline __both__ float saturate(const float &f) { return min(1.f,max(0.f,f)); }
#else
  using std::min;
  using std::max;
  using std::abs;
  // inline __both__ double sin(double f) { return ::sin(f); }
  inline __both__ float saturate(const float &f) { return min(1.f,max(0.f,f)); }
#endif

  // inline __both__ float abs(float f)      { return fabsf(f); }
  // inline __both__ double abs(double f)    { return fabs(f); }
  inline __both__ float rcp(float f)      { return 1.f/f; }
  inline __both__ double rcp(double d)    { return 1./d; }
  
  inline __both__ int32_t divRoundUp(int32_t a, int32_t b) { return (a+b-1)/b; }
  inline __both__ uint32_t divRoundUp(uint32_t a, uint32_t b) { return (a+b-1)/b; }
  inline __both__ int64_t divRoundUp(int64_t a, int64_t b) { return (a+b-1)/b; }
  inline __both__ uint64_t divRoundUp(uint64_t a, uint64_t b) { return (a+b-1)/b; }
  
#if defined(__CUDACC__) || defined(__HIPCC__)
  using ::sin; // this is the double version
  // inline __both__ float sin(float f) { return ::sinf(f); }
  using ::cos; // this is the double version
  // inline __both__ float cos(float f) { return ::cosf(f); }
#else
  using ::sin; // this is the double version
  using ::cos; // this is the double version
#endif

// #ifdef __CUDA_ARCH__
  // using ::sqrt;
  // using ::sqrtf;
// #else
  namespace overloaded {
    /* move all those in a special namespace so they will never get
       included - and thus, conflict with, the default namesapce */
    inline __both__ float  sqrt(const float f)   { return ::sqrtf(f); }
    inline __both__ double sqrt(const double d)   { return ::sqrt(d); }
  }
// #endif
//   inline __both__ float rsqrt(const float f)   { return 1.f/sqrtf(f); }
//   inline __both__ double rsqrt(const double d)   { return 1./sqrt(d); }

#ifdef __WIN32__
#  define osp_snprintf sprintf_s
#else
#  define osp_snprintf snprintf
#endif
  
  /*! added pretty-print function for large numbers, printing 10000000 as "10M" instead */
  inline std::string prettyDouble(const double val) {
    const double absVal = abs(val);
    char result[1000];

    if      (absVal >= 1e+18f) osp_snprintf(result,1000,"%.1f%c",val/1e18f,'E');
    else if (absVal >= 1e+15f) osp_snprintf(result,1000,"%.1f%c",val/1e15f,'P');
    else if (absVal >= 1e+12f) osp_snprintf(result,1000,"%.1f%c",val/1e12f,'T');
    else if (absVal >= 1e+09f) osp_snprintf(result,1000,"%.1f%c",val/1e09f,'G');
    else if (absVal >= 1e+06f) osp_snprintf(result,1000,"%.1f%c",val/1e06f,'M');
    else if (absVal >= 1e+03f) osp_snprintf(result,1000,"%.1f%c",val/1e03f,'k');
    else if (absVal <= 1e-12f) osp_snprintf(result,1000,"%.1f%c",val*1e15f,'f');
    else if (absVal <= 1e-09f) osp_snprintf(result,1000,"%.1f%c",val*1e12f,'p');
    else if (absVal <= 1e-06f) osp_snprintf(result,1000,"%.1f%c",val*1e09f,'n');
    else if (absVal <= 1e-03f) osp_snprintf(result,1000,"%.1f%c",val*1e06f,'u');
    else if (absVal <= 1e-00f) osp_snprintf(result,1000,"%.1f%c",val*1e03f,'m');
    else osp_snprintf(result,1000,"%f",(float)val);

    return result;
  }

  inline std::string prettyNumber(const size_t s)
  {
    char buf[1000];
    if (s >= (1024LL*1024LL*1024LL*1024LL)) {
		osp_snprintf(buf, 1000,"%.2fT",s/(1024.f*1024.f*1024.f*1024.f));
    } else if (s >= (1024LL*1024LL*1024LL)) {
		osp_snprintf(buf, 1000, "%.2fG",s/(1024.f*1024.f*1024.f));
    } else if (s >= (1024LL*1024LL)) {
		osp_snprintf(buf, 1000, "%.2fM",s/(1024.f*1024.f));
    } else if (s >= (1024LL)) {
		osp_snprintf(buf, 1000, "%.2fK",s/(1024.f));
    } else {
		osp_snprintf(buf,1000,"%zi",s);
    }
    return buf;
  }
  
  inline double getCurrentTime()
  {
#ifdef _WIN32
    SYSTEMTIME tp; GetSystemTime(&tp);
    return double(tp.wSecond) + double(tp.wMilliseconds) / 1E3;
#else
    struct timeval tp; gettimeofday(&tp,nullptr);
    return double(tp.tv_sec) + double(tp.tv_usec)/1E6;
#endif
  }

  inline bool hasSuffix(const std::string &s, const std::string &suffix)
  {
    return s.substr(s.size()-suffix.size()) == suffix;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/16: box.h
// RELATIVE PATH: math/box.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "gdt/math/vec.h"

namespace gdt {

  template<typename T>
  struct interval {
    typedef T scalar_t;

    inline __both__ interval() 
      : lower(gdt::empty_bounds_lower<T>()),
        upper(gdt::empty_bounds_upper<T>())
    {}

    inline __both__ interval(T begin, T end) : begin(begin), end(end) {}
    
    union {
      T begin;
      T lower;
      T lo;
      T minimum;
    };
    union {
      T end;
      T upper;
      T hi;
      T maximum;
    };

    inline __both__ bool contains(const T &t) const { return t >= lower && t <= upper; }
    inline __both__ bool is_empty() const { return begin > end; }
    inline __both__ T center() const { return (begin+end)/2; }
    inline __both__ T span() const { return end - begin; }
    inline __both__ T diagonal() const { return end - begin; }
    inline __both__ interval<T> &extend(const T &t)
    { lower = min(lower,t); upper = max(upper,t); return *this; }
    inline __both__ interval<T> &extend(const interval<T> &t)
    { lower = min(lower,t.lower); upper = max(upper,t.upper); return *this; }
    
    static inline __both__ interval<T> positive()
    {
      return interval<T>(0.f,gdt::open_range_upper<T>());
    }
  };

  template<typename T>
  inline __both__ std::ostream &operator<<(std::ostream &o, const interval<T> &b)
  {
#ifndef __CUDACC__
    o << "[" << b.lower << ":" << b.upper << "]";
#endif
    return o;
  }
  
  template<typename T>
  inline __both__ interval<T> build_interval(const T &a, const T &b)
  { return interval<T>(min(a,b),max(a,b)); }
  
  template<typename T>
  inline __both__ interval<T> intersect(const interval<T> &a, const interval<T> &b)
  { return interval<T>(max(a.lower,b.lower),min(a.upper,b.upper)); }
  
  template<typename T>
  inline __both__ interval<T> operator-(const interval<T> &a, const T &b)
  { return interval<T>(a.lower-b,a.upper-b); }

  template<typename T>
  inline __both__ interval<T> operator*(const interval<T> &a, const T &b)
  { return build_interval<T>(a.lower*b,a.upper*b); }
  
  template<typename T>
  inline __both__ bool operator==(const interval<T> &a, const interval<T> &b)
  { return a.lower == b.lower && a.upper == b.upper; }
  
  template<typename T>
  inline __both__ bool operator!=(const interval<T> &a, const interval<T> &b)
  { return !(a == b); }


  template<typename T>
  struct box_t {
    typedef T vec_t;
    typedef typename T::scalar_t scalar_t;
    enum { dims = T::dims };

    inline __both__ box_t()
      : lower(gdt::empty_bounds_lower<typename T::scalar_t>()),
        upper(gdt::empty_bounds_upper<typename T::scalar_t>())
    {}

    // /*! construct a new, origin-oriented box of given size */
    // explicit inline __both__ box_t(const vec_t &box_size)
    //   : lower(vec_t(0)),
    //     upper(box_size)
    // {}

    /*! construct a new box around a single point */
    explicit inline __both__ box_t(const vec_t &v)
      : lower(v),
        upper(v)
    {}

    /*! construct a new, origin-oriented box of given size */
    inline __both__ box_t(const vec_t &lo, const vec_t &hi)
      : lower(lo),
        upper(hi)
    {}

    /*! returns new box including both ourselves _and_ the given point */
    inline __both__ box_t including(const vec_t &other) const
    { return box_t(min(lower,other),max(upper,other)); }

    
    /*! returns new box including both ourselves _and_ the given point */
    inline __both__ box_t &extend(const vec_t &other) 
    { lower = min(lower,other); upper = max(upper,other); return *this; }
    /*! returns new box including both ourselves _and_ the given point */
    inline __both__ box_t &extend(const box_t &other) 
    { lower = min(lower,other.lower); upper = max(upper,other.upper); return *this; }
    
    
    /*! get the d-th dimensional slab (lo[dim]..hi[dim] */
    inline __both__ interval<scalar_t> get_slab(const uint32_t dim)
    {
      return interval<scalar_t>(lower[dim],upper[dim]);
    }
    
    inline __both__ bool contains(const vec_t &point) const
    { return !(any_less_than(point,lower) || any_greater_than(point,upper)); }

    inline __both__ bool overlaps(const box_t &other) const
    { return !(any_less_than(other.upper,lower) || any_greater_than(other.lower,upper)); }

    inline __both__ vec_t center() const { return (lower+upper)/(typename vec_t::scalar_t)2; }
    inline __both__ vec_t span()   const { return upper-lower; }
    inline __both__ vec_t size()   const { return upper-lower; }

    inline __both__ typename long_type_of<typename T::scalar_t>::type volume() const
    { return gdt::volume(size()); }
    
    inline __both__ bool empty() const { return any_less_than(upper,lower); }

    vec_t lower, upper;
  };
  
  // =======================================================
  // default functions
  // =======================================================

  template<typename T>
  inline __both__ typename long_type_of<T>::type area(const box_t<vec_t<T,2>> &b)
  { return area(b.upper - b.lower); }

  template<typename T>
  inline __both__ typename long_type_of<T>::type area(const box_t<vec_t<T,3>> &b)
  {
    const vec_t<T,3> diag = b.upper - b.lower;
    return 2.f*(area(vec_t<T,2>(diag.x,diag.y))+
                area(vec_t<T,2>(diag.y,diag.z))+
                area(vec_t<T,2>(diag.z,diag.x)));
  }

  template<typename T>
  inline __both__ typename long_type_of<T>::type volume(const box_t<vec_t<T,3>> &b)
  {
    const vec_t<T,3> diag = b.upper - b.lower;
    return diag.x*diag.y*diag.z;
  }

  template<typename T>
  inline __both__ std::ostream &operator<<(std::ostream &o, const box_t<T> &b)
  {
#ifndef __CUDACC__
    o << "[" << b.lower << ":" << b.upper << "]";
#endif
    return o;
  }

  template<typename T>
  inline __both__ box_t<T> intersection(const box_t<T> &a, const box_t<T> &b)
  { return box_t<T>(max(a.lower,b.lower),min(a.upper,b.upper)); }
  
  template<typename T>
  inline __both__ bool operator==(const box_t<T> &a, const box_t<T> &b)
  { return a.lower == b.lower && a.upper == b.upper; }
  
  template<typename T>
  inline __both__ bool operator!=(const box_t<T> &a, const box_t<T> &b)
  { return !(a == b); }

  // =======================================================
  // default instantiations
  // =======================================================
  
#define _define_box_types(T,t)               \
  typedef box_t<vec_t<T,2>> box2##t;         \
  typedef box_t<vec_t<T,3>> box3##t;         \
  typedef box_t<vec_t<T,4>> box4##t;         \
  typedef box_t<vec3a_t<T>> box3##t##a;
  _define_box_types(int, i);
  _define_box_types(unsigned int, ui);
  _define_box_types(float, f);
#undef _define_box_types

typedef interval<int>   range1i;
typedef interval<float> range1f;

typedef box2f range2f;
typedef box3f range3f;
typedef box4f range4f;

} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 4/16: constants.h
// RELATIVE PATH: math/constants.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#ifndef _USE_MATH_DEFINES
#define _USE_MATH_DEFINES
#endif

#include "gdt/math/vec.h"
#ifdef __CUDA_ARCH__
#include <math_constants.h>
#endif
#include <limits>

// #ifndef M_PI
// #define M_PI 3.141593f
// #endif
#include <cmath>

namespace gdt {

  constexpr struct ZeroTy
  {
    __both__ operator          double   ( ) const { return 0; }
    __both__ operator          float    ( ) const { return 0; }
    __both__ operator          long long( ) const { return 0; }
    __both__ operator unsigned long long( ) const { return 0; }
    __both__ operator          long     ( ) const { return 0; }
    __both__ operator unsigned long     ( ) const { return 0; }
    __both__ operator          int      ( ) const { return 0; }
    __both__ operator unsigned int      ( ) const { return 0; }
    __both__ operator          short    ( ) const { return 0; }
    __both__ operator unsigned short    ( ) const { return 0; }
    __both__ operator          char     ( ) const { return 0; }
    __both__ operator unsigned char     ( ) const { return 0; }
  } __gdt_device zero MAYBE_UNUSED;

  constexpr struct OneTy
  {
    __both__ operator          double   ( ) const { return 1; }
    __both__ operator          float    ( ) const { return 1; }
    __both__ operator          long long( ) const { return 1; }
    __both__ operator unsigned long long( ) const { return 1; }
    __both__ operator          long     ( ) const { return 1; }
    __both__ operator unsigned long     ( ) const { return 1; }
    __both__ operator          int      ( ) const { return 1; }
    __both__ operator unsigned int      ( ) const { return 1; }
    __both__ operator          short    ( ) const { return 1; }
    __both__ operator unsigned short    ( ) const { return 1; }
    __both__ operator          char     ( ) const { return 1; }
    __both__ operator unsigned char     ( ) const { return 1; }
  } __gdt_device one MAYBE_UNUSED;

  inline __both__ float infty() 
  {
#ifdef __CUDA_ARCH__
    return CUDART_INF_F; 
#else
    return std::numeric_limits<float>::infinity(); 
#endif
  }

  constexpr struct NegInfTy
  {
#ifdef __CUDA_ARCH__
    __device__ operator          double   ( ) const { return -CUDART_INF; }
    __device__ operator          float    ( ) const { return -CUDART_INF_F; }
#else
    __both__ operator          double   ( ) const { return -std::numeric_limits<double>::infinity(); }
    __both__ operator          float    ( ) const { return -std::numeric_limits<float>::infinity(); }
    __both__ operator          long long( ) const { return std::numeric_limits<long long>::min(); }
    __both__ operator unsigned long long( ) const { return std::numeric_limits<unsigned long long>::min(); }
    __both__ operator          long     ( ) const { return std::numeric_limits<long>::min(); }
    __both__ operator unsigned long     ( ) const { return std::numeric_limits<unsigned long>::min(); }
    __both__ operator          int      ( ) const { return std::numeric_limits<int>::min(); }
    __both__ operator unsigned int      ( ) const { return std::numeric_limits<unsigned int>::min(); }
    __both__ operator          short    ( ) const { return std::numeric_limits<short>::min(); }
    __both__ operator unsigned short    ( ) const { return std::numeric_limits<unsigned short>::min(); }
    __both__ operator          char     ( ) const { return std::numeric_limits<char>::min(); }
    __both__ operator unsigned char     ( ) const { return std::numeric_limits<unsigned char>::min(); }
#endif
  } neg_inf MAYBE_UNUSED;

  constexpr struct PosInfTy
  {
#ifdef __CUDA_ARCH__
    __device__ operator          double   ( ) const { return CUDART_INF; }
    __device__ operator          float    ( ) const { return CUDART_INF_F; }
#else
    __both__ operator          double   ( ) const { return std::numeric_limits<double>::infinity(); }
    __both__ operator          float    ( ) const { return std::numeric_limits<float>::infinity(); }
    __both__ operator          long long( ) const { return std::numeric_limits<long long>::max(); }
    __both__ operator unsigned long long( ) const { return std::numeric_limits<unsigned long long>::max(); }
    __both__ operator          long     ( ) const { return std::numeric_limits<long>::max(); }
    __both__ operator unsigned long     ( ) const { return std::numeric_limits<unsigned long>::max(); }
    __both__ operator          int      ( ) const { return std::numeric_limits<int>::max(); }
    __both__ operator unsigned int      ( ) const { return std::numeric_limits<unsigned int>::max(); }
    __both__ operator          short    ( ) const { return std::numeric_limits<short>::max(); }
    __both__ operator unsigned short    ( ) const { return std::numeric_limits<unsigned short>::max(); }
    __both__ operator          char     ( ) const { return std::numeric_limits<char>::max(); }
    __both__ operator unsigned char     ( ) const { return std::numeric_limits<unsigned char>::max(); }
#endif
  } inf MAYBE_UNUSED, pos_inf MAYBE_UNUSED;

  constexpr struct NaNTy
  {
#ifdef __CUDA_ARCH__
    __device__ operator double( ) const { return CUDART_NAN_F; }
    __device__ operator float ( ) const { return CUDART_NAN; }
#else
    __both__ operator double( ) const { return std::numeric_limits<double>::quiet_NaN(); }
    __both__ operator float ( ) const { return std::numeric_limits<float>::quiet_NaN(); }
#endif
  } nan MAYBE_UNUSED;

  constexpr struct UlpTy
  {
#ifdef __CUDACC__
    // todo
#else
    __both__ operator double( ) const { return std::numeric_limits<double>::epsilon(); }
    __both__ operator float ( ) const { return std::numeric_limits<float>::epsilon(); }
#endif
  } ulp MAYBE_UNUSED;

  template<bool is_integer>
  struct limits_traits;

  template<> struct limits_traits<true> {
    template<typename T> static inline __both__ T value_limits_lower(T) { return std::numeric_limits<T>::min(); }
    template<typename T> static inline __both__ T value_limits_upper(T) { return std::numeric_limits<T>::max(); }
  };
  template<> struct limits_traits<false> {
    template<typename T> static inline __both__ T value_limits_lower(T) { return (T)NegInfTy(); }//{ return -std::numeric_limits<T>::infinity(); }
    template<typename T> static inline __both__ T value_limits_upper(T) { return (T)PosInfTy(); }//{ return +std::numeric_limits<T>::infinity();  }
  };
  
  /*! lower value of a completely *empty* range [+inf..-inf] */
  template<typename T> inline __both__ T empty_bounds_lower()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_upper(T());
  }
  
  /*! upper value of a completely *empty* range [+inf..-inf] */
  template<typename T> inline __both__ T empty_bounds_upper()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_lower(T());
  }

  /*! lower value of a completely *empty* range [+inf..-inf] */
  template<typename T> inline __both__ T empty_range_lower()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_upper(T());
  }
  
  /*! upper value of a completely *empty* range [+inf..-inf] */
  template<typename T> inline __both__ T empty_range_upper()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_lower(T());
  }

  /*! lower value of a completely open range [-inf..+inf] */
  template<typename T> inline __both__ T open_range_lower()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_lower(T());
  }

  /*! upper value of a completely open range [-inf..+inf] */
  template<typename T> inline __both__ T open_range_upper()
  {
    return limits_traits<std::numeric_limits<T>::is_integer>::value_limits_upper(T());
  }
  
} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 5/16: fixedpoint.h
// RELATIVE PATH: math/fixedpoint.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "gdt/gdt.h"
#include "gdt/math/constants.h"
#include <iostream>

namespace gdt {

  /*! a n-bit fixed-point float in the [0..1] region */
  template<typename storageT, int Nbits, int is_signed>
  struct FixedPoint {
    FixedPoint();

    float operator float() const {
      return bits / float((1ULL << Nbits)-1);
    }
    storageT bits;
  };
}
 



////////////////////////////////////////////////////////////////////////////////
// FILE 6/16: AffineSpace.h
// RELATIVE PATH: mat/AffineSpace.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018-2019 Ingo Wald                                            //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

/* originally taken (and adapted) from ospray, under following license */

// ======================================================================== //
// Copyright 2009-2018 Intel Corporation                                    //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "LinearSpace.h"
#include "../box.h"

namespace gdt {

#define VectorT typename L::vector_t
#define ScalarT typename L::vector_t::scalar_t

  ////////////////////////////////////////////////////////////////////////////////
  // Affine Space
  ////////////////////////////////////////////////////////////////////////////////

  template<typename L>
  struct GDT_INTERFACE AffineSpaceT
  {
    L l;           /*< linear part of affine space */
    VectorT p;     /*< affine part of affine space */

    ////////////////////////////////////////////////////////////////////////////////
    // Constructors, Assignment, Cast, Copy Operations
    ////////////////////////////////////////////////////////////////////////////////

    inline AffineSpaceT                    ( ) = default;
    inline __both__ AffineSpaceT           ( const AffineSpaceT& other ) { l = other.l; p = other.p; }
    inline __both__ AffineSpaceT           ( const L           & other ) { l = other  ; p = VectorT(zero); }
    inline __both__ AffineSpaceT& operator=( const AffineSpaceT& other ) { l = other.l; p = other.p; return *this; }

    template<typename L1> inline __both__ AffineSpaceT( const AffineSpaceT<L1>& s ) : l(s.l), p(s.p) {}

    inline __both__ AffineSpaceT( const VectorT& vx, const VectorT& vy, const VectorT& vz, const VectorT& p ) : l(vx,vy,vz), p(p) {}
    inline __both__ AffineSpaceT( const L& l, const VectorT& p ) : l(l), p(p) {}

    /*! compute inverse matrix */
    inline __both__ const AffineSpaceT inverse() const 
    { 
      const auto inv = l.inverse();
      return AffineSpaceT(inv, -xfmPoint(inv,p));
    }

    ////////////////////////////////////////////////////////////////////////////////
    // Constants
    ////////////////////////////////////////////////////////////////////////////////

    inline __both__ AffineSpaceT( ZeroTy ) : l(zero), p(zero) {}
    inline __both__ AffineSpaceT( OneTy )  : l(one),  p(zero) {}

    /*! return matrix for scaling */
    static inline __both__ AffineSpaceT scale(const VectorT& s) { return L::scale(s); }

    /*! return matrix for translation */
    static inline __both__ AffineSpaceT translate(const VectorT& p) { return AffineSpaceT(one,p); }

    /*! return matrix for rotation, only in 2D */
    static inline __both__ AffineSpaceT rotate(const ScalarT& r) { return L::rotate(r); }

    /*! return matrix for rotation around arbitrary point (2D) or axis (3D) */
    static inline __both__ AffineSpaceT rotate(const VectorT& u, const ScalarT& r) { return L::rotate(u,r); }

    /*! return matrix for rotation around arbitrary axis and point, only in 3D */
    static inline __both__ AffineSpaceT rotate(const VectorT& p, const VectorT& u, const ScalarT& r) { return translate(+p) * rotate(u,r) * translate(-p);  }

    /*! return matrix for looking at given point, only in 3D; right-handed coordinate system */
    static inline __both__ AffineSpaceT lookat(const VectorT& eye, const VectorT& point, const VectorT& up) {
      VectorT Z = normalize(point-eye);
      VectorT U = normalize(cross(Z,up));
      VectorT V = cross(U,Z);
      return AffineSpaceT(L(U,V,Z),eye);
    }

  };

  ////////////////////////////////////////////////////////////////////////////////
  // Unary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename L> inline __both__ AffineSpaceT<L> operator -( const AffineSpaceT<L>& a ) { return AffineSpaceT<L>(-a.l,-a.p); }
  template<typename L> inline __both__ AffineSpaceT<L> operator +( const AffineSpaceT<L>& a ) { return AffineSpaceT<L>(+a.l,+a.p); }
  template<typename L> inline __both__ AffineSpaceT<L>        rcp( const AffineSpaceT<L>& a ) { L il = rcp(a.l); return AffineSpaceT<L>(il,-(il*a.p)); }

  ////////////////////////////////////////////////////////////////////////////////
  // Binary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename L> inline __both__ AffineSpaceT<L> operator +( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return AffineSpaceT<L>(a.l+b.l,a.p+b.p); }
  template<typename L> inline __both__ AffineSpaceT<L> operator -( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return AffineSpaceT<L>(a.l-b.l,a.p-b.p); }

  template<typename L> inline __both__ AffineSpaceT<L> operator *( const ScalarT        & a, const AffineSpaceT<L>& b ) { return AffineSpaceT<L>(a*b.l,a*b.p); }
  template<typename L> inline __both__ AffineSpaceT<L> operator *( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return AffineSpaceT<L>(a.l*b.l,a.l*b.p+a.p); }
  template<typename L> inline __both__ AffineSpaceT<L> operator /( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return a * rcp(b); }
  template<typename L> inline __both__ AffineSpaceT<L> operator /( const AffineSpaceT<L>& a, const ScalarT        & b ) { return a * rcp(b); }

  template<typename L> inline __both__ AffineSpaceT<L>& operator *=( AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return a = a * b; }
  template<typename L> inline __both__ AffineSpaceT<L>& operator *=( AffineSpaceT<L>& a, const ScalarT        & b ) { return a = a * b; }
  template<typename L> inline __both__ AffineSpaceT<L>& operator /=( AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return a = a / b; }
  template<typename L> inline __both__ AffineSpaceT<L>& operator /=( AffineSpaceT<L>& a, const ScalarT        & b ) { return a = a / b; }

  template<typename L> inline __both__ const VectorT xfmPoint (const AffineSpaceT<L>& m, const VectorT& p) { return madd(VectorT(p.x),m.l.vx,madd(VectorT(p.y),m.l.vy,madd(VectorT(p.z),m.l.vz,m.p))); }
  template<typename L> inline __both__ const VectorT xfmVector(const AffineSpaceT<L>& m, const VectorT& v) { return xfmVector(m.l,v); }
  template<typename L> inline __both__ const VectorT xfmNormal(const AffineSpaceT<L>& m, const VectorT& n) { return xfmNormal(m.l,n); }

  // template<typename S, bool A=false>
  // inline const box_t<S,3,A> 
  // xfmBounds(const AffineSpaceT<LinearSpace3<vec_t<S,3,A>>> &m, 
  //           const box_t<S,3,A> &b)
  // {
  //   box_t<S,3,A> dst = empty;
  //   const vec_t<S,3,A> p0(b.lower.x,b.lower.y,b.lower.z); dst.extend(xfmPoint(m,p0));
  //   const vec_t<S,3,A> p1(b.lower.x,b.lower.y,b.upper.z); dst.extend(xfmPoint(m,p1));
  //   const vec_t<S,3,A> p2(b.lower.x,b.upper.y,b.lower.z); dst.extend(xfmPoint(m,p2));
  //   const vec_t<S,3,A> p3(b.lower.x,b.upper.y,b.upper.z); dst.extend(xfmPoint(m,p3));
  //   const vec_t<S,3,A> p4(b.upper.x,b.lower.y,b.lower.z); dst.extend(xfmPoint(m,p4));
  //   const vec_t<S,3,A> p5(b.upper.x,b.lower.y,b.upper.z); dst.extend(xfmPoint(m,p5));
  //   const vec_t<S,3,A> p6(b.upper.x,b.upper.y,b.lower.z); dst.extend(xfmPoint(m,p6));
  //   const vec_t<S,3,A> p7(b.upper.x,b.upper.y,b.upper.z); dst.extend(xfmPoint(m,p7));
  //   return dst;
  // }

  ////////////////////////////////////////////////////////////////////////////////
  /// Comparison Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename L> inline __both__ bool operator ==( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return a.l == b.l && a.p == b.p; }
  template<typename L> inline __both__ bool operator !=( const AffineSpaceT<L>& a, const AffineSpaceT<L>& b ) { return a.l != b.l || a.p != b.p; }

  ////////////////////////////////////////////////////////////////////////////////
  // Output Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename L> inline std::ostream& operator<<(std::ostream& cout, const AffineSpaceT<L>& m) {
    return cout << "{ l = " << m.l << ", p = " << m.p << " }";
  }

  ////////////////////////////////////////////////////////////////////////////////
  // Type Aliases
  ////////////////////////////////////////////////////////////////////////////////

  using AffineSpace2f      = AffineSpaceT<LinearSpace2f>;
  using AffineSpace3f      = AffineSpaceT<LinearSpace3f>;
  using AffineSpace3fa     = AffineSpaceT<LinearSpace3fa>;
  using OrthonormalSpace3f = AffineSpaceT<Quaternion3f >;

  using affine2f = AffineSpace2f;
  using affine3f = AffineSpace3f;

  ////////////////////////////////////////////////////////////////////////////////
  /*! Template Specialization for 2D: return matrix for rotation around point (rotation around arbitrarty vector is not meaningful in 2D) */
  template<> inline __both__ AffineSpace2f AffineSpace2f::rotate(const vec2f& p, const float& r)
  { return translate(+p) * AffineSpace2f(LinearSpace2f::rotate(r)) * translate(-p); }

#undef VectorT
#undef ScalarT

} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 7/16: LinearSpace.h
// RELATIVE PATH: mat/LinearSpace.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018-2019 Ingo Wald                                            //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

/* originally taken (and adapted) from ospray, under following license */

// ======================================================================== //
// Copyright 2009-2018 Intel Corporation                                    //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "../vec.h"
#include "Quaternion.h"

namespace gdt {

  ////////////////////////////////////////////////////////////////////////////////
  /// 2D Linear Transform (2x2 Matrix)
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> struct GDT_INTERFACE LinearSpace2
  {
    using vector_t = T;
    using scalar_t = typename T::scalar_t;
    
    /*! default matrix constructor */
    inline LinearSpace2           ( ) = default;
    inline __both__ LinearSpace2           ( const LinearSpace2& other ) { vx = other.vx; vy = other.vy; }
    inline __both__ LinearSpace2& operator=( const LinearSpace2& other ) { vx = other.vx; vy = other.vy; return *this; }

    template<typename L1> inline __both__ LinearSpace2( const LinearSpace2<L1>& s ) : vx(s.vx), vy(s.vy) {}

    /*! matrix construction from column vectors */
    inline __both__ LinearSpace2(const vector_t& vx, const vector_t& vy)
      : vx(vx), vy(vy) {}

    /*! matrix construction from row mayor data */
    inline __both__ LinearSpace2(const scalar_t& m00, const scalar_t& m01, 
                        const scalar_t& m10, const scalar_t& m11)
      : vx(m00,m10), vy(m01,m11) {}

    /*! compute the determinant of the matrix */
    inline __both__ const scalar_t det() const { return vx.x*vy.y - vx.y*vy.x; }

    /*! compute adjoint matrix */
    inline __both__ const LinearSpace2 adjoint() const { return LinearSpace2(vy.y,-vy.x,-vx.y,vx.x); }

    /*! compute inverse matrix */
    inline __both__ const LinearSpace2 inverse() const { return adjoint()/det(); }

    /*! compute transposed matrix */
    inline __both__ const LinearSpace2 transposed() const { return LinearSpace2(vx.x,vx.y,vy.x,vy.y); }

    /*! returns first row of matrix */
    inline __both__ const vector_t row0() const { return vector_t(vx.x,vy.x); }

    /*! returns second row of matrix */
    inline __both__ const vector_t row1() const { return vector_t(vx.y,vy.y); }

    /*! returns a particular column */
    inline __both__ const vector_t operator[](size_t col) const { return (&vx)[col]; }

    ////////////////////////////////////////////////////////////////////////////////
    /// Constants
    ////////////////////////////////////////////////////////////////////////////////

    inline __both__ LinearSpace2( ZeroTy ) : vx(zero), vy(zero) {}
    inline __both__ LinearSpace2( OneTy ) : vx(one, zero), vy(zero, one) {}

    /*! return matrix for scaling */
    static inline __both__ LinearSpace2 scale(const vector_t& s) {
      return LinearSpace2(s.x,   0,
                          0  , s.y);
    }

    /*! return matrix for rotation */
    static inline __both__ LinearSpace2 rotate(const scalar_t& r) {
      scalar_t s = sin(r), c = cos(r);
      return LinearSpace2(c, -s,
                          s,  c);
    }

    /*! return closest orthogonal matrix (i.e. a general rotation including reflection) */
    LinearSpace2 orthogonal() const {
      LinearSpace2 m = *this;

      // mirrored?
      scalar_t mirror(one);
      if (m.det() < scalar_t(zero)) {
        m.vx = -m.vx;
        mirror = -mirror;
      }

      // rotation
      for (int i = 0; i < 99; i++) {
        const LinearSpace2 m_next = 0.5 * (m + m.transposed().inverse());
        const LinearSpace2 d = m_next - m;
        m = m_next;
        // norm^2 of difference small enough?
        if (max(dot(d.vx, d.vx), dot(d.vy, d.vy)) < 1e-8)
          break;
      }

      // rotation * mirror_x
      return LinearSpace2(mirror*m.vx, m.vy);
    }

  public:

    /*! the column vectors of the matrix */
    vector_t vx,vy;
  };

  ////////////////////////////////////////////////////////////////////////////////
  // Unary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> __both__ inline LinearSpace2<T> operator -( const LinearSpace2<T>& a ) { return LinearSpace2<T>(-a.vx,-a.vy); }
  template<typename T> __both__ inline LinearSpace2<T> operator +( const LinearSpace2<T>& a ) { return LinearSpace2<T>(+a.vx,+a.vy); }
  template<typename T> __both__ inline LinearSpace2<T> rcp       ( const LinearSpace2<T>& a ) { return a.inverse(); }

  ////////////////////////////////////////////////////////////////////////////////
  // Binary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline __both__ LinearSpace2<T> operator +( const LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return LinearSpace2<T>(a.vx+b.vx,a.vy+b.vy); }
  template<typename T> inline __both__ LinearSpace2<T> operator -( const LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return LinearSpace2<T>(a.vx-b.vx,a.vy-b.vy); }

  template<typename T> inline __both__ LinearSpace2<T> operator*(const typename T::scalar_t & a, const LinearSpace2<T>& b) { return LinearSpace2<T>(a*b.vx, a*b.vy); }
  template<typename T> inline __both__ T               operator*(const LinearSpace2<T>& a, const T              & b) { return b.x*a.vx + b.y*a.vy; }
  template<typename T> inline __both__ LinearSpace2<T> operator*(const LinearSpace2<T>& a, const LinearSpace2<T>& b) { return LinearSpace2<T>(a*b.vx, a*b.vy); }

  template<typename T> inline __both__ LinearSpace2<T> operator/(const LinearSpace2<T>& a, const typename T::scalar_t & b) { return LinearSpace2<T>(a.vx/b, a.vy/b); }
  template<typename T> inline __both__ LinearSpace2<T> operator/(const LinearSpace2<T>& a, const LinearSpace2<T>& b) { return a * rcp(b); }

  template<typename T> inline __both__ LinearSpace2<T>& operator *=( LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return a = a * b; }
  template<typename T> inline __both__ LinearSpace2<T>& operator /=( LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return a = a / b; }

  ////////////////////////////////////////////////////////////////////////////////
  /// Comparison Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline __both__ bool operator ==( const LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return a.vx == b.vx && a.vy == b.vy; }
  template<typename T> inline __both__ bool operator !=( const LinearSpace2<T>& a, const LinearSpace2<T>& b ) { return a.vx != b.vx || a.vy != b.vy; }

  ////////////////////////////////////////////////////////////////////////////////
  /// Output Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> static std::ostream& operator<<(std::ostream& cout, const LinearSpace2<T>& m) {
    return cout << "{ vx = " << m.vx << ", vy = " << m.vy << "}";
  }

  ////////////////////////////////////////////////////////////////////////////////
  /// 3D Linear Transform (3x3 Matrix)
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> 
  struct GDT_INTERFACE LinearSpace3
  {
    // using vector_t = T;
    using scalar_t = typename T::scalar_t;
    using vector_t = T;
    // using scalar_t = typename T::scalar_t;

    /*! default matrix constructor */
    inline LinearSpace3                    ( ) = default;
    inline __both__ LinearSpace3           ( const LinearSpace3& other ) { vx = other.vx; vy = other.vy; vz = other.vz; }
    inline __both__ LinearSpace3& operator=( const LinearSpace3& other ) { vx = other.vx; vy = other.vy; vz = other.vz; return *this; }

    template<typename L1> inline __both__ LinearSpace3( const LinearSpace3<L1>& s ) : vx(s.vx), vy(s.vy), vz(s.vz) {}

    /*! matrix construction from column vectors */
    inline __both__ LinearSpace3(const vector_t& vx, const vector_t& vy, const vector_t& vz)
      : vx(vx), vy(vy), vz(vz) {}

    /*! construction from quaternion */
    inline __both__ LinearSpace3( const QuaternionT<scalar_t>& q )
      : vx((q.r*q.r + q.i*q.i - q.j*q.j - q.k*q.k), 2.0f*(q.i*q.j + q.r*q.k), 2.0f*(q.i*q.k - q.r*q.j))
      , vy(2.0f*(q.i*q.j - q.r*q.k), (q.r*q.r - q.i*q.i + q.j*q.j - q.k*q.k), 2.0f*(q.j*q.k + q.r*q.i))
      , vz(2.0f*(q.i*q.k + q.r*q.j), 2.0f*(q.j*q.k - q.r*q.i), (q.r*q.r - q.i*q.i - q.j*q.j + q.k*q.k)) {}

    /*! matrix construction from row mayor data */
    inline __both__ LinearSpace3(const scalar_t& m00, const scalar_t& m01, const scalar_t& m02,
                        const scalar_t& m10, const scalar_t& m11, const scalar_t& m12,
                        const scalar_t& m20, const scalar_t& m21, const scalar_t& m22)
      : vx(m00,m10,m20), vy(m01,m11,m21), vz(m02,m12,m22) {}

    /*! compute the determinant of the matrix */
    inline __both__ const scalar_t det() const { return dot(vx,cross(vy,vz)); }

    /*! compute adjoint matrix */
    inline __both__ const LinearSpace3 adjoint() const { return LinearSpace3(cross(vy,vz),cross(vz,vx),cross(vx,vy)).transposed(); }

    /*! compute inverse matrix */
    inline __both__ const LinearSpace3 inverse() const { return adjoint()/det(); }

    /*! compute transposed matrix */
    inline __both__ const LinearSpace3 transposed() const { return LinearSpace3(vx.x,vx.y,vx.z,vy.x,vy.y,vy.z,vz.x,vz.y,vz.z); }

    /*! returns first row of matrix */
    inline __both__ const vector_t row0() const { return vector_t(vx.x,vy.x,vz.x); }

    /*! returns second row of matrix */
    inline __both__ const vector_t row1() const { return vector_t(vx.y,vy.y,vz.y); }

    /*! returns third row of matrix */
    inline __both__ const vector_t row2() const { return vector_t(vx.z,vy.z,vz.z); }

    /*! returns a particular column */
    inline __both__ const vector_t operator[](size_t col) const { return (&vx)[col]; }

    ////////////////////////////////////////////////////////////////////////////////
    /// Constants
    ////////////////////////////////////////////////////////////////////////////////

    inline __both__ LinearSpace3( ZeroTy ) : vx(zero), vy(zero), vz(zero) {}
    inline __both__ LinearSpace3( OneTy ) : vx(one, zero, zero), vy(zero, one, zero), vz(zero, zero, one) {}

    /*! return matrix for scaling */
    static inline __both__ LinearSpace3 scale(const vector_t& s) {
      return LinearSpace3(s.x,   0,   0,
                          0  , s.y,   0,
                          0  ,   0, s.z);
    }

    /*! return matrix for rotation around arbitrary axis */
    static inline __both__ LinearSpace3 rotate(const vector_t& _u, const scalar_t& r) {
      vector_t u = normalize(_u);
      scalar_t s = sin(r), c = cos(r);
      return LinearSpace3(u.x*u.x+(1-u.x*u.x)*c,  u.x*u.y*(1-c)-u.z*s,    u.x*u.z*(1-c)+u.y*s,
                          u.x*u.y*(1-c)+u.z*s,    u.y*u.y+(1-u.y*u.y)*c,  u.y*u.z*(1-c)-u.x*s,
                          u.x*u.z*(1-c)-u.y*s,    u.y*u.z*(1-c)+u.x*s,    u.z*u.z+(1-u.z*u.z)*c);
    }

  public:

    /*! the column vectors of the matrix */
	  T vx,vy,vz;
  };

  ////////////////////////////////////////////////////////////////////////////////
  // Unary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline __both__ LinearSpace3<T> operator -( const LinearSpace3<T>& a ) { return LinearSpace3<T>(-a.vx,-a.vy,-a.vz); }
  template<typename T> inline __both__ LinearSpace3<T> operator +( const LinearSpace3<T>& a ) { return LinearSpace3<T>(+a.vx,+a.vy,+a.vz); }
  template<typename T> inline __both__ LinearSpace3<T> rcp       ( const LinearSpace3<T>& a ) { return a.inverse(); }

  /* constructs a coordinate frame form a normalized normal */
  template<typename T> inline __both__ LinearSpace3<T> frame(const T& N) 
  {
    const T dx0 = cross(T(one,zero,zero),N);
    const T dx1 = cross(T(zero,one,zero),N);
    const T dx = normalize(select(dot(dx0,dx0) > dot(dx1,dx1),dx0,dx1));
    const T dy = normalize(cross(N,dx));
    return LinearSpace3<T>(dx,dy,N);
  }

  /* constructs a coordinate frame from a normal and approximate x-direction */
  template<typename T> inline __both__ LinearSpace3<T> frame(const T& N, const T& dxi)
  {
    if (abs(dot(dxi,N)) > 0.99f) return frame(N); // fallback in case N and dxi are very parallel
    const T dx = normalize(cross(dxi,N));
    const T dy = normalize(cross(N,dx));
    return LinearSpace3<T>(dx,dy,N);
  }
  
  /* clamps linear space to range -1 to +1 */
  template<typename T> inline __both__ LinearSpace3<T> clamp(const LinearSpace3<T>& space) {
    return LinearSpace3<T>(clamp(space.vx,T(-1.0f),T(1.0f)),
                           clamp(space.vy,T(-1.0f),T(1.0f)),
                           clamp(space.vz,T(-1.0f),T(1.0f)));
  }

  ////////////////////////////////////////////////////////////////////////////////
  // Binary Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline __both__ LinearSpace3<T> operator +( const LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return LinearSpace3<T>(a.vx+b.vx,a.vy+b.vy,a.vz+b.vz); }
  template<typename T> inline __both__ LinearSpace3<T> operator -( const LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return LinearSpace3<T>(a.vx-b.vx,a.vy-b.vy,a.vz-b.vz); }

  template<typename T> inline __both__ LinearSpace3<T> operator*(const typename T::scalar_t & a, const LinearSpace3<T>& b) { return LinearSpace3<T>(a*b.vx, a*b.vy, a*b.vz); }
  template<typename T> inline __both__ T               operator*(const LinearSpace3<T>& a, const T              & b) { return b.x*a.vx + b.y*a.vy + b.z*a.vz; }
  template<typename T> inline __both__ LinearSpace3<T> operator*(const LinearSpace3<T>& a, const LinearSpace3<T>& b) { return LinearSpace3<T>(a*b.vx, a*b.vy, a*b.vz); }

  template<typename T> __both__ inline LinearSpace3<T> operator/(const LinearSpace3<T>& a, const typename T::scalar_t & b) { return LinearSpace3<T>(a.vx/b, a.vy/b, a.vz/b); }
  
  template<typename T> __both__ inline LinearSpace3<T> operator/(const LinearSpace3<T>& a, const LinearSpace3<T>& b) { return a * rcp(b); }

  template<typename T> inline __both__ LinearSpace3<T>& operator *=( LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return a = a * b; }
  template<typename T> inline __both__ LinearSpace3<T>& operator /=( LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return a = a / b; }

  template<typename T> inline __both__ T xfmPoint (const LinearSpace3<T>& s, const T& a) { return madd(T(a.x),s.vx,madd(T(a.y),s.vy,T(a.z*s.vz))); }
  template<typename T> inline __both__ T xfmVector(const LinearSpace3<T>& s, const T& a) { return madd(T(a.x),s.vx,madd(T(a.y),s.vy,T(a.z*s.vz))); }
  template<typename T> inline __both__ T xfmNormal(const LinearSpace3<T>& s, const T& a) { return xfmVector(s.inverse().transposed(),a); }

  ////////////////////////////////////////////////////////////////////////////////
  /// Comparison Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline __both__ bool operator ==( const LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return a.vx == b.vx && a.vy == b.vy && a.vz == b.vz; }
  template<typename T> inline __both__ bool operator !=( const LinearSpace3<T>& a, const LinearSpace3<T>& b ) { return a.vx != b.vx || a.vy != b.vy || a.vz != b.vz; }

  ////////////////////////////////////////////////////////////////////////////////
  /// Output Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> inline std::ostream& operator<<(std::ostream& cout, const LinearSpace3<T>& m) {
    return cout << "{ vx = " << m.vx << ", vy = " << m.vy << ", vz = " << m.vz << "}";
  }

  /*! Shortcuts for common linear spaces. */
  using LinearSpace2f  = LinearSpace2<vec2f> ;
  using LinearSpace3f  = LinearSpace3<vec3f> ;
  using LinearSpace3fa = LinearSpace3<vec3fa>;

  using linear2f = LinearSpace2f;
  using linear3f = LinearSpace3f;
} // ::ospcommon



////////////////////////////////////////////////////////////////////////////////
// FILE 8/16: Quaternion.h
// RELATIVE PATH: mat/Quaternion.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

/* originally taken (and adapted) from ospray, under following license */

// ======================================================================== //
// Copyright 2009-2018 Intel Corporation                                    //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "../vec.h"

namespace gdt
{
  ////////////////////////////////////////////////////////////////
  // Quaternion Struct
  ////////////////////////////////////////////////////////////////

  template<typename T>
  struct QuaternionT
  {
    typedef vec_t<T,3> Vector;

    ////////////////////////////////////////////////////////////////////////////////
    /// Construction
    ////////////////////////////////////////////////////////////////////////////////

    __both__ QuaternionT           ( void )                     { }
    __both__ QuaternionT           ( const QuaternionT& other ) { r = other.r; i = other.i; j = other.j; k = other.k; }
    __both__ QuaternionT& operator=( const QuaternionT& other ) { r = other.r; i = other.i; j = other.j; k = other.k; return *this; }

    __both__          QuaternionT( const T& r       ) : r(r), i(zero), j(zero), k(zero) {}
    __both__ explicit QuaternionT( const Vector& v ) : r(zero), i(v.x), j(v.y), k(v.z) {}
    __both__          QuaternionT( const T& r, const T& i, const T& j, const T& k ) : r(r), i(i), j(j), k(k) {}
    __both__          QuaternionT( const T& r, const Vector& v ) : r(r), i(v.x), j(v.y), k(v.z) {}

    __inline QuaternionT( const Vector& vx, const Vector& vy, const Vector& vz );
    __inline QuaternionT( const T& yaw, const T& pitch, const T& roll );

    ////////////////////////////////////////////////////////////////////////////////
    /// Constants
    ////////////////////////////////////////////////////////////////////////////////

    __both__ QuaternionT( ZeroTy ) : r(zero), i(zero), j(zero), k(zero) {}
    __both__ QuaternionT( OneTy  ) : r( one), i(zero), j(zero), k(zero) {}

    /*! return quaternion for rotation around arbitrary axis */
    static __both__ QuaternionT rotate(const Vector& u, const T& r) {
      return QuaternionT<T>(cos(T(0.5)*r),sin(T(0.5)*r)*normalize(u));
    }

    /*! returns the rotation axis of the quaternion as a vector */
    __both__ const Vector v( ) const { return Vector(i, j, k); }

  public:
    union {
      T r;
      T x;
    };
    union {
      T i;
      T y;
    };
    union {
      T j;
      T z;
    };
    union {
      T k;
      T w;
    };
  };

  template<typename T> __both__ QuaternionT<T> operator *( const T             & a, const QuaternionT<T>& b ) { return QuaternionT<T>(a * b.r, a * b.i, a * b.j, a * b.k); }
  template<typename T> __both__ QuaternionT<T> operator *( const QuaternionT<T>& a, const T             & b ) { return QuaternionT<T>(a.r * b, a.i * b, a.j * b, a.k * b); }

  ////////////////////////////////////////////////////////////////
  // Unary Operators
  ////////////////////////////////////////////////////////////////

  template<typename T> __both__ QuaternionT<T> operator +( const QuaternionT<T>& a ) { return QuaternionT<T>(+a.r, +a.i, +a.j, +a.k); }
  template<typename T> __both__ QuaternionT<T> operator -( const QuaternionT<T>& a ) { return QuaternionT<T>(-a.r, -a.i, -a.j, -a.k); }
  template<typename T> __both__ QuaternionT<T> conj      ( const QuaternionT<T>& a ) { return QuaternionT<T>(a.r, -a.i, -a.j, -a.k); }
  template<typename T> __both__ T              abs       ( const QuaternionT<T>& a ) { return sqrt(a.r*a.r + a.i*a.i + a.j*a.j + a.k*a.k); }
  template<typename T> __both__ QuaternionT<T> rcp       ( const QuaternionT<T>& a ) { return conj(a)*rcp(a.r*a.r + a.i*a.i + a.j*a.j + a.k*a.k); }
  template<typename T> __both__ QuaternionT<T> normalize ( const QuaternionT<T>& a ) { return a*rsqrt(a.r*a.r + a.i*a.i + a.j*a.j + a.k*a.k); }

  ////////////////////////////////////////////////////////////////
  // Binary Operators
  ////////////////////////////////////////////////////////////////

  template<typename T> __both__ QuaternionT<T> operator +( const T             & a, const QuaternionT<T>& b ) { return QuaternionT<T>(a + b.r,  b.i,  b.j,  b.k); }
  template<typename T> __both__ QuaternionT<T> operator +( const QuaternionT<T>& a, const T             & b ) { return QuaternionT<T>(a.r + b, a.i, a.j, a.k); }
  template<typename T> __both__ QuaternionT<T> operator +( const QuaternionT<T>& a, const QuaternionT<T>& b ) { return QuaternionT<T>(a.r + b.r, a.i + b.i, a.j + b.j, a.k + b.k); }
  template<typename T> __both__ QuaternionT<T> operator -( const T             & a, const QuaternionT<T>& b ) { return QuaternionT<T>(a - b.r, -b.i, -b.j, -b.k); }
  template<typename T> __both__ QuaternionT<T> operator -( const QuaternionT<T>& a, const T             & b ) { return QuaternionT<T>(a.r - b, a.i, a.j, a.k); }
  template<typename T> __both__ QuaternionT<T> operator -( const QuaternionT<T>& a, const QuaternionT<T>& b ) { return QuaternionT<T>(a.r - b.r, a.i - b.i, a.j - b.j, a.k - b.k); }

  template<typename T> __both__ typename QuaternionT<T>::Vector       operator *( const QuaternionT<T>& a, const typename QuaternionT<T>::Vector      & b ) { return (a*QuaternionT<T>(b)*conj(a)).v(); }
  template<typename T> __both__ QuaternionT<T> operator *( const QuaternionT<T>& a, const QuaternionT<T>& b ) {
    return QuaternionT<T>(a.r*b.r - a.i*b.i - a.j*b.j - a.k*b.k,
                          a.r*b.i + a.i*b.r + a.j*b.k - a.k*b.j,
                          a.r*b.j - a.i*b.k + a.j*b.r + a.k*b.i,
                          a.r*b.k + a.i*b.j - a.j*b.i + a.k*b.r);
  }
  template<typename T> __both__ QuaternionT<T> operator /( const T             & a, const QuaternionT<T>& b ) { return a*rcp(b); }
  template<typename T> __both__ QuaternionT<T> operator /( const QuaternionT<T>& a, const T             & b ) { return a*rcp(b); }
  template<typename T> __both__ QuaternionT<T> operator /( const QuaternionT<T>& a, const QuaternionT<T>& b ) { return a*rcp(b); }

  template<typename T> __both__ QuaternionT<T>& operator +=( QuaternionT<T>& a, const T             & b ) { return a = a+b; }
  template<typename T> __both__ QuaternionT<T>& operator +=( QuaternionT<T>& a, const QuaternionT<T>& b ) { return a = a+b; }
  template<typename T> __both__ QuaternionT<T>& operator -=( QuaternionT<T>& a, const T             & b ) { return a = a-b; }
  template<typename T> __both__ QuaternionT<T>& operator -=( QuaternionT<T>& a, const QuaternionT<T>& b ) { return a = a-b; }
  template<typename T> __both__ QuaternionT<T>& operator *=( QuaternionT<T>& a, const T             & b ) { return a = a*b; }
  template<typename T> __both__ QuaternionT<T>& operator *=( QuaternionT<T>& a, const QuaternionT<T>& b ) { return a = a*b; }
  template<typename T> __both__ QuaternionT<T>& operator /=( QuaternionT<T>& a, const T             & b ) { return a = a*rcp(b); }
  template<typename T> __both__ QuaternionT<T>& operator /=( QuaternionT<T>& a, const QuaternionT<T>& b ) { return a = a*rcp(b); }

  template<typename T> __both__ typename QuaternionT<T>::Vector 
  xfmPoint ( const QuaternionT<T>& a, 
             const typename QuaternionT<T>::Vector&       b ) 
  { return (a*QuaternionT<T>(b)*conj(a)).v(); }

  template<typename T> __both__ typename QuaternionT<T>::Vector 
  xfmQuaternion( const QuaternionT<T>& a, 
                 const typename QuaternionT<T>::Vector&   b ) 
  { return (a*QuaternionT<T>(b)*conj(a)).v(); }


  template<typename T> __both__ typename QuaternionT<T>::Vector 
  xfmNormal( const QuaternionT<T>& a, 
             const typename QuaternionT<T>::Vector&       b ) 
  { return (a*QuaternionT<T>(b)*conj(a)).v(); }

  ////////////////////////////////////////////////////////////////////////////////
  /// Comparison Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> __both__ bool operator ==( const QuaternionT<T>& a, const QuaternionT<T>& b ) { return a.r == b.r && a.i == b.i && a.j == b.j && a.k == b.k; }

  template<typename T> __both__ bool operator !=( const QuaternionT<T>& a, const QuaternionT<T>& b ) { return a.r != b.r || a.i != b.i || a.j != b.j || a.k != b.k; }


  ////////////////////////////////////////////////////////////////////////////////
  /// Orientation Functions
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> 
  QuaternionT<T>::QuaternionT(const typename QuaternionT<T>::Vector& vx, 
                              const typename QuaternionT<T>::Vector& vy, 
                              const typename QuaternionT<T>::Vector& vz )
  {
    if ( vx.x + vy.y + vz.z >= T(zero) )
    {
      const T t = T(one) + (vx.x + vy.y + vz.z);
      const T s = rsqrt(t)*T(0.5f);
      r = t*s;
      i = (vy.z - vz.y)*s;
      j = (vz.x - vx.z)*s;
      k = (vx.y - vy.x)*s;
    }
    else if ( vx.x >= max(vy.y, vz.z) )
    {
      const T t = (T(one) + vx.x) - (vy.y + vz.z);
      const T s = rsqrt(t)*T(0.5f);
      r = (vy.z - vz.y)*s;
      i = t*s;
      j = (vx.y + vy.x)*s;
      k = (vz.x + vx.z)*s;
    }
    else if ( vy.y >= vz.z ) // if ( vy.y >= max(vz.z, vx.x) )
    {
      const T t = (T(one) + vy.y) - (vz.z + vx.x);
      const T s = rsqrt(t)*T(0.5f);
      r = (vz.x - vx.z)*s;
      i = (vx.y + vy.x)*s;
      j = t*s;
      k = (vy.z + vz.y)*s;
    }
    else //if ( vz.z >= max(vy.y, vx.x) )
    {
      const T t = (T(one) + vz.z) - (vx.x + vy.y);
      const T s = rsqrt(t)*T(0.5f);
      r = (vx.y - vy.x)*s;
      i = (vz.x + vx.z)*s;
      j = (vy.z + vz.y)*s;
      k = t*s;
    }
  }

  template<typename T> QuaternionT<T>::QuaternionT( const T& yaw, const T& pitch, const T& roll )
  {
    const T cya = cos(yaw  *T(0.5f));
    const T cpi = cos(pitch*T(0.5f));
    const T cro = cos(roll *T(0.5f));
    const T sya = sin(yaw  *T(0.5f));
    const T spi = sin(pitch*T(0.5f));
    const T sro = sin(roll *T(0.5f));
    r = cro*cya*cpi + sro*sya*spi;
    i = cro*cya*spi + sro*sya*cpi;
    j = cro*sya*cpi - sro*cya*spi;
    k = sro*cya*cpi - cro*sya*spi;
  }

  ////////////////////////////////////////////////////////////////////////////////
  /// Output Operators
  ////////////////////////////////////////////////////////////////////////////////

  template<typename T> static std::ostream& operator<<(std::ostream& cout, const QuaternionT<T>& q) {
    return cout << "{ r = " << q.r << ", i = " << q.i << ", j = " << q.j << ", k = " << q.k << " }";
  }

  /*! default template instantiations */
  typedef QuaternionT<float>  Quaternion3f;
  typedef QuaternionT<double> Quaternion3d;

  typedef Quaternion3f quat3f;
  typedef Quaternion3d quat3d;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/16: mat.h
// RELATIVE PATH: math/mat.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "gdt/gdt.h"
#include "gdt/math/constants.h"
#include "gdt/math/mat/AffineSpace.h"
#include "gdt/math/mat/LinearSpace.h"
#include "gdt/math/mat/Quaternion.h"



////////////////////////////////////////////////////////////////////////////////
// FILE 10/16: compare.h
// RELATIVE PATH: vec/compare.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

namespace gdt {

  // ------------------------------------------------------------------
  // operator ==
  // ------------------------------------------------------------------

#ifdef __CUDACC__
  template<typename T>
  inline __both__ bool operator==(const vec_t<T,2> &a, const vec_t<T,2> &b)
  { return (a.x==b.x) & (a.y==b.y); }
  
  template<typename T>
  inline __both__ bool operator==(const vec_t<T,3> &a, const vec_t<T,3> &b)
  { return (a.x==b.x) & (a.y==b.y) & (a.z==b.z); }
  
  template<typename T>
  inline __both__ bool operator==(const vec_t<T,4> &a, const vec_t<T,4> &b)
  { return (a.x==b.x) & (a.y==b.y) & (a.z==b.z) & (a.w==b.w); }
#else
  template<typename T>
  inline __both__ bool operator==(const vec_t<T,2> &a, const vec_t<T,2> &b)
  { return a.x==b.x && a.y==b.y; }

  template<typename T>
  inline __both__ bool operator==(const vec_t<T,3> &a, const vec_t<T,3> &b)
  { return a.x==b.x && a.y==b.y && a.z==b.z; }

  template<typename T>
  inline __both__ bool operator==(const vec_t<T,4> &a, const vec_t<T,4> &b)
  { return a.x==b.x && a.y==b.y && a.z==b.z && a.w==b.w; }
#endif
  
  // ------------------------------------------------------------------
  // operator !=
  // ------------------------------------------------------------------
  
  template<typename T, int N>
  inline __both__ bool operator!=(const vec_t<T,N> &a, const vec_t<T,N> &b)
  { return !(a==b); }
  
} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 11/16: functors.h
// RELATIVE PATH: vec/functors.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include <type_traits>

namespace gdt {

  // inline __both__ float min(float x, float y) { return fminf(x,y); }
  // inline __both__ float max(float x, float y) { return fmaxf(x,y); }
  
  // =======================================================
  // scalar functors
  // =======================================================

  template<typename T>
  inline __both__ T divRoundUp(const T &a, const T &b)
  { //causes issues on ubuntu16-gcc: static_assert(std::numeric_limits<T>::is_integer);
    return T((a+b-1)/b); }

  // =======================================================
  // vector specializations of those scalar functors
  // =======================================================

  template<typename T, int N> inline __both__
  bool any_less_than(const vec_t<T,N> &a, const vec_t<T,N> &b)
  { for (int i=0;i<N;i++) if (a[i] < b[i]) return true; return false; }
  
  template<typename T, int N> inline __both__
  bool any_greater_than(const vec_t<T,N> &a, const vec_t<T,N> &b)
  { for (int i=0;i<N;i++) if (a[i] > b[i]) return true; return false; }

  template<typename T, int N> inline __both__
  bool any_greater_than_or_equal(const vec_t<T,N> &a, const vec_t<T,N> &b)
  { for (int i=0;i<N;i++) if (a[i] >= b[i]) return true; return false; }

  // -------------------------------------------------------
  // unary functors
  // -------------------------------------------------------

  template<typename T>
  inline __both__ T clamp(const T &val, const T &lo, const T &hi)
  { return min(hi,max(lo,val)); }
  
  template<typename T>
  inline __both__ T clamp(const T &val, const T &hi)
  { return clamp(val,(T)0,hi); }

  template<typename T>
  inline __both__ T rsqrt(const T &x) 
  { return 1.0/sqrt(x); }

  template<>
  inline __both__ float rsqrt<float>(const float &_x)
  { 
    float x = _x;
    float xhalf = 0.5f * x;
    int i = *(int*)&x;
    i = 0x5f3759df - (i >> 1);
    x = *(float*)&i;  
    x = x*(1.5f-(xhalf*x*x));
    return x;
  }

#define _define_float_functor(func)                                     \
  template<typename T> inline __both__ vec_t<T,2> func(const vec_t<T,2> &v) \
  { return vec_t<T,2>(func(v.x),func(v.y)); }                           \
                                                                        \
  template<typename T> inline __both__ vec_t<T,3> func(const vec_t<T,3> &v) \
  { return vec_t<T,3>(func(v.x),func(v.y),func(v.z)); }                 \
                                                                        \
  template<typename T> inline __both__ vec_t<T,4> func(const vec_t<T,4> &v) \
  { return vec_t<T,4>(func(v.x),func(v.y),func(v.z),func(v.w)); }       \

  _define_float_functor(rcp)
  _define_float_functor(sin)
  _define_float_functor(cos)
  _define_float_functor(abs)
  _define_float_functor(saturate)
  _define_float_functor(floor)
  _define_float_functor(ceil)

#undef _define_float_functor
  
  // -------------------------------------------------------
  // binary functors
  // -------------------------------------------------------
  // template<typename T>
  // __both__ vec_t<T,2> divRoundUp(const vec_t<T,2> &a, const vec_t<T,2> &b)
  // { return vec_t<T,2>(divRoundUp(a.x,b.x),divRoundUp(a.y,b.y)); }
  
  // template<typename T>
  // __both__ vec_t<T,3> divRoundUp(const vec_t<T,3> &a, const vec_t<T,3> &b)
  // { return vec_t<T,3>(divRoundUp(a.x,b.x),divRoundUp(a.y,b.y),divRoundUp(a.z,b.z)); }

#define _define_binary_functor(fct)                                     \
  template<typename T>                                                  \
  __both__ vec_t<T,1> fct(const vec_t<T,1> &a, const vec_t<T,1> &b)     \
  {                                                                     \
    return vec_t<T,1>(fct(a.x,b.x));                                    \
  }                                                                     \
                                                                        \
  template<typename T>                                                  \
  __both__ vec_t<T,2> fct(const vec_t<T,2> &a, const vec_t<T,2> &b)     \
  {                                                                     \
    return vec_t<T,2>(fct(a.x,b.x),                                     \
                      fct(a.y,b.y));                                    \
  }                                                                     \
                                                                        \
  template<typename T>                                                  \
  __both__ vec_t<T,3> fct(const vec_t<T,3> &a, const vec_t<T,3> &b)     \
  {                                                                     \
    return vec_t<T,3>(fct(a.x,b.x),                                     \
                      fct(a.y,b.y),                                     \
                      fct(a.z,b.z));                                    \
  }                                                                     \
                                                                        \
  template<typename T1, typename T2>                                    \
  __both__ vec_t<typename BinaryOpResultType<T1,T2>::type,3>            \
  fct(const vec_t<T1,3> &a, const vec_t<T2,3> &b)                       \
  {                                                                     \
    return vec_t<typename BinaryOpResultType<T1,T2>::type,3>            \
      (fct(a.x,b.x),                                                    \
       fct(a.y,b.y),                                                    \
       fct(a.z,b.z));                                                   \
  }                                                                     \
                                                                        \
  template<typename T>                                                  \
  __both__ vec_t<T,4> fct(const vec_t<T,4> &a, const vec_t<T,4> &b)     \
  {                                                                     \
    return vec_t<T,4>(fct(a.x,b.x),                                     \
                      fct(a.y,b.y),                                     \
                      fct(a.z,b.z),                                     \
                      fct(a.w,b.w));                                    \
  }

  _define_binary_functor(divRoundUp)
  _define_binary_functor(min)
  _define_binary_functor(max)

#undef _define_binary_functor

  // -------------------------------------------------------
  // binary operators
  // -------------------------------------------------------
#define _define_operator(op)                                            \
  /* vec op vec */                                                      \
  template<typename T>                                                  \
  inline __both__ vec_t<T,2> operator op(const vec_t<T,2> &a,           \
                                         const vec_t<T,2> &b)           \
  { return vec_t<T,2>(a.x op b.x, a.y op b.y); }                        \
                                                                        \
  template<typename T>                                                  \
  inline __both__ vec_t<T,3> operator op(const vec_t<T,3> &a,           \
                                         const vec_t<T,3> &b)           \
  { return vec_t<T,3>(a.x op b.x, a.y op b.y, a.z op b.z); }            \
                                                                        \
  template<typename T>                                                  \
  inline __both__ vec_t<T,4> operator op(const vec_t<T,4> &a,           \
                                         const vec_t<T,4> &b)           \
  { return vec_t<T,4>(a.x op b.x,a.y op b.y,a.z op b.z,a.w op b.w); }   \
                                                                        \
  /* vec op scalar */                                                   \
  template<typename T>                                                  \
  inline __both__ vec_t<T,2> operator op(const vec_t<T,2> &a,           \
                                         const T &b)                    \
  { return vec_t<T,2>(a.x op b, a.y op b); }                            \
                                                                        \
  template<typename T1, typename T2>                                    \
  inline __both__ vec_t<typename BinaryOpResultType<T1,T2>::type,3>     \
  operator op(const vec_t<T1,3> &a, const T2 &b)                        \
  { return vec_t<typename BinaryOpResultType<T1,T2>::type,3>            \
      (a.x op b, a.y op b, a.z op b);                                   \
  }                                                                     \
                                                                        \
  template<typename T>                                                  \
  inline __both__ vec_t<T,4> operator op(const vec_t<T,4> &a,           \
                                         const T &b)                    \
  { return vec_t<T,4>(a.x op b, a.y op b, a.z op b, a.w op b); }        \
                                                                        \
  /* scalar op vec */                                                   \
  template<typename T>                                                  \
  inline __both__ vec_t<T,2> operator op(const T &a,                    \
                                         const vec_t<T,2> &b)           \
  { return vec_t<T,2>(a op b.x, a op b.y); }                            \
                                                                        \
  template<typename T>                                                  \
  inline __both__ vec_t<T,3> operator op(const T &a,                    \
                                         const vec_t<T,3> &b)           \
  { return vec_t<T,3>(a op b.x, a op b.y, a op b.z); }                  \
                                                                        \
  template<typename T>                                                  \
  inline __both__ vec_t<T,4> operator op(const T &a,                    \
                                         const vec_t<T,4> &b)           \
  { return vec_t<T,4>(a op b.x, a op b.y, a op b.z, a op b.w); }

  _define_operator(*);
  _define_operator(/);
  _define_operator(+);
  _define_operator(-);
  
#undef _define_operator

  // -------------------------------------------------------
  // unary operators
  // -------------------------------------------------------

  template<typename T>
  inline __both__ vec_t<T,2> operator-(const vec_t<T,2> &v)
  { return vec_t<T,2>(-v.x, -v.y); }
  
  template<typename T>
  inline __both__ vec_t<T,2> operator+(const vec_t<T,2> &v)
  { return vec_t<T,2>(v.x, v.y); }

  template<typename T>
  inline __both__ vec_t<T,3> operator-(const vec_t<T,3> &v)
  { return vec_t<T,3>(-v.x, -v.y, -v.z); }
  
  template<typename T>
  inline __both__ vec_t<T,3> operator+(const vec_t<T,3> &v)
  { return vec_t<T,3>(v.x, v.y, v.z); }

  // -------------------------------------------------------
  // binary op-assign operators
  // -------------------------------------------------------
#define  _define_op_assign_operator(operator_op,op)                     \
  /* vec op vec */                                                      \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,2> &operator_op(vec_t<T,2> &a,                \
                                          const vec_t<OT,2> &b)         \
  {                                                                     \
    a.x op (T)b.x;                                                      \
    a.y op (T)b.y;                                                      \
    return a;                                                           \
  }                                                                     \
                                                                        \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,3> &operator_op(vec_t<T,3> &a,                \
                                          const vec_t<OT,3> &b)         \
  {                                                                     \
    a.x op (T)b.x;                                                      \
    a.y op (T)b.y;                                                      \
    a.z op (T)b.z;                                                      \
    return a;                                                           \
  }                                                                     \
                                                                        \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,4> &operator_op(vec_t<T,4> &a,                \
                                          const vec_t<OT,4> &b)         \
  {                                                                     \
    a.x op (T)b.x;                                                      \
    a.y op (T)b.y;                                                      \
    a.z op (T)b.z;                                                      \
    a.w op (T)b.w;                                                      \
    return a;                                                           \
  }                                                                     \
                                                                        \
  /* vec op scalar */                                                   \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,2> &operator_op(vec_t<T,2> &a,                \
                                          const OT &b)                  \
  { a.x op (T)b; a.y op (T)b; return a; }                               \
                                                                        \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,3> &operator_op(vec_t<T,3> &a,                \
                                          const OT &b)                  \
  { a.x op (T)b; a.y op (T)b; a.z op (T)b; return a; }                  \
                                                                        \
  template<typename T, typename OT>                                     \
  inline __both__ vec_t<T,4> &operator_op(vec_t<T,4> &a,                \
                                          const OT &b)                  \
  { a.x op (T)b; a.y op (T)b; a.z op (T)b; a.w op (T)b; return a; }

  _define_op_assign_operator(operator*=,*=);
  _define_op_assign_operator(operator/=,/=);
  _define_op_assign_operator(operator+=,+=);
  _define_op_assign_operator(operator-=,-=);

#undef _define_op_assign_operator

  template<typename T>
  __both__ T reduce_min(const vec_t<T,1> &v) { return v.x; }
  template<typename T>
  __both__ T reduce_min(const vec_t<T,2> &v) { return min(v.x,v.y); }
  template<typename T>
  __both__ T reduce_min(const vec_t<T,3> &v) { return min(min(v.x,v.y),v.z); }
  template<typename T>
  __both__ T reduce_min(const vec_t<T,4> &v) { return min(min(v.x,v.y),min(v.z,v.w)); }
  template<typename T>
  __both__ T reduce_max(const vec_t<T,2> &v) { return max(v.x,v.y); }
  template<typename T>
  __both__ T reduce_max(const vec_t<T,3> &v) { return max(max(v.x,v.y),v.z); }
  template<typename T>
  __both__ T reduce_max(const vec_t<T,4> &v) { return max(max(v.x,v.y),max(v.z,v.w)); }

  template<typename T, int N>
  __both__ vec_t<T,3> madd(const vec_t<T,N> &a, const vec_t<T,N> &b, const vec_t<T,N> &c)
  {
    return a*b + c;
  }

  template<typename T, int N>
  __both__ int arg_max(const vec_t<T,N> &v)
  {
    int biggestDim = 0;
    for (int i=1;i<N;i++)
      if (abs(v[i]) > abs(v[biggestDim])) biggestDim = i;
    return biggestDim;
  }

  // less, for std::set, std::map, etc
  template<typename T>
  __both__ bool operator<(const vec_t<T,3> &a, const vec_t<T,3> &b)
  {
    if (a.x < b.x) return true;
    if (a.x == b.x && a.y < b.y) return true;
    if (a.x == b.x && a.y == b.y && a.z < b.z) return true;
    return false;
    // return
    //   (a.x < b.x) |
    //   ((a.x == b.x) & ((a.y < b.y) |
    //                    ((a.y == b.y) & (a.z < b.z))));
  }

  /*! helper function that creates a semi-random color from an ID */
  inline __both__ vec3f randomColor(int i)
  {
    int r = unsigned(i)*13*17 + 0x234235;
    int g = unsigned(i)*7*3*5 + 0x773477;
    int b = unsigned(i)*11*19 + 0x223766;
    return vec3f((r&255)/255.f,
                 (g&255)/255.f,
                 (b&255)/255.f);
  }

  /*! helper function that creates a semi-random color from an ID */
  inline __both__ vec3f randomColor(size_t idx)
  {
    unsigned int r = (unsigned int)(idx*13*17 + 0x234235);
    unsigned int g = (unsigned int)(idx*7*3*5 + 0x773477);
    unsigned int b = (unsigned int)(idx*11*19 + 0x223766);
    return vec3f((r&255)/255.f,
                 (g&255)/255.f,
                 (b&255)/255.f);
  }

  /*! helper function that creates a semi-random color from an ID */
  template<typename T>
  inline __both__ vec3f randomColor(const T *ptr)
  {
    return randomColor((size_t)ptr);
  }
  
} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 12/16: rotate.h
// RELATIVE PATH: vec/rotate.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

namespace gdt {

  /*! perform 'rotation' of float a by amount b. Both a and b must be
      in 0,1 range, the result will be (a+1) clamped to that same
      range (ie, it is the value a shifted by the amount b to the
      right, and re-entering the [0,1) range on the left if it
      "rotates" out on the right */
  inline __both__ float rotate(const float a, const float b)
  {
    float sum = a+b;
    return (sum-1.f)<0.f?sum:(sum-1.f);
  }

  /*! perform 'rotation' of float a by amount b. Both a and b must be
      in 0,1 range, the result will be (a+1) clamped to that same
      range (ie, it is the value a shifted by the amount b to the
      right, and re-entering the [0,1) range on the left if it
      "rotates" out on the right */
  inline __both__ vec2f rotate(const vec2f a, const vec2f b) 
  { return vec2f(rotate(a.x,b.x),rotate(a.y,b.y)); }
  
} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 13/16: vec.h
// RELATIVE PATH: math/vec.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

#pragma once

#include "gdt/gdt.h"
#include "gdt/math/constants.h"
#include <algorithm>
#include <iostream>
#include <math.h>

namespace gdt {

template<typename T>
struct long_type_of {
  typedef T type;
};
template<>
struct long_type_of<int32_t> {
  typedef int64_t type;
};
template<>
struct long_type_of<uint32_t> {
  typedef uint64_t type;
};

template<typename T, int N>
struct GDT_INTERFACE vec_t {
  T t[N];
};

template<typename ScalarTypeA, typename ScalarTypeB>
struct BinaryOpResultType;

// Binary Result type: scalar type with itself always returns same type
template<typename ScalarType>
struct BinaryOpResultType<ScalarType, ScalarType> {
  typedef ScalarType type;
};

template<>
struct BinaryOpResultType<int, float> {
  typedef float type;
};
template<>
struct BinaryOpResultType<float, int> {
  typedef float type;
};
template<>
struct BinaryOpResultType<unsigned int, float> {
  typedef float type;
};
template<>
struct BinaryOpResultType<float, unsigned int> {
  typedef float type;
};

template<>
struct BinaryOpResultType<int, double> {
  typedef double type;
};
template<>
struct BinaryOpResultType<double, int> {
  typedef double type;
};
template<>
struct BinaryOpResultType<unsigned int, double> {
  typedef double type;
};
template<>
struct BinaryOpResultType<double, unsigned int> {
  typedef double type;
};

// ------------------------------------------------------------------
// vec1 - not really a vector, but makes a scalar look like a
// vector, so we can use it in, say, box1f
// ------------------------------------------------------------------
template<typename T>
struct GDT_INTERFACE vec_t<T, 1> {
  enum { dims = 1 };
  typedef T scalar_t;

  inline __both__ vec_t() {}
  inline __both__ vec_t(const T& v) : v(v) {}

  /*! assignment operator */
  inline __both__ vec_t<T, 1>& operator=(const vec_t<T, 1>& other)
  {
    this->v = other.v;
    return *this;
  }

  /*! construct 2-vector from 2-vector of another type */
  template<typename OT>
  inline __both__ explicit vec_t(const vec_t<OT, 1>& o) : v(o.v)
  {
  }

  inline __both__ T& operator[](size_t dim)
  {
    return (&x)[dim];
  }
  inline __both__ const T& operator[](size_t dim) const
  {
    return (&x)[dim];
  }

  inline __both__ size_t long_product() const { return v; }

  union {
    T v;
    T x; //!< just to allow all vec types to use x,y,z,w,...
  };
};

// ------------------------------------------------------------------
// vec2
// ------------------------------------------------------------------
template<typename T>
struct GDT_INTERFACE vec_t<T, 2> {
  enum { dims = 2 };
  typedef T scalar_t;

  inline __both__ vec_t() {}
  inline __both__ vec_t(const T& t) : x(t), y(t) {}
  inline __both__ vec_t(const T& x, const T& y) : x(x), y(y) {}
#if defined (__CUDACC__) || defined(__HIPCC__)
  inline __both__ vec_t(const float2 v) : x(v.x), y(v.y) {}
  inline __both__ vec_t(const int2 v) : x(v.x), y(v.y) {}
  inline __both__ vec_t(const uint2 v) : x(v.x), y(v.y) {}

  inline __both__ operator float2() const
  {
    return make_float2(x, y);
  }
  inline __both__ operator int2() const
  {
    return make_int2(x, y);
  }
  inline __both__ operator uint2() const
  {
    return make_uint2(x, y);
  }
  // inline __both__ vec_t(const size_t2 v) : x(v.x), y(v.y), z(v.z) {}
  // inline __both__ operator size_t2() { return make_size_t2(x,y); }
#endif

  /*! assignment operator */
  inline __both__ vec_t<T, 2>& operator=(const vec_t<T, 2>& other)
  {
    this->x = other.x;
    this->y = other.y;
    return *this;
  }

  /*! construct 2-vector from 2-vector of another type */
  template<typename OT>
  inline __both__ explicit vec_t(const vec_t<OT, 2>& o) : x((T)o.x), y((T)o.y)
  {
  }

  inline __both__ T& operator[](size_t dim)
  {
    return (&x)[dim];
  }
  inline __both__ const T& operator[](size_t dim) const
  {
    return (&x)[dim];
  }

  inline __both__ size_t long_product() const { return (size_t)x * y; }

  union {
    struct {
      T x, y;
    };
    struct {
      T s, t;
    };
    struct {
      T u, v;
    };
  };
};

// ------------------------------------------------------------------
// vec3
// ------------------------------------------------------------------
template<typename T>
struct GDT_INTERFACE vec_t<T, 3> {
  enum { dims = 3 };
  typedef T scalar_t;

  inline __both__ vec_t() {}
  inline __both__ vec_t(const T& t) : x(t), y(t), z(t) {}
  inline __both__ vec_t(const T& _x, const T& _y, const T& _z) : x(_x), y(_y), z(_z) {}
#if defined (__CUDACC__) || defined(__HIPCC__)
  inline __both__ vec_t(const int3& v) : x(v.x), y(v.y), z(v.z) {}
  inline __both__ vec_t(const uint3& v) : x(v.x), y(v.y), z(v.z) {}
  inline __both__ vec_t(const float3& v) : x(v.x), y(v.y), z(v.z) {}
  inline __both__ operator float3() const
  {
    return make_float3((float)x, (float)y, (float)z);
  }
  inline __both__ operator int3() const
  {
    return make_int3(x, y, z);
  }
  inline __both__ operator uint3() const
  {
    return make_uint3(x, y, z);
  }
#endif
  inline __both__ explicit vec_t(const vec_t<T, 4>& v);
  /*! construct 3-vector from 3-vector of another type */
  template<typename OT>
  inline __both__ explicit vec_t(const vec_t<OT, 3>& o) : x((T)o.x), y((T)o.y), z((T)o.z)
  {
  }

  /*! swizzle ... */
  inline __both__ vec_t<T, 3> yzx() const
  {
    return vec_t<T, 3>(y, z, x);
  }

  /*! assignment operator */
  inline __both__ vec_t<T, 3>& operator=(const vec_t<T, 3>& other)
  {
    this->x = other.x;
    this->y = other.y;
    this->z = other.z;
    return *this;
  }

  inline __both__ T& operator[](size_t dim)
  {
    return (&x)[dim];
  }
  inline __both__ const T& operator[](size_t dim) const
  {
    return (&x)[dim];
  }

  template<typename OT, typename Lambda>
  static inline __both__ vec_t<T, 3> make_from(const vec_t<OT, 3>& v, const Lambda& lambda)
  {
    return vec_t<T, 3>(lambda(v.x), lambda(v.y), lambda(v.z));
  }

  inline __both__ size_t long_product() const { return (size_t)x * y * z; }

  union {
    struct {
      T x, y, z;
    };
    struct {
      T r, s, t;
    };
    struct {
      T u, v, w;
    };
  };
};

// ------------------------------------------------------------------
// vec3a
// ------------------------------------------------------------------
template<typename T>
struct GDT_INTERFACE vec3a_t : public vec_t<T, 3> {
  inline vec3a_t() {}
  inline vec3a_t(const T& t) : vec_t<T, 3>(t) {}
  inline vec3a_t(const T& x, const T& y, const T& z) : vec_t<T, 3>(x, y, z) {}

  template<typename OT>
  inline vec3a_t(const vec_t<OT, 3>& v) : vec_t<T, 3>(v.x, v.y, v.z)
  {
  }

  T a;
};

// ------------------------------------------------------------------
// vec4
// ------------------------------------------------------------------
template<typename T>
struct GDT_INTERFACE vec_t<T, 4> {
  enum { dims = 4 };
  typedef T scalar_t;

  inline __both__ vec_t() {}

  inline __both__ vec_t(const T& t) : x(t), y(t), z(t), w(t) {}
  inline __both__ vec_t(const vec_t<T, 3>& xyz, const T& _w) : x(xyz.x), y(xyz.y), z(xyz.z), w(_w) {}
  inline __both__ vec_t(const T& _x, const T& _y, const T& _z, const T& _w) : x(_x), y(_y), z(_z), w(_w) {}

#if defined (__CUDACC__) || defined(__HIPCC__)
  inline __both__ vec_t(const float4& v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
  inline __both__ vec_t(const int4& v) : x(v.x), y(v.y), z(v.z), w(v.w) {}
  inline __both__ operator float4() const
  {
    return make_float4(x, y, z, w);
  }
  inline __both__ operator int4() const
  {
    return make_int4(x, y, z, w);
  }
#endif
  /*! construct 3-vector from 3-vector of another type */
  template<typename OT>
  inline __both__ explicit vec_t(const vec_t<OT, 4>& o) : x(o.x), y(o.y), z(o.z), w(o.w)
  {
  }
  inline __both__ vec_t(const vec_t<T, 4>& o) : x(o.x), y(o.y), z(o.z), w(o.w) {}

  /*! swizzle ... */
  inline __both__ const vec_t<T, 3>& xyz() const
  {
    return (const vec_t<T, 3>&)(*this);
  }
  inline __both__ vec_t<T, 3>& xyz()
  {
    return (vec_t<T, 3>&)(*this);
  }

  /*! assignment operator */
  inline __both__ vec_t<T, 4>& operator=(const vec_t<T, 4>& other)
  {
    this->x = other.x;
    this->y = other.y;
    this->z = other.z;
    this->w = other.w;
    return *this;
  }

  inline __both__ T& operator[](size_t dim)
  {
    return (&x)[dim];
  }
  inline __both__ const T& operator[](size_t dim) const
  {
    return (&x)[dim];
  }

  template<typename OT, typename Lambda>
  static inline __both__ vec_t<T, 4> make_from(const vec_t<OT, 4>& v, const Lambda& lambda)
  {
    return vec_t<T, 4>(lambda(v.x), lambda(v.y), lambda(v.z), lambda(v.w));
  }

  inline __both__ size_t long_product() const { return (size_t)x * y * z * w; }

  T x, y, z, w;
};

template<typename T>
inline __both__
vec_t<T, 3>::vec_t(const vec_t<T, 4>& v)
  : x(v.x), y(v.y), z(v.z)
{
}

// =======================================================
// default functions
// =======================================================

template<typename T>
inline __both__ typename long_type_of<T>::type
area(const vec_t<T, 2>& v)
{
  return (typename long_type_of<T>::type)(v.x) * (typename long_type_of<T>::type)(v.y);
}

template<typename T>
inline __both__ typename long_type_of<T>::type
volume(const vec_t<T, 3>& v)
{
  return (typename long_type_of<T>::type)(v.x) * (typename long_type_of<T>::type)(v.y) *
         (typename long_type_of<T>::type)(v.z);
}

template<typename T>
inline __both__ typename long_type_of<T>::type
volume(const vec_t<T, 4>& v)
{
  return (typename long_type_of<T>::type)(v.x) * (typename long_type_of<T>::type)(v.y) *
         (typename long_type_of<T>::type)(v.z) * (typename long_type_of<T>::type)(v.w);
}

template<typename T>
inline __both__ typename long_type_of<T>::type
area(const vec_t<T, 3>& v)
{
  return T(2) * ((typename long_type_of<T>::type)(v.x) * v.y + (typename long_type_of<T>::type)(v.y) * v.z +
                 (typename long_type_of<T>::type)(v.z) * v.x);
}

/*! vector cross product */
template<typename T>
inline __both__ vec_t<T, 3>
cross(const vec_t<T, 3>& a, const vec_t<T, 3>& b)
{
  return vec_t<T, 3>(a.y * b.z - b.y * a.z, a.z * b.x - b.z * a.x, a.x * b.y - b.x * a.y);
}

/*! vector cross product */
template<typename T>
inline __both__ T
dot(const vec_t<T, 2>& a, const vec_t<T, 2>& b)
{
  return a.x * b.x + a.y * b.y;
}

template<typename T>
inline __both__ T
dot(const vec_t<T, 3>& a, const vec_t<T, 3>& b)
{
  return a.x * b.x + a.y * b.y + a.z * b.z;
}

/*! vector cross product */
template<typename T>
inline __both__ vec_t<T, 2>
normalize(const vec_t<T, 2>& v)
{
  return v * 1.f / gdt::overloaded::sqrt(dot(v, v));
}

template<typename T>
inline __both__ vec_t<T, 3>
normalize(const vec_t<T, 3>& v)
{
  return v * 1.f / gdt::overloaded::sqrt(dot(v, v));
}

/*! vector cross product */
template<typename T>
inline __both__ T
length(const vec_t<T, 3>& v)
{
  return gdt::overloaded::sqrt(dot(v, v));
}

template<typename T>
inline __gdt_host std::ostream&
operator<<(std::ostream& o, const vec_t<T, 1>& v)
{
  o << "(" << v.x << ")";
  return o;
}

template<typename T>
inline __gdt_host std::ostream&
operator<<(std::ostream& o, const vec_t<T, 2>& v)
{
  o << "(" << v.x << "," << v.y << ")";
  return o;
}

template<typename T>
inline __gdt_host std::ostream&
operator<<(std::ostream& o, const vec_t<T, 3>& v)
{
  o << "(" << v.x << "," << v.y << "," << v.z << ")";
  return o;
}

template<typename T>
inline __gdt_host std::ostream&
operator<<(std::ostream& o, const vec_t<T, 4>& v)
{
  o << "(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
  return o;
}

// =======================================================
// default instantiations
// =======================================================

#define _define_vec_types(T, t) \
  using vec2##t = vec_t<T, 2>;  \
  using vec3##t = vec_t<T, 3>;  \
  using vec4##t = vec_t<T, 4>;  \
  using vec3##t##a = vec3a_t<T>;

_define_vec_types(int8_t, c);
_define_vec_types(int16_t, s);
_define_vec_types(int32_t, i);
_define_vec_types(int64_t, l);
_define_vec_types(uint8_t, uc);
_define_vec_types(uint16_t, us);
_define_vec_types(uint32_t, ui);
_define_vec_types(uint64_t, ul);
_define_vec_types(float, f);
_define_vec_types(double, d);

#undef _define_vec_types

} // namespace gdt

#include "vec/functors.h"
// comparison operators
#include "vec/compare.h"
#include "vec/rotate.h"



////////////////////////////////////////////////////////////////////////////////
// FILE 14/16: random.h
// RELATIVE PATH: random/random.h
////////////////////////////////////////////////////////////////////////////////

// ======================================================================== //
// Copyright 2018 Ingo Wald                                                 //
//                                                                          //
// Licensed under the Apache License, Version 2.0 (the "License");          //
// you may not use this file except in compliance with the License.         //
// You may obtain a copy of the License at                                  //
//                                                                          //
//     http://www.apache.org/licenses/LICENSE-2.0                           //
//                                                                          //
// Unless required by applicable law or agreed to in writing, software      //
// distributed under the License is distributed on an "AS IS" BASIS,        //
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. //
// See the License for the specific language governing permissions and      //
// limitations under the License.                                           //
// ======================================================================== //

/* pieces originally taken from optixPathTracer/random.h example,
   under following license */

/* 
 * Copyright (c) 2018 NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */

#pragma once

#include "gdt/gdt.h"
#include "gdt/math/vec.h"

namespace gdt {

///////////////////////////////////////////////////////////////////////////////
// TEA - Random numbers based on Tiny Encryption Algorithm ////////////////////
///////////////////////////////////////////////////////////////////////////////
// https://github.com/NVIDIA/OptiX_Apps/blob/master/apps/intro_driver/shaders/random_number_generators.h

// struct RandomTEA {
// 
//   __device__ RandomTEA(const unsigned int idx, const unsigned int seed)
//   {
//     this->v0 = idx;
//     this->v1 = seed;
//   }
// 
//   __device__ float2 get_floats()
//   {
//     tea8(this->v0, this->v1);
//     const float tofloat = 2.3283064365386962890625e-10f; // 1/2^32
//     return make_float2(this->v0 * tofloat, this->v1 * tofloat);
//   }
// 
// private:
//   inline __device__ void tea8(unsigned int& _v0, unsigned int& _v1)
//   {
//     unsigned int v0 = _v0; // Operate on registers to avoid slowdown!
//     unsigned int v1 = _v1;
//     unsigned int sum = 0;
// 
//     for (int i = 0; i < 8; i++) { // just 8 instead of 32 rounds
//       sum += 0x9e3779b9;
//       v0 += ((v1 << 4) + 0xa341316c) ^ (v1 + sum) ^ ((v1 >> 5) + 0xc8013ea4);
//       v1 += ((v0 << 4) + 0xad90777d) ^ (v0 + sum) ^ ((v0 >> 5) + 0x7e95761e);
//     }
// 
//     _v0 = v0;
//     _v1 = v1;
//   }
// 
//   unsigned int v0, v1;
// };

  /*! simple 24-bit linear congruence generator */
  template<unsigned int N=16>
  struct LCG {
    
    inline __both__ LCG()
    { /* intentionally empty so we can use it in device vars that
         don't allow dynamic initialization (ie, PRD) */
    }

    inline __both__ LCG(unsigned int val0, unsigned int val1) { init(val0,val1); }
    
    inline __both__ void init(unsigned int val0, unsigned int val1)
    {
      unsigned int v0 = val0;
      unsigned int v1 = val1;
      unsigned int s0 = 0;
      
      for (unsigned int n = 0; n < N; n++) {
        s0 += 0x9e3779b9;
        v0 += ((v1<<4)+0xa341316c)^(v1+s0)^((v1>>5)+0xc8013ea4);
        v1 += ((v0<<4)+0xad90777d)^(v0+s0)^((v0>>5)+0x7e95761e);
      }
      state = v0;
    }
    
    // Generate random unsigned int in [0, 2^24)
    inline __both__ float operator() ()
    {
      return get_float();
    }

    inline __both__ float get_float()
    {
      const uint32_t LCG_A = 1664525u;
      const uint32_t LCG_C = 1013904223u;
      state = (LCG_A * state + LCG_C);
      return (state & 0x00FFFFFF) / (float) 0x01000000;
    }

    inline __both__ vec2f get_floats()
    {
      return vec2f(get_float(), get_float());
    }

    uint32_t state;
  };

} // ::gdt



////////////////////////////////////////////////////////////////////////////////
// FILE 15/16: main.cu
// RELATIVE PATH: ssim-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <stdlib.h>
#include <stdio.h>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/execution_policy.h>
#include <thrust/reduce.h>
#include "gdt/math/vec.h"
#include "utils.h"

using vec3i = gdt::vec3i;

template<int WIN_SIZE>
__global__ void 
compute_ssim(const uint32_t dimx, const uint32_t dimy, const uint32_t dimz,
             float* __restrict__ _fx, float* __restrict__ _fy, vec3i gdims,              
             float data_range, float cov_norm, float K1, float K2,
             float* __restrict__ out)
{
  const int32_t x = blockIdx.x * blockDim.x + threadIdx.x; if (x >= dimx) return;
  const int32_t y = blockIdx.y * blockDim.y + threadIdx.y; if (y >= dimy) return;
  const int32_t z = blockIdx.z * blockDim.z + threadIdx.z; if (z >= dimz) return;

  float ux = 0.f, uy = 0.f, uxx = 0.f, uyy = 0.f, uxy = 0.f;

  for (int kz = 0; kz < WIN_SIZE; ++kz) {
  for (int ky = 0; ky < WIN_SIZE; ++ky) {
  for (int kx = 0; kx < WIN_SIZE; ++kx) {

    const vec3i g = vec3i(x + kx, y + ky, z + kz);
    const uint32_t gidx = g.x + g.y * gdims.x + g.z * gdims.x * gdims.y;
    const float fx = _fx[gidx];
    const float fy = _fy[gidx];

    ux  += fx;
    uy  += fy;    
    uxx += fx * fx;
    uyy += fy * fy;
    uxy += fx * fy;

  } } }
    
  const float w = 1.f / (WIN_SIZE*WIN_SIZE*WIN_SIZE); // uniform filter
  ux  *= w;
  uy  *= w;
  uxx *= w;
  uyy *= w;
  uxy *= w;

  const float vx = cov_norm * (uxx - ux * ux);
  const float vy = cov_norm * (uyy - uy * uy);
  const float vxy = cov_norm * (uxy - ux * uy);

  const float R = data_range;
  const float C1 = (K1 * R) * (K1 * R);
  const float C2 = (K2 * R) * (K2 * R);

  const float A1 = 2.f * ux * uy + C1;
  const float A2 = 2.f * vxy + C2;
  const float B1 = ux * ux + uy * uy + C1;
  const float B2 = vx + vy + C2;
  const float D = B1 * B2;
  const float S = (A1 * A2) / D;

  out[x + y * dimx + z * dimx * dimy] = S;
}

int main() {
  const vec3i dims(4096, 1024, 1024); // inputs are volumetric data
  constexpr float K1 = 0.01f; // paramemters of SSIM
  constexpr float K2 = 0.03f;
  const float data_range = 1.f; // range of the image

  constexpr bool use_sample_covariance = true;

  constexpr int win_size = 7; // kernel size (backwards compatibility)
  constexpr int crop = win_size >> 1;
  constexpr int NP = win_size * win_size * win_size;
  // filter has already normalized by NP
  constexpr float cov_norm = use_sample_covariance 
                             ? (float)NP / (NP - 1) // sample covariance
                             : 1.f; // population covariance to match Wang et. al. 2004

  const vec3i batch = std::min(vec3i(4096,16,16),dims);

  const vec3i batch_grid = batch + win_size - 1;
  const auto batch_grid_count = util::next_multiple<size_t>(batch_grid.long_product(), 256);

  const size_t input_size = sizeof(float) * batch_grid_count; 
  const size_t output_size = input_size * 3;

  float *h_grid_inference = (float*) malloc (input_size);
  float *h_grid_reference = (float*) malloc (input_size);

  srand(123);
  for (size_t i = 0; i < batch_grid_count; i++) {
    h_grid_reference[i] = rand() / (float)RAND_MAX;
    h_grid_inference[i] = h_grid_reference[i] * 0.75f;
  }

  float *grid_output;
  CUDA_CHECK(cudaMalloc((void**)&grid_output, output_size));

  float *grid_inference;
  CUDA_CHECK(cudaMalloc((void**)&grid_inference, input_size));

  float *grid_reference;
  CUDA_CHECK(cudaMalloc((void**)&grid_reference, input_size));
  
  CUDA_CHECK(cudaMemcpy(grid_reference, h_grid_reference, input_size, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(grid_inference, h_grid_inference, input_size, cudaMemcpyHostToDevice));

  float ssim_sum = 0.f;
  long etime = 0;
  for (int z = crop; z < dims.z - crop; z += batch.z) {
  for (int y = crop; y < dims.y - crop; y += batch.y) {
  for (int x = crop; x < dims.x - crop; x += batch.x) {
    const vec3i block_offset = vec3i(x,y,z);
    const vec3i block = std::min(batch, dims - crop - block_offset);
    const auto block_count = block.long_product();
    if (block_count == 0) continue;

    // compute grid values
    const vec3i block_grid = block + win_size - 1;

    auto start = std::chrono::steady_clock::now();

    // calculate SSIM between reference and inference
    util::trilinear_kernel(compute_ssim<win_size>, 0, 0, block.x, block.y, block.z, 
                     grid_reference, grid_inference, block_grid,
                     data_range, cov_norm, K1, K2, grid_output);

    // compute total ssim
    const auto begin = thrust::device_ptr<float>(grid_output); // wrap raw pointer with a device_ptr
    ssim_sum += thrust::reduce(begin, begin + block_count, (float) 0, thrust::plus<float>());

    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    etime += time;
  } } }

  CUDA_CHECK(cudaFree(grid_reference));
  CUDA_CHECK(cudaFree(grid_inference));
  CUDA_CHECK(cudaFree(grid_output));
  free(h_grid_reference);
  free(h_grid_inference);

  printf("Total kernel execution time (s): %lf\n", etime * 1e-9);
  printf("Structural Similarity Index Measure: %f\n",
          ssim_sum / (dims - win_size + 1).long_product());

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 16/16: utils.h
// RELATIVE PATH: ssim-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

//. ======================================================================== //
//.                                                                          //
//. Copyright 2019-2022 Qi Wu                                                //
//.                                                                          //
//. Licensed under the MIT License                                           //
//.                                                                          //
//. ======================================================================== //
#pragma once

#define _USE_MATH_DEFINES
#include <cmath>
#include <stdexcept>

#include <cuda_runtime.h>

#ifndef MAX
#define MAX(a, b) ((a > b) ? a : b)
#endif
#ifndef MIN
#define MIN(a, b) ((a < b) ? a : b)
#endif

#ifdef CUDA_CHECK
#undef CUDA_CHECK
#endif 

#define CUDA_CHECK(call)                                                                       \
  do {                                                                                         \
    cudaError_t error = call;                                                                  \
    if (error != cudaSuccess) {                                                                \
      const char* msg = cudaGetErrorString(error);                                             \
      fprintf(stderr, "CUDA error (%s: line %d): %s\n", __FILE__, __LINE__, msg);              \
      throw std::runtime_error(std::string("CUDA error: " #call " failed with error ") + msg); \
    }                                                                                          \
  } while (0)


#ifdef __NVCC__
#define CUDA_UTIL_BOTH_INLINE __forceinline__ __device__ __host__
#else
#define CUDA_UTIL_BOTH_INLINE 
#endif

namespace util {

  template <typename T>
    CUDA_UTIL_BOTH_INLINE T div_round_up(T val, T divisor) {
      return (val + divisor - 1) / divisor;
    }

  template <typename T>
    CUDA_UTIL_BOTH_INLINE T next_multiple(T val, T divisor) {
      return div_round_up(val, divisor) * divisor;
    }

  constexpr uint32_t n_threads_trilinear = 8;

#ifdef __NVCC__

  //. ======================================================================== //
  // trilinear version 
  //. ======================================================================== //

  template<typename T>
    constexpr uint32_t
    n_blocks_trilinear(T n_elements)
    {
      return ((uint32_t)n_elements + n_threads_trilinear - 1) / n_threads_trilinear;
    }

  template<typename K, typename T, typename... Types>
    inline void
    trilinear_kernel(K kernel, uint32_t shmem_size, cudaStream_t stream, T width, T height, T depth, Types... args)
    {
      if (width <= 0 || height <= 0 || depth <= 0) {
        return;
      }
      dim3 block_size(n_threads_trilinear, n_threads_trilinear, n_threads_trilinear);
      dim3 grid_size(n_blocks_trilinear(width), n_blocks_trilinear(height), n_blocks_trilinear(depth));
      kernel<<<grid_size, block_size, shmem_size, stream>>>((uint32_t)width, (uint32_t)height, (uint32_t)depth, args...);
    }

  template<typename K, typename... Types>
    inline void
    trilinear_kernel(K kernel, uint32_t shmem_size, cudaStream_t stream, int3 dims, Types... args)
    {
      if (dims.x <= 0 || dims.y <= 0 || dims.z <= 0) {
        return;
      }
      dim3 block_size(n_threads_trilinear, n_threads_trilinear, n_threads_trilinear);
      dim3 grid_size(n_blocks_trilinear(dims.x), n_blocks_trilinear(dims.y), n_blocks_trilinear(dims.z));
      kernel<<<grid_size, block_size, shmem_size, stream>>>(dims, args...);
    }

#endif
}


