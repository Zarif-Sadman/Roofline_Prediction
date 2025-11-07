================================================================================
PROGRAM: kurtosis-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: StoreElement.h
// RELATIVE PATH: kurtosis-cuda/StoreElement.h
////////////////////////////////////////////////////////////////////////////////

#ifndef STOREELEMENT_H_
#define STOREELEMENT_H_

#include <string>
#include <sstream>
#include <cstring>
#
#include "StoreTypedefs.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define HOST __host__
#define DEVICE __device__
#else
#define HOST
#define DEVICE
#endif

/*
  storeElement is the data structure send to this system by customers as a single
  time series event. It contains time as unsigned long long int, is tagged, has
  a value and belongs to certain series.
*/
struct storeElement
{
  public:
    /* FIELDS */
    int32_t tag;
    metric_type metric;
    ullint time;
    store_value_type value;

    /* CONSTRUCTORS */

    HOST DEVICE
      storeElement(){ tag = 0; metric = 0; time = 0; value = 0; }
    HOST DEVICE
      storeElement(int _tag, metric_type _metric, ullint _time, store_value_type _value)
      : tag(_tag), metric(_metric), time(_time), value(_value) {}
    HOST DEVICE
      storeElement(const storeElement& elem)
      {
        this->tag = elem.tag;
        this->metric = elem.metric;
        this->time = elem.time;
        this->value = elem.value;
      }
    HOST DEVICE
      ~storeElement(){}

    HOST DEVICE
      storeElement & operator= (const storeElement& elem)
      {
        tag = elem.tag;
        metric = elem.metric;
        time = elem.time;
        value = elem.value;
        return *this;
      }

    std::string toString()
    {
      std::ostringstream stream;
      stream << "[" << tag << ", " << metric << ", " << time << ", " << value << "]";
      return  stream.str();
    }
};


#endif /* defined( STOREELEMENT_H_) */



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: StoreTypedefs.h
// RELATIVE PATH: kurtosis-cuda/StoreTypedefs.h
////////////////////////////////////////////////////////////////////////////////

#ifndef STORETYPEDEFS_H_
#define STORETYPEDEFS_H_

typedef int metric_type;
typedef float store_value_type;
typedef unsigned long long int ullint;
typedef struct { ullint x; ullint y; } ullint2;

#endif /* STORETYPEDEFS_H_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: kurtosis.h
// RELATIVE PATH: kurtosis-cuda/kurtosis.h
////////////////////////////////////////////////////////////////////////////////

struct kurtosisResult {
  int count;
  float mean;
  float m2;
  float m3;
  float m4;

  HOST DEVICE
  kurtosisResult() : count(0),mean(0),m2(0),m3(0),m4(0) {}

  HOST DEVICE
  kurtosisResult(int count, float mean, float M2, float M3, float M4) :
    count(count),mean(mean),m2(M2),m3(M3),m4(M4){}
};

template <typename T>
struct kurtosis_unary_op
{
  HOST DEVICE
  kurtosisResult operator()(const T& x) const {
    kurtosisResult result;
    result.count = 1;
    result.mean = x.value;
    result.m2 = 0;
    result.m3 = 0;
    result.m4 = 0;
    return result;
  }
};

struct kurtosis_binary_op
: public thrust::binary_function<const kurtosisResult&, const kurtosisResult&, kurtosisResult>
{
  HOST DEVICE
  kurtosisResult operator()(const kurtosisResult& x, const kurtosisResult& y) const {
    float count  = x.count + y.count;
    float count2 = count  * count;
    float count3 = count2 * count;

    float delta  = y.mean - x.mean;
    float delta2 = delta  * delta;
    float delta3 = delta2 * delta;
    float delta4 = delta3 * delta;

    kurtosisResult result;
    result.count = count;

    result.mean = x.mean + delta * y.count / count;

    result.m2  = x.m2 + y.m2;
    result.m2 += delta2 * x.count * y.count / count;

    result.m3  = x.m3 + y.m3;
    result.m3 += delta3 * x.count * y.count * (x.count - y.count) / count2;
    result.m3 += 3.0f * delta * (x.count * y.m2 - y.count * x.m2) / count;

    result.m4  = x.m4 + y.m4;
    result.m4 += delta4 * x.count * y.count * (x.count * x.count - x.count * y.count + y.count * y.count) / count3;
    result.m4 += 6.0f * delta2 * (x.count * x.count * y.m2 + y.count * y.count * x.m2) / count2;
    result.m4 += 4.0f * delta * (x.count * y.m3 - y.count * x.m3) / count;

    return result;
  }
};

size_t kurtosis(storeElement* elements, int elemCount, int repeat, void** result)
{
  thrust::device_ptr<storeElement> elem_ptr(elements);

  kurtosis_unary_op<storeElement> unary_op;
  kurtosis_binary_op binary_op;
  kurtosisResult init;

  for (int i = 0; i < repeat-1; i++)
    thrust::transform_reduce(elem_ptr, elem_ptr+elemCount, unary_op, init, binary_op);

  kurtosisResult* variance =
    new kurtosisResult(thrust::transform_reduce(elem_ptr, elem_ptr+elemCount, unary_op, init, binary_op));

  (*result) = variance;

  return sizeof(kurtosisResult);
}





////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: main.cu
// RELATIVE PATH: kurtosis-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cstdio>
#include <iostream>
#include <random>
#include <cuda.h>
#include <thrust/device_ptr.h>
#include <thrust/transform_reduce.h>
#include <thrust/functional.h>
#include "StoreTypedefs.h"
#include "StoreElement.h"
#include "kurtosis.h"

int main(int argc, char* argv[]) {
  if (argc != 3) {
    std::cout << "Usage ./main <elemCount> <repeat>\n";
    return 1;
  }

  const int elemCount = atoi(argv[1]);
  const int repeat = atoi(argv[2]);
    
  storeElement *elem = new storeElement[elemCount];

  std::mt19937 gen(19937);
  std::uniform_real_distribution<float> dis(1.f, 2.f);
  for (int i = 0; i < elemCount; i++)
    elem[i] = {i, 0, (unsigned long long int)i, dis(gen)};

  storeElement *d_elem;
  cudaMalloc((void**)&d_elem, sizeof(storeElement) * elemCount);
  cudaMemcpy(d_elem, elem, sizeof(storeElement) * elemCount, cudaMemcpyHostToDevice);

  auto start = std::chrono::steady_clock::now();

  kurtosisResult* result;
  const size_t s = kurtosis(d_elem, elemCount, repeat, (void**)&result);

  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  std::cout << "Total device compute time: " << time * 1e-9 << " (s)\n";
  
  cudaFree(d_elem);

  std::cout << "Results:" << std::endl;
  std::cout << s << " "
            << result->count << " "
            << result->m2 << " "
            << result->m3 << " "
            << result->m4 << std::endl;

  delete [] elem;
  delete result;
  return 0;
}


