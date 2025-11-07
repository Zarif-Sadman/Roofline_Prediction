================================================================================
PROGRAM: log2-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: kernel.h
// RELATIVE PATH: log2-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cuda.h>

typedef union type_caster_union { /* a union between a float and an integer */
  public:
    float f;
    uint32_t i;
} placeholder_name;

__host__ __device__
float binary_log(float input, int precision)
{
  type_caster_union d1;
  d1.f = input;
  uint8_t exponent = ((d1.i & 0x7F800000) >> 23) - 127; // mask off the float's sign bit
  int m = 0;
  int sum_m = 0;
  float result = 0;
  int test = (1 << exponent);
  float y = input / test;
  bool max_condition_met = 0;
  uint64_t one = 1;
  uint64_t denom = 0;
  uint64_t prev_denom = 0;
  while((sum_m < precision + 1 && y != 1) || max_condition_met){
    m = 0;
    while((y < 2.f) && (sum_m + m < precision + 1)){
      y *= y;
      m++;
    }

    sum_m += m;
    prev_denom = denom;
    denom = one << sum_m;

    if(sum_m >= precision){ //break when we deliver as much precision as requested
      break;
    }
    if(prev_denom > denom){
      max_condition_met = 1;
      //std::cout << "Warning : unable to provide precision of 2^-" << precision << 
      //             " requested. Providing maximum precision of 2^-64" << std::endl;
      break;
    }

    result += 1.f / (float)denom;
    y /= 2.f;
  }
  return exponent + result;
}

__global__
void compute_log( float* __restrict__ output,
            const float* __restrict__  input,
            int r, int num_inputs, int precision)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < num_inputs) {
    output[r*num_inputs+i] = binary_log(input[i], precision);
  }
}

void log2_approx (
  std::vector<float> &inputs, 
  std::vector<float> &outputs,
  std::vector<int> &precision,
  const int num_inputs,
  const int precision_count,
  const int repeat)
{
  const int input_size_bytes = num_inputs * sizeof(float);
  const int output_size = num_inputs * precision_count;
  const int output_size_bytes = output_size * sizeof(float);


  float *d_inputs, *d_outputs;
  cudaMalloc((void**)&d_inputs, input_size_bytes);
  cudaMalloc((void**)&d_outputs, output_size_bytes);

  cudaMemcpy(d_inputs, inputs.data(), input_size_bytes, cudaMemcpyHostToDevice); 

  dim3 grid ((num_inputs + 255)/256);
  dim3 block (256);

  for(int i = 0; i < precision_count; ++i) {
    cudaDeviceSynchronize();
    auto start = std::chrono::high_resolution_clock::now(); 

    for (int k = 0; k < repeat; ++k) {
      compute_log<<<grid, block>>>(d_outputs, d_inputs, i, num_inputs, precision[i]);
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::high_resolution_clock::now(); 
    auto etime = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    std::cout << "\nIterative approximation with " << precision[i] <<" bits of precision\n";
    std::cout << "Average kernel execution time " << etime * 1e-3 / repeat << " (us)\n";
  }

  cudaMemcpy(outputs.data(), d_outputs, output_size_bytes, cudaMemcpyDeviceToHost); 

  cudaFree(d_inputs); 
  cudaFree(d_outputs);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: main.cu
// RELATIVE PATH: log2-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <fstream>
#include <iomanip>
#include <vector>
#include <cmath>
#include "kernel.h"

int main(int argc, char* argv[]) {

  if (argc != 2) {
    std::cout << "Usage: ./main <config filename>\n";
    return 1;
  }

  std::ifstream message_file (argv[1]);

  std::string placeholder;
  message_file >> placeholder;
  long ceilingVal;
  message_file >> ceilingVal;

  message_file >> placeholder;
  int repeat;
  message_file >> repeat;

  message_file >> placeholder;
  int precision_count;
  message_file >> precision_count;

  std::vector<int> precision(precision_count, 0);
  message_file >> placeholder;

  for (int i = 0; i < precision_count; ++i) {
    message_file >> precision[i];
  }

  std::vector<float> inputs;

  long i = 1;
  int increment = 1;

  while (i <= ceilingVal) {
    inputs.push_back((float) i);
    i += increment;
  }

  size_t inputs_size = inputs.size();

  std::cout << "Number of precision counts : " 
            << precision_count << std::endl
            << " Number of inputs to evaluate for each precision: "
            << inputs_size << std::endl
            << " Number of runs for each precision : " << repeat << std::endl;

  std::vector<float> empty_vector(inputs_size, 0);

#ifdef HOST
  // compute on the host
  std::vector<std::vector<float>> output_vals(precision_count, empty_vector);

  for(int i = 0; i < precision_count; ++i) {
    for(int k = 0; k < repeat; ++k) {
      for(size_t j = 0; j < inputs_size; ++j) {
        output_vals[i][j] = binary_log(inputs[j], precision[i]);
      }
    }
  }
#endif

  // store device results
  std::vector<float> d_output_vals(inputs_size * precision_count);

  // compute on the device
  log2_approx(inputs, d_output_vals, precision, 
              inputs.size(), precision_count, repeat);

  //generate references for MSE
  std::vector<float> ref_vals(inputs_size, 0);
  for (size_t i = 0; i < inputs_size; ++i)
    ref_vals[i] = log2f (inputs[i]);

  // compare references with host and device results
#ifdef HOST
  std::cout << "-------------- SUMMARY (Host results):" << " --------------" << std::endl<<std::endl;
  for (int i = 0; i < precision_count; ++i){
    std::cout << "----- Iterative approximation with " << precision[i] <<" bits of precision -----" << std::endl;
    float s = 0;
    for (size_t j = 0; j < inputs_size; ++j){
      s += (output_vals[i][j] - ref_vals[j]) * (output_vals[i][j] - ref_vals[j]);
    }
    s /= inputs.size();
    std::cout << "RMSE : " << sqrtf(s) << std::endl;
  }
#endif

  std::cout << "-------------- SUMMARY (Device results):" << " --------------" << std::endl<<std::endl;
  for (int i = 0; i < precision_count; ++i){
    std::cout << "----- Iterative approximation with " << precision[i] <<" bits of precision -----" << std::endl;
    float s = 0;
    for (size_t j = 0; j < inputs_size; ++j){
      s += (d_output_vals[i*inputs_size+j] - ref_vals[j]) * (d_output_vals[i*inputs_size+j] - ref_vals[j]);
    }
    s /= inputs.size();
    std::cout << "RMSE : " << sqrtf(s) << std::endl;
  }

  return 0;
}


