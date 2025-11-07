================================================================================
PROGRAM: projectile-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: Projectile.cu
// RELATIVE PATH: projectile-cuda/Projectile.cu
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright © 2020 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <chrono>
#include <vector>
#include <cuda.h>
#include "Projectile.hpp"

#ifdef DEBUG
static const int num_elements = 100;
#else
static const int num_elements = 10000000;
#endif
const float kPIValue = 3.1415;
const float kGValue = 9.81;
const int BLOCK_SIZE = 256; 

// Function to calculate the range, maximum height and total flight time of a
// projectile

__global__ void CalculateRange(const Projectile *obj, Projectile *pObj) {  
  
  int i = blockDim.x*blockIdx.x + threadIdx.x;
  if (i >= num_elements) return;
  float proj_angle = obj[i].getangle();
  float proj_vel = obj[i].getvelocity();
  float sin_value = sinf(proj_angle * kPIValue / 180.0f);
  float cos_value = cosf(proj_angle * kPIValue / 180.0f);
  float total_time = fabsf((2 * proj_vel * sin_value)) / kGValue;
  float max_range =  fabsf(proj_vel * total_time * cos_value);
  float max_height = (proj_vel * proj_vel * sin_value * sin_value) / 2.0f *
                     kGValue;  // h = v^2 * sin^2theta/2g

  pObj[i].setRangeandTime(max_range, total_time, proj_angle, proj_vel, max_height);
}

// in_vect and out_vect are the vectors with N Projectile numbers and are inputs to the
// parallel function
void GpuParallel(std::vector<Projectile>& in_vect,
                 std::vector<Projectile>& out_vect,
                 const int repeat)
{
  Projectile *bufin_vect, *bufout_vect;

  cudaMalloc((void**)&bufin_vect, sizeof(Projectile) * num_elements);
  cudaMalloc((void**)&bufout_vect, sizeof(Projectile) * num_elements);
  cudaMemcpy(bufin_vect, in_vect.data(), sizeof(Projectile) * num_elements, cudaMemcpyHostToDevice);

  dim3 grids ((num_elements + BLOCK_SIZE - 1) / BLOCK_SIZE);
  dim3 blocks (BLOCK_SIZE);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++)
    CalculateRange <<< grids, blocks >>> (bufin_vect, bufout_vect);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", (time * 1e-9f) / repeat);

  cudaMemcpy(out_vect.data(), bufout_vect, sizeof(Projectile) * num_elements, cudaMemcpyDeviceToHost);
  cudaFree(bufin_vect);
  cudaFree(bufout_vect);
}

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  float init_angle = 0.0f;
  float init_vel = 0.0f;
  vector<Projectile> input_vect1, out_parallel_vect2, out_scalar_vect3;

  // Initialize the Input and Output vectors
  srand(2);
  for (int i = 0; i < num_elements; i++) {
    init_angle = rand() % 90 + 10;
    init_vel = rand() % 400 + 10;
    input_vect1.push_back(Projectile(init_angle, init_vel, 1.0f, 1.0f, 1.0f));
    out_parallel_vect2.push_back(Projectile());
    out_scalar_vect3.push_back(Projectile());
  }

  GpuParallel(input_vect1, out_parallel_vect2, repeat);
      
#ifdef DEBUG
  for (int i = 0; i < num_elements; i++)
  {
    // Displaying the Parallel computation results.
    cout << "Parallel " << out_parallel_vect2[i];
  } 
#endif
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: Projectile.hpp
// RELATIVE PATH: projectile-cuda/Projectile.hpp
////////////////////////////////////////////////////////////////////////////////

//==============================================================
// Copyright  2019 Intel Corporation
//
// SPDX-License-Identifier: MIT
// =============================================================

#include <math.h>
#include <iostream>
#include <vector>

using namespace std;
// Projectile class
class Projectile {
 private:
  float m_angle_;
  float m_velocity_;
  float m_range_;
  float m_totalTime_;
  float m_maxHeight_;

 public:
  Projectile() {
    m_angle_ = 0;
    m_velocity_ = 0;
    m_range_ = 0;
    m_totalTime_ = 0;
    m_maxHeight_ = 0;
  }

  Projectile(float angle, float velocity, float range, float time,
             float maxheight) {
    m_angle_ = angle;
    m_velocity_ = velocity;
    m_range_ = range;
    m_totalTime_ = time;
    m_maxHeight_ = maxheight;
  }

  __host__ __device__
  float getangle() const { return m_angle_; }
  __host__ __device__
  float getvelocity() const { return m_velocity_; }
  // Set the Range and total flight time
  __device__
  void setRangeandTime(float frange, float ttime, float angle_s,
                       float velocity_s, float height_s) {
    m_range_ = frange;
    m_totalTime_ = ttime;
    m_angle_ = angle_s;
    m_velocity_ = velocity_s;
    m_maxHeight_ = height_s;
  }
  __host__ __device__
  float getRange() const { return m_range_; }

  float gettotalTime() const { return m_totalTime_; }

  float getmaxHeight() const { return m_maxHeight_; }
  // Overloaded == operator to compare two projectile objects
  friend bool operator!=(const Projectile& a, const Projectile& b) {
    return (a.m_angle_ != b.m_angle_) || (a.m_velocity_ != b.m_velocity_) ||
           (a.m_range_ != b.m_range_) || (a.m_totalTime_ != b.m_totalTime_) ||
           (a.m_maxHeight_ != b.m_maxHeight_);
  }
  // Ostream operator overloaded to display a projectile object
  friend ostream& operator<<(ostream& out, const Projectile& obj) {
    out << "Angle: " << obj.getangle() << " Velocity: " << obj.getvelocity()
        << " Range: " << obj.getRange() << " Total time: " << obj.gettotalTime()
        << " Maximum Height: " << obj.getmaxHeight() << "\n";
    return out;
  }
};


