================================================================================
PROGRAM: cobahh-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: main.cu
// RELATIVE PATH: cobahh-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <math.h>

#include "neuron_update.h"
#include "neuron_update_host.h"


int main(int argc, char* argv[])
{
  if (argc != 3) {
    printf("Usage: %s <neurons> <repeat>\n", argv[0]);
    return 1;
  }

  int N = atoi(argv[1]);
  int iteration = atoi(argv[2]);
  srand(2);

  float *h_ge, *h_gi, *h_h, *h_m, *h_n, *h_v, *h_lastspike, *h_dt, *h_t;
  h_ge = h_gi = h_h = h_m = h_n = h_v = h_lastspike = h_dt = h_t = NULL;
  char *h_not_refract = NULL;

  posix_memalign((void**)&h_ge, 1024, N * sizeof(float));
  posix_memalign((void**)&h_gi, 1024, N * sizeof(float));
  posix_memalign((void**)&h_h, 1024,  N * sizeof(float));
  posix_memalign((void**)&h_m, 1024,  N * sizeof(float));
  posix_memalign((void**)&h_n, 1024,  N * sizeof(float));
  posix_memalign((void**)&h_v, 1024,  N * sizeof(float));
  posix_memalign((void**)&h_lastspike, 1024,  N * sizeof(float));
  posix_memalign((void**)&h_dt, 1024,  1 * sizeof(float));
  posix_memalign((void**)&h_t, 1024,  1 * sizeof(float));
  posix_memalign((void**)&h_not_refract, 1024,  N * sizeof(char));

  float *ge, *gi, *h, *m, *n, *v, *lastspike, *dt, *t;
  ge = gi = h = m = n = v = lastspike = dt = t = NULL;
  char *not_refract = NULL;

  posix_memalign((void**)&ge, 1024, N * sizeof(float));
  posix_memalign((void**)&gi, 1024, N * sizeof(float));
  posix_memalign((void**)&h, 1024,  N * sizeof(float));
  posix_memalign((void**)&m, 1024,  N * sizeof(float));
  posix_memalign((void**)&n, 1024,  N * sizeof(float));
  posix_memalign((void**)&v, 1024,  N * sizeof(float));
  posix_memalign((void**)&lastspike, 1024,  N * sizeof(float));
  posix_memalign((void**)&dt, 1024,  1 * sizeof(float));
  posix_memalign((void**)&t, 1024,  1 * sizeof(float));
  posix_memalign((void**)&not_refract, 1024,  N * sizeof(char));

  printf("initializing ... ");
  for (int i = 1; i < N; i++) {
    h_ge[i] = ge[i] = 0.15f + ((rand()%2 == 0) ? 0.1 : -0.1);
    h_gi[i] = gi[i] = 0.25f + ((rand()%2 == 0) ? 0.2 : -0.2);
    h_h[i]  =  h[i] = 0.35f + ((rand()%2 == 0) ? 0.3 : -0.3);
    h_m[i]  =  m[i] = 0.45f + ((rand()%2 == 0) ? 0.4 : -0.4);
    h_n[i]  =  n[i] = 0.55f + ((rand()%2 == 0) ? 0.5 : -0.5);
    h_v[i]  =  v[i] = 0.65f + ((rand()%2 == 0) ? 0.6 : -0.6);
    h_lastspike[i] = lastspike[i] = 1.0f / (rand() % 1000 + 1);
  }

  for (int i = 0; i < 1; i++) { 
    h_dt[i] = dt[i] = 0.0001;
    h_t[i] = t[i] = 0.01;
  }
  printf("done.\n");

  // run the kernel with 'N' neurons and 'iteration' counts on host and device

  neurongroup_stateupdater_host (h_ge, h_gi, h_h, h_m, h_n, h_v, h_lastspike, 
                                 h_dt, h_t, h_not_refract, N, iteration);

  neurongroup_stateupdater (ge, gi, h, m, n, v, lastspike, dt, 
                            t, not_refract, N, iteration);

  double rsme = 0.0;
  for (int i = 0; i < N; i++) {
    rsme += (ge[i]-h_ge[i])*(ge[i]-h_ge[i]); 
    rsme += (gi[i]-h_gi[i])*(gi[i]-h_gi[i]); 
    rsme += (h[i]-h_h[i])*(h[i]-h_h[i]); 
    rsme += (m[i]-h_m[i])*(m[i]-h_m[i]); 
    rsme += (n[i]-h_n[i])*(n[i]-h_n[i]); 
    rsme += (v[i]-h_v[i])*(v[i]-h_v[i]); 
    rsme += (not_refract[i]-h_not_refract[i])*(not_refract[i]-h_not_refract[i]); 
  }
  printf("RSME = %lf\n", sqrt(rsme/N));

  free(ge);
  free(h_ge);
  free(gi);
  free(h_gi);
  free(h);
  free(h_h);
  free(m);
  free(h_m);
  free(n);
  free(h_n);
  free(v);
  free(h_v);
  free(lastspike);
  free(h_lastspike);
  free(dt);
  free(h_dt);
  free(t);
  free(h_t);
  free(not_refract);
  free(h_not_refract);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: neuron_update.h
// RELATIVE PATH: cobahh-cuda/neuron_update.h
////////////////////////////////////////////////////////////////////////////////

#include <chrono>
#include <cuda.h>

__device__  __host__
inline int _timestep(float t, float dt)
{
  return (int)((t + 1e-3f*dt)/dt); 
}

__global__ void cobahh (
    float* __restrict__ d_h, 
    float* __restrict__ d_m,
    float* __restrict__ d_n,
    float* __restrict__ d_ge,
    float* __restrict__ d_v,
    float* __restrict__ d_gi,
    const float* __restrict__ d_lastspike, 
    char* __restrict__ d_not_refractory, 
    const int _N ,
    const float dt,
    const float t,
    const int    _lio_1,
    const float  _lio_2,
    const float  _lio_3,
    const float  _lio_4,
    const float  _lio_5,
    const float  _lio_6,
    const float  _lio_7,
    const float  _lio_8,
    const float  _lio_9,
    const float _lio_10,
    const float _lio_11,
    const float _lio_12,
    const float _lio_13,
    const float _lio_14,
    const float _lio_15,
    const float _lio_16,
    const float _lio_17,
    const float _lio_18,
    const float _lio_19,
    const float _lio_20,
    const float _lio_21,
    const float _lio_22,
    const float _lio_23,
    const float _lio_24,
    const float _lio_25,
    const float _lio_26,
    const float _lio_27,
    const float _lio_28,
    const float _lio_29,
    const float _lio_30,
    const float _lio_31,
    const float _lio_32,
    const float _lio_33
    )

{
  int _idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (_idx >= _N) return;
  float h = d_h[_idx];
  float m = d_m[_idx];
  float n = d_n[_idx];
  float ge = d_ge[_idx];
  float v = d_v[_idx];
  const float lastspike = d_lastspike[_idx];
  float gi = d_gi[_idx];
  char not_refractory;
  not_refractory = _timestep(t - lastspike, dt) >= _lio_1;
  const float _BA_h = (_lio_2 * expf(_lio_3 * v))/(((-4.0f)/(0.001f + (_lio_4 * expf(_lio_5 * v)))) - (_lio_2 * expf(_lio_3 * v)));
  const float _h = (- _BA_h) + ((_BA_h + h) * expf(dt * (((-4.0f)/(0.001f + (_lio_4 * expf(_lio_5 * v)))) - (_lio_2 * expf(_lio_3 * v)))));
  const float _BA_m = (((_lio_6/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))))/(((((_lio_11/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + ((0.28f * v)/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))));
  const float _m = (- _BA_m) + ((_BA_m + m) * expf(dt * (((((_lio_11/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + ((0.28f * v)/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))))));
  const float _BA_n = (((_lio_17/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))))/(((_lio_20/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_21 * expf(_lio_22 * v))));
  const float _n = (- _BA_n) + ((_BA_n + n) * expf(dt * (((_lio_20/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_21 * expf(_lio_22 * v))))));
  const float _ge = _lio_23 * ge;
  const float _BA_v = (_lio_24 + ((((_lio_25 * (n*n*n*n)) + (_lio_26 * (h * (m*m*m)))) + (_lio_27 * ge)) + (_lio_28 * gi)))/((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)));
  const float _v = (- _BA_v) + ((_BA_v + v) * expf(dt * ((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)))));
  const float _gi = _lio_33 * gi;

  d_h[_idx] = _h;
  d_m[_idx] = _m;
  d_n[_idx] = _n;
  d_ge[_idx] = _ge;
  d_v[_idx] = _v;
  d_gi[_idx] = _gi;
  d_not_refractory[_idx] = not_refractory;
}

void neurongroup_stateupdater (
    float* __restrict__  _ptr_array_neurongroup_ge,
    float* __restrict__  _ptr_array_neurongroup_gi,
    float* __restrict__  _ptr_array_neurongroup_h,
    float* __restrict__  _ptr_array_neurongroup_m,
    float* __restrict__  _ptr_array_neurongroup_n,
    float* __restrict__  _ptr_array_neurongroup_v,
    float* __restrict__   _ptr_array_neurongroup_lastspike,
    float* __restrict__  _ptr_array_defaultclock_dt,
    float*__restrict__  _ptr_array_defaultclock_t,
    char* __restrict__  _ptr_array_neurongroup_not_refractory,
    const int _N,
    const int iteration ) 
{
  const float dt = _ptr_array_defaultclock_dt[0];
  const float t = _ptr_array_defaultclock_t[0];
  const int    _lio_1 = _timestep(0.003, dt);
  const float  _lio_2 = 9.939082f; //1.0f*(0.3291372 * exp(1.0f*(0.055555556 * (-0.063f))/0.001f))/0.001f;
  const float  _lio_3 = -55.555556f; //1.0f*(-0.055555556)/0.001f;
  const float  _lio_4 = 0.00001f; //2980.958 * (0.001f * exp(1.0f*(0.2 * (-0.063f))/0.001f));
  const float  _lio_5 = -200.0f; //1.0f*(-0.2)/0.001f;
  const float  _lio_6 = -0.02016f; //0.32 * (-0.063f);
  const float  _lio_7 = -0.000001f; //- 0.001f * 0.001f;
  const float  _lio_8 = 0; //25.79034 * ((0.001f * 0.001f) * exp(1.0f*(0.25 * (-0.063f))/0.001f));
  const float  _lio_9 = -250.0f; //1.0f*(-0.25)/0.001f;
  const float _lio_10 = 0.00416f; //4.16 * 0.001f;
  const float _lio_11 = 0.02016f; //(-0.32) * (-0.063f);
  const float _lio_12 = -0.01764f; //0.28 * (-0.063f);
  const float _lio_13 = -0.000001f; //(-1.0) * (0.001f * 0.001f);
  const float _lio_14 = 0.000099f; //0.00033546262 * ((0.001f * 0.001f) * exp(1.0f*((-0.2) * (-0.063f))/0.001f));
  const float _lio_15 = 200.0f; //1.0f*0.2/0.001f;
  const float _lio_16 = 0.0112f; //11.2 * 0.001f;
  const float _lio_17 = -0.002016f; //0.032 * (-0.063f);
  const float _lio_18 = 0; //20.085537 * ((0.001f * 0.001f) * exp(1.0f*(0.2 * (-0.063f))/0.001f));
  const float _lio_19 = 0.00048f; //0.48 * 0.001f;
  const float _lio_20 = 0.002016f; //(-0.032) * (-0.063f);
  const float _lio_21 = 132.901474f; //1.0f*(0.6420127 * exp(1.0f*(0.025 * (-0.063f))/0.001f))/0.001f;
  const float _lio_22 = -25.0f ;//1.0f*(-0.025)/0.001f;
  const float _lio_23 = expf(-2000.0f*dt);
  const float _lio_24 = -3.0f; //1.0f*((-0.06f) * 1e-08f)/2e-10f;
  const float _lio_25 = -2700.0f; //1.0f*((-0.09f) * 6e-06f)/2e-10f;
  const float _lio_26 = 5000.0f; //1.0f*(0.05f * 2e-05f)/2e-10f;
  const float _lio_27 = 0; // 1.0f*0.0f/2e-10f;
  const float _lio_28 = -400000000.0f; //1.0f*(-0.08f)/2e-10f;
  const float _lio_29 = -50.0f; //0.0 - (1.0f*1e-08f/2e-10f);
  const float _lio_30 = -30000.0f; //1.0f*(- 6e-06f)/2e-10f;
  const float _lio_31 = 100000.0f; //1.0f*2e-05f/2e-10f;
  const float _lio_32 = 5000000000.0f; //1.0f*1.0/2e-10f;
  const float _lio_33 = expf(-100.0f*dt);

  float* d_h;
  cudaMalloc((void**)&d_h, _N*sizeof(float)); 
  cudaMemcpyAsync(d_h, _ptr_array_neurongroup_h, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_m;
  cudaMalloc((void**)&d_m, _N*sizeof(float)); 
  cudaMemcpyAsync(d_m, _ptr_array_neurongroup_m, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_n;
  cudaMalloc((void**)&d_n, _N*sizeof(float)); 
  cudaMemcpyAsync(d_n, _ptr_array_neurongroup_n, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_ge;
  cudaMalloc((void**)&d_ge, _N*sizeof(float)); 
  cudaMemcpyAsync(d_ge, _ptr_array_neurongroup_ge, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_v;
  cudaMalloc((void**)&d_v, _N*sizeof(float)); 
  cudaMemcpyAsync(d_v, _ptr_array_neurongroup_v, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_gi;
  cudaMalloc((void**)&d_gi, _N*sizeof(float)); 
  cudaMemcpyAsync(d_gi, _ptr_array_neurongroup_gi, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  float* d_lastspike;
  cudaMalloc((void**)&d_lastspike, _N*sizeof(float)); 
  cudaMemcpyAsync(d_lastspike, _ptr_array_neurongroup_lastspike, _N*sizeof(float), cudaMemcpyHostToDevice, 0);

  char* d_not_refractory;
  cudaMalloc((void**)&d_not_refractory, _N*sizeof(char)); 

  dim3 grids ((_N+255)/256);
  dim3 threads (256);

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();
    
  for (int n = 0; n < iteration; n++) {

    cobahh<<<grids, threads>>>(d_h, d_m, d_n, d_ge,
        d_v, d_gi, d_lastspike, d_not_refractory, _N, 
        dt,
        t,
        _lio_1,
        _lio_2,
        _lio_3,
        _lio_4,
        _lio_5,
        _lio_6,
        _lio_7,
        _lio_8,
        _lio_9,
        _lio_10,
        _lio_11,
        _lio_12,
        _lio_13,
        _lio_14,
        _lio_15,
        _lio_16,
        _lio_17,
        _lio_18,
        _lio_19,
        _lio_20,
        _lio_21,
        _lio_22,
        _lio_23,
        _lio_24,
        _lio_25,
        _lio_26,
        _lio_27,
        _lio_28,
        _lio_29,
        _lio_30,
        _lio_31,
        _lio_32,
        _lio_33);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time %f (us)\n", (time * 1e-3f) / iteration);

  cudaMemcpyAsync(_ptr_array_neurongroup_ge, d_ge, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_gi, d_gi, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_m, d_m, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_n, d_n, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_v, d_v, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_h, d_h, _N*sizeof(float), cudaMemcpyDeviceToHost, 0);
  cudaMemcpyAsync(_ptr_array_neurongroup_not_refractory, d_not_refractory, _N*sizeof(char), cudaMemcpyDeviceToHost, 0);
  cudaDeviceSynchronize();

  cudaFree(d_h);
  cudaFree(d_m);
  cudaFree(d_n);
  cudaFree(d_ge);
  cudaFree(d_gi);
  cudaFree(d_v);
  cudaFree(d_lastspike);
  cudaFree(d_not_refractory);
}





////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: neuron_update_host.h
// RELATIVE PATH: cobahh-cuda/neuron_update_host.h
////////////////////////////////////////////////////////////////////////////////

inline int reference_timestep(float t, float dt)
{
  return (int)((t + 1e-3f*dt)/dt); 
}

void reference_cobahh (
    float* d_h, float* d_m, float* d_n, float* d_ge,
    float* d_v, float* d_gi, const float* d_lastspike, 
    char* d_not_refractory, const int _N ,
    const float dt,
    const float t,
    const int    _lio_1,
    const float  _lio_2,
    const float  _lio_3,
    const float  _lio_4,
    const float  _lio_5,
    const float  _lio_6,
    const float  _lio_7,
    const float  _lio_8,
    const float  _lio_9,
    const float _lio_10,
    const float _lio_11,
    const float _lio_12,
    const float _lio_13,
    const float _lio_14,
    const float _lio_15,
    const float _lio_16,
    const float _lio_17,
    const float _lio_18,
    const float _lio_19,
    const float _lio_20,
    const float _lio_21,
    const float _lio_22,
    const float _lio_23,
    const float _lio_24,
    const float _lio_25,
    const float _lio_26,
    const float _lio_27,
    const float _lio_28,
    const float _lio_29,
    const float _lio_30,
    const float _lio_31,
    const float _lio_32,
    const float _lio_33)
{
  for (int _idx = 0; _idx < _N; _idx++) {
    float h = d_h[_idx];
    float m = d_m[_idx];
    float n = d_n[_idx];
    float ge = d_ge[_idx];
    float v = d_v[_idx];
    const float lastspike = d_lastspike[_idx];
    float gi = d_gi[_idx];
    char not_refractory;
    not_refractory = reference_timestep(t - lastspike, dt) >= _lio_1;
    const float _BA_h = (_lio_2 * expf(_lio_3 * v))/(((-4.0f)/(0.001f + (_lio_4 * expf(_lio_5 * v)))) - (_lio_2 * expf(_lio_3 * v)));
    const float _h = (- _BA_h) + ((_BA_h + h) * expf(dt * (((-4.0f)/(0.001f + (_lio_4 * expf(_lio_5 * v)))) - (_lio_2 * expf(_lio_3 * v)))));
    const float _BA_m = (((_lio_6/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))))/(((((_lio_11/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + ((0.28f * v)/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))));
    const float _m = (- _BA_m) + ((_BA_m + m) * expf(dt * (((((_lio_11/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + (_lio_12/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + (_lio_16/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))) + ((0.32f * v)/(_lio_7 + (_lio_8 * expf(_lio_9 * v))))) - ((_lio_10/(_lio_7 + (_lio_8 * expf(_lio_9 * v)))) + ((0.28f * v)/(_lio_13 + (_lio_14 * expf(_lio_15 * v))))))));
    const float _BA_n = (((_lio_17/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))))/(((_lio_20/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_21 * expf(_lio_22 * v))));
    const float _n = (- _BA_n) + ((_BA_n + n) * expf(dt * (((_lio_20/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + ((0.032f * v)/(_lio_7 + (_lio_18 * expf(_lio_5 * v))))) - ((_lio_19/(_lio_7 + (_lio_18 * expf(_lio_5 * v)))) + (_lio_21 * expf(_lio_22 * v))))));
    const float _ge = _lio_23 * ge;
    const float _BA_v = (_lio_24 + ((((_lio_25 * (n*n*n*n)) + (_lio_26 * (h * (m*m*m)))) + (_lio_27 * ge)) + (_lio_28 * gi)))/((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)));
    const float _v = (- _BA_v) + ((_BA_v + v) * expf(dt * ((_lio_29 + (_lio_30 * (n*n*n*n))) - (((_lio_31 * (h * (m*m*m))) + (_lio_32 * ge)) + (_lio_32 * gi)))));
    const float _gi = _lio_33 * gi;

    d_h[_idx] = _h;
    d_m[_idx] = _m;
    d_n[_idx] = _n;
    d_ge[_idx] = _ge;
    d_v[_idx] = _v;
    d_gi[_idx] = _gi;
    d_not_refractory[_idx] = not_refractory;
  }
}

void neurongroup_stateupdater_host (
    float* h_ge,
    float* h_gi,
    float* h_h,
    float* h_m,
    float* h_n,
    float* h_v,
    float* h_lastspike,
    float* h_dt,
    float* h_t,
     char* h_not_refractory,
    const int _N,
    const int iteration ) 
{
  const float dt = h_dt[0];
  const float t = h_t[0];
  const int    _lio_1 = reference_timestep(0.003, dt);
  const float  _lio_2 = 9.939082f; //1.0f*(0.3291372 * exp(1.0f*(0.055555556 * (-0.063f))/0.001f))/0.001f;
  const float  _lio_3 = -55.555556f; //1.0f*(-0.055555556)/0.001f;
  const float  _lio_4 = 0.00001f; //2980.958 * (0.001f * exp(1.0f*(0.2 * (-0.063f))/0.001f));
  const float  _lio_5 = -200.0f; //1.0f*(-0.2)/0.001f;
  const float  _lio_6 = -0.02016f; //0.32 * (-0.063f);
  const float  _lio_7 = -0.000001f; //- 0.001f * 0.001f;
  const float  _lio_8 = 0; //25.79034 * ((0.001f * 0.001f) * exp(1.0f*(0.25 * (-0.063f))/0.001f));
  const float  _lio_9 = -250.0f; //1.0f*(-0.25)/0.001f;
  const float _lio_10 = 0.00416f; //4.16 * 0.001f;
  const float _lio_11 = 0.02016f; //(-0.32) * (-0.063f);
  const float _lio_12 = -0.01764f; //0.28 * (-0.063f);
  const float _lio_13 = -0.000001f; //(-1.0) * (0.001f * 0.001f);
  const float _lio_14 = 0.000099f; //0.00033546262 * ((0.001f * 0.001f) * exp(1.0f*((-0.2) * (-0.063f))/0.001f));
  const float _lio_15 = 200.0f; //1.0f*0.2/0.001f;
  const float _lio_16 = 0.0112f; //11.2 * 0.001f;
  const float _lio_17 = -0.002016f; //0.032 * (-0.063f);
  const float _lio_18 = 0; //20.085537 * ((0.001f * 0.001f) * exp(1.0f*(0.2 * (-0.063f))/0.001f));
  const float _lio_19 = 0.00048f; //0.48 * 0.001f;
  const float _lio_20 = 0.002016f; //(-0.032) * (-0.063f);
  const float _lio_21 = 132.901474f; //1.0f*(0.6420127 * exp(1.0f*(0.025 * (-0.063f))/0.001f))/0.001f;
  const float _lio_22 = -25.0f ;//1.0f*(-0.025)/0.001f;
  const float _lio_23 = expf(-2000.0f*dt);
  const float _lio_24 = -3.0f; //1.0f*((-0.06f) * 1e-08f)/2e-10f;
  const float _lio_25 = -2700.0f; //1.0f*((-0.09f) * 6e-06f)/2e-10f;
  const float _lio_26 = 5000.0f; //1.0f*(0.05f * 2e-05f)/2e-10f;
  const float _lio_27 = 0; // 1.0f*0.0f/2e-10f;
  const float _lio_28 = -400000000.0f; //1.0f*(-0.08f)/2e-10f;
  const float _lio_29 = -50.0f; //0.0 - (1.0f*1e-08f/2e-10f);
  const float _lio_30 = -30000.0f; //1.0f*(- 6e-06f)/2e-10f;
  const float _lio_31 = 100000.0f; //1.0f*2e-05f/2e-10f;
  const float _lio_32 = 5000000000.0f; //1.0f*1.0/2e-10f;
  const float _lio_33 = expf(-100.0f*dt);

  for (int n = 0; n < iteration; n++) {
    reference_cobahh(h_h, h_m, h_n, h_ge, h_v, h_gi, h_lastspike, h_not_refractory, _N, 
        dt,
        t,
        _lio_1,
        _lio_2,
        _lio_3,
        _lio_4,
        _lio_5,
        _lio_6,
        _lio_7,
        _lio_8,
        _lio_9,
        _lio_10,
        _lio_11,
        _lio_12,
        _lio_13,
        _lio_14,
        _lio_15,
        _lio_16,
        _lio_17,
        _lio_18,
        _lio_19,
        _lio_20,
        _lio_21,
        _lio_22,
        _lio_23,
        _lio_24,
        _lio_25,
        _lio_26,
        _lio_27,
        _lio_28,
        _lio_29,
        _lio_30,
        _lio_31,
        _lio_32,
        _lio_33);
  }
}


