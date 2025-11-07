================================================================================
PROGRAM: lsqt-cuda
SOURCE FILES: 18
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/18: anderson.cu
// RELATIVE PATH: lsqt-cuda/anderson.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "anderson.h"

void Anderson::add_disorder(int N, std::mt19937& generator, real* potential)
{
  real W2 = disorder_strength * 0.5;
  std::uniform_real_distribution<real> on_site_potential(-W2, W2);
  for (int n = 0; n < N; ++n) {
    potential[n] = on_site_potential(generator);
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/18: anderson.h
// RELATIVE PATH: lsqt-cuda/anderson.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"
#include <random>

class Anderson
{
public:
  void add_disorder(int N, std::mt19937& generator, real* potential);
  bool has_disorder = false;
  real disorder_strength;
};



////////////////////////////////////////////////////////////////////////////////
// FILE 3/18: charge.cu
// RELATIVE PATH: lsqt-cuda/charge.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "charge.h"
#include <fstream>
#include <iostream>
#include <limits.h>

void Charge::add_impurities(
  std::mt19937& generator,
  int number_of_atoms,
  real box_length[3],
  int pbc[3],
  std::vector<real>& x,
  std::vector<real>& y,
  std::vector<real>& z,
  real* potential)
{
  rc = 5.0 * xi; // exp(-25/2) is of the order of 1.0e-6
  rc2 = rc * rc;
  impurity_indices.resize(Ni);
  impurity_strength.resize(Ni);
  find_impurity_indices(generator, number_of_atoms);
  find_impurity_strength(generator);
  find_cell_numbers(pbc, box_length);
  find_cell_contents(number_of_atoms, pbc, box_length, x, y, z);
  find_potentials(number_of_atoms, box_length, pbc, x, y, z, potential);
}

void Charge::find_impurity_indices(std::mt19937& generator, int max_value)
{
  int* permuted_numbers = new int[max_value];
  for (int i = 0; i < max_value; ++i) {
    permuted_numbers[i] = i;
  }
  std::uniform_int_distribution<int> rand_int(0, INT_MAX);
  for (int i = 0; i < max_value; ++i) {
    int j = rand_int(generator) % (max_value - i) + i;
    int temp = permuted_numbers[i];
    permuted_numbers[i] = permuted_numbers[j];
    permuted_numbers[j] = temp;
  }
  for (int i = 0; i < Ni; ++i) {
    impurity_indices[i] = permuted_numbers[i];
  }
  delete[] permuted_numbers;
}

void Charge::find_impurity_strength(std::mt19937& generator)
{
  real W2 = W * 0.5;
  std::uniform_real_distribution<real> strength(-W2, W2);
  for (int i = 0; i < Ni; ++i) {
    impurity_strength[i] = strength(generator);
  }
}

void Charge::find_cell_numbers(int pbc[3], real box_length[3])
{
  if (pbc[0])
    Nx = floor(box_length[0] / rc);
  else
    Nx = 1;
  if (pbc[1])
    Ny = floor(box_length[1] / rc);
  else
    Ny = 1;
  if (pbc[2])
    Nz = floor(box_length[2] / rc);
  else
    Nz = 1;
  Nxyz = Nx * Ny * Nz;
}

void Charge::find_cell_contents(
  int N,
  int pbc[3],
  real box_length[3],
  std::vector<real>& x,
  std::vector<real>& y,
  std::vector<real>& z)
{
  cell_count.assign(Nxyz, 0);
  cell_count_sum.assign(Nxyz, 0);
  for (int i = 0; i < N; ++i) {
    int nxyz = find_cell_id(x[i], y[i], z[i], rc);
    ++cell_count[nxyz];
  }
  for (int i = 1; i < Nxyz; ++i) {
    cell_count_sum[i] = cell_count[i - 1] + cell_count_sum[i - 1];
  }
  cell_count.assign(Nxyz, 0);
  cell_contents.assign(N, 0);
  for (int i = 0; i < N; ++i) {
    int nxyz = find_cell_id(x[i], y[i], z[i], rc);
    cell_contents[cell_count_sum[nxyz] + cell_count[nxyz]] = i;
    ++cell_count[nxyz];
  }
}

static real find_d12_square(int pbc[3], real box_length[3], real box_length_half[3], real r12[3])
{
  real d12_square = 0.0;
  for (int d = 0; d < 3; ++d) {
    r12[d] = fabs(r12[d]);
    if (pbc[d] == 1 && r12[d] > box_length_half[d]) {
      r12[d] = box_length[d] - r12[d];
    }
    d12_square += r12[d] * r12[d];
  }
  return d12_square;
}

void Charge::find_potentials(
  int number_of_atoms,
  real box_length[3],
  int pbc[3],
  std::vector<real>& x,
  std::vector<real>& y,
  std::vector<real>& z,
  real* potential)
{
  real xi_factor = -0.5 / (xi * xi);
  real box_length_half[3];
  for (int d = 0; d < 3; ++d)
    box_length_half[d] = box_length[d] * 0.5;
  for (int n = 0; n < number_of_atoms; ++n)
    potential[n] = 0.0;
  for (int ni = 0; ni < Ni; ++ni) {
    int n1 = impurity_indices[ni];
    real x1 = x[n1];
    real y1 = y[n1];
    real z1 = z[n1];
    int nx, ny, nz, nxyz;
    find_cell_id(x1, y1, z1, rc, nx, ny, nz, nxyz);
    int klim = pbc[2] ? 1 : 0;
    int jlim = pbc[1] ? 1 : 0;
    int ilim = pbc[0] ? 1 : 0;
    for (int k = -klim; k < klim + 1; ++k)
      for (int j = -jlim; j < jlim + 1; ++j)
        for (int i = -ilim; i < ilim + 1; ++i) {
          int neighbor = find_neighbor_cell(nx, ny, nz, nxyz, i, j, k);
          for (int m = 0; m < cell_count[neighbor]; ++m) {
            int n2 = cell_contents[cell_count_sum[neighbor] + m];
            real r12[3];
            r12[0] = x[n2] - x1;
            r12[1] = y[n2] - y1;
            r12[2] = z[n2] - z1;
            real d12_square = find_d12_square(pbc, box_length, box_length_half, r12);
            if (d12_square > rc2)
              continue;
            potential[n2] += impurity_strength[ni] * exp(d12_square * xi_factor);
          }
        }
  }
}

int Charge::find_cell_id(real x, real y, real z, real rc)
{
  int nx = floor(x / rc);
  int ny = floor(y / rc);
  int nz = floor(z / rc);
  while (nx < 0)
    nx += Nx;
  while (nx >= Nx)
    nx -= Nx;
  while (ny < 0)
    ny += Ny;
  while (ny >= Ny)
    ny -= Ny;
  while (nz < 0)
    nz += Nz;
  while (nz >= Nz)
    nz -= Nz;
  int nxyz = nx + Nx * ny + Nx * Ny * nz;
  return nxyz;
}

void Charge::find_cell_id(real x, real y, real z, real rc, int& nx, int& ny, int& nz, int& nxyz)
{
  nx = floor(x / rc);
  ny = floor(y / rc);
  nz = floor(z / rc);
  while (nx < 0)
    nx += Nx;
  while (nx >= Nx)
    nx -= Nx;
  while (ny < 0)
    ny += Ny;
  while (ny >= Ny)
    ny -= Ny;
  while (nz < 0)
    nz += Nz;
  while (nz >= Nz)
    nz -= Nz;
  nxyz = nx + Nx * ny + Nx * Ny * nz;
}

int Charge::find_neighbor_cell(int nx, int ny, int nz, int nxyz, int i, int j, int k)
{
  int neighbor = nxyz + k * Nx * Ny + j * Nx + i;
  if (nx + i < 0)
    neighbor += Nx;
  if (nx + i >= Nx)
    neighbor -= Nx;
  if (ny + j < 0)
    neighbor += Ny * Nx;
  if (ny + j >= Ny)
    neighbor -= Ny * Nx;
  if (nz + k < 0)
    neighbor += Nxyz;
  if (nz + k >= Nz)
    neighbor -= Nxyz;
  return neighbor;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/18: charge.h
// RELATIVE PATH: lsqt-cuda/charge.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"
#include <random>

class Charge
{
public:
  void add_impurities(
    std::mt19937&,
    int,
    real*,
    int*,
    std::vector<real>&,
    std::vector<real>&,
    std::vector<real>&,
    real*);
  bool has = false;
  int Ni;  // number of impurities
  real W;  // impurity strength
  real xi; // impurity range
private:
  int Nx, Ny, Nz, Nxyz; // number of cells
  real rc;              // cutoff distance for impurity potential
  real rc2;             // cutoff square
  std::vector<int> cell_count;
  std::vector<int> cell_count_sum;
  std::vector<int> cell_contents;
  std::vector<int> impurity_indices;
  std::vector<real> impurity_strength;
  void find_impurity_indices(std::mt19937&, int);
  void find_impurity_strength(std::mt19937&);
  void find_potentials(
    int, real*, int*, std::vector<real>&, std::vector<real>&, std::vector<real>&, real*);
  int find_cell_id(real, real, real, real);
  void find_cell_id(real, real, real, real, int&, int&, int&, int&);
  void find_cell_numbers(int*, real*);
  void
  find_cell_contents(int, int*, real*, std::vector<real>&, std::vector<real>&, std::vector<real>&);
  int find_neighbor_cell(int, int, int, int, int, int, int);
};



////////////////////////////////////////////////////////////////////////////////
// FILE 5/18: common.h
// RELATIVE PATH: lsqt-cuda/common.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once

#ifdef USE_SP
typedef float real; // single precision
#else
typedef double real; // double precision
#endif

#ifndef CPU_ONLY
#include <stdio.h>
#include <cuda.h>

#define CHECK(call)                                                                                \
  do {                                                                                             \
    const cudaError_t error_code = call;                                                           \
    if (error_code != cudaSuccess) {                                                               \
      printf("CUDA Error:\n");                                                                     \
      printf("    File:       %s\n", __FILE__);                                                    \
      printf("    Line:       %d\n", __LINE__);                                                    \
      printf("    Error code: %d\n", error_code);                                                  \
      printf("    Error text: %s\n", cudaGetErrorString(error_code));                              \
      exit(1);                                                                                     \
    }                                                                                              \
  } while (0)

#endif // #ifndef CPU_ONLY



////////////////////////////////////////////////////////////////////////////////
// FILE 6/18: hamiltonian.cu
// RELATIVE PATH: lsqt-cuda/hamiltonian.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "hamiltonian.h"
#include "model.h"
#include "vector.h"
#include <string.h>    // memcpy
#define BLOCK_SIZE 256

#ifndef CPU_ONLY
void Hamiltonian::initialize_gpu(Model& model)
{
  n = model.number_of_atoms;
  max_neighbor = model.max_neighbor;
  energy_max = model.energy_max;
  grid_size = (model.number_of_atoms - 1) / BLOCK_SIZE + 1;

  CHECK(cudaMalloc((void**)&neighbor_number, sizeof(int) * n));
  CHECK(cudaMalloc((void**)&neighbor_list, sizeof(int) * model.number_of_pairs));
  CHECK(cudaMalloc((void**)&potential, sizeof(real) * n));
  CHECK(cudaMalloc((void**)&hopping_real, sizeof(real) * model.number_of_pairs));
  CHECK(cudaMalloc((void**)&hopping_imag, sizeof(real) * model.number_of_pairs));
  CHECK(cudaMalloc((void**)&xx, sizeof(real) * model.number_of_pairs));

  CHECK(
    cudaMemcpy(neighbor_number, model.neighbor_number, sizeof(int) * n, cudaMemcpyHostToDevice));
  delete[] model.neighbor_number;
  CHECK(cudaMemcpy(potential, model.potential, sizeof(real) * n, cudaMemcpyHostToDevice));
  delete[] model.potential;

  int* neighbor_list_new = new int[model.number_of_pairs];
  for (int m = 0; m < max_neighbor; ++m) {
    for (int i = 0; i < n; ++i) {
      neighbor_list_new[m * n + i] = model.neighbor_list[i * max_neighbor + m];
    }
  }
  delete[] model.neighbor_list;
  CHECK(cudaMemcpy(
    neighbor_list, neighbor_list_new, sizeof(int) * model.number_of_pairs, cudaMemcpyHostToDevice));
  delete[] neighbor_list_new;

  real* hopping_real_new = new real[model.number_of_pairs];
  for (int m = 0; m < max_neighbor; ++m) {
    for (int i = 0; i < n; ++i) {
      hopping_real_new[m * n + i] = model.hopping_real[i * max_neighbor + m];
    }
  }
  delete[] model.hopping_real;
  CHECK(cudaMemcpy(
    hopping_real, hopping_real_new, sizeof(real) * model.number_of_pairs, cudaMemcpyHostToDevice));
  delete[] hopping_real_new;

  real* hopping_imag_new = new real[model.number_of_pairs];
  for (int m = 0; m < max_neighbor; ++m) {
    for (int i = 0; i < n; ++i) {
      hopping_imag_new[m * n + i] = model.hopping_imag[i * max_neighbor + m];
    }
  }
  delete[] model.hopping_imag;
  CHECK(cudaMemcpy(
    hopping_imag, hopping_imag_new, sizeof(real) * model.number_of_pairs, cudaMemcpyHostToDevice));
  delete[] hopping_imag_new;

  real* xx_new = new real[model.number_of_pairs];
  for (int m = 0; m < max_neighbor; ++m) {
    for (int i = 0; i < n; ++i) {
      xx_new[m * n + i] = model.xx[i * max_neighbor + m];
    }
  }
  delete[] model.xx;
  CHECK(cudaMemcpy(xx, xx_new, sizeof(real) * model.number_of_pairs, cudaMemcpyHostToDevice));
  delete[] xx_new;
}
#else
void Hamiltonian::initialize_cpu(Model& model)
{
  n = model.number_of_atoms;
  max_neighbor = model.max_neighbor;
  energy_max = model.energy_max;
  int number_of_pairs = model.number_of_pairs;

  neighbor_number = new int[n];
  memcpy(neighbor_number, model.neighbor_number, sizeof(int) * n);
  delete[] model.neighbor_number;

  neighbor_list = new int[number_of_pairs];
  memcpy(neighbor_list, model.neighbor_list, sizeof(int) * number_of_pairs);
  delete[] model.neighbor_list;

  potential = new real[n];
  memcpy(potential, model.potential, sizeof(real) * n);
  delete[] model.potential;

  hopping_real = new real[number_of_pairs];
  memcpy(hopping_real, model.hopping_real, sizeof(real) * number_of_pairs);
  delete[] model.hopping_real;

  hopping_imag = new real[number_of_pairs];
  memcpy(hopping_imag, model.hopping_imag, sizeof(real) * number_of_pairs);
  delete[] model.hopping_imag;

  xx = new real[number_of_pairs];
  memcpy(xx, model.xx, sizeof(real) * number_of_pairs);
  delete[] model.xx;
}
#endif

Hamiltonian::Hamiltonian(Model& model)
{
#ifndef CPU_ONLY
  initialize_gpu(model);
#else
  initialize_cpu(model);
#endif
}

Hamiltonian::~Hamiltonian()
{
#ifndef CPU_ONLY
  CHECK(cudaFree(neighbor_number));
  CHECK(cudaFree(neighbor_list));
  CHECK(cudaFree(potential));
  CHECK(cudaFree(hopping_real));
  CHECK(cudaFree(hopping_imag));
  CHECK(cudaFree(xx));
#else
  delete[] neighbor_number;
  delete[] neighbor_list;
  delete[] potential;
  delete[] hopping_real;
  delete[] hopping_imag;
  delete[] xx;
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_apply_hamiltonian(
  const int number_of_atoms,
  const real energy_max,
  const  int* __restrict__ g_neighbor_number,
  const  int* __restrict__ g_neighbor_list,
  const real* __restrict__ g_potential,
  const real* __restrict__ g_hopping_real,
  const real* __restrict__ g_hopping_imag,
  const real* __restrict__ g_state_in_real,
  const real* __restrict__ g_state_in_imag,
        real* __restrict__ g_state_out_real,
        real* __restrict__ g_state_out_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = g_potential[n] * g_state_in_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_in_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }
    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale
    g_state_out_real[n] = temp_real;
    g_state_out_imag[n] = temp_imag;
  }
}
#else
void cpu_apply_hamiltonian(
  int number_of_atoms,
  int max_neighbor,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_potential,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_state_in_real,
  real* g_state_in_imag,
  real* g_state_out_real,
  real* g_state_out_imag)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = g_potential[n] * g_state_in_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_in_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }
    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale
    g_state_out_real[n] = temp_real;
    g_state_out_imag[n] = temp_imag;
  }
}
#endif

// |output> = H |input>
void Hamiltonian::apply(Vector& input, Vector& output)
{
#ifndef CPU_ONLY
  gpu_apply_hamiltonian<<<grid_size, BLOCK_SIZE>>>(
    n, energy_max, neighbor_number, neighbor_list, potential, hopping_real, hopping_imag,
    input.real_part, input.imag_part, output.real_part, output.imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_apply_hamiltonian(
    n, max_neighbor, energy_max, neighbor_number, neighbor_list, potential, hopping_real,
    hopping_imag, input.real_part, input.imag_part, output.real_part, output.imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_apply_commutator(
  int number_of_atoms,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_xx,
  real* g_state_in_real,
  real* g_state_in_imag,
  real* g_state_out_real,
  real* g_state_out_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = 0.0;
    real temp_imag = 0.0;
    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      real xx = g_xx[index_1];
      temp_real -= (a * c - b * d) * xx;
      temp_imag -= (a * d + b * c) * xx;
    }
    g_state_out_real[n] = temp_real / energy_max; // scale
    g_state_out_imag[n] = temp_imag / energy_max; // scale
  }
}
#else
void cpu_apply_commutator(
  int number_of_atoms,
  int max_neighbor,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_xx,
  real* g_state_in_real,
  real* g_state_in_imag,
  real* g_state_out_real,
  real* g_state_out_imag)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = 0.0;
    real temp_imag = 0.0;
    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      real xx = g_xx[index_1];
      temp_real -= (a * c - b * d) * xx;
      temp_imag -= (a * d + b * c) * xx;
    }
    g_state_out_real[n] = temp_real / energy_max; // scale
    g_state_out_imag[n] = temp_imag / energy_max; // scale
  }
}
#endif

// |output> = [X, H] |input>
void Hamiltonian::apply_commutator(Vector& input, Vector& output)
{
#ifndef CPU_ONLY
  gpu_apply_commutator<<<grid_size, BLOCK_SIZE>>>(
    n, energy_max, neighbor_number, neighbor_list, hopping_real, hopping_imag, xx, input.real_part,
    input.imag_part, output.real_part, output.imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_apply_commutator(
    n, max_neighbor, energy_max, neighbor_number, neighbor_list, hopping_real, hopping_imag, xx,
    input.real_part, input.imag_part, output.real_part, output.imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_apply_current(
  const int number_of_atoms,
  const  int* __restrict__ g_neighbor_number,
  const  int* __restrict__ g_neighbor_list,
  const real* __restrict__ g_hopping_real,
  const real* __restrict__ g_hopping_imag,
  const real* __restrict__ g_xx,
  const real* __restrict__ g_state_in_real,
  const real* __restrict__ g_state_in_imag,
        real* __restrict__ g_state_out_real,
        real* __restrict__ g_state_out_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = 0.0;
    real temp_imag = 0.0;
    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      temp_real += (a * c - b * d) * g_xx[index_1];
      temp_imag += (a * d + b * c) * g_xx[index_1];
    }
    g_state_out_real[n] = +temp_imag;
    g_state_out_imag[n] = -temp_real;
  }
}
#else
void cpu_apply_current(
  int number_of_atoms,
  int max_neighbor,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_xx,
  real* g_state_in_real,
  real* g_state_in_imag,
  real* g_state_out_real,
  real* g_state_out_imag)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = 0.0;
    real temp_imag = 0.0;
    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_in_real[index_2];
      real d = g_state_in_imag[index_2];
      temp_real += (a * c - b * d) * g_xx[index_1];
      temp_imag += (a * d + b * c) * g_xx[index_1];
    }
    g_state_out_real[n] = +temp_imag;
    g_state_out_imag[n] = -temp_real;
  }
}
#endif

// |output> = V |input>
void Hamiltonian::apply_current(Vector& input, Vector& output)
{
#ifndef CPU_ONLY
  gpu_apply_current<<<grid_size, BLOCK_SIZE>>>(
    n, neighbor_number, neighbor_list, hopping_real, hopping_imag, xx, input.real_part,
    input.imag_part, output.real_part, output.imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_apply_current(
    n, max_neighbor, neighbor_number, neighbor_list, hopping_real, hopping_imag, xx,
    input.real_part, input.imag_part, output.real_part, output.imag_part);
#endif
}

// Kernel which calculates the two first terms of time evolution as described by
// Eq. (36) in [Comput. Phys. Commun.185, 28 (2014)].
#ifndef CPU_ONLY
__global__ void gpu_chebyshev_01(
  const int number_of_atoms,
  const real* __restrict__ g_state_0_real,
  const real* __restrict__ g_state_0_imag,
  const real* __restrict__ g_state_1_real,
  const real* __restrict__ g_state_1_imag,
        real* __restrict__ g_state_real,
        real* __restrict__ g_state_imag,
  const real b0,
  const real b1,
  const int direction)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real bessel_0 = b0;
    real bessel_1 = b1 * direction;
    g_state_real[n] = bessel_0 * g_state_0_real[n] + bessel_1 * g_state_1_imag[n];
    g_state_imag[n] = bessel_0 * g_state_0_imag[n] - bessel_1 * g_state_1_real[n];
  }
}
#else
void cpu_chebyshev_01(
  int number_of_atoms,
  real* g_state_0_real,
  real* g_state_0_imag,
  real* g_state_1_real,
  real* g_state_1_imag,
  real* g_state_real,
  real* g_state_imag,
  real b0,
  real b1,
  int direction)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real bessel_0 = b0;
    real bessel_1 = b1 * direction;
    g_state_real[n] = bessel_0 * g_state_0_real[n] + bessel_1 * g_state_1_imag[n];
    g_state_imag[n] = bessel_0 * g_state_0_imag[n] - bessel_1 * g_state_1_real[n];
  }
}
#endif

// Wrapper for the kernel above
void Hamiltonian::chebyshev_01(
  Vector& state_0, Vector& state_1, Vector& state, real bessel_0, real bessel_1, int direction)
{
#ifndef CPU_ONLY
  gpu_chebyshev_01<<<grid_size, BLOCK_SIZE>>>(
    n, state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part, state.real_part,
    state.imag_part, bessel_0, bessel_1, direction);
  CHECK(cudaGetLastError());
#else
  cpu_chebyshev_01(
    n, state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part, state.real_part,
    state.imag_part, bessel_0, bessel_1, direction);
#endif
}

// Kernel for calculating further terms of Eq. (36)
// in [Comput. Phys. Commun.185, 28 (2014)].
#ifndef CPU_ONLY
__global__ void gpu_chebyshev_2(
  const int number_of_atoms,
  const real energy_max,
  const  int* __restrict__ g_neighbor_number,
  const  int* __restrict__ g_neighbor_list,
  const real* __restrict__ g_potential,
  const real* __restrict__ g_hopping_real,
  const real* __restrict__ g_hopping_imag,
  const real* __restrict__ g_state_0_real,
  const real* __restrict__ g_state_0_imag,
  const real* __restrict__ g_state_1_real,
  const real* __restrict__ g_state_1_imag,
        real* __restrict__ g_state_2_real,
        real* __restrict__ g_state_2_imag,
        real* __restrict__ g_state_real,
        real* __restrict__ g_state_imag,
  const real bessel_m,
  const int label)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = g_potential[n] * g_state_1_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }
    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale

    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    switch (label) {
      case 1: {
        g_state_real[n] += bessel_m * temp_real;
        g_state_imag[n] += bessel_m * temp_imag;
        break;
      }
      case 2: {
        g_state_real[n] -= bessel_m * temp_real;
        g_state_imag[n] -= bessel_m * temp_imag;
        break;
      }
      case 3: {
        g_state_real[n] += bessel_m * temp_imag;
        g_state_imag[n] -= bessel_m * temp_real;
        break;
      }
      case 4: {
        g_state_real[n] -= bessel_m * temp_imag;
        g_state_imag[n] += bessel_m * temp_real;
        break;
      }
    }
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;
  }
}
#else
void cpu_chebyshev_2(
  int number_of_atoms,
  int max_neighbor,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_potential,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_state_0_real,
  real* g_state_0_imag,
  real* g_state_1_real,
  real* g_state_1_imag,
  real* g_state_2_real,
  real* g_state_2_imag,
  real* g_state_real,
  real* g_state_imag,
  real bessel_m,
  int label)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = g_potential[n] * g_state_1_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }
    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale

    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    switch (label) {
      case 1: {
        g_state_real[n] += bessel_m * temp_real;
        g_state_imag[n] += bessel_m * temp_imag;
        break;
      }
      case 2: {
        g_state_real[n] -= bessel_m * temp_real;
        g_state_imag[n] -= bessel_m * temp_imag;
        break;
      }
      case 3: {
        g_state_real[n] += bessel_m * temp_imag;
        g_state_imag[n] -= bessel_m * temp_real;
        break;
      }
      case 4: {
        g_state_real[n] -= bessel_m * temp_imag;
        g_state_imag[n] += bessel_m * temp_real;
        break;
      }
    }
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;
  }
}
#endif

// Wrapper for the kernel above
void Hamiltonian::chebyshev_2(
  Vector& state_0, Vector& state_1, Vector& state_2, Vector& state, real bessel_m, int label)
{
#ifndef CPU_ONLY
  gpu_chebyshev_2<<<grid_size, BLOCK_SIZE>>>(
    n, energy_max, neighbor_number, neighbor_list, potential, hopping_real, hopping_imag,
    state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part, state_2.real_part,
    state_2.imag_part, state.real_part, state.imag_part, bessel_m, label);
  CHECK(cudaGetLastError());
#else
  cpu_chebyshev_2(
    n, max_neighbor, energy_max, neighbor_number, neighbor_list, potential, hopping_real,
    hopping_imag, state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part,
    state_2.real_part, state_2.imag_part, state.real_part, state.imag_part, bessel_m, label);
#endif
}

// Kernel which calculates the two first terms of commutator [X, U(dt)]
// Corresponds to Eq. (37) in [Comput. Phys. Commun.185, 28 (2014)].
#ifndef CPU_ONLY
__global__ void gpu_chebyshev_1x(
  const int number_of_atoms,
  const real* __restrict__ g_state_1x_real,
  const real* __restrict__ g_state_1x_imag,
        real* __restrict__ g_state_real,
        real* __restrict__ g_state_imag,
  const real g_bessel_1)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real b1 = g_bessel_1;
    g_state_real[n] = +b1 * g_state_1x_imag[n];
    g_state_imag[n] = -b1 * g_state_1x_real[n];
  }
}
#else
void cpu_chebyshev_1x(
  int number_of_atoms,
  real* g_state_1x_real,
  real* g_state_1x_imag,
  real* g_state_real,
  real* g_state_imag,
  real g_bessel_1)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real b1 = g_bessel_1;
    g_state_real[n] = +b1 * g_state_1x_imag[n];
    g_state_imag[n] = -b1 * g_state_1x_real[n];
  }
}
#endif

// Wrapper for kernel above
void Hamiltonian::chebyshev_1x(Vector& input, Vector& output, real bessel_1)
{
#ifndef CPU_ONLY
  gpu_chebyshev_1x<<<grid_size, BLOCK_SIZE>>>(
    n, input.real_part, input.imag_part, output.real_part, output.imag_part, bessel_1);
  CHECK(cudaGetLastError());
#else
  cpu_chebyshev_1x(
    n, input.real_part, input.imag_part, output.real_part, output.imag_part, bessel_1);
#endif
}

// Kernel which calculates the further terms of [X, U(dt)]
#ifndef CPU_ONLY
__global__ void gpu_chebyshev_2x(
  const int number_of_atoms,
  const real energy_max,
  const  int* __restrict__ g_neighbor_number,
  const  int* __restrict__ g_neighbor_list,
  const real* __restrict__ g_potential,
  const real* __restrict__ g_hopping_real,
  const real* __restrict__ g_hopping_imag,
  const real* __restrict__ g_xx,
  const real* __restrict__ g_state_0_real,
  const real* __restrict__ g_state_0_imag,
  const real* __restrict__ g_state_0x_real,
  const real* __restrict__ g_state_0x_imag,
  const real* __restrict__ g_state_1_real,
  const real* __restrict__ g_state_1_imag,
  const real* __restrict__ g_state_1x_real,
  const real* __restrict__ g_state_1x_imag,
        real* __restrict__ g_state_2_real,
        real* __restrict__ g_state_2_imag,
        real* __restrict__ g_state_2x_real,
        real* __restrict__ g_state_2x_imag,
        real* __restrict__ g_state_real,
        real* __restrict__ g_state_imag,
  const real g_bessel_m,
  const int g_label)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = g_potential[n] * g_state_1_real[n];    // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n];    // on-site
    real temp_x_real = g_potential[n] * g_state_1x_real[n]; // on-site
    real temp_x_imag = g_potential[n] * g_state_1x_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];

      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping

      real cx = g_state_1x_real[index_2];
      real dx = g_state_1x_imag[index_2];
      temp_x_real += a * cx - b * dx; // hopping
      temp_x_imag += a * dx + b * cx; // hopping

      real xx = g_xx[index_1];
      temp_x_real -= (a * c - b * d) * xx; // hopping
      temp_x_imag -= (a * d + b * c) * xx; // hopping
    }

    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale
    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;

    temp_x_real /= energy_max; // scale
    temp_x_imag /= energy_max; // scale
    temp_x_real = 2.0 * temp_x_real - g_state_0x_real[n];
    temp_x_imag = 2.0 * temp_x_imag - g_state_0x_imag[n];
    g_state_2x_real[n] = temp_x_real;
    g_state_2x_imag[n] = temp_x_imag;

    real bessel_m = g_bessel_m;
    switch (g_label) {
      case 1: {
        g_state_real[n] += bessel_m * temp_x_real;
        g_state_imag[n] += bessel_m * temp_x_imag;
        break;
      }
      case 2: {
        g_state_real[n] -= bessel_m * temp_x_real;
        g_state_imag[n] -= bessel_m * temp_x_imag;
        break;
      }
      case 3: {
        g_state_real[n] += bessel_m * temp_x_imag;
        g_state_imag[n] -= bessel_m * temp_x_real;
        break;
      }
      case 4: {
        g_state_real[n] -= bessel_m * temp_x_imag;
        g_state_imag[n] += bessel_m * temp_x_real;
        break;
      }
    }
  }
}
#else
void cpu_chebyshev_2x(
  int number_of_atoms,
  int max_neighbor,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_potential,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_xx,
  real* g_state_0_real,
  real* g_state_0_imag,
  real* g_state_0x_real,
  real* g_state_0x_imag,
  real* g_state_1_real,
  real* g_state_1_imag,
  real* g_state_1x_real,
  real* g_state_1x_imag,
  real* g_state_2_real,
  real* g_state_2_imag,
  real* g_state_2x_real,
  real* g_state_2x_imag,
  real* g_state_real,
  real* g_state_imag,
  real g_bessel_m,
  int g_label)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = g_potential[n] * g_state_1_real[n];    // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n];    // on-site
    real temp_x_real = g_potential[n] * g_state_1x_real[n]; // on-site
    real temp_x_imag = g_potential[n] * g_state_1x_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];

      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping

      real cx = g_state_1x_real[index_2];
      real dx = g_state_1x_imag[index_2];
      temp_x_real += a * cx - b * dx; // hopping
      temp_x_imag += a * dx + b * cx; // hopping

      real xx = g_xx[index_1];
      temp_x_real -= (a * c - b * d) * xx; // hopping
      temp_x_imag -= (a * d + b * c) * xx; // hopping
    }

    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale
    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;

    temp_x_real /= energy_max; // scale
    temp_x_imag /= energy_max; // scale
    temp_x_real = 2.0 * temp_x_real - g_state_0x_real[n];
    temp_x_imag = 2.0 * temp_x_imag - g_state_0x_imag[n];
    g_state_2x_real[n] = temp_x_real;
    g_state_2x_imag[n] = temp_x_imag;

    real bessel_m = g_bessel_m;
    switch (g_label) {
      case 1: {
        g_state_real[n] += bessel_m * temp_x_real;
        g_state_imag[n] += bessel_m * temp_x_imag;
        break;
      }
      case 2: {
        g_state_real[n] -= bessel_m * temp_x_real;
        g_state_imag[n] -= bessel_m * temp_x_imag;
        break;
      }
      case 3: {
        g_state_real[n] += bessel_m * temp_x_imag;
        g_state_imag[n] -= bessel_m * temp_x_real;
        break;
      }
      case 4: {
        g_state_real[n] -= bessel_m * temp_x_imag;
        g_state_imag[n] += bessel_m * temp_x_real;
        break;
      }
    }
  }
}
#endif

// Wrapper for the kernel above
void Hamiltonian::chebyshev_2x(
  Vector& state_0,
  Vector& state_0x,
  Vector& state_1,
  Vector& state_1x,
  Vector& state_2,
  Vector& state_2x,
  Vector& state,
  real bessel_m,
  int label)
{
#ifndef CPU_ONLY
  gpu_chebyshev_2x<<<grid_size, BLOCK_SIZE>>>(
    n, energy_max, neighbor_number, neighbor_list, potential, hopping_real, hopping_imag, xx,
    state_0.real_part, state_0.imag_part, state_0x.real_part, state_0x.imag_part, state_1.real_part,
    state_1.imag_part, state_1x.real_part, state_1x.imag_part, state_2.real_part, state_2.imag_part,
    state_2x.real_part, state_2x.imag_part, state.real_part, state.imag_part, bessel_m, label);
  CHECK(cudaGetLastError());
#else
  cpu_chebyshev_2x(
    n, max_neighbor, energy_max, neighbor_number, neighbor_list, potential, hopping_real,
    hopping_imag, xx, state_0.real_part, state_0.imag_part, state_0x.real_part, state_0x.imag_part,
    state_1.real_part, state_1.imag_part, state_1x.real_part, state_1x.imag_part, state_2.real_part,
    state_2.imag_part, state_2x.real_part, state_2x.imag_part, state.real_part, state.imag_part,
    bessel_m, label);
#endif
}

// Kernel for doing the Chebyshev iteration phi_2 = 2 * H * phi_1 - phi_0.
#ifndef CPU_ONLY
__global__ void gpu_kernel_polynomial(
  const int number_of_atoms,
  const real energy_max,
  const  int* __restrict__ g_neighbor_number,
  const  int* __restrict__ g_neighbor_list,
  const real* __restrict__ g_potential,
  const real* __restrict__ g_hopping_real,
  const real* __restrict__ g_hopping_imag,
  const real* __restrict__ g_state_0_real,
  const real* __restrict__ g_state_0_imag,
  const real* __restrict__ g_state_1_real,
  const real* __restrict__ g_state_1_imag,
        real* __restrict__ g_state_2_real,
        real* __restrict__ g_state_2_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_atoms) {
    real temp_real = g_potential[n] * g_state_1_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = m * number_of_atoms + n;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }

    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale

    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;
  }
}
#else
void cpu_kernel_polynomial(
  int number_of_atoms,
  int max_neighbor,
  real energy_max,
  int* g_neighbor_number,
  int* g_neighbor_list,
  real* g_potential,
  real* g_hopping_real,
  real* g_hopping_imag,
  real* g_state_0_real,
  real* g_state_0_imag,
  real* g_state_1_real,
  real* g_state_1_imag,
  real* g_state_2_real,
  real* g_state_2_imag)
{
  for (int n = 0; n < number_of_atoms; ++n) {
    real temp_real = g_potential[n] * g_state_1_real[n]; // on-site
    real temp_imag = g_potential[n] * g_state_1_imag[n]; // on-site

    for (int m = 0; m < g_neighbor_number[n]; ++m) {
      int index_1 = n * max_neighbor + m;
      int index_2 = g_neighbor_list[index_1];
      real a = g_hopping_real[index_1];
      real b = g_hopping_imag[index_1];
      real c = g_state_1_real[index_2];
      real d = g_state_1_imag[index_2];
      temp_real += a * c - b * d; // hopping
      temp_imag += a * d + b * c; // hopping
    }

    temp_real /= energy_max; // scale
    temp_imag /= energy_max; // scale

    temp_real = 2.0 * temp_real - g_state_0_real[n];
    temp_imag = 2.0 * temp_imag - g_state_0_imag[n];
    g_state_2_real[n] = temp_real;
    g_state_2_imag[n] = temp_imag;
  }
}
#endif

// Wrapper for the Chebyshev iteration
void Hamiltonian::kernel_polynomial(Vector& state_0, Vector& state_1, Vector& state_2)
{
#ifndef CPU_ONLY
  gpu_kernel_polynomial<<<grid_size, BLOCK_SIZE>>>(
    n, energy_max, neighbor_number, neighbor_list, potential, hopping_real, hopping_imag,
    state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part, state_2.real_part,
    state_2.imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_kernel_polynomial(
    n, max_neighbor, energy_max, neighbor_number, neighbor_list, potential, hopping_real,
    hopping_imag, state_0.real_part, state_0.imag_part, state_1.real_part, state_1.imag_part,
    state_2.real_part, state_2.imag_part);
#endif
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/18: hamiltonian.h
// RELATIVE PATH: lsqt-cuda/hamiltonian.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"
class Vector;
class Model;

class Hamiltonian
{
public:
  Hamiltonian(Model&);
  ~Hamiltonian();

  void apply(Vector&, Vector&);
  void apply_commutator(Vector&, Vector&);
  void apply_current(Vector&, Vector&);
  void kernel_polynomial(Vector&, Vector&, Vector&);
  void chebyshev_01(Vector&, Vector&, Vector&, real, real, int);
  void chebyshev_2(Vector&, Vector&, Vector&, Vector&, real, int);
  void chebyshev_1x(Vector&, Vector&, real);
  void chebyshev_2x(Vector&, Vector&, Vector&, Vector&, Vector&, Vector&, Vector&, real, int);

private:
  void initialize_gpu(Model&);
  void initialize_cpu(Model&);

  int* neighbor_number;
  int* neighbor_list;
  real* potential;
  real* hopping_real;
  real* hopping_imag;
  real* xx;
  int grid_size;
  int n;
  int max_neighbor;
  real energy_max;
};



////////////////////////////////////////////////////////////////////////////////
// FILE 8/18: lsqt.cu
// RELATIVE PATH: lsqt-cuda/lsqt.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
    The driver function of LSQT
------------------------------------------------------------------------------*/

#include "hamiltonian.h"
#include "lsqt.h"
#include "model.h"
#include "sigma.h"
#include "vector.h"
#include <iostream>

static void print_started_random_vector(int i)
{
  std::cout << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl;
  std::cout << "Started  simulation with random vector number " << i << std::endl;
  std::cout << std::endl;
}

static void print_finished_random_vector(int i)
{
  std::cout << std::endl;
  std::cout << "Finished simulation with random vector number " << i << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl << std::endl;
}

static void print_started_ldos()
{
  std::cout << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl;
  std::cout << "Started LDOS calculation" << std::endl;
  std::cout << std::endl;
}

static void print_finished_ldos()
{
  std::cout << std::endl;
  std::cout << "Finished LDOS calculation" << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl << std::endl;
}

static void run_dos(Model& model, Hamiltonian& H, Vector& random_state)
{
  clock_t time_begin = clock();
  find_dos(model, H, random_state, 0);
  clock_t time_finish = clock();
  real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
  std::cout << "- Time used for finding DOS = " << time_used << " s" << std::endl;
}

static void run_vac0(Model& model, Hamiltonian& H, Vector& random_state)
{
  if (model.calculate_vac0 == 1) {
    clock_t time_begin = clock();
    find_vac0(model, H, random_state);
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    std::cout << "- Time used for finding VAC0 = " << time_used << " s" << std::endl;
  }
}

static void run_vac(Model& model, Hamiltonian& H, Vector& random_state)
{
  if (model.calculate_vac == 1) {
    clock_t time_begin = clock();
    find_vac(model, H, random_state);
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    std::cout << "- Time used for finding VAC = " << time_used << " s" << std::endl;
  }
}

static void run_msd(Model& model, Hamiltonian& H, Vector& random_state)
{
  if (model.calculate_msd == 1) {
    clock_t time_begin = clock();
    find_msd(model, H, random_state);
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    std::cout << "- Time used for finding MSD = " << time_used << " s" << std::endl;
  }
}

static void run_spin(Model& model, Hamiltonian& H, Vector& random_state)
{
  if (model.calculate_spin == 1) {
    clock_t time_begin = clock();
    find_spin_polarization(model, H, random_state);
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    std::cout << "- Time used for finding spin polarization = " << time_used << " s" << std::endl;
  }
}

static void run_ldos(Model& model, Hamiltonian& H, Vector& random_state)
{
  if (model.calculate_ldos) {
    print_started_ldos();
    clock_t time_begin = clock();
    for (int i = 0; i < model.number_of_local_orbitals; ++i) {
      int orbital = model.local_orbitals[i];
      model.initialize_state(random_state, orbital);
      find_dos(model, H, random_state, 1);
    }
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    std::cout << "- Time used for finding LDOS = " << time_used << " s" << std::endl;
    print_finished_ldos();
  }
}

void lsqt(std::string input_directory)
{
  Model model(input_directory);
  Hamiltonian H(model);
  Vector random_state(model.number_of_atoms);
  for (int i = 0; i < model.number_of_random_vectors; ++i) {
    print_started_random_vector(i);
    int orbital = -1; // using random vectors rather than a local orbital
    model.initialize_state(random_state, orbital);
    run_dos(model, H, random_state);
    run_vac0(model, H, random_state);
    run_vac(model, H, random_state);
    run_msd(model, H, random_state);
    run_spin(model, H, random_state);
    print_finished_random_vector(i);
  }
  run_ldos(model, H, random_state);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/18: lsqt.h
// RELATIVE PATH: lsqt-cuda/lsqt.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"
#include <string>

void lsqt(std::string input_directory);



////////////////////////////////////////////////////////////////////////////////
// FILE 10/18: main.cu
// RELATIVE PATH: lsqt-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

/*----------------------------------------------------------------------------80
    The main function of the LSQT code
------------------------------------------------------------------------------*/

#include "lsqt.h"
#include <fstream>
#include <iostream>

static void print_welcome();
static void check_argc(int);
static void print_start(std::string);
static void print_finish(std::string, real);

int main(int argc, char* argv[])
{
  print_welcome();
  check_argc(argc);
  std::ifstream input(argv[1]); // input = the driver input file
  if (!input.is_open()) {
    std::cout << "Failed to open " << argv[1] << std::endl;
    exit(1);
  }
  std::string directory;
  while (getline(input, directory)) {
    if (directory == "") {
      continue;
    }
    print_start(directory);
    clock_t time_begin = clock();
    lsqt(directory);
    clock_t time_finish = clock();
    real time_used = real(time_finish - time_begin) / CLOCKS_PER_SEC;
    print_finish(directory, time_used);
  }
  return 0;
}

static void print_welcome()
{
  std::cout << std::endl;
  std::cout << "***************************************************************\n";
  std::cout << "*                  Welcome to use LSQT                        *\n";
  std::cout << "*          (Linear Scaling Quantum Transport)                 *\n";
  std::cout << "*        (Author:  Zheyong Fan <brucenju@gmail.com>)          *\n";
  std::cout << "***************************************************************\n";
  std::cout << std::endl;
}

static void check_argc(int argc)
{
  if (argc != 2) {
    std::cout << "Usage: src/gpuqt input.txt" << std::endl;
    exit(1);
  }
}

static void print_start(std::string directory)
{
  std::cout << std::endl;
  std::cout << "===============================================================\n";
  std::cout << "Run LSQT simulation for " << directory << std::endl;
  std::cout << "===============================================================\n";
}

static void print_finish(std::string directory, real time)
{
  std::cout << std::endl;
  std::cout << "===============================================================\n";
  std::cout << "Total time used for " << directory << " = " << time << " s" << std::endl;
  std::cout << "===============================================================\n";
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/18: model.cu
// RELATIVE PATH: lsqt-cuda/model.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "model.h"
#include "vector.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#define PI 3.141592653589793

Model::Model(std::string input_dir)
{
#ifdef DEBUG
  // use the same seed for different runs
  generator = std::mt19937(12345678);
#else
  // use different seeds for different runs
  generator = std::mt19937(std::chrono::system_clock::now().time_since_epoch().count());
#endif

  // determine the input directory
  this->input_dir = input_dir;

  // read in para.in
  initialize_parameters();

  // initialize the model
  if (use_lattice_model) // use a lattice model
  {
    initialize_lattice_model();
  } else // use general inputs to build the model
  {
    initialize_model_general();
  }

  // always need to read in energies
  initialize_energy();

  // only read in time steps when needed
  if (requires_time)
    initialize_time();

  // only read in local orbitals when needed
  if (calculate_ldos)
    initialize_local_orbitals();
}

Model::~Model()
{
  // other memory will be freed when constructing the Hamiltonian
  delete[] energy;
  if (requires_time)
    delete[] time_step;
}

// This function is called by the lsqt function in the lsqt.cu file
// It initializes a random vector
void Model::initialize_state(Vector& random_state, int orbital)
{
  std::uniform_real_distribution<real> phase(0, 2 * PI);
  real* random_state_real = new real[number_of_atoms];
  real* random_state_imag = new real[number_of_atoms];

  if (orbital >= 0) {
    for (int n = 0; n < number_of_atoms; ++n) {
      random_state_real[n] = 0.0;
      random_state_imag[n] = 0.0;
    }
    random_state_real[orbital] = sqrt(1.0 * number_of_atoms);
  } else if (calculate_spin) // normalize to N/2 to remove spin degeneracy
  {
    for (int n = 0; n < number_of_atoms; n += 2) {
      real random_phase = phase(generator);
      random_state_real[n] = cos(random_phase);
      random_state_imag[n] = sin(random_phase);
      random_state_real[n + 1] = 0.0;
      random_state_imag[n + 1] = 0.0;
    }
  } else // normalize to N to keep spin degeneracy
  {
    for (int n = 0; n < number_of_atoms; ++n) {
      real random_phase = phase(generator);
      random_state_real[n] = cos(random_phase);
      random_state_imag[n] = sin(random_phase);
    }
  }
  random_state.copy_from_host(random_state_real, random_state_imag);
  delete[] random_state_real;
  delete[] random_state_imag;
}

void Model::print_started_reading(std::string filename)
{
  std::cout << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl;
  std::cout << "Started reading " + filename << std::endl;
  std::cout << std::endl;
}

void Model::print_finished_reading(std::string filename)
{
  std::cout << std::endl;
  std::cout << "Finished reading " + filename << std::endl;
  std::cout << "===========================================================";
  std::cout << std::endl << std::endl;
}

void Model::verify_parameters()
{
  // determine whether or not we need to read in time steps
  if (calculate_vac || calculate_msd || calculate_spin)
    requires_time = true;

  // Verify the used parameters (make a seperate function later)
  if (use_lattice_model) {
    std::cout << "- Use lattice model" << std::endl;
    if (calculate_spin) {
      std::cout << "Error: lattice model does not support "
                << "spin calculations yet" << std::endl;
      exit(1);
    }

    if (anderson.has_disorder) {
      std::cout << "- Add Anderson disorder with strength W = " << anderson.disorder_strength
                << std::endl;
    } else {
      std::cout << "- No Anderson disorder" << std::endl;
    }

    if (charge.has) {
      std::cout << "- Add charged impurities with " << std::endl
                << "  N = " << charge.Ni << std::endl
                << "  W = " << charge.W << std::endl
                << "  xi = " << charge.xi << std::endl;
    } else {
      std::cout << "- No charged impurity" << std::endl;
    }

    if (has_vacancy_disorder) {
      std::cout << "- Add " << number_of_vacancies << " vacancies" << std::endl;
      if (number_of_vacancies <= 0) {
        std::cout << "Error: number of vacancies should > 0" << std::endl;
        exit(1);
      }
    } else {
      std::cout << "- No vacancy disorder" << std::endl;
    }
  } else {
    std::cout << "- Use general model" << std::endl;
    if (anderson.has_disorder) {
      std::cout << "Error: General model does not allowed to add "
                << "Anderson disorder" << std::endl;
      exit(1);
    }
    if (has_vacancy_disorder) {
      std::cout << "Error: General model does not allowed to add "
                << "vacancy disorder" << std::endl;
      exit(1);
    }
    if (charge.has) {
      std::cout << "Error: General model does not allowed to add "
                << "charged impurities" << std::endl;
      exit(1);
    }
  }

  std::cout << "- DOS will be calculated" << std::endl;

  if (calculate_vac0)
    std::cout << "- VAC0 will be calculated" << std::endl;
  else
    std::cout << "- VAC0 will not be calculated" << std::endl;

  if (calculate_vac)
    std::cout << "- VAC will be calculated" << std::endl;
  else
    std::cout << "- VAC will not be calculated" << std::endl;

  if (calculate_msd)
    std::cout << "- MSD will be calculated" << std::endl;
  else
    std::cout << "- MSD will not be calculated" << std::endl;

  if (calculate_spin)
    std::cout << "- spin polarization will be calculated" << std::endl;
  else
    std::cout << "- spin polarization will not be calculated" << std::endl;

  if (calculate_spin && calculate_vac0) {
    std::cout << "Error: spin and VAC0 cannot be calculated together" << std::endl;
    exit(1);
  }

  if (calculate_spin && calculate_vac) {
    std::cout << "Error: spin and VAC cannot be calculated together" << std::endl;
    exit(1);
  }

  if (calculate_spin && calculate_msd) {
    std::cout << "Error: spin and MSD cannot be calculated together" << std::endl;
    exit(1);
  }

  std::cout << "- Number of random vectors is " << number_of_random_vectors << std::endl;
  if (number_of_random_vectors <= 0) {
    std::cout << "Error: Number of random vectors should > 0" << std::endl;
    exit(1);
  }

  std::cout << "- Number of moments is " << number_of_moments << std::endl;
  if (number_of_moments <= 0) {
    std::cout << "Error: Number of moments should > 0" << std::endl;
    exit(1);
  }

  std::cout << "- Energy maximum is " << energy_max << std::endl;
  if (energy_max <= 0) {
    std::cout << "Error: Energy maximum should > 0" << std::endl;
    exit(1);
  }
}

void Model::initialize_parameters()
{
  std::string filename = input_dir + "/para.in";
  std::ifstream input(filename);
  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }
  print_started_reading(filename);

  std::string line;
  while (std::getline(input, line)) {
    std::stringstream ss(line);
    std::string token;
    ss >> token;
    if (token == "")
      continue;
    if (token == "model") {
      ss >> use_lattice_model;
    } else if (token == "anderson_disorder") {
      anderson.has_disorder = true;
      ss >> anderson.disorder_strength;
    } else if (token == "charged_impurity") {
      charge.has = true;
      ss >> charge.Ni;
      ss >> charge.W;
      ss >> charge.xi;
    } else if (token == "vacancy_disorder") {
      has_vacancy_disorder = true;
      ss >> number_of_vacancies;
    } else if (token == "calculate_vac0") {
      calculate_vac0 = true;
    } else if (token == "calculate_vac") {
      calculate_vac = true;
    } else if (token == "calculate_msd") {
      calculate_msd = true;
    } else if (token == "calculate_spin") {
      calculate_spin = true;
    } else if (token == "calculate_ldos") {
      calculate_ldos = true;
    } else if (token == "number_of_random_vectors") {
      ss >> number_of_random_vectors;
    } else if (token == "number_of_moments") {
      ss >> number_of_moments;
    } else if (token == "energy_max") {
      ss >> energy_max;
    } else {
      std::cout << "Error: Unknown identifier in " << input_dir + "/para.in: " + line << std::endl;
      std::cout << "Valid keywords include: " << std::endl
                << "--model" << std::endl
                << "--anderson_disorder" << std::endl
                << "--charged_impurity" << std::endl
                << "--vacancy_disorder" << std::endl
                << "--calculate_vac0" << std::endl
                << "--calculate_vac" << std::endl
                << "--calculate_msd" << std::endl
                << "--calculate_spin" << std::endl
                << "--calculate_ldos" << std::endl
                << "--number_of_random_vectors" << std::endl
                << "--number_of_moments" << std::endl
                << "--energy_max" << std::endl;
      exit(1);
    }
  }
  input.close();
  verify_parameters();
  print_finished_reading(filename);
}

void Model::initialize_energy()
{
  std::string filename = input_dir + "/energy.in";
  std::ifstream input(filename);
  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }

  print_started_reading(filename);

  input >> number_of_energy_points;
  std::cout << "- number of energy points = " << number_of_energy_points << std::endl;
  energy = new real[number_of_energy_points];

  for (int n = 0; n < number_of_energy_points; ++n) {
    input >> energy[n];
  }

  input.close();

  print_finished_reading(filename);
}

void Model::initialize_local_orbitals()
{
  std::string filename = input_dir + "/local_orbitals.in";
  std::ifstream input(filename);

  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }
  print_started_reading(filename);

  input >> number_of_local_orbitals;
  std::cout << "- number of local orbitals = " << number_of_local_orbitals << std::endl;
  local_orbitals.resize(number_of_local_orbitals);

  for (int n = 0; n < number_of_local_orbitals; ++n) {
    input >> local_orbitals[n];
    if (local_orbitals[n] < 0 || local_orbitals[n] >= number_of_atoms) {
      std::cout << "Error: wrong local orbital index: " << local_orbitals[n] << std::endl;
      exit(1);
    }
  }

  input.close();
  print_finished_reading(filename);
}

void Model::initialize_time()
{
  std::string filename = input_dir + "/time_step.in";
  std::ifstream input(filename);

  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }
  print_started_reading(filename);

  input >> number_of_steps_correlation;
  std::cout << "- number of time steps = " << number_of_steps_correlation << std::endl;
  time_step = new real[number_of_steps_correlation];

  for (int n = 0; n < number_of_steps_correlation; ++n) {
    input >> time_step[n];
  }

  input.close();
  print_finished_reading(filename);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/18: model.h
// RELATIVE PATH: lsqt-cuda/model.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "anderson.h"
#include "charge.h"
#include "common.h"
#include <random>
class Vector;

class Model
{
public:
  Model(std::string input_dir);
  ~Model();
  void initialize_state(Vector& random_state, int orbital);

  bool calculate_vac0 = false;
  bool calculate_vac = false;
  bool calculate_msd = false;
  bool calculate_spin = false;
  bool calculate_ldos = false;

  int number_of_random_vectors = 1;
  int number_of_atoms = 0;
  int max_neighbor = 0;
  int number_of_pairs = 0;
  int number_of_energy_points = 0;
  int number_of_moments = 1000;
  int number_of_steps_correlation = 0;
  int number_of_local_orbitals = 0;
  std::string input_dir;
  real energy_max = 10;

  real* energy;
  real* time_step;
  std::vector<int> local_orbitals;

  int* neighbor_number;
  int* neighbor_list;
  real* xx;
  real* potential;
  real* hopping_real;
  real* hopping_imag;

  real volume;

private:
  void print_started_reading(std::string filename);
  void print_finished_reading(std::string filename);

  // for both lattice and general models
  void initialize_parameters();
  void verify_parameters();
  void initialize_energy();
  void initialize_time();
  void initialize_local_orbitals();

  // only for general model
  void initialize_neighbor();
  void initialize_positions();
  void initialize_potential();
  void initialize_hopping();
  void initialize_model_general();

  // only for lattice model
  void initialize_lattice_model();
  void add_vacancies();
  void create_random_numbers(int, int, int*);
  void specify_vacancies(int*, int);
  void find_new_atom_index(int*, int*, int);

  bool requires_time = false;
  bool use_lattice_model = false;

  // disorder
  Anderson anderson;
  Charge charge;

  bool has_vacancy_disorder = false;
  int number_of_vacancies;

  int pbc[3];
  real box_length[3];
  std::vector<real> x, y, z;

  std::mt19937 generator;
};



////////////////////////////////////////////////////////////////////////////////
// FILE 13/18: model_general.cu
// RELATIVE PATH: lsqt-cuda/model_general.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "model.h"
#include <fstream>
#include <iostream>

void Model::initialize_model_general()
{
  initialize_neighbor();
  initialize_positions();
  initialize_potential();
  initialize_hopping();
}

void Model::initialize_neighbor()
{
  std::string filename = input_dir + "/neighbor.in";
  std::ifstream input(filename);

  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }
  print_started_reading(filename);

  input >> number_of_atoms >> max_neighbor;
  number_of_pairs = number_of_atoms * max_neighbor;

  neighbor_number = new int[number_of_atoms];
  neighbor_list = new int[number_of_pairs];

  for (int n = 0; n < number_of_atoms; ++n) {
    input >> neighbor_number[n];
    for (int m = 0; m < neighbor_number[n]; ++m) {
      int index = n * max_neighbor + m;
      input >> neighbor_list[index];
    }
  }

  input.close();

  std::cout << "- Number of orbitals is " << number_of_atoms << std::endl;
  std::cout << "- Maximum neighbor number is " << max_neighbor << std::endl;
  print_finished_reading(filename);
}

real reduce_distance(real d, real box)
{
  if (d > box / 2.0)
    return d - box;
  if (d < -box / 2.0)
    return d + box;
  else
    return d;
}

void Model::initialize_positions()
{
  std::string filename = input_dir + "/position.in";
  std::ifstream input(filename);

  if (!input.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  }
  print_started_reading(filename);

  real box;
  input >> box >> volume;
  real* x = new real[number_of_atoms];

  for (int i = 0; i < number_of_atoms; ++i)
    input >> x[i];
  input.close();

  std::cout << "- Box length along the transport direction is " << box << std::endl;
  std::cout << "- System volume is " << volume << std::endl;

  xx = new real[number_of_pairs];
  for (int n = 0; n < number_of_atoms; ++n) {
    for (int m = 0; m < neighbor_number[n]; ++m) {
      int index = n * max_neighbor + m;
      xx[index] = reduce_distance(x[neighbor_list[index]] - x[n], box);
    }
  }

  delete[] x;
  print_finished_reading(filename);
}

void Model::initialize_potential()
{
  std::string filename = input_dir + "/potential.in";
  print_started_reading(filename);

  std::ifstream input(filename);
  bool nonzero_potential = true;
  if (!input.is_open()) {
    std::cout << "- Could not open " + filename << std::endl;
    std::cout << "- Assuming zero on-site potential" << std::endl;
    nonzero_potential = false;
  } else {
    std::cout << "- On-site potential will be read in" << std::endl;
  }

  potential = new real[number_of_atoms];

  for (int n = 0; n < number_of_atoms; ++n) {
    if (nonzero_potential)
      input >> potential[n];
    else
      potential[n] = 0.0;
  }

  input.close();

  print_finished_reading(filename);
}

void Model::initialize_hopping()
{
  std::string filename = input_dir + "/hopping.in";
  print_started_reading(filename);
  std::ifstream input(filename);

  // type == 1 : complex hoppings
  // type == 2 : real hoppings
  // type == 3 : uniform hoppings (hoppings.in is not read)
  int type = 0;

  if (!input.is_open()) {
    type = 3;
    std::cout << "- Could not open " + filename << std::endl;
    std::cout << "- Assuming uniform hoppings with strength -1" << std::endl;
  } else {
    std::string first_line;
    input >> first_line;
    if (first_line == "complex") {
      type = 1;
      std::cout << "- Hoppings have imaginary part" << std::endl;
    } else if (first_line == "real") {
      type = 2;
      std::cout << "- Hoppings are real" << std::endl;
    } else {
      std::cout << "- Hoppings can only be real or complex" << std::endl;
      exit(1);
    }
  }

  hopping_real = new real[number_of_pairs];
  hopping_imag = new real[number_of_pairs];
  for (int n = 0; n < number_of_atoms; ++n) {
    for (int m = 0; m < neighbor_number[n]; ++m) {
      int index = n * max_neighbor + m;
      if (type < 3)
        input >> hopping_real[index];
      else
        hopping_real[index] = -1.0;
      if (type == 1)
        input >> hopping_imag[index];
      else
        hopping_imag[index] = 0.0;
    }
  }
  input.close();

  print_finished_reading(filename);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/18: model_lattice.cu
// RELATIVE PATH: lsqt-cuda/model_lattice.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "model.h"
#include <fstream>
#include <iostream>
#include <limits.h>
#include <random>

void Model::create_random_numbers(int max_value, int total_number, int* random_numbers)
{
  int* permuted_numbers = new int[max_value];
  for (int i = 0; i < max_value; ++i) {
    permuted_numbers[i] = i;
  }
  std::uniform_int_distribution<int> rand_int(0, INT_MAX);
  for (int i = 0; i < max_value; ++i) {
    int j = rand_int(generator) % (max_value - i) + i;
    int temp = permuted_numbers[i];
    permuted_numbers[i] = permuted_numbers[j];
    permuted_numbers[j] = temp;
  }
  for (int i = 0; i < total_number; ++i) {
    random_numbers[i] = permuted_numbers[i];
  }
  delete[] permuted_numbers;
}

void Model::specify_vacancies(int* is_vacancy, int number_of_atoms_pristine)
{
  int* vacancy_indices = new int[number_of_vacancies];
  create_random_numbers(number_of_atoms_pristine, number_of_vacancies, vacancy_indices);

  for (int n = 0; n < number_of_atoms_pristine; ++n) {
    is_vacancy[n] = 0;
  }
  for (int n = 0; n < number_of_vacancies; ++n) {
    is_vacancy[vacancy_indices[n]] = 1;
  }
  delete[] vacancy_indices;
}

void Model::find_new_atom_index(int* is_vacancy, int* new_atom_index, int number_of_atoms_pristine)
{
  int count = 0;
  for (int n = 0; n < number_of_atoms_pristine; ++n) {
    if (is_vacancy[n] == 0) {
      new_atom_index[n] = count;
      ++count;
    }
  }
}

void Model::add_vacancies()
{
  // copy some data
  int* neighbor_number_pristine = new int[number_of_atoms];
  int* neighbor_list_pristine = new int[number_of_pairs];
  real* hopping_real_pristine = new real[number_of_pairs];
  real* hopping_imag_pristine = new real[number_of_pairs];
  real* xx_pristine = new real[number_of_pairs];

  for (int n = 0; n < number_of_atoms; ++n) {
    neighbor_number_pristine[n] = neighbor_number[n];
  }
  for (int m = 0; m < number_of_pairs; ++m) {
    neighbor_list_pristine[m] = neighbor_list[m];
    hopping_real_pristine[m] = hopping_real[m];
    hopping_imag_pristine[m] = hopping_imag[m];
    xx_pristine[m] = xx[m];
  }

  // change parameters
  int number_of_atoms_pristine = number_of_atoms;
  number_of_atoms = number_of_atoms_pristine - number_of_vacancies;
  number_of_pairs = number_of_atoms * max_neighbor;

  // delete old memory
  delete[] neighbor_number;
  delete[] neighbor_list;
  delete[] hopping_real;
  delete[] hopping_imag;
  delete[] xx;

  // allocate new memory
  neighbor_number = new int[number_of_atoms];
  neighbor_list = new int[number_of_pairs];
  hopping_real = new real[number_of_pairs];
  hopping_imag = new real[number_of_pairs];
  xx = new real[number_of_pairs];

  // specify the distribution of the vacancies
  int* is_vacancy = new int[number_of_atoms_pristine];
  specify_vacancies(is_vacancy, number_of_atoms_pristine);

  // find the new indices of the atoms
  int* new_atom_index = new int[number_of_atoms_pristine];
  find_new_atom_index(is_vacancy, new_atom_index, number_of_atoms_pristine);

  // get the new neighbor structure and related data
  int count_atom = 0;
  for (int n = 0; n < number_of_atoms_pristine; ++n) {
    if (is_vacancy[n] == 0) {
      int count_neighbor = 0;
      for (int m = 0; m < neighbor_number_pristine[n]; ++m) {
        int index_old = n * max_neighbor + m;
        int k = neighbor_list_pristine[index_old];
        if (is_vacancy[k] == 0) {
          int index_new = count_atom * max_neighbor + count_neighbor;
          neighbor_list[index_new] = new_atom_index[k];
          hopping_real[index_new] = hopping_real_pristine[index_old];
          hopping_imag[index_new] = hopping_imag_pristine[index_old];
          xx[index_new] = xx_pristine[index_old];
          ++count_neighbor;
        }
      }
      neighbor_number[count_atom] = count_neighbor;
      ++count_atom;
    }
  }

  // free memory
  delete[] neighbor_number_pristine;
  delete[] neighbor_list_pristine;
  delete[] hopping_real_pristine;
  delete[] hopping_imag_pristine;
  delete[] xx_pristine;
  delete[] is_vacancy;
  delete[] new_atom_index;
}

static int find_index(int nx, int ny, int nz, int Nx, int Ny, int Nz, int m, int N_orbital)
{
  if (nx < 0)
    nx += Nx;
  if (nx >= Nx)
    nx -= Nx;
  if (ny < 0)
    ny += Ny;
  if (ny >= Ny)
    ny -= Ny;
  if (nz < 0)
    nz += Nz;
  if (nz >= Nz)
    nz -= Nz;
  return ((nx * Ny + ny) * Nz + nz) * N_orbital + m;
}

void Model::initialize_lattice_model()
{
  std::string filename = input_dir + "/lattice.in";
  print_started_reading(filename);
  std::ifstream input(filename);

  if (!input.is_open()) {
    std::cout << "Could not open " + filename << std::endl;
    exit(1);
  }

  int N_orbital;
  int transport_direction;
  int N_cell[3];
  real lattice_constant[3];

  input >> N_cell[0] >> N_cell[1] >> N_cell[2];
  std::cout << "- Number of cells in the x direction = " << N_cell[0] << std::endl;
  if (N_cell[0] <= 0) {
    std::cout << "Error: Number of cells in the x direction should > 0" << std::endl;
    exit(1);
  }
  std::cout << "- Number of cells in the y direction = " << N_cell[1] << std::endl;
  if (N_cell[1] <= 0) {
    std::cout << "Error: Number of cells in the y direction should > 0" << std::endl;
    exit(1);
  }
  std::cout << "- Number of cells in the z direction = " << N_cell[2] << std::endl;
  if (N_cell[2] <= 0) {
    std::cout << "Error: Number of cells in the z direction should > 0" << std::endl;
    exit(1);
  }

  input >> pbc[0] >> pbc[1] >> pbc[2] >> transport_direction;

  if (pbc[0] == 1) {
    std::cout << "- x direction has periodic boundary" << std::endl;
  } else if (pbc[0] == 0) {
    std::cout << "- x direction has open boundary" << std::endl;
  } else {
    std::cout << "Error: x direction has wrong boundary" << std::endl;
    exit(1);
  }

  if (pbc[1] == 1) {
    std::cout << "- y direction has periodic boundary" << std::endl;
  } else if (pbc[1] == 0) {
    std::cout << "- y direction has open boundary" << std::endl;
  } else {
    std::cout << "Error: y direction has wrong boundary" << std::endl;
    exit(1);
  }

  if (pbc[2] == 1) {
    std::cout << "- z direction has periodic boundary" << std::endl;
  } else if (pbc[2] == 0) {
    std::cout << "- z direction has open boundary" << std::endl;
  } else {
    std::cout << "Error: z direction has wrong boundary" << std::endl;
    exit(1);
  }

  if (transport_direction == 0) {
    std::cout << "- transport in x direction" << std::endl;
  } else if (transport_direction == 1) {
    std::cout << "- transport in y direction" << std::endl;
  } else if (transport_direction == 2) {
    std::cout << "- transport in z direction" << std::endl;
  } else {
    std::cout << "Error: wrong transport direction" << std::endl;
    exit(1);
  }

  if (pbc[transport_direction] != 1) {
    std::cout << "Error: transport direction must be periodic" << std::endl;
    exit(1);
  }

  input >> lattice_constant[0] >> lattice_constant[1] >> lattice_constant[2];

  std::cout << "- lattice constant in x direction = " << lattice_constant[0] << std::endl;
  if (lattice_constant[0] <= 0) {
    std::cout << "Error: lattice constant in x direction < 0" << std::endl;
    exit(1);
  }

  std::cout << "- lattice constant in y direction = " << lattice_constant[1] << std::endl;
  if (lattice_constant[1] <= 0) {
    std::cout << "Error: lattice constant in y direction < 0" << std::endl;
    exit(1);
  }

  std::cout << "- lattice constant in z direction = " << lattice_constant[2] << std::endl;
  if (lattice_constant[2] <= 0) {
    std::cout << "Error: lattice constant in z direction < 0" << std::endl;
    exit(1);
  }

  for (int d = 0; d < 3; ++d)
    box_length[d] = lattice_constant[d] * N_cell[d];
  volume = box_length[0] * box_length[1] * box_length[2];

  input >> N_orbital >> max_neighbor;
  std::cout << "- number of orbitals per cell = " << N_orbital << std::endl;
  if (N_orbital <= 0) {
    std::cout << "Error: number of orbitals per cell should > 0";
    exit(1);
  }

  std::cout << "- maximum number of hoppings per orbital = " << max_neighbor << std::endl;
  if (max_neighbor <= 0) {
    std::cout << "Error: maximum number of hoppings per orbital should > 0";
    exit(1);
  }

  number_of_atoms = N_orbital * N_cell[0] * N_cell[1] * N_cell[2];
  std::cout << "- total number of orbitals = " << number_of_atoms << std::endl;

  number_of_pairs = number_of_atoms * max_neighbor;
  neighbor_number = new int[number_of_atoms];
  neighbor_list = new int[number_of_pairs];
  hopping_real = new real[number_of_pairs];
  hopping_imag = new real[number_of_pairs];
  xx = new real[number_of_pairs];
  potential = new real[number_of_atoms];
  for (int n = 0; n < number_of_atoms; ++n) {
    potential[n] = 0.0;
  }

  // currently, I only need the positions in this case
  if (charge.has) {
    x.resize(number_of_atoms);
    y.resize(number_of_atoms);
    z.resize(number_of_atoms);
  }

  std::vector<real> x_cell, y_cell, z_cell;
  x_cell.resize(N_orbital);
  y_cell.resize(N_orbital);
  z_cell.resize(N_orbital);
  int number_of_hoppings_per_cell = N_orbital * max_neighbor;
  std::vector<std::vector<int>> hopping_index;
  hopping_index.assign(4, std::vector<int>(number_of_hoppings_per_cell, 0));
  std::vector<std::vector<real>> hopping_data;
  hopping_data.assign(2, std::vector<real>(number_of_hoppings_per_cell, 0));

  std::cout << std::endl << "\torbital\tx\ty\tz" << std::endl;
  for (int n = 0; n < N_orbital; ++n) {
    input >> x_cell[n] >> y_cell[n] >> z_cell[n];
    std::cout << "\t" << n << "\t" << x_cell[n] << "\t" << y_cell[n] << "\t" << z_cell[n]
              << std::endl;
  }

  std::vector<int> number_of_hoppings;
  number_of_hoppings.resize(N_orbital);
  for (int m = 0; m < N_orbital; m++) {
    input >> number_of_hoppings[m];
    std::cout << std::endl
              << "- number of hoppings for orbital " << m << " = " << number_of_hoppings[m]
              << std::endl;

    for (int n = 0; n < number_of_hoppings[m]; ++n) {
      int nx, ny, nz, m_neighbor;
      real hopping_real, hopping_imag;
      input >> nx >> ny >> nz >> m_neighbor >> hopping_real >> hopping_imag;

      hopping_index[0][m * max_neighbor + n] = nx;
      hopping_index[1][m * max_neighbor + n] = ny;
      hopping_index[2][m * max_neighbor + n] = nz;
      hopping_index[3][m * max_neighbor + n] = m_neighbor;
      hopping_data[0][m * max_neighbor + n] = hopping_real;
      hopping_data[1][m * max_neighbor + n] = hopping_imag;

      std::cout << "\tH(0,0,0," << m << "; " << nx << "," << ny << "," << nz << "," << m_neighbor
                << ") = " << hopping_real << " + i " << hopping_imag << std::endl;
    }
  }

  for (int nx1 = 0; nx1 < N_cell[0]; ++nx1) {
    for (int ny1 = 0; ny1 < N_cell[1]; ++ny1) {
      for (int nz1 = 0; nz1 < N_cell[2]; ++nz1) {
        for (int m = 0; m < N_orbital; ++m) {
          int n1 = find_index(nx1, ny1, nz1, N_cell[0], N_cell[1], N_cell[2], m, N_orbital);

          // currently, I only need the positions in this case
          if (charge.has) {
            x[n1] = x_cell[m] + lattice_constant[0] * nx1;
            y[n1] = y_cell[m] + lattice_constant[1] * ny1;
            z[n1] = z_cell[m] + lattice_constant[2] * nz1;
          }

          int count = 0;
          for (int i = 0; i < number_of_hoppings[m]; ++i) {
            int neighbor_index = n1 * max_neighbor + count;
            int k = m * max_neighbor + i;

            int nx2 = hopping_index[0][k] + nx1;
            int ny2 = hopping_index[1][k] + ny1;
            int nz2 = hopping_index[2][k] + nz1;
            bool skip_x = !pbc[0] && (nx2 < 0 || nx2 >= N_cell[0]);
            bool skip_y = !pbc[1] && (ny2 < 0 || ny2 >= N_cell[1]);
            bool skip_z = !pbc[2] && (nz2 < 0 || nz2 >= N_cell[2]);
            if (skip_x || skip_y || skip_z)
              continue;

            neighbor_list[neighbor_index] = find_index(
              nx2, ny2, nz2, N_cell[0], N_cell[1], N_cell[2], hopping_index[3][k], N_orbital);

            real x12 =
              lattice_constant[transport_direction] * hopping_index[transport_direction][k];
            x12 += x_cell[hopping_index[3][k]] - x_cell[m];
            xx[neighbor_index] = x12;

            hopping_real[neighbor_index] = hopping_data[0][k];
            hopping_imag[neighbor_index] = hopping_data[1][k];

            ++count;
          }
          neighbor_number[n1] = count;
        }
      }
    }
  }

  if (has_vacancy_disorder) {
    add_vacancies();
  }

  if (anderson.has_disorder) {
    anderson.add_disorder(number_of_atoms, generator, potential);
  }

  if (charge.has) {
    charge.add_impurities(generator, number_of_atoms, box_length, pbc, x, y, z, potential);
  }

  print_finished_reading(filename);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 15/18: sigma.cu
// RELATIVE PATH: lsqt-cuda/sigma.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "hamiltonian.h"
#include "model.h"
#include "sigma.h"
#include "vector.h"
#include <fstream>
#include <iostream>
#define BLOCK_SIZE 256
#define PI 3.141592653589793
//#define LORENTZ // Lorentz damping is not as good as Jackson damping

// Find the Chebyshev moments defined in Eqs. (32-34)
// in [Comput. Phys. Commun.185, 28 (2014)].
// See Algorithm 5 in [Comput. Phys. Commun.185, 28 (2014)].
void find_moments_chebyshev(
  Model& model, Hamiltonian& H, Vector& state_left, Vector& state_right, Vector& output)
{
  int n = model.number_of_atoms;
  int grid_size = (n - 1) / BLOCK_SIZE + 1;

  Vector state_0(state_right), state_1(n), state_2(n);
  Vector inner_product_1(grid_size * model.number_of_moments);

  // <left|right>
  int offset = 0 * grid_size;
  state_0.inner_product_1(n, state_left, inner_product_1, offset);

  // <left|H|right>
  H.apply(state_0, state_1);
  offset = 1 * grid_size;
  state_1.inner_product_1(n, state_left, inner_product_1, offset);

  // <left|T_m(H)|right> (m >= 2)
  for (int m = 2; m < model.number_of_moments; ++m) {
    H.kernel_polynomial(state_0, state_1, state_2);
    offset = m * grid_size;
    state_2.inner_product_1(n, state_left, inner_product_1, offset);
    // permute the pointers; do not need to copy the data
    state_0.swap(state_1);
    state_1.swap(state_2);
  }
  inner_product_1.inner_product_2(n, model.number_of_moments, output);
}

// Jackson damping in Eq. (35) of [Comput. Phys. Commun.185, 28 (2014)].
#ifdef LORENTZ
void apply_damping(Model& model, real* inner_product_real, real* inner_product_imag)
{
  real lambda = 4.0;
  real f1 = sinh(lambda);
  for (int k = 0; k < model.number_of_moments; ++k) {
    real f2 = sinh(lambda * (1.0 - k / model.number_of_moments)) / f1;
    inner_product_real[k] *= f2;
    inner_product_imag[k] *= f2;
  }
}
#else
void apply_damping(Model& model, real* inner_product_real, real* inner_product_imag)
{
  for (int k = 0; k < model.number_of_moments; ++k) {
    real factor = 1.0 / (model.number_of_moments + 1);
    real damping =
      (1 - k * factor) * cos(k * PI * factor) + sin(k * PI * factor) * factor / tan(PI * factor);
    inner_product_real[k] *= damping;
    inner_product_imag[k] *= damping;
  }
}
#endif

// Do the summation in Eqs. (29-31) in [Comput. Phys. Commun.185, 28 (2014)]
void perform_chebyshev_summation(
  Model& model, real* inner_product_real, real* inner_product_imag, real* correlation_function)
{
  for (int step1 = 0; step1 < model.number_of_energy_points; ++step1) {
    real energy_scaled = model.energy[step1] / model.energy_max;
    real chebyshev_0 = 1.0;
    real chebyshev_1 = energy_scaled;
    real chebyshev_2;
    real temp = inner_product_real[1] * chebyshev_1;
    for (int step2 = 2; step2 < model.number_of_moments; ++step2) {
      chebyshev_2 = 2.0 * energy_scaled * chebyshev_1 - chebyshev_0;
      chebyshev_0 = chebyshev_1;
      chebyshev_1 = chebyshev_2;
      temp += inner_product_real[step2] * chebyshev_2;
    }
    temp *= 2.0;
    temp += inner_product_real[0];
    temp *= 2.0 / (PI * model.volume);
    temp /= sqrt(1.0 - energy_scaled * energy_scaled);
    correlation_function[step1] = temp / model.energy_max;
  }
}

// Calculate:
// U(+t) |state> when direction = +1;
// U(-t) |state> when direction = -1.
// See Eq. (36) and Algorithm 6 in [Comput. Phys. Commun.185, 28 (2014)].
void evolve(Model& model, int direction, real time_step_scaled, Hamiltonian& H, Vector& state_in)
{
  int n = model.number_of_atoms;
  Vector state_0(state_in), state_1(n), state_2(n);

  // T_1(H) |psi> = H |psi>
  H.apply(state_in, state_1);

  // |final_state> = c_0 * T_0(H) |psi> + c_1 * T_1(H) |psi>
  real bessel_0 = j0(static_cast<double>(time_step_scaled));
  real bessel_1 = 2.0 * j1(static_cast<double>(time_step_scaled));
  H.chebyshev_01(state_0, state_1, state_in, bessel_0, bessel_1, direction);

  for (int m = 2; m < 1000000; ++m) {
    real bessel_m = jn(m, static_cast<double>(time_step_scaled));
    if (bessel_m < 1.0e-15 && bessel_m > -1.0e-15) {
      break;
    }
    bessel_m *= 2.0;
    int label;
    int m_mod_4 = m % 4;
    if (m_mod_4 == 0) {
      label = 1;
    } else if (m_mod_4 == 2) {
      label = 2;
    } else if ((m_mod_4 == 1 && direction == 1) || (m_mod_4 == 3 && direction == -1)) {
      label = 3;
    } else {
      label = 4;
    }
    H.chebyshev_2(state_0, state_1, state_2, state_in, bessel_m, label);
    // permute the pointers; do not need to copy the data
    state_0.swap(state_1);
    state_1.swap(state_2);
  }
}

// Calculate:
// [X, U(+t)] |state> when direction = +1;
// [U(-t), X] |state> when direction = -1.
// See Eq. (37) and Algorithm 7 in [Comput. Phys. Commun.185, 28 (2014)].
void evolvex(Model& model, int direction, real time_step_scaled, Hamiltonian& H, Vector& state_in)
{
  int n = model.number_of_atoms;
  Vector state_0(state_in), state_0x(n);
  Vector state_1(n), state_1x(n);
  Vector state_2(n), state_2x(n);

  // T_1(H) |psi> = H |psi>
  H.apply(state_in, state_1);

  // [X, T_1(H)] |psi> = J |psi>
  H.apply_commutator(state_in, state_1x);

  // |final_state> = c_1 * [X, T_1(H)] |psi>
  real bessel_1 = 2.0 * j1(static_cast<double>(time_step_scaled));
  H.chebyshev_1x(state_1x, state_in, bessel_1);

  for (int m = 2; m <= 1000000; ++m) {
    real bessel_m = jn(m, static_cast<double>(time_step_scaled));
    if (bessel_m < 1.0e-15 && bessel_m > -1.0e-15) {
      break;
    }
    bessel_m *= 2.0;
    int label;
    int m_mod_4 = m % 4;
    if (m_mod_4 == 1) {
      label = 3;
    } else if (m_mod_4 == 3) {
      label = 4;
    } else if ((m_mod_4 == 0 && direction == 1) || (m_mod_4 == 2 && direction == -1)) {
      label = 1;
    } else {
      label = 2;
    }
    H.chebyshev_2x(
      state_0, state_0x, state_1, state_1x, state_2, state_2x, state_in, bessel_m, label);

    // Permute the pointers; do not need to copy the data
    state_0.swap(state_1);
    state_1.swap(state_2);
    state_0x.swap(state_1x);
    state_1x.swap(state_2x);
  }
}

// calculate the DOS as a function of Fermi energy
// See Algorithm 1 in [Comput. Phys. Commun.185, 28 (2014)].
void find_dos(Model& model, Hamiltonian& H, Vector& random_state, int flag)
{
  Vector inner_product_2(model.number_of_moments);

  real* dos;
  real* inner_product_real;
  real* inner_product_imag;

  dos = new real[model.number_of_energy_points];
  inner_product_real = new real[model.number_of_moments];
  inner_product_imag = new real[model.number_of_moments];

  find_moments_chebyshev(model, H, random_state, random_state, inner_product_2);
  inner_product_2.copy_to_host(inner_product_real, inner_product_imag);

  apply_damping(model, inner_product_real, inner_product_imag);
  perform_chebyshev_summation(model, inner_product_real, inner_product_imag, dos);

  //std::string filename = model.input_dir + ((flag == 0) ? "/dos.out" : "/ldos.out");
  std::string filename = ((flag == 0) ? "./dos.out" : "./ldos.out");
  std::ofstream output(filename, std::ios::app);

  if (!output.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  } else {
    std::cout << "Info: open " + filename <<  " for output " << std::endl;
  }

  for (int n = 0; n < model.number_of_energy_points; ++n) {
    output << dos[n] << " ";
  }
  output << std::endl;
  output.close();

  delete[] inner_product_real;
  delete[] inner_product_imag;
  delete[] dos;
}

// calculate the group velocity, which is sqrt{VAC(t=0)}
// as a function of Fermi energy
void find_vac0(Model& model, Hamiltonian& H, Vector& random_state)
{
  Vector inner_product_2(model.number_of_moments);
  real* inner_product_real;
  real* inner_product_imag;
  real* vac0;
  inner_product_real = new real[model.number_of_moments];
  inner_product_imag = new real[model.number_of_moments];
  vac0 = new real[model.number_of_energy_points];

  Vector state(model.number_of_atoms);
  H.apply_current(random_state, state);
  find_moments_chebyshev(model, H, state, state, inner_product_2);
  inner_product_2.copy_to_host(inner_product_real, inner_product_imag);
  apply_damping(model, inner_product_real, inner_product_imag);
  perform_chebyshev_summation(model, inner_product_real, inner_product_imag, vac0);

  //std::string filename = model.input_dir + "/vac0.out";
  std::string filename = "./vac0.out";
  std::ofstream output(filename, std::ios::app);
  if (!output.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  } else {
    std::cout << "Info: open " + filename <<  " for output " << std::endl;
  }
  for (int n = 0; n < model.number_of_energy_points; ++n) {
    output << vac0[n] << " ";
  }
  output << std::endl;
  output.close();

  delete[] inner_product_real;
  delete[] inner_product_imag;
  delete[] vac0;
}

// calculate the VAC as a function of correlation time and Fermi energy
// See Algorithm 2 in [Comput. Phys. Commun.185, 28 (2014)].
void find_vac(Model& model, Hamiltonian& H, Vector& random_state)
{
  Vector state_left(random_state);
  Vector state_left_copy(model.number_of_atoms);
  Vector state_right(random_state);
  Vector inner_product_2(model.number_of_moments);

  real* inner_product_real;
  real* inner_product_imag;
  real* vac;

  vac = new real[model.number_of_energy_points];
  inner_product_real = new real[model.number_of_moments];
  inner_product_imag = new real[model.number_of_moments];

  H.apply_current(state_left, state_right);

  //std::string filename = model.input_dir + "/vac.out";
  std::string filename = "./vac.out";
  std::ofstream output(filename, std::ios::app);
  if (!output.is_open()) {
    std::cout << "Error: cannot open " << filename << std::endl;
    exit(1);
  } else {
    std::cout << "Info: open " + filename <<  " for output " << std::endl;
  }

  for (int m = 0; m < model.number_of_steps_correlation; ++m) {
    std::cout << "- calculating VAC step " << m << std::endl;
    H.apply_current(state_left, state_left_copy);
    find_moments_chebyshev(model, H, state_right, state_left_copy, inner_product_2);
    inner_product_2.copy_to_host(inner_product_real, inner_product_imag);

    apply_damping(model, inner_product_real, inner_product_imag);
    perform_chebyshev_summation(model, inner_product_real, inner_product_imag, vac);

    for (int n = 0; n < model.number_of_energy_points; ++n) {
      output << vac[n] << " ";
    }
    output << std::endl;

    if (m < model.number_of_steps_correlation - 1) {
      real time_step_scaled = model.time_step[m] * model.energy_max;
      evolve(model, -1, time_step_scaled, H, state_left);
      evolve(model, -1, time_step_scaled, H, state_right);
    }
  }

  output.close();

  delete[] inner_product_real;
  delete[] inner_product_imag;
  delete[] vac;
}

// calculate the MSD as a function of correlation time and Fermi energy
// See Algorithm 3 in [Comput. Phys. Commun.185, 28 (2014)].
void find_msd(Model& model, Hamiltonian& H, Vector& random_state)
{
  Vector state(random_state);
  Vector state_x(random_state);
  Vector state_copy(model.number_of_atoms);
  Vector inner_product_2(model.number_of_moments);

  real* inner_product_real;
  real* inner_product_imag;
  real* msd;

  msd = new real[model.number_of_energy_points];
  inner_product_real = new real[model.number_of_moments];
  inner_product_imag = new real[model.number_of_moments];

  real time_step_scaled = model.time_step[0] * model.energy_max;
  evolve(model, 1, time_step_scaled, H, state);
  evolvex(model, 1, time_step_scaled, H, state_x);

  //std::string filename = model.input_dir + "/msd.out";
  std::string filename = "./msd.out";
  std::ofstream output(filename, std::ios::app);
  if (!output.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  } else {
    std::cout << "Info: open " + filename <<  " for output " << std::endl;
  }

  for (int m = 0; m < model.number_of_steps_correlation; ++m) {
    std::cout << "- calculating MSD step " << m << std::endl;

    find_moments_chebyshev(model, H, state_x, state_x, inner_product_2);
    inner_product_2.copy_to_host(inner_product_real, inner_product_imag);

    apply_damping(model, inner_product_real, inner_product_imag);
    perform_chebyshev_summation(model, inner_product_real, inner_product_imag, msd);

    for (int n = 0; n < model.number_of_energy_points; ++n) {
      output << msd[n] << " ";
    }
    output << std::endl;

    if (m < model.number_of_steps_correlation - 1) {
      time_step_scaled = model.time_step[m + 1] * model.energy_max;

      // update [X, U^m] |phi> to [X, U^(m+1)] |phi>
      state_copy.copy(state);

      evolvex(model, 1, time_step_scaled, H, state_copy);
      evolve(model, 1, time_step_scaled, H, state_x);

      state_x.add(state_copy);

      // update U^m |phi> to U^(m+1) |phi>
      evolve(model, 1, time_step_scaled, H, state);
    }
  }

  output.close();

  delete[] inner_product_real;
  delete[] inner_product_imag;
  delete[] msd;
}

// calculate the spin polarization as a function of correlation time and
// Fermi energy. See Eq. (6) in [Phys. Rev. B 95, 041401(R) (2017)].
void find_spin_polarization(Model& model, Hamiltonian& H, Vector& random_state)
{
  Vector state(random_state);
  Vector state_sz(model.number_of_atoms);
  Vector inner_product_2(model.number_of_moments);

  real* inner_product_real;
  real* inner_product_imag;
  real* S;

  S = new real[model.number_of_energy_points];
  inner_product_real = new real[model.number_of_moments];
  inner_product_imag = new real[model.number_of_moments];

  //std::string filename = model.input_dir + "/S.out";
  std::string filename = "./S.out";
  std::ofstream output(filename , std::ios::app);
  if (!output.is_open()) {
    std::cout << "Error: cannot open " + filename << std::endl;
    exit(1);
  } else {
    std::cout << "Info: open " + filename <<  " for output " << std::endl;
  }

  for (int m = 0; m < model.number_of_steps_correlation; ++m) {
    std::cout << "- calculating spin step " << m << std::endl;

    state_sz.apply_sz(state);

    find_moments_chebyshev(model, H, state, state_sz, inner_product_2);
    inner_product_2.copy_to_host(inner_product_real, inner_product_imag);
    apply_damping(model, inner_product_real, inner_product_imag);
    perform_chebyshev_summation(model, inner_product_real, inner_product_imag, S);

    for (int n = 0; n < model.number_of_energy_points; ++n) {
      output << S[n] << " ";
    }
    output << std::endl;

    if (m < model.number_of_steps_correlation - 1) {
      // update U^m |phi> to U^(m+1) |phi>
      real time_step_scaled = model.time_step[m] * model.energy_max;
      evolve(model, 1, time_step_scaled, H, state);
    }
  }

  output.close();

  delete[] inner_product_real;
  delete[] inner_product_imag;
  delete[] S;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 16/18: sigma.h
// RELATIVE PATH: lsqt-cuda/sigma.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"
class Model;
class Hamiltonian;
class Vector;

void find_dos(Model&, Hamiltonian&, Vector&, int);
void find_vac0(Model&, Hamiltonian&, Vector&);
void find_vac(Model&, Hamiltonian&, Vector&);
void find_msd(Model&, Hamiltonian&, Vector&);
void find_spin_polarization(Model&, Hamiltonian&, Vector&);



////////////////////////////////////////////////////////////////////////////////
// FILE 17/18: vector.cu
// RELATIVE PATH: lsqt-cuda/vector.cu
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#include "vector.h"
#include <string.h>    // memcpy
#define BLOCK_SIZE 256

#ifndef CPU_ONLY
__global__ void gpu_set_zero(int number_of_elements, 
  real* __restrict__ g_state_real, 
  real* __restrict__ g_state_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < number_of_elements) {
    g_state_real[n] = 0;
    g_state_imag[n] = 0;
  }
}
#else
void cpu_set_zero(int number_of_elements, real* g_state_real, real* g_state_imag)
{
  for (int n = 0; n < number_of_elements; ++n) {
    g_state_real[n] = 0;
    g_state_imag[n] = 0;
  }
}
#endif

#ifndef CPU_ONLY
void Vector::initialize_gpu(int n)
{
  this->n = n;
  array_size = n * sizeof(real);
  CHECK(cudaMalloc((void**)&real_part, array_size));
  CHECK(cudaMalloc((void**)&imag_part, array_size));
}
#else
void Vector::initialize_cpu(int n)
{
  this->n = n;
  array_size = n * sizeof(real);
  real_part = new real[n];
  imag_part = new real[n];
}
#endif

Vector::Vector(int n)
{
#ifndef CPU_ONLY
  initialize_gpu(n);
  gpu_set_zero<<<(n - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(n, real_part, imag_part);
  CHECK(cudaGetLastError());
#else
  initialize_cpu(n);
  cpu_set_zero(n, real_part, imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_copy_state(
  const int N,
  const real* __restrict__ in_real,
  const real* __restrict__ in_imag, 
        real* __restrict__ out_real, 
        real* __restrict__ out_imag)
{
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n < N) {
    out_real[n] = in_real[n];
    out_imag[n] = in_imag[n];
  }
}
#else
void cpu_copy_state(int N, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int n = 0; n < N; ++n) {
    out_real[n] = in_real[n];
    out_imag[n] = in_imag[n];
  }
}
#endif

Vector::Vector(Vector& original)
{
  // Just teach myself: one can access private members of another instance
  // of the class from within the class
#ifndef CPU_ONLY
  initialize_gpu(original.n);
  gpu_copy_state<<<(n - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
    n, original.real_part, original.imag_part, real_part, imag_part);
  CHECK(cudaGetLastError());
#else
  initialize_cpu(original.n);
  cpu_copy_state(n, original.real_part, original.imag_part, real_part, imag_part);
#endif
}

Vector::~Vector()
{
#ifndef CPU_ONLY
  CHECK(cudaFree(real_part));
  CHECK(cudaFree(imag_part));
#else
  delete[] real_part;
  delete[] imag_part;
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_add_state(
  const int n, 
  const real*__restrict__ in_real,
  const real*__restrict__ in_imag, 
        real*__restrict__ out_real, 
        real*__restrict__ out_imag)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out_real[i] += in_real[i];
    out_imag[i] += in_imag[i];
  }
}
#else
void cpu_add_state(int n, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int i = 0; i < n; ++i) {
    out_real[i] += in_real[i];
    out_imag[i] += in_imag[i];
  }
}
#endif

void Vector::add(Vector& other)
{
#ifndef CPU_ONLY
  gpu_add_state<<<(n - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_add_state(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

void Vector::copy(Vector& other)
{
#ifndef CPU_ONLY
  gpu_copy_state<<<(n - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_copy_state(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_apply_sz(
  const int n, 
  const real* __restrict__ in_real, 
  const real* __restrict__ in_imag, 
        real* __restrict__ out_real, 
        real* __restrict__ out_imag)
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    if (i % 2 == 0) {
      out_real[i] = in_real[i];
      out_imag[i] = in_imag[i];
    } else {
      out_real[i] = -in_real[i];
      out_imag[i] = -in_imag[i];
    }
  }
}
#else
void cpu_apply_sz(int n, real* in_real, real* in_imag, real* out_real, real* out_imag)
{
  for (int i = 0; i < n; ++i) {
    if (i % 2 == 0) {
      out_real[i] = in_real[i];
      out_imag[i] = in_imag[i];
    } else {
      out_real[i] = -in_real[i];
      out_imag[i] = -in_imag[i];
    }
  }
}
#endif

void Vector::apply_sz(Vector& other)
{
#ifndef CPU_ONLY
  gpu_apply_sz<<<(n - 1) / BLOCK_SIZE + 1, BLOCK_SIZE>>>(
    n, other.real_part, other.imag_part, real_part, imag_part);
  CHECK(cudaGetLastError());
#else
  cpu_apply_sz(n, other.real_part, other.imag_part, real_part, imag_part);
#endif
}

void Vector::copy_from_host(real* other_real, real* other_imag)
{
#ifndef CPU_ONLY
  CHECK(cudaMemcpy(real_part, other_real, array_size, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(imag_part, other_imag, array_size, cudaMemcpyHostToDevice));
#else
  memcpy(real_part, other_real, array_size);
  memcpy(imag_part, other_imag, array_size);
#endif
}

void Vector::copy_to_host(real* target_real, real* target_imag)
{
#ifndef CPU_ONLY
  CHECK(cudaMemcpy(target_real, real_part, array_size, cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(target_imag, imag_part, array_size, cudaMemcpyDeviceToHost));
#else
  memcpy(target_real, real_part, array_size);
  memcpy(target_imag, imag_part, array_size);
#endif
}

void Vector::swap(Vector& other)
{
  real* tmp_real = real_part;
  real* tmp_imag = imag_part;
  real_part = other.real_part, imag_part = other.imag_part;
  other.real_part = tmp_real;
  other.imag_part = tmp_imag;
}

#ifndef CPU_ONLY
__device__ void warp_reduce(volatile real* s, int t)
{
  real v = s[t];
  v += s[t + 32];   __syncwrap();
  s[t] = v;         __syncwrap();
  v += s[t + 16];   __syncwrap();
  s[t] = v;         __syncwrap();
  v += s[t + 8];    __syncwrap();
  s[t] = v;         __syncwrap();
  v += s[t + 4];    __syncwrap();
  s[t] = v;         __syncwrap();
  v += s[t + 2];    __syncwrap();
  s[t] = v;         __syncwrap();
  v += s[t + 1];    __syncwrap();
  s[t] = v;
}
#endif

#ifndef CPU_ONLY
__global__ void gpu_find_inner_product_1(
  const int number_of_atoms,
  const real* __restrict__ g_final_state_real,
  const real* __restrict__ g_final_state_imag,
  const real* __restrict__ g_random_state_real,
  const real* __restrict__ g_random_state_imag,
        real* __restrict__ g_inner_product_real,
        real* __restrict__ g_inner_product_imag,
  const int g_offset)
{
  int tid = threadIdx.x;
  int n = blockIdx.x * blockDim.x + tid;
  int m;
  real a, b, c, d;
  __shared__ real s_data_real[BLOCK_SIZE];
  __shared__ real s_data_imag[BLOCK_SIZE];
  s_data_real[tid] = 0.0;
  s_data_imag[tid] = 0.0;

  if (n < number_of_atoms) {
    a = g_final_state_real[n];
    b = g_final_state_imag[n];
    c = g_random_state_real[n];
    d = g_random_state_imag[n];
    s_data_real[tid] = (a * c + b * d);
    s_data_imag[tid] = (b * c - a * d);
  }
  __syncthreads();

/*
  if (tid < 256) {
    m = tid + 256;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
*/

  if (tid < 128) {
    m = tid + 128;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 64) {
    m = tid + 64;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 32) {
    warp_reduce(s_data_real, tid);
    warp_reduce(s_data_imag, tid);
  }
  if (tid == 0) {
    g_inner_product_real[blockIdx.x + g_offset] = s_data_real[0];
    g_inner_product_imag[blockIdx.x + g_offset] = s_data_imag[0];
  }
}
#else
void cpu_find_inner_product_1(
  int grid_size,
  int number_of_atoms,
  real* g_final_state_real,
  real* g_final_state_imag,
  real* g_random_state_real,
  real* g_random_state_imag,
  real* g_inner_product_real,
  real* g_inner_product_imag,
  int g_offset)
{
  for (int m = 0; m < grid_size; ++m) {
    real s_data_real = 0.0;
    real s_data_imag = 0.0;
    for (int k = 0; k < BLOCK_SIZE; ++k) {
      int n = m * BLOCK_SIZE + k;
      if (n < number_of_atoms) {
        real a = g_final_state_real[n];
        real b = g_final_state_imag[n];
        real c = g_random_state_real[n];
        real d = g_random_state_imag[n];
        s_data_real += (a * c + b * d);
        s_data_imag += (b * c - a * d);
      }
    }
    g_inner_product_real[m + g_offset] = s_data_real;
    g_inner_product_imag[m + g_offset] = s_data_imag;
  }
}
#endif

void Vector::inner_product_1(int number_of_atoms, Vector& other, Vector& target, int offset)
{
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE + 1;
#ifndef CPU_ONLY
  gpu_find_inner_product_1<<<grid_size, BLOCK_SIZE>>>(
    number_of_atoms, real_part, imag_part, other.real_part, other.imag_part, target.real_part,
    target.imag_part, offset);
  CHECK(cudaGetLastError());
#else
  cpu_find_inner_product_1(
    grid_size, number_of_atoms, real_part, imag_part, other.real_part, other.imag_part,
    target.real_part, target.imag_part, offset);
#endif
}

#ifndef CPU_ONLY
__global__ void gpu_find_inner_product_2(
  const int number_of_atoms,
  const real* __restrict__ g_inner_product_1_real,
  const real* __restrict__ g_inner_product_1_imag,
        real* __restrict__ g_inner_product_2_real,
        real* __restrict__ g_inner_product_2_imag)
{
  //<<<para.number_of_energy_points, BLOCK_SIZE)>>>
  int tid = threadIdx.x;
  int patch, n, m;

  __shared__ real s_data_real[BLOCK_SIZE];
  __shared__ real s_data_imag[BLOCK_SIZE];
  s_data_real[tid] = 0.0;
  s_data_imag[tid] = 0.0;
  int number_of_blocks = (number_of_atoms - 1) / BLOCK_SIZE + 1;
  int number_of_patches = (number_of_blocks - 1) / BLOCK_SIZE + 1;

  for (patch = 0; patch < number_of_patches; ++patch) {
    n = tid + patch * BLOCK_SIZE;
    if (n < number_of_blocks) {
      m = blockIdx.x * number_of_blocks + n;
      s_data_real[tid] += g_inner_product_1_real[m];
      s_data_imag[tid] += g_inner_product_1_imag[m];
    }
  }
  __syncthreads();

/*
  if (tid < 256) {
    m = tid + 256;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
*/

  if (tid < 128) {
    m = tid + 128;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 64) {
    m = tid + 64;
    s_data_real[tid] += s_data_real[m];
    s_data_imag[tid] += s_data_imag[m];
  }
  __syncthreads();
  if (tid < 32) {
    warp_reduce(s_data_real, tid);
    warp_reduce(s_data_imag, tid);
  }
  if (tid == 0) {
    g_inner_product_2_real[blockIdx.x] = s_data_real[0];
    g_inner_product_2_imag[blockIdx.x] = s_data_imag[0];
  }
}
#else
void cpu_find_inner_product_2(
  int number_of_moments,
  int grid_size,
  real* g_inner_product_1_real,
  real* g_inner_product_1_imag,
  real* g_inner_product_2_real,
  real* g_inner_product_2_imag)
{
  for (int m = 0; m < number_of_moments; ++m) {
    real s_data_real = 0.0;
    real s_data_imag = 0.0;
    for (int k = 0; k < grid_size; ++k) {
      int n = m * grid_size + k;
      s_data_real += g_inner_product_1_real[n];
      s_data_imag += g_inner_product_1_imag[n];
    }
    g_inner_product_2_real[m] = s_data_real;
    g_inner_product_2_imag[m] = s_data_imag;
  }
}
#endif

void Vector::inner_product_2(int number_of_atoms, int number_of_moments, Vector& target)
{
#ifndef CPU_ONLY
  gpu_find_inner_product_2<<<number_of_moments, BLOCK_SIZE>>>(
    number_of_atoms, real_part, imag_part, target.real_part, target.imag_part);
  CHECK(cudaGetLastError());
#else
  int grid_size = (number_of_atoms - 1) / BLOCK_SIZE + 1;
  cpu_find_inner_product_2(
    number_of_moments, grid_size, real_part, imag_part, target.real_part, target.imag_part);
#endif
}



////////////////////////////////////////////////////////////////////////////////
// FILE 18/18: vector.h
// RELATIVE PATH: lsqt-cuda/vector.h
////////////////////////////////////////////////////////////////////////////////

/*
    Copyright 2017 Zheyong Fan, Ville Vierimaa, and Ari Harju

    This file is part of GPUQT.

    GPUQT is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    GPUQT is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with GPUQT.  If not, see <http://www.gnu.org/licenses/>.
*/

#pragma once
#include "common.h"

class Vector
{
public:
  Vector(int n);
  Vector(Vector& original);
  ~Vector();

  void add(Vector& other);
  void copy(Vector& other);
  void apply_sz(Vector& other);
  void copy_from_host(real* other_real, real* other_imag);
  void copy_to_host(real* target_real, real* target_imag);
  void swap(Vector& other);
  void inner_product_1(int, Vector& other, Vector& target, int offset);
  void inner_product_2(int, int, Vector& target);

  real* real_part;
  real* imag_part;

private:
  void initialize_gpu(int n);
  void initialize_cpu(int n);
  int n;
  int array_size;
};


