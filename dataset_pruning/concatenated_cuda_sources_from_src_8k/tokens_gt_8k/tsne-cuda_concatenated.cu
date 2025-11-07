================================================================================
PROGRAM: tsne-cuda
SOURCE FILES: 27
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/27: apply_forces.cu
// RELATIVE PATH: tsne-cuda/apply_forces.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
    Apply forces to the points with momentum, exaggeration, etc.
*/

#include "apply_forces.h"

/******************************************************************************/
/*** advance bodies ***********************************************************/
/******************************************************************************/
// Edited to add momentum, repulsive, attr forces, etc.
__global__ void IntegrationKernel(
    volatile float* __restrict__ points,        // num_points * 2
    volatile float* __restrict__ attr_forces,   // num_points * 2
    volatile float* __restrict__ rep_forces,    // num_points * 2
    volatile float* __restrict__ gains,         // num_points * 2
    volatile float* __restrict__ old_forces,    // num_points * 2
    const float eta,
    const float normalization,
    const float momentum,
    const float exaggeration,
    const int   num_points)
{
    int tid;
    float dx, dy, ux, uy, gx, gy;

    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if ( tid < num_points) {
        ux = old_forces[tid];
        uy = old_forces[tid + num_points];
        gx = gains[tid];
        gy = gains[tid + num_points];
        dx = exaggeration * attr_forces[tid]              - (rep_forces[tid]              / normalization);
        dy = exaggeration * attr_forces[tid + num_points] - (rep_forces[tid + num_points] / normalization);

        gx = (signbit(dx) != signbit(ux)) ? gx + 0.2f : gx * 0.8f;
        gy = (signbit(dy) != signbit(uy)) ? gy + 0.2f : gy * 0.8f;
        gx = (gx < 0.01f) ? 0.01f : gx;
        gy = (gy < 0.01f) ? 0.01f : gy;

        ux = momentum * ux - eta * gx * dx;
        uy = momentum * uy - eta * gy * dy;

        points[tid] += ux;
        points[tid + num_points] += uy;

        attr_forces[tid]              = 0.0f;
        attr_forces[tid + num_points] = 0.0f;
        rep_forces[tid]               = 0.0f;
        rep_forces[tid + num_points]  = 0.0f;
        old_forces[tid]               = ux;
        old_forces[tid + num_points]  = uy;
        gains[tid]                    = gx;
        gains[tid + num_points]       = gy;
    }
}

void tsne::ApplyForces(
    thrust::device_vector<float>& points,
    thrust::device_vector<float>& attr_forces,
    thrust::device_vector<float>& rep_forces,
    thrust::device_vector<float>& gains,
    thrust::device_vector<float>& old_forces,
    const float eta,
    const float normalization,
    const float momentum,
    const float exaggeration,
    const int   num_points)
{
    const int BLOCKSIZE = 256; //1024;
    const int NBLOCKS = iDivUp(num_points, BLOCKSIZE);

    IntegrationKernel<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(points.data()),
        thrust::raw_pointer_cast(attr_forces.data()),
        thrust::raw_pointer_cast(rep_forces.data()),
        thrust::raw_pointer_cast(gains.data()),
        thrust::raw_pointer_cast(old_forces.data()),
        eta,
        normalization,
        momentum,
        exaggeration,
        num_points
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/27: apply_forces.h
// RELATIVE PATH: tsne-cuda/apply_forces.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Kernels for applying t-SNE forces with momentum.
 *
 * @file apply_forces.cu
 * @author Roshan Rao
 * @date 2018-05-08
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_KERNELS_APPLY_FORCES_H_
#define SRC_INCLUDE_KERNELS_APPLY_FORCES_H_

#include "common.h"
#include "options.h"
#include "cuda_utils.h"

namespace tsne {

void ApplyForces(
    thrust::device_vector<float>& points,
    thrust::device_vector<float>& attr_forces,
    thrust::device_vector<float>& rep_forces,
    thrust::device_vector<float>& gains,
    thrust::device_vector<float>& old_forces,
    const float eta,
    const float normalization,
    const float momentum,
    const float exaggeration,
    const int num_points);

}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/27: attr_forces.cu
// RELATIVE PATH: tsne-cuda/attr_forces.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// TODO: add copyright

/*
    Compute unnormalized attractive force for barnes-hut approximation of t-SNE.

    Attractive force is given by pij*qij.
*/

#include "attr_forces.h"

__global__ void ComputePijxQijKernelV3(
          float* __restrict__ workspace_x,
          float* __restrict__ workspace_y,
    const float* __restrict__ pij,
    const int*   __restrict__ pij_ind,
    const float* __restrict__ points,
    const int num_points,
    const int num_neighbors)
{
    int tid, i, j;
    float ix, iy, jx, jy, dx, dy, pijqij;
    tid = threadIdx.x + blockIdx.x * blockDim.x; // This is the location in the pij matrix
    if (tid >= num_points * num_neighbors)
        return;

    i = tid / num_neighbors;
    j = pij_ind[tid];

    ix = points[i];
    iy = points[num_points + i];
    jx = points[j];
    jy = points[num_points + j];
    dx = ix - jx; // X distance
    dy = iy - jy; // Y distance
    pijqij = pij[tid] / (1 + dx * dx + dy * dy);

    workspace_x[tid] = pijqij * dx;
    workspace_y[tid] = pijqij * dy;
}

__global__ void reduce_sum_kernel(
          float* __restrict__ attractive_forces,
    const float* __restrict__ workspace_x,
    const float* __restrict__ workspace_y,
    const int num_points,
    const int num_neighbors)
{
    int tid, jend, j;
    float acc_x, acc_y;
    tid = threadIdx.x + blockIdx.x * blockDim.x; // This is the location in the pij matrix
    if (tid >= num_points)
        return;

    acc_x = 0.0f;
    acc_y = 0.0f;
    jend = (tid + 1) * num_neighbors;
    for (j = tid * num_neighbors; j < jend; j++)
    {
        acc_x += workspace_x[j];
        acc_y += workspace_y[j];
    }

    attractive_forces[tid] = acc_x;
    attractive_forces[num_points + tid] = acc_y;
}

void tsne::ComputeAttractiveForcesV3(
    thrust::device_vector<float>& attractive_forces,
    thrust::device_vector<float>& pij_device,
    thrust::device_vector<int>&   pij_indices_device,
    thrust::device_vector<float>& pij_workspace_device,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& ones_vec,
    const int num_points,
    const int num_neighbors)
{
    const int BLOCKSIZE1 = 256; // 1024;
    const int NBLOCKS1 = iDivUp(num_points * num_neighbors, BLOCKSIZE1);

    ComputePijxQijKernelV3<<<NBLOCKS1, BLOCKSIZE1>>>(
        thrust::raw_pointer_cast(pij_workspace_device.data()),                              // workspace x
        thrust::raw_pointer_cast(pij_workspace_device.data()) + num_points * num_neighbors, // workspace y
        thrust::raw_pointer_cast(pij_device.data()),
        thrust::raw_pointer_cast(pij_indices_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        num_points,
        num_neighbors
    );
    CUDA_CHECK_LAST_ERROR()

    const int BLOCKSIZE2 = 256;
    const int NBLOCKS2 = iDivUp(num_points, BLOCKSIZE2);

    reduce_sum_kernel<<<NBLOCKS2, BLOCKSIZE2>>>(
        thrust::raw_pointer_cast(attractive_forces.data()),
        thrust::raw_pointer_cast(pij_workspace_device.data()),                              // workspace x
        thrust::raw_pointer_cast(pij_workspace_device.data()) + num_points * num_neighbors, // workspace y
        num_points,
        num_neighbors
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/27: attr_forces.h
// RELATIVE PATH: tsne-cuda/attr_forces.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Kernels for computing t-SNE attractive forces with nearest neighbor approximation.
 *
 * @file apply_forces.cu
 * @author Roshan Rao
 * @date 2018-05-08
 * Copyright (c) 2018, Regents of the University of California
 */
#ifndef SRC_INCLUDE_KERNELS_ATTR_FORCES_H_
#define SRC_INCLUDE_KERNELS_ATTR_FORCES_H_

#include "common.h"
#include "options.h"
#include "cuda_utils.h"
#include "debug_utils.h"

namespace tsne
{

void ComputeAttractiveForcesV3(
    thrust::device_vector<float>& attr_forces,
    thrust::device_vector<float>& pij_device,
    thrust::device_vector<int>&   pij_indices_device,
    thrust::device_vector<float>& pij_workspace_device,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& ones_vec,
    const int num_points,
    const int num_neighbors);

} // namespace tsne

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/27: common.h
// RELATIVE PATH: tsne-cuda/common.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Common includes for the Cuda-TSNE project
 *
 * @file common.h
 * @author David Chan
 * @date 2018-04-04
 */

 #ifndef COMMON_H
 #define COMMON_H

// Includes
#include <cuda_runtime.h>

// Thrust includes
#include <thrust/host_vector.h>
#include <thrust/device_vector.h>
#include <thrust/generate.h>
#include <thrust/reduce.h>
#include <thrust/functional.h>
#include <thrust/random.h>
#include <thrust/sequence.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <thrust/iterator/permutation_iterator.h>
#include <thrust/iterator/constant_iterator.h>
#include <thrust/functional.h>
#include <thrust/fill.h>
#include <thrust/gather.h>
#include <thrust/sort.h>

// C Library includes
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <float.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>

// C++ Library includes
#include <random>
#include <stdexcept>
#include <iostream>
#include <fstream>
#include <vector>
#include <numeric>
#include <algorithm>
#include <iomanip>
#include <cmath>

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/27: cuda_utils.cu
// RELATIVE PATH: tsne-cuda/cuda_utils.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Utility/Error Checking code.
 *
 * @file cuda_utils.cu
 * @date 2018-04-04
 * Copyright (C) 2012-2017 Orange Owl Solutions.
 */


 /*
 CUDA Utilities - Utilities for high performance CPUs/C/C++ and GPUs/CUDA computing library.

    Copyright (C) 2012-2017 Orange Owl Solutions.


    CUDA Utilities is free software: you can redistribute it and/or modify
    it under the terms of the Lesser GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    CUDA Utilities is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    Lesser GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Bluebird Library.  If not, see <http://www.gnu.org/licenses/>.


    For any request, question or bug reporting please visit http://www.orangeowlsolutions.com/
    or send an e-mail to: info@orangeowlsolutions.com
*/

#include "cuda_utils.h"

/*******************/
/* iDivUp FUNCTION */
/*******************/
//extern "C" int iDivUp(int a, int b){ return ((a % b) != 0) ? (a / b + 1) : (a / b); }
__host__ __device__ int iDivUp(int a, int b) { return ((a % b) != 0) ? (a / b + 1) : (a / b); }

/********************/
/* CUDA ERROR CHECK */
/********************/
// --- Credit to http://stackoverflow.com/questions/14038589/what-is-the-canonical-way-to-check-for-errors-using-the-cuda-runtime-api
void gpuAssert(cudaError_t code, const char *file, int line, bool abort = true)
{
	if (code != cudaSuccess)
	{
		fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
		if (abort) { exit(code); }
	}
}

extern "C" void GpuErrorCheck(cudaError_t ans) { gpuAssert((ans), __FILE__, __LINE__); }

/// END OF CUDA UTILITIES



////////////////////////////////////////////////////////////////////////////////
// FILE 7/27: cuda_utils.h
// RELATIVE PATH: tsne-cuda/cuda_utils.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Utility/Error Checking code.
 *
 * @file cuda_utils.cu
 * @date 2018-04-04
 * Copyright (C) 2012-2017 Orange Owl Solutions.
 */

 /*
 CUDA Utilities - Utilities for high performance CPUs/C/C++ and GPUs/CUDA computing library.

    Copyright (C) 2012-2017 Orange Owl Solutions.


    CUDA Utilities is free software: you can redistribute it and/or modify
    it under the terms of the Lesser GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    CUDA Utilities is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    Lesser GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Bluebird Library.  If not, see <http://www.gnu.org/licenses/>.


    For any request, question or bug reporting please visit http://www.orangeowlsolutions.com/
    or send an e-mail to: info@orangeowlsolutions.com
*/


#ifndef CUDA_UTILITIES_CUH
#define CUDA_UTILITIES_CUH

#include "common.h"

__host__ __device__ int iDivUp(int, int);
extern "C" void GpuErrorCheck(cudaError_t ans);

#define CUDA_CHECK_LAST_ERROR() {                                           \
    if( cudaSuccess != cudaGetLastError()) {                                \
        fprintf(stderr, "Cuda error in file '%s' in line %i : %s.\n",       \
            __FILE__, __LINE__, cudaGetErrorString( cudaGetLastError() ) ); \
        exit(EXIT_FAILURE);                                                 \
    }                                                                       \
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/27: cxxopts.hpp
// RELATIVE PATH: tsne-cuda/cxxopts.hpp
////////////////////////////////////////////////////////////////////////////////

/*

Copyright (c) 2014, 2015, 2016, 2017 Jarryd Beck

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.

*/

#ifndef CXXOPTS_HPP_INCLUDED
#define CXXOPTS_HPP_INCLUDED

#include <cctype>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include <algorithm>

#if defined(__GNUC__) && !defined(__clang__)
#  if (__GNUC__ * 10 + __GNUC_MINOR__) < 49
#    define CXXOPTS_NO_REGEX true
#  endif
#endif

#ifndef CXXOPTS_NO_REGEX
#  include <regex>
#endif  // CXXOPTS_NO_REGEX

// Nonstandard before C++17, which is coincidentally what we also need for <optional>
#ifdef __has_include
#  if __has_include(<optional>)
#include <optional>
#    ifdef __cpp_lib_optional
#      define CXXOPTS_HAS_OPTIONAL
#    endif
#  endif
#endif

#if __cplusplus >= 201603L
#define CXXOPTS_NODISCARD [[nodiscard]]
#else
#define CXXOPTS_NODISCARD
#endif

#ifndef CXXOPTS_VECTOR_DELIMITER
#define CXXOPTS_VECTOR_DELIMITER ','
#endif

#define CXXOPTS__VERSION_MAJOR 3
#define CXXOPTS__VERSION_MINOR 0
#define CXXOPTS__VERSION_PATCH 0

#if (__GNUC__ < 10 || (__GNUC__ == 10 && __GNUC_MINOR__ < 1)) && __GNUC__ >= 6
  #define CXXOPTS_NULL_DEREF_IGNORE
#endif

namespace cxxopts
{
  static constexpr struct {
    uint8_t major, minor, patch;
  } version = {
    CXXOPTS__VERSION_MAJOR,
    CXXOPTS__VERSION_MINOR,
    CXXOPTS__VERSION_PATCH
  };
} // namespace cxxopts

//when we ask cxxopts to use Unicode, help strings are processed using ICU,
//which results in the correct lengths being computed for strings when they
//are formatted for the help output
//it is necessary to make sure that <unicode/unistr.h> can be found by the
//compiler, and that icu-uc is linked in to the binary.

#ifdef CXXOPTS_USE_UNICODE
#include <unicode/unistr.h>

namespace cxxopts
{
  using String = icu::UnicodeString;

  inline
  String
  toLocalString(std::string s)
  {
    return icu::UnicodeString::fromUTF8(std::move(s));
  }

#if defined(__GNUC__)
// GNU GCC with -Weffc++ will issue a warning regarding the upcoming class, we want to silence it:
// warning: base class 'class std::enable_shared_from_this<cxxopts::Value>' has accessible non-virtual destructor
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#pragma GCC diagnostic ignored "-Weffc++"
// This will be ignored under other compilers like LLVM clang.
#endif
  class UnicodeStringIterator : public
    std::iterator<std::forward_iterator_tag, int32_t>
  {
    public:

    UnicodeStringIterator(const icu::UnicodeString* string, int32_t pos)
    : s(string)
    , i(pos)
    {
    }

    value_type
    operator*() const
    {
      return s->char32At(i);
    }

    bool
    operator==(const UnicodeStringIterator& rhs) const
    {
      return s == rhs.s && i == rhs.i;
    }

    bool
    operator!=(const UnicodeStringIterator& rhs) const
    {
      return !(*this == rhs);
    }

    UnicodeStringIterator&
    operator++()
    {
      ++i;
      return *this;
    }

    UnicodeStringIterator
    operator+(int32_t v)
    {
      return UnicodeStringIterator(s, i + v);
    }

    private:
    const icu::UnicodeString* s;
    int32_t i;
  };
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

  inline
  String&
  stringAppend(String&s, String a)
  {
    return s.append(std::move(a));
  }

  inline
  String&
  stringAppend(String& s, size_t n, UChar32 c)
  {
    for (size_t i = 0; i != n; ++i)
    {
      s.append(c);
    }

    return s;
  }

  template <typename Iterator>
  String&
  stringAppend(String& s, Iterator begin, Iterator end)
  {
    while (begin != end)
    {
      s.append(*begin);
      ++begin;
    }

    return s;
  }

  inline
  size_t
  stringLength(const String& s)
  {
    return s.length();
  }

  inline
  std::string
  toUTF8String(const String& s)
  {
    std::string result;
    s.toUTF8String(result);

    return result;
  }

  inline
  bool
  empty(const String& s)
  {
    return s.isEmpty();
  }
}

namespace std
{
  inline
  cxxopts::UnicodeStringIterator
  begin(const icu::UnicodeString& s)
  {
    return cxxopts::UnicodeStringIterator(&s, 0);
  }

  inline
  cxxopts::UnicodeStringIterator
  end(const icu::UnicodeString& s)
  {
    return cxxopts::UnicodeStringIterator(&s, s.length());
  }
}

//ifdef CXXOPTS_USE_UNICODE
#else

namespace cxxopts
{
  using String = std::string;

  template <typename T>
  T
  toLocalString(T&& t)
  {
    return std::forward<T>(t);
  }

  inline
  size_t
  stringLength(const String& s)
  {
    return s.length();
  }

  inline
  String&
  stringAppend(String&s, const String& a)
  {
    return s.append(a);
  }

  inline
  String&
  stringAppend(String& s, size_t n, char c)
  {
    return s.append(n, c);
  }

  template <typename Iterator>
  String&
  stringAppend(String& s, Iterator begin, Iterator end)
  {
    return s.append(begin, end);
  }

  template <typename T>
  std::string
  toUTF8String(T&& t)
  {
    return std::forward<T>(t);
  }

  inline
  bool
  empty(const std::string& s)
  {
    return s.empty();
  }
} // namespace cxxopts

//ifdef CXXOPTS_USE_UNICODE
#endif

namespace cxxopts
{
  namespace
  {
#ifdef _WIN32
    const std::string LQUOTE("\'");
    const std::string RQUOTE("\'");
#else
    const std::string LQUOTE("‘");
    const std::string RQUOTE("’");
#endif
  } // namespace

#if defined(__GNUC__)
// GNU GCC with -Weffc++ will issue a warning regarding the upcoming class, we want to silence it:
// warning: base class 'class std::enable_shared_from_this<cxxopts::Value>' has accessible non-virtual destructor
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#pragma GCC diagnostic ignored "-Weffc++"
// This will be ignored under other compilers like LLVM clang.
#endif
  class Value : public std::enable_shared_from_this<Value>
  {
    public:

    virtual ~Value() = default;

    virtual
    std::shared_ptr<Value>
    clone() const = 0;

    virtual void
    parse(const std::string& text) const = 0;

    virtual void
    parse() const = 0;

    virtual bool
    has_default() const = 0;

    virtual bool
    is_container() const = 0;

    virtual bool
    has_implicit() const = 0;

    virtual std::string
    get_default_value() const = 0;

    virtual std::string
    get_implicit_value() const = 0;

    virtual std::shared_ptr<Value>
    default_value(const std::string& value) = 0;

    virtual std::shared_ptr<Value>
    implicit_value(const std::string& value) = 0;

    virtual std::shared_ptr<Value>
    no_implicit_value() = 0;

    virtual bool
    is_boolean() const = 0;
  };
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
  class OptionException : public std::exception
  {
    public:
    explicit OptionException(std::string  message)
    : m_message(std::move(message))
    {
    }

    CXXOPTS_NODISCARD
    const char*
    what() const noexcept override
    {
      return m_message.c_str();
    }

    private:
    std::string m_message;
  };

  class OptionSpecException : public OptionException
  {
    public:

    explicit OptionSpecException(const std::string& message)
    : OptionException(message)
    {
    }
  };

  class OptionParseException : public OptionException
  {
    public:
    explicit OptionParseException(const std::string& message)
    : OptionException(message)
    {
    }
  };

  class option_exists_error : public OptionSpecException
  {
    public:
    explicit option_exists_error(const std::string& option)
    : OptionSpecException("Option " + LQUOTE + option + RQUOTE + " already exists")
    {
    }
  };

  class invalid_option_format_error : public OptionSpecException
  {
    public:
    explicit invalid_option_format_error(const std::string& format)
    : OptionSpecException("Invalid option format " + LQUOTE + format + RQUOTE)
    {
    }
  };

  class option_syntax_exception : public OptionParseException {
    public:
    explicit option_syntax_exception(const std::string& text)
    : OptionParseException("Argument " + LQUOTE + text + RQUOTE +
        " starts with a - but has incorrect syntax")
    {
    }
  };

  class option_not_exists_exception : public OptionParseException
  {
    public:
    explicit option_not_exists_exception(const std::string& option)
    : OptionParseException("Option " + LQUOTE + option + RQUOTE + " does not exist")
    {
    }
  };

  class missing_argument_exception : public OptionParseException
  {
    public:
    explicit missing_argument_exception(const std::string& option)
    : OptionParseException(
        "Option " + LQUOTE + option + RQUOTE + " is missing an argument"
      )
    {
    }
  };

  class option_requires_argument_exception : public OptionParseException
  {
    public:
    explicit option_requires_argument_exception(const std::string& option)
    : OptionParseException(
        "Option " + LQUOTE + option + RQUOTE + " requires an argument"
      )
    {
    }
  };

  class option_not_has_argument_exception : public OptionParseException
  {
    public:
    option_not_has_argument_exception
    (
      const std::string& option,
      const std::string& arg
    )
    : OptionParseException(
        "Option " + LQUOTE + option + RQUOTE +
        " does not take an argument, but argument " +
        LQUOTE + arg + RQUOTE + " given"
      )
    {
    }
  };

  class option_not_present_exception : public OptionParseException
  {
    public:
    explicit option_not_present_exception(const std::string& option)
    : OptionParseException("Option " + LQUOTE + option + RQUOTE + " not present")
    {
    }
  };

  class option_has_no_value_exception : public OptionException
  {
    public:
    explicit option_has_no_value_exception(const std::string& option)
    : OptionException(
        !option.empty() ?
        ("Option " + LQUOTE + option + RQUOTE + " has no value") :
        "Option has no value")
    {
    }
  };

  class argument_incorrect_type : public OptionParseException
  {
    public:
    explicit argument_incorrect_type
    (
      const std::string& arg
    )
    : OptionParseException(
        "Argument " + LQUOTE + arg + RQUOTE + " failed to parse"
      )
    {
    }
  };

  class option_required_exception : public OptionParseException
  {
    public:
    explicit option_required_exception(const std::string& option)
    : OptionParseException(
        "Option " + LQUOTE + option + RQUOTE + " is required but not present"
      )
    {
    }
  };

  template <typename T>
  void throw_or_mimic(const std::string& text)
  {
    static_assert(std::is_base_of<std::exception, T>::value,
                  "throw_or_mimic only works on std::exception and "
                  "deriving classes");

#ifndef CXXOPTS_NO_EXCEPTIONS
    // If CXXOPTS_NO_EXCEPTIONS is not defined, just throw
    throw T{text};
#else
    // Otherwise manually instantiate the exception, print what() to stderr,
    // and exit
    T exception{text};
    std::cerr << exception.what() << std::endl;
    std::exit(EXIT_FAILURE);
#endif
  }

  namespace values
  {
    namespace parser_tool
    {
      struct IntegerDesc
      {
        std::string negative = "";
        std::string base     = "";
        std::string value    = "";
      };
      struct ArguDesc {
        std::string arg_name  = "";
        bool        grouping  = false;
        bool        set_value = false;
        std::string value     = "";
      };
#ifdef CXXOPTS_NO_REGEX
      inline IntegerDesc SplitInteger(const std::string &text)
      {
        if (text.empty())
        {
          throw_or_mimic<argument_incorrect_type>(text);
        }
        IntegerDesc desc;
        const char *pdata = text.c_str();
        if (*pdata == '-')
        {
          pdata += 1;
          desc.negative = "-";
        }
        if (strncmp(pdata, "0x", 2) == 0)
        {
          pdata += 2;
          desc.base = "0x";
        }
        if (*pdata != '\0')
        {
          desc.value = std::string(pdata);
        }
        else
        {
          throw_or_mimic<argument_incorrect_type>(text);
        }
        return desc;
      }

      inline bool IsTrueText(const std::string &text)
      {
        const char *pdata = text.c_str();
        if (*pdata == 't' || *pdata == 'T')
        {
          pdata += 1;
          if (strncmp(pdata, "rue\0", 4) == 0)
          {
            return true;
          }
        }
        else if (strncmp(pdata, "1\0", 2) == 0)
        {
          return true;
        }
        return false;
      }

      inline bool IsFalseText(const std::string &text)
      {
        const char *pdata = text.c_str();
        if (*pdata == 'f' || *pdata == 'F')
        {
          pdata += 1;
          if (strncmp(pdata, "alse\0", 5) == 0)
          {
            return true;
          }
        }
        else if (strncmp(pdata, "0\0", 2) == 0)
        {
          return true;
        }
        return false;
      }

      inline std::pair<std::string, std::string> SplitSwitchDef(const std::string &text)
      {
        std::string short_sw, long_sw;
        const char *pdata = text.c_str();
        if (isalnum(*pdata) && *(pdata + 1) == ',') {
          short_sw = std::string(1, *pdata);
          pdata += 2;
        }
        while (*pdata == ' ') { pdata += 1; }
        if (isalnum(*pdata)) {
          const char *store = pdata;
          pdata += 1;
          while (isalnum(*pdata) || *pdata == '-' || *pdata == '_') {
            pdata += 1;
          }
          if (*pdata == '\0') {
            long_sw = std::string(store, pdata - store);
          } else {
            throw_or_mimic<invalid_option_format_error>(text);
          }
        }
        return std::pair<std::string, std::string>(short_sw, long_sw);
      }

      inline ArguDesc ParseArgument(const char *arg, bool &matched)
      {
        ArguDesc argu_desc;
        const char *pdata = arg;
        matched = false;
        if (strncmp(pdata, "--", 2) == 0)
        {
          pdata += 2;
          if (isalnum(*pdata))
          {
            argu_desc.arg_name.push_back(*pdata);
            pdata += 1;
            while (isalnum(*pdata) || *pdata == '-' || *pdata == '_')
            {
              argu_desc.arg_name.push_back(*pdata);
              pdata += 1;
            }
            if (argu_desc.arg_name.length() > 1)
            {
              if (*pdata == '=')
              {
                argu_desc.set_value = true;
                pdata += 1;
                if (*pdata != '\0')
                {
                  argu_desc.value = std::string(pdata);
                }
                matched = true;
              }
              else if (*pdata == '\0')
              {
                matched = true;
              }
            }
          }
        }
        else if (strncmp(pdata, "-", 1) == 0)
        {
          pdata += 1;
          argu_desc.grouping = true;
          while (isalnum(*pdata))
          {
            argu_desc.arg_name.push_back(*pdata);
            pdata += 1;
          }
          matched = !argu_desc.arg_name.empty() && *pdata == '\0';
        }
        return argu_desc;
      }

#else  // CXXOPTS_NO_REGEX

      namespace
      {

        std::basic_regex<char> integer_pattern
          ("(-)?(0x)?([0-9a-zA-Z]+)|((0x)?0)");
        std::basic_regex<char> truthy_pattern
          ("(t|T)(rue)?|1");
        std::basic_regex<char> falsy_pattern
          ("(f|F)(alse)?|0");

        std::basic_regex<char> option_matcher
          ("--([[:alnum:]][-_[:alnum:]]+)(=(.*))?|-([[:alnum:]]+)");
        std::basic_regex<char> option_specifier
          ("(([[:alnum:]]),)?[ ]*([[:alnum:]][-_[:alnum:]]*)?");

      } // namespace

      inline IntegerDesc SplitInteger(const std::string &text)
      {
        std::smatch match;
        std::regex_match(text, match, integer_pattern);

        if (match.length() == 0)
        {
          throw_or_mimic<argument_incorrect_type>(text);
        }

        IntegerDesc desc;
        desc.negative = match[1];
        desc.base = match[2];
        desc.value = match[3];

        if (match.length(4) > 0)
        {
          desc.base = match[5];
          desc.value = "0";
          return desc;
        }

        return desc;
      }

      inline bool IsTrueText(const std::string &text)
      {
        std::smatch result;
        std::regex_match(text, result, truthy_pattern);
        return !result.empty();
      }

      inline bool IsFalseText(const std::string &text)
      {
        std::smatch result;
        std::regex_match(text, result, falsy_pattern);
        return !result.empty();
      }

      inline std::pair<std::string, std::string> SplitSwitchDef(const std::string &text)
      {
        std::match_results<const char*> result;
        std::regex_match(text.c_str(), result, option_specifier);
        if (result.empty())
        {
          throw_or_mimic<invalid_option_format_error>(text);
        }

        const std::string& short_sw = result[2];
        const std::string& long_sw = result[3];

        return std::pair<std::string, std::string>(short_sw, long_sw);
      }

      inline ArguDesc ParseArgument(const char *arg, bool &matched)
      {
        std::match_results<const char*> result;
        std::regex_match(arg, result, option_matcher);
        matched = !result.empty();

        ArguDesc argu_desc;
        if (matched) {
          argu_desc.arg_name = result[1].str();
          argu_desc.set_value = result[2].length() > 0;
          argu_desc.value = result[3].str();
          if (result[4].length() > 0)
          {
            argu_desc.grouping = true;
            argu_desc.arg_name = result[4].str();
          }
        }

        return argu_desc;
      }

#endif  // CXXOPTS_NO_REGEX
#undef CXXOPTS_NO_REGEX
  }

    namespace detail
    {
      template <typename T, bool B>
      struct SignedCheck;

      template <typename T>
      struct SignedCheck<T, true>
      {
        template <typename U>
        void
        operator()(bool negative, U u, const std::string& text)
        {
          if (negative)
          {
            if (u > static_cast<U>((std::numeric_limits<T>::min)()))
            {
              throw_or_mimic<argument_incorrect_type>(text);
            }
          }
          else
          {
            if (u > static_cast<U>((std::numeric_limits<T>::max)()))
            {
              throw_or_mimic<argument_incorrect_type>(text);
            }
          }
        }
      };

      template <typename T>
      struct SignedCheck<T, false>
      {
        template <typename U>
        void
        operator()(bool, U, const std::string&) const {}
      };

      template <typename T, typename U>
      void
      check_signed_range(bool negative, U value, const std::string& text)
      {
        SignedCheck<T, std::numeric_limits<T>::is_signed>()(negative, value, text);
      }
    } // namespace detail

    template <typename R, typename T>
    void
    checked_negate(R& r, T&& t, const std::string&, std::true_type)
    {
      // if we got to here, then `t` is a positive number that fits into
      // `R`. So to avoid MSVC C4146, we first cast it to `R`.
      // See https://github.com/jarro2783/cxxopts/issues/62 for more details.
      r = static_cast<R>(-static_cast<R>(t-1)-1);
    }

    template <typename R, typename T>
    void
    checked_negate(R&, T&&, const std::string& text, std::false_type)
    {
      throw_or_mimic<argument_incorrect_type>(text);
    }

    template <typename T>
    void
    integer_parser(const std::string& text, T& value)
    {
      parser_tool::IntegerDesc int_desc = parser_tool::SplitInteger(text);

      using US = typename std::make_unsigned<T>::type;
      constexpr bool is_signed = std::numeric_limits<T>::is_signed;

      const bool          negative    = int_desc.negative.length() > 0;
      const uint8_t       base        = int_desc.base.length() > 0 ? 16 : 10;
      const std::string & value_match = int_desc.value;

      US result = 0;

      for (char ch : value_match)
      {
        US digit = 0;

        if (ch >= '0' && ch <= '9')
        {
          digit = static_cast<US>(ch - '0');
        }
        else if (base == 16 && ch >= 'a' && ch <= 'f')
        {
          digit = static_cast<US>(ch - 'a' + 10);
        }
        else if (base == 16 && ch >= 'A' && ch <= 'F')
        {
          digit = static_cast<US>(ch - 'A' + 10);
        }
        else
        {
          throw_or_mimic<argument_incorrect_type>(text);
        }

        const US next = static_cast<US>(result * base + digit);
        if (result > next)
        {
          throw_or_mimic<argument_incorrect_type>(text);
        }

        result = next;
      }

      detail::check_signed_range<T>(negative, result, text);

      if (negative)
      {
        checked_negate<T>(value, result, text, std::integral_constant<bool, is_signed>());
      }
      else
      {
        value = static_cast<T>(result);
      }
    }

    template <typename T>
    void stringstream_parser(const std::string& text, T& value)
    {
      std::stringstream in(text);
      in >> value;
      if (!in) {
        throw_or_mimic<argument_incorrect_type>(text);
      }
    }

    template <typename T,
             typename std::enable_if<std::is_integral<T>::value>::type* = nullptr
             >
    void parse_value(const std::string& text, T& value)
    {
        integer_parser(text, value);
    }

    inline
    void
    parse_value(const std::string& text, bool& value)
    {
      if (parser_tool::IsTrueText(text))
      {
        value = true;
        return;
      }

      if (parser_tool::IsFalseText(text))
      {
        value = false;
        return;
      }

      throw_or_mimic<argument_incorrect_type>(text);
    }

    inline
    void
    parse_value(const std::string& text, std::string& value)
    {
      value = text;
    }

    // The fallback parser. It uses the stringstream parser to parse all types
    // that have not been overloaded explicitly.  It has to be placed in the
    // source code before all other more specialized templates.
    template <typename T,
             typename std::enable_if<!std::is_integral<T>::value>::type* = nullptr
             >
    void
    parse_value(const std::string& text, T& value) {
      stringstream_parser(text, value);
    }

    template <typename T>
    void
    parse_value(const std::string& text, std::vector<T>& value)
    {
      if (text.empty()) {
        T v;
        parse_value(text, v);
        value.emplace_back(std::move(v));
        return;
      }
      std::stringstream in(text);
      std::string token;
      while(!in.eof() && std::getline(in, token, CXXOPTS_VECTOR_DELIMITER)) {
        T v;
        parse_value(token, v);
        value.emplace_back(std::move(v));
      }
    }

#ifdef CXXOPTS_HAS_OPTIONAL
    template <typename T>
    void
    parse_value(const std::string& text, std::optional<T>& value)
    {
      T result;
      parse_value(text, result);
      value = std::move(result);
    }
#endif

    inline
    void parse_value(const std::string& text, char& c)
    {
      if (text.length() != 1)
      {
        throw_or_mimic<argument_incorrect_type>(text);
      }

      c = text[0];
    }

    template <typename T>
    struct type_is_container
    {
      static constexpr bool value = false;
    };

    template <typename T>
    struct type_is_container<std::vector<T>>
    {
      static constexpr bool value = true;
    };

    template <typename T>
    class abstract_value : public Value
    {
      using Self = abstract_value<T>;

      public:
      abstract_value()
      : m_result(std::make_shared<T>())
      , m_store(m_result.get())
      {
      }

      explicit abstract_value(T* t)
      : m_store(t)
      {
      }

      ~abstract_value() override = default;

      abstract_value& operator=(const abstract_value&) = default;

      abstract_value(const abstract_value& rhs)
      {
        if (rhs.m_result)
        {
          m_result = std::make_shared<T>();
          m_store = m_result.get();
        }
        else
        {
          m_store = rhs.m_store;
        }

        m_default = rhs.m_default;
        m_implicit = rhs.m_implicit;
        m_default_value = rhs.m_default_value;
        m_implicit_value = rhs.m_implicit_value;
      }

      void
      parse(const std::string& text) const override
      {
        parse_value(text, *m_store);
      }

      bool
      is_container() const override
      {
        return type_is_container<T>::value;
      }

      void
      parse() const override
      {
        parse_value(m_default_value, *m_store);
      }

      bool
      has_default() const override
      {
        return m_default;
      }

      bool
      has_implicit() const override
      {
        return m_implicit;
      }

      std::shared_ptr<Value>
      default_value(const std::string& value) override
      {
        m_default = true;
        m_default_value = value;
        return shared_from_this();
      }

      std::shared_ptr<Value>
      implicit_value(const std::string& value) override
      {
        m_implicit = true;
        m_implicit_value = value;
        return shared_from_this();
      }

      std::shared_ptr<Value>
      no_implicit_value() override
      {
        m_implicit = false;
        return shared_from_this();
      }

      std::string
      get_default_value() const override
      {
        return m_default_value;
      }

      std::string
      get_implicit_value() const override
      {
        return m_implicit_value;
      }

      bool
      is_boolean() const override
      {
        return std::is_same<T, bool>::value;
      }

      const T&
      get() const
      {
        if (m_store == nullptr)
        {
          return *m_result;
        }
        return *m_store;
      }

      protected:
      std::shared_ptr<T> m_result{};
      T* m_store{};

      bool m_default = false;
      bool m_implicit = false;

      std::string m_default_value{};
      std::string m_implicit_value{};
    };

    template <typename T>
    class standard_value : public abstract_value<T>
    {
      public:
      using abstract_value<T>::abstract_value;

      CXXOPTS_NODISCARD
      std::shared_ptr<Value>
      clone() const override
      {
        return std::make_shared<standard_value<T>>(*this);
      }
    };

    template <>
    class standard_value<bool> : public abstract_value<bool>
    {
      public:
      ~standard_value() override = default;

      standard_value()
      {
        set_default_and_implicit();
      }

      explicit standard_value(bool* b)
      : abstract_value(b)
      {
        set_default_and_implicit();
      }

      std::shared_ptr<Value>
      clone() const override
      {
        return std::make_shared<standard_value<bool>>(*this);
      }

      private:

      void
      set_default_and_implicit()
      {
        m_default = true;
        m_default_value = "false";
        m_implicit = true;
        m_implicit_value = "true";
      }
    };
  } // namespace values

  template <typename T>
  std::shared_ptr<Value>
  value()
  {
    return std::make_shared<values::standard_value<T>>();
  }

  template <typename T>
  std::shared_ptr<Value>
  value(T& t)
  {
    return std::make_shared<values::standard_value<T>>(&t);
  }

  class OptionAdder;

  class OptionDetails
  {
    public:
    OptionDetails
    (
      std::string short_,
      std::string long_,
      String desc,
      std::shared_ptr<const Value> val
    )
    : m_short(std::move(short_))
    , m_long(std::move(long_))
    , m_desc(std::move(desc))
    , m_value(std::move(val))
    , m_count(0)
    {
      m_hash = std::hash<std::string>{}(m_long + m_short);
    }

    OptionDetails(const OptionDetails& rhs)
    : m_desc(rhs.m_desc)
    , m_value(rhs.m_value->clone())
    , m_count(rhs.m_count)
    {
    }

    OptionDetails(OptionDetails&& rhs) = default;

    CXXOPTS_NODISCARD
    const String&
    description() const
    {
      return m_desc;
    }

    CXXOPTS_NODISCARD
    const Value&
    value() const {
        return *m_value;
    }

    CXXOPTS_NODISCARD
    std::shared_ptr<Value>
    make_storage() const
    {
      return m_value->clone();
    }

    CXXOPTS_NODISCARD
    const std::string&
    short_name() const
    {
      return m_short;
    }

    CXXOPTS_NODISCARD
    const std::string&
    long_name() const
    {
      return m_long;
    }

    size_t
    hash() const
    {
      return m_hash;
    }

    private:
    std::string m_short{};
    std::string m_long{};
    String m_desc{};
    std::shared_ptr<const Value> m_value{};
    int m_count;

    size_t m_hash{};
  };

  struct HelpOptionDetails
  {
    std::string s;
    std::string l;
    String desc;
    bool has_default;
    std::string default_value;
    bool has_implicit;
    std::string implicit_value;
    std::string arg_help;
    bool is_container;
    bool is_boolean;
  };

  struct HelpGroupDetails
  {
    std::string name{};
    std::string description{};
    std::vector<HelpOptionDetails> options{};
  };

  class OptionValue
  {
    public:
    void
    parse
    (
      const std::shared_ptr<const OptionDetails>& details,
      const std::string& text
    )
    {
      ensure_value(details);
      ++m_count;
      m_value->parse(text);
      m_long_name = &details->long_name();
    }

    void
    parse_default(const std::shared_ptr<const OptionDetails>& details)
    {
      ensure_value(details);
      m_default = true;
      m_long_name = &details->long_name();
      m_value->parse();
    }

    void
    parse_no_value(const std::shared_ptr<const OptionDetails>& details)
    {
      m_long_name = &details->long_name();
    }

#if defined(CXXOPTS_NULL_DEREF_IGNORE)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnull-dereference"
#endif

    CXXOPTS_NODISCARD
    size_t
    count() const noexcept
    {
      return m_count;
    }

#if defined(CXXOPTS_NULL_DEREF_IGNORE)
#pragma GCC diagnostic pop
#endif

    // TODO: maybe default options should count towards the number of arguments
    CXXOPTS_NODISCARD
    bool
    has_default() const noexcept
    {
      return m_default;
    }

    template <typename T>
    const T&
    as() const
    {
      if (m_value == nullptr) {
          throw_or_mimic<option_has_no_value_exception>(
              m_long_name == nullptr ? "" : *m_long_name);
      }

#ifdef CXXOPTS_NO_RTTI
      return static_cast<const values::standard_value<T>&>(*m_value).get();
#else
      return dynamic_cast<const values::standard_value<T>&>(*m_value).get();
#endif
    }

    private:
    void
    ensure_value(const std::shared_ptr<const OptionDetails>& details)
    {
      if (m_value == nullptr)
      {
        m_value = details->make_storage();
      }
    }


    const std::string* m_long_name = nullptr;
    // Holding this pointer is safe, since OptionValue's only exist in key-value pairs,
    // where the key has the string we point to.
    std::shared_ptr<Value> m_value{};
    size_t m_count = 0;
    bool m_default = false;
  };

  class KeyValue
  {
    public:
    KeyValue(std::string key_, std::string value_)
    : m_key(std::move(key_))
    , m_value(std::move(value_))
    {
    }

    CXXOPTS_NODISCARD
    const std::string&
    key() const
    {
      return m_key;
    }

    CXXOPTS_NODISCARD
    const std::string&
    value() const
    {
      return m_value;
    }

    template <typename T>
    T
    as() const
    {
      T result;
      values::parse_value(m_value, result);
      return result;
    }

    private:
    std::string m_key;
    std::string m_value;
  };

  using ParsedHashMap = std::unordered_map<size_t, OptionValue>;
  using NameHashMap = std::unordered_map<std::string, size_t>;

  class ParseResult
  {
    public:
    class Iterator
    {
      public:
      using iterator_category = std::forward_iterator_tag;
      using value_type = KeyValue;
      using difference_type = void;
      using pointer = const KeyValue*;
      using reference = const KeyValue&;

      Iterator() = default;
      Iterator(const Iterator&) = default;

      Iterator(const ParseResult *pr, bool end=false)
      : m_pr(pr)
      , m_iter(end? pr->m_defaults.end(): pr->m_sequential.begin())
      {
      }

      Iterator& operator++()
      {
        ++m_iter;
        if(m_iter == m_pr->m_sequential.end())
        {
          m_iter = m_pr->m_defaults.begin();
          return *this;
        }
        return *this;
      }

      Iterator operator++(int)
      {
        Iterator retval = *this;
        ++(*this);
        return retval;
      }

      bool operator==(const Iterator& other) const
      {
        return m_iter == other.m_iter;
      }

      bool operator!=(const Iterator& other) const
      {
        return !(*this == other);
      }

      const KeyValue& operator*()
      {
        return *m_iter;
      }

      const KeyValue* operator->()
      {
        return m_iter.operator->();
      }

      private:
      const ParseResult* m_pr;
      std::vector<KeyValue>::const_iterator m_iter;
    };

    ParseResult() = default;
    ParseResult(const ParseResult&) = default;

    ParseResult(NameHashMap&& keys, ParsedHashMap&& values, std::vector<KeyValue> sequential, 
            std::vector<KeyValue> default_opts, std::vector<std::string>&& unmatched_args)
    : m_keys(std::move(keys))
    , m_values(std::move(values))
    , m_sequential(std::move(sequential))
    , m_defaults(std::move(default_opts))
    , m_unmatched(std::move(unmatched_args))
    {
    }

    ParseResult& operator=(ParseResult&&) = default;
    ParseResult& operator=(const ParseResult&) = default;

    Iterator
    begin() const
    {
      return Iterator(this);
    }

    Iterator
    end() const
    {
      return Iterator(this, true);
    }

    size_t
    count(const std::string& o) const
    {
      auto iter = m_keys.find(o);
      if (iter == m_keys.end())
      {
        return 0;
      }

      auto viter = m_values.find(iter->second);

      if (viter == m_values.end())
      {
        return 0;
      }

      return viter->second.count();
    }

    const OptionValue&
    operator[](const std::string& option) const
    {
      auto iter = m_keys.find(option);

      if (iter == m_keys.end())
      {
        throw_or_mimic<option_not_present_exception>(option);
      }

      auto viter = m_values.find(iter->second);

      if (viter == m_values.end())
      {
        throw_or_mimic<option_not_present_exception>(option);
      }

      return viter->second;
    }

    const std::vector<KeyValue>&
    arguments() const
    {
      return m_sequential;
    }

    const std::vector<std::string>&
    unmatched() const
    {
      return m_unmatched;
    }

    const std::vector<KeyValue>&
    defaults() const
    {
      return m_defaults;
    }

    const std::string
    arguments_string() const
    {
      std::string result;
      for(const auto& kv: m_sequential)
      {
        result += kv.key() + " = " + kv.value() + "\n";
      }
      for(const auto& kv: m_defaults)
      {
        result += kv.key() + " = " + kv.value() + " " + "(default)" + "\n";
      }
      return result;
    }

    private:
    NameHashMap m_keys{};
    ParsedHashMap m_values{};
    std::vector<KeyValue> m_sequential{};
    std::vector<KeyValue> m_defaults{};
    std::vector<std::string> m_unmatched{};
  };

  struct Option
  {
    Option
    (
      std::string opts,
      std::string desc,
      std::shared_ptr<const Value>  value = ::cxxopts::value<bool>(),
      std::string arg_help = ""
    )
    : opts_(std::move(opts))
    , desc_(std::move(desc))
    , value_(std::move(value))
    , arg_help_(std::move(arg_help))
    {
    }

    std::string opts_;
    std::string desc_;
    std::shared_ptr<const Value> value_;
    std::string arg_help_;
  };

  using OptionMap = std::unordered_map<std::string, std::shared_ptr<OptionDetails>>;
  using PositionalList = std::vector<std::string>;
  using PositionalListIterator = PositionalList::const_iterator;

  class OptionParser
  {
    public:
    OptionParser(const OptionMap& options, const PositionalList& positional, bool allow_unrecognised)
    : m_options(options)
    , m_positional(positional)
    , m_allow_unrecognised(allow_unrecognised)
    {
    }

    ParseResult
    parse(int argc, const char* const* argv);

    bool
    consume_positional(const std::string& a, PositionalListIterator& next);

    void
    checked_parse_arg
    (
      int argc,
      const char* const* argv,
      int& current,
      const std::shared_ptr<OptionDetails>& value,
      const std::string& name
    );

    void
    add_to_option(OptionMap::const_iterator iter, const std::string& option, const std::string& arg);

    void
    parse_option
    (
      const std::shared_ptr<OptionDetails>& value,
      const std::string& name,
      const std::string& arg = ""
    );

    void
    parse_default(const std::shared_ptr<OptionDetails>& details);

    void
    parse_no_value(const std::shared_ptr<OptionDetails>& details);

    private:

    void finalise_aliases();

    const OptionMap& m_options;
    const PositionalList& m_positional;

    std::vector<KeyValue> m_sequential{};
    std::vector<KeyValue> m_defaults{};
    bool m_allow_unrecognised;

    ParsedHashMap m_parsed{};
    NameHashMap m_keys{};
  };

  class Options
  {
    public:

    explicit Options(std::string program, std::string help_string = "")
    : m_program(std::move(program))
    , m_help_string(toLocalString(std::move(help_string)))
    , m_custom_help("[OPTION...]")
    , m_positional_help("positional parameters")
    , m_show_positional(false)
    , m_allow_unrecognised(false)
    , m_width(76)
    , m_tab_expansion(false)
    , m_options(std::make_shared<OptionMap>())
    {
    }

    Options&
    positional_help(std::string help_text)
    {
      m_positional_help = std::move(help_text);
      return *this;
    }

    Options&
    custom_help(std::string help_text)
    {
      m_custom_help = std::move(help_text);
      return *this;
    }

    Options&
    show_positional_help()
    {
      m_show_positional = true;
      return *this;
    }

    Options&
    allow_unrecognised_options()
    {
      m_allow_unrecognised = true;
      return *this;
    }

    Options&
    set_width(size_t width)
    {
      m_width = width;
      return *this;
    }

    Options&
    set_tab_expansion(bool expansion=true)
    {
      m_tab_expansion = expansion;
      return *this;
    }

    ParseResult
    parse(int argc, const char* const* argv);

    OptionAdder
    add_options(std::string group = "");

    void
    add_options
    (
      const std::string& group,
      std::initializer_list<Option> options
    );

    void
    add_option
    (
      const std::string& group,
      const Option& option
    );

    void
    add_option
    (
      const std::string& group,
      const std::string& s,
      const std::string& l,
      std::string desc,
      const std::shared_ptr<const Value>& value,
      std::string arg_help
    );

    //parse positional arguments into the given option
    void
    parse_positional(std::string option);

    void
    parse_positional(std::vector<std::string> options);

    void
    parse_positional(std::initializer_list<std::string> options);

    template <typename Iterator>
    void
    parse_positional(Iterator begin, Iterator end) {
      parse_positional(std::vector<std::string>{begin, end});
    }

    std::string
    help(const std::vector<std::string>& groups = {}) const;

    std::vector<std::string>
    groups() const;

    const HelpGroupDetails&
    group_help(const std::string& group) const;

    private:

    void
    add_one_option
    (
      const std::string& option,
      const std::shared_ptr<OptionDetails>& details
    );

    String
    help_one_group(const std::string& group) const;

    void
    generate_group_help
    (
      String& result,
      const std::vector<std::string>& groups
    ) const;

    void
    generate_all_groups_help(String& result) const;

    std::string m_program{};
    String m_help_string{};
    std::string m_custom_help{};
    std::string m_positional_help{};
    bool m_show_positional;
    bool m_allow_unrecognised;
    size_t m_width;
    bool m_tab_expansion;

    std::shared_ptr<OptionMap> m_options;
    std::vector<std::string> m_positional{};
    std::unordered_set<std::string> m_positional_set{};

    //mapping from groups to help options
    std::map<std::string, HelpGroupDetails> m_help{};

    std::list<OptionDetails> m_option_list{};
    std::unordered_map<std::string, decltype(m_option_list)::iterator> m_option_map{};
  };

  class OptionAdder
  {
    public:

    OptionAdder(Options& options, std::string group)
    : m_options(options), m_group(std::move(group))
    {
    }

    OptionAdder&
    operator()
    (
      const std::string& opts,
      const std::string& desc,
      const std::shared_ptr<const Value>& value
        = ::cxxopts::value<bool>(),
      std::string arg_help = ""
    );

    private:
    Options& m_options;
    std::string m_group;
  };

  namespace
  {
    constexpr size_t OPTION_LONGEST = 30;
    constexpr size_t OPTION_DESC_GAP = 2;

    String
    format_option
    (
      const HelpOptionDetails& o
    )
    {
      const auto& s = o.s;
      const auto& l = o.l;

      String result = "  ";

      if (!s.empty())
      {
        result += "-" + toLocalString(s);
        if (!l.empty())
        {
          result += ",";
        }
      }
      else
      {
        result += "   ";
      }

      if (!l.empty())
      {
        result += " --" + toLocalString(l);
      }

      auto arg = !o.arg_help.empty() ? toLocalString(o.arg_help) : "arg";

      if (!o.is_boolean)
      {
        if (o.has_implicit)
        {
          result += " [=" + arg + "(=" + toLocalString(o.implicit_value) + ")]";
        }
        else
        {
          result += " " + arg;
        }
      }

      return result;
    }

    String
    format_description
    (
      const HelpOptionDetails& o,
      size_t start,
      size_t allowed,
      bool tab_expansion
    )
    {
      auto desc = o.desc;

      if (o.has_default && (!o.is_boolean || o.default_value != "false"))
      {
        if(!o.default_value.empty())
        {
          desc += toLocalString(" (default: " + o.default_value + ")");
        }
        else
        {
          desc += toLocalString(" (default: \"\")");
        }
      }

      String result;

      if (tab_expansion)
      {
        String desc2;
        auto size = size_t{ 0 };
        for (auto c = std::begin(desc); c != std::end(desc); ++c)
        {
          if (*c == '\n')
          {
            desc2 += *c;
            size = 0;
          }
          else if (*c == '\t')
          {
            auto skip = 8 - size % 8;
            stringAppend(desc2, skip, ' ');
            size += skip;
          }
          else
          {
            desc2 += *c;
            ++size;
          }
        }
        desc = desc2;
      }

      desc += " ";

      auto current = std::begin(desc);
      auto previous = current;
      auto startLine = current;
      auto lastSpace = current;

      auto size = size_t{};

      bool appendNewLine;
      bool onlyWhiteSpace = true;

      while (current != std::end(desc))
      {
        appendNewLine = false;

        if (std::isblank(*previous))
        {
          lastSpace = current;
        }

        if (!std::isblank(*current))
        {
          onlyWhiteSpace = false;
        }

        while (*current == '\n')
        {
          previous = current;
          ++current;
          appendNewLine = true;
        }

        if (!appendNewLine && size >= allowed)
        {
          if (lastSpace != startLine)
          {
            current = lastSpace;
            previous = current;
          }
          appendNewLine = true;
        }

        if (appendNewLine)
        {
          stringAppend(result, startLine, current);
          startLine = current;
          lastSpace = current;

          if (*previous != '\n')
          {
            stringAppend(result, "\n");
          }

          stringAppend(result, start, ' ');

          if (*previous != '\n')
          {
            stringAppend(result, lastSpace, current);
          }

          onlyWhiteSpace = true;
          size = 0;
        }

        previous = current;
        ++current;
        ++size;
      }

      //append whatever is left but ignore whitespace
      if (!onlyWhiteSpace)
      {
        stringAppend(result, startLine, previous);
      }

      return result;
    }
  } // namespace

inline
void
Options::add_options
(
  const std::string &group,
  std::initializer_list<Option> options
)
{
 OptionAdder option_adder(*this, group);
 for (const auto &option: options)
 {
   option_adder(option.opts_, option.desc_, option.value_, option.arg_help_);
 }
}

inline
OptionAdder
Options::add_options(std::string group)
{
  return OptionAdder(*this, std::move(group));
}

inline
OptionAdder&
OptionAdder::operator()
(
  const std::string& opts,
  const std::string& desc,
  const std::shared_ptr<const Value>& value,
  std::string arg_help
)
{
  std::string short_sw, long_sw;
  std::tie(short_sw, long_sw) = values::parser_tool::SplitSwitchDef(opts);

  if (!short_sw.length() && !long_sw.length())
  {
    throw_or_mimic<invalid_option_format_error>(opts);
  }
  else if (long_sw.length() == 1 && short_sw.length())
  {
    throw_or_mimic<invalid_option_format_error>(opts);
  }

  auto option_names = []
  (
    const std::string &short_,
    const std::string &long_
  )
  {
    if (long_.length() == 1)
    {
      return std::make_tuple(long_, short_);
    }
    return std::make_tuple(short_, long_);
  }(short_sw, long_sw);

  m_options.add_option
  (
    m_group,
    std::get<0>(option_names),
    std::get<1>(option_names),
    desc,
    value,
    std::move(arg_help)
  );

  return *this;
}

inline
void
OptionParser::parse_default(const std::shared_ptr<OptionDetails>& details)
{
  // TODO: remove the duplicate code here
  auto& store = m_parsed[details->hash()];
  store.parse_default(details);
  m_defaults.emplace_back(details->long_name(), details->value().get_default_value());
}

inline
void
OptionParser::parse_no_value(const std::shared_ptr<OptionDetails>& details)
{
  auto& store = m_parsed[details->hash()];
  store.parse_no_value(details);
}

inline
void
OptionParser::parse_option
(
  const std::shared_ptr<OptionDetails>& value,
  const std::string& /*name*/,
  const std::string& arg
)
{
  auto hash = value->hash();
  auto& result = m_parsed[hash];
  result.parse(value, arg);

  m_sequential.emplace_back(value->long_name(), arg);
}

inline
void
OptionParser::checked_parse_arg
(
  int argc,
  const char* const* argv,
  int& current,
  const std::shared_ptr<OptionDetails>& value,
  const std::string& name
)
{
  if (current + 1 >= argc)
  {
    if (value->value().has_implicit())
    {
      parse_option(value, name, value->value().get_implicit_value());
    }
    else
    {
      throw_or_mimic<missing_argument_exception>(name);
    }
  }
  else
  {
    if (value->value().has_implicit())
    {
      parse_option(value, name, value->value().get_implicit_value());
    }
    else
    {
      parse_option(value, name, argv[current + 1]);
      ++current;
    }
  }
}

inline
void
OptionParser::add_to_option(OptionMap::const_iterator iter, const std::string& option, const std::string& arg)
{
  parse_option(iter->second, option, arg);
}

inline
bool
OptionParser::consume_positional(const std::string& a, PositionalListIterator& next)
{
  while (next != m_positional.end())
  {
    auto iter = m_options.find(*next);
    if (iter != m_options.end())
    {
      if (!iter->second->value().is_container())
      {
        auto& result = m_parsed[iter->second->hash()];
        if (result.count() == 0)
        {
          add_to_option(iter, *next, a);
          ++next;
          return true;
        }
        ++next;
        continue;
      }
      add_to_option(iter, *next, a);
      return true;
    }
    throw_or_mimic<option_not_exists_exception>(*next);
  }

  return false;
}

inline
void
Options::parse_positional(std::string option)
{
  parse_positional(std::vector<std::string>{std::move(option)});
}

inline
void
Options::parse_positional(std::vector<std::string> options)
{
  m_positional = std::move(options);

  m_positional_set.insert(m_positional.begin(), m_positional.end());
}

inline
void
Options::parse_positional(std::initializer_list<std::string> options)
{
  parse_positional(std::vector<std::string>(options));
}

inline
ParseResult
Options::parse(int argc, const char* const* argv)
{
  OptionParser parser(*m_options, m_positional, m_allow_unrecognised);

  return parser.parse(argc, argv);
}

inline ParseResult
OptionParser::parse(int argc, const char* const* argv)
{
  int current = 1;
  bool consume_remaining = false;
  auto next_positional = m_positional.begin();

  std::vector<std::string> unmatched;

  while (current != argc)
  {
    if (strcmp(argv[current], "--") == 0)
    {
      consume_remaining = true;
      ++current;
      break;
    }
    bool matched = false;
    values::parser_tool::ArguDesc argu_desc =
        values::parser_tool::ParseArgument(argv[current], matched);

    if (!matched)
    {
      //not a flag

      // but if it starts with a `-`, then it's an error
      if (argv[current][0] == '-' && argv[current][1] != '\0') {
        if (!m_allow_unrecognised) {
          throw_or_mimic<option_syntax_exception>(argv[current]);
        }
      }

      //if true is returned here then it was consumed, otherwise it is
      //ignored
      if (consume_positional(argv[current], next_positional))
      {
      }
      else
      {
        unmatched.emplace_back(argv[current]);
      }
      //if we return from here then it was parsed successfully, so continue
    }
    else
    {
      //short or long option?
      if (argu_desc.grouping)
      {
        const std::string& s = argu_desc.arg_name;

        for (std::size_t i = 0; i != s.size(); ++i)
        {
          std::string name(1, s[i]);
          auto iter = m_options.find(name);

          if (iter == m_options.end())
          {
            if (m_allow_unrecognised)
            {
              unmatched.push_back(std::string("-") + s[i]);
              continue;
            }
            //error
            throw_or_mimic<option_not_exists_exception>(name);
          }

          auto value = iter->second;

          if (i + 1 == s.size())
          {
            //it must be the last argument
            checked_parse_arg(argc, argv, current, value, name);
          }
          else if (value->value().has_implicit())
          {
            parse_option(value, name, value->value().get_implicit_value());
          }
          else if (i + 1 < s.size())
          {
            std::string arg_value = s.substr(i + 1);
            parse_option(value, name, arg_value);
            break;
          }
          else
          {
            //error
            throw_or_mimic<option_requires_argument_exception>(name);
          }
        }
      }
      else if (argu_desc.arg_name.length() != 0)
      {
        const std::string& name = argu_desc.arg_name;

        auto iter = m_options.find(name);

        if (iter == m_options.end())
        {
          if (m_allow_unrecognised)
          {
            // keep unrecognised options in argument list, skip to next argument
            unmatched.emplace_back(argv[current]);
            ++current;
            continue;
          }
          //error
          throw_or_mimic<option_not_exists_exception>(name);
        }

        auto opt = iter->second;

        //equals provided for long option?
        if (argu_desc.set_value)
        {
          //parse the option given

          parse_option(opt, name, argu_desc.value);
        }
        else
        {
          //parse the next argument
          checked_parse_arg(argc, argv, current, opt, name);
        }
      }

    }

    ++current;
  }

  for (auto& opt : m_options)
  {
    auto& detail = opt.second;
    const auto& value = detail->value();

    auto& store = m_parsed[detail->hash()];

    if (value.has_default()) {
      if (!store.count() && !store.has_default()) {
        parse_default(detail);
      }
    }
    else {
      parse_no_value(detail);
    }
  }

  if (consume_remaining)
  {
    while (current < argc)
    {
      if (!consume_positional(argv[current], next_positional)) {
        break;
      }
      ++current;
    }

    //adjust argv for any that couldn't be swallowed
    while (current != argc) {
      unmatched.emplace_back(argv[current]);
      ++current;
    }
  }

  finalise_aliases();

  ParseResult parsed(std::move(m_keys), std::move(m_parsed), std::move(m_sequential), std::move(m_defaults), std::move(unmatched));
  return parsed;
}

inline
void
OptionParser::finalise_aliases()
{
  for (auto& option: m_options)
  {
    auto& detail = *option.second;
    auto hash = detail.hash();
    m_keys[detail.short_name()] = hash;
    m_keys[detail.long_name()] = hash;

    m_parsed.emplace(hash, OptionValue());
  }
}

inline
void
Options::add_option
(
  const std::string& group,
  const Option& option
)
{
    add_options(group, {option});
}

inline
void
Options::add_option
(
  const std::string& group,
  const std::string& s,
  const std::string& l,
  std::string desc,
  const std::shared_ptr<const Value>& value,
  std::string arg_help
)
{
  auto stringDesc = toLocalString(std::move(desc));
  auto option = std::make_shared<OptionDetails>(s, l, stringDesc, value);

  if (!s.empty())
  {
    add_one_option(s, option);
  }

  if (!l.empty())
  {
    add_one_option(l, option);
  }

  m_option_list.push_front(*option.get());
  auto iter = m_option_list.begin();
  m_option_map[s] = iter;
  m_option_map[l] = iter;

  //add the help details
  auto& options = m_help[group];

  options.options.emplace_back(HelpOptionDetails{s, l, stringDesc,
      value->has_default(), value->get_default_value(),
      value->has_implicit(), value->get_implicit_value(),
      std::move(arg_help),
      value->is_container(),
      value->is_boolean()});
}

inline
void
Options::add_one_option
(
  const std::string& option,
  const std::shared_ptr<OptionDetails>& details
)
{
  auto in = m_options->emplace(option, details);

  if (!in.second)
  {
    throw_or_mimic<option_exists_error>(option);
  }
}

inline
String
Options::help_one_group(const std::string& g) const
{
  using OptionHelp = std::vector<std::pair<String, String>>;

  auto group = m_help.find(g);
  if (group == m_help.end())
  {
    return "";
  }

  OptionHelp format;

  size_t longest = 0;

  String result;

  if (!g.empty())
  {
    result += toLocalString(" " + g + " options:\n");
  }

  for (const auto& o : group->second.options)
  {
    if (m_positional_set.find(o.l) != m_positional_set.end() &&
        !m_show_positional)
    {
      continue;
    }

    auto s = format_option(o);
    longest = (std::max)(longest, stringLength(s));
    format.push_back(std::make_pair(s, String()));
  }
  longest = (std::min)(longest, OPTION_LONGEST);

  //widest allowed description -- min 10 chars for helptext/line
  size_t allowed = 10;
  if (m_width > allowed + longest + OPTION_DESC_GAP)
  {
    allowed = m_width - longest - OPTION_DESC_GAP;
  }

  auto fiter = format.begin();
  for (const auto& o : group->second.options)
  {
    if (m_positional_set.find(o.l) != m_positional_set.end() &&
        !m_show_positional)
    {
      continue;
    }

    auto d = format_description(o, longest + OPTION_DESC_GAP, allowed, m_tab_expansion);

    result += fiter->first;
    if (stringLength(fiter->first) > longest)
    {
      result += '\n';
      result += toLocalString(std::string(longest + OPTION_DESC_GAP, ' '));
    }
    else
    {
      result += toLocalString(std::string(longest + OPTION_DESC_GAP -
        stringLength(fiter->first),
        ' '));
    }
    result += d;
    result += '\n';

    ++fiter;
  }

  return result;
}

inline
void
Options::generate_group_help
(
  String& result,
  const std::vector<std::string>& print_groups
) const
{
  for (size_t i = 0; i != print_groups.size(); ++i)
  {
    const String& group_help_text = help_one_group(print_groups[i]);
    if (empty(group_help_text))
    {
      continue;
    }
    result += group_help_text;
    if (i < print_groups.size() - 1)
    {
      result += '\n';
    }
  }
}

inline
void
Options::generate_all_groups_help(String& result) const
{
  std::vector<std::string> all_groups;

  std::transform(
    m_help.begin(),
    m_help.end(),
    std::back_inserter(all_groups),
    [] (const std::map<std::string, HelpGroupDetails>::value_type& group)
    {
      return group.first;
    }
  );

  generate_group_help(result, all_groups);
}

inline
std::string
Options::help(const std::vector<std::string>& help_groups) const
{
  String result = m_help_string + "\nUsage:\n  " +
    toLocalString(m_program) + " " + toLocalString(m_custom_help);

  if (!m_positional.empty() && !m_positional_help.empty()) {
    result += " " + toLocalString(m_positional_help);
  }

  result += "\n\n";

  if (help_groups.empty())
  {
    generate_all_groups_help(result);
  }
  else
  {
    generate_group_help(result, help_groups);
  }

  return toUTF8String(result);
}

inline
std::vector<std::string>
Options::groups() const
{
  std::vector<std::string> g;

  std::transform(
    m_help.begin(),
    m_help.end(),
    std::back_inserter(g),
    [] (const std::map<std::string, HelpGroupDetails>::value_type& pair)
    {
      return pair.first;
    }
  );

  return g;
}

inline
const HelpGroupDetails&
Options::group_help(const std::string& group) const
{
  return m_help.at(group);
}

} // namespace cxxopts

#endif //CXXOPTS_HPP_INCLUDED


////////////////////////////////////////////////////////////////////////////////
// FILE 9/27: debug_utils.cu
// RELATIVE PATH: tsne-cuda/debug_utils.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief 
 * 
 * @file debug_utils.cu
 * @author your name
 * @date 2018-05-05
 * 
 */

#include <thrust/complex.h>
#include "debug_utils.h"

template <typename T>
void tsne::debug::PrintArray(
    const thrust::device_vector<T>& d_matrix,
    const int N,
    const int M) {
    for (size_t i = 0; i < N; i++) {
        for (size_t j = 0; j < M; j++) {
            std::cout << d_matrix[i + j * N] << " ";
        }
        std::cout << std::endl;
    }
}

template <typename T>
void tsne::debug::writeData(const thrust::device_vector<T>& data, const int N, std::string filename)
{
    std::ofstream out;
    out.open(filename);
    for (int i = 0; i < N; ++i) {
        out << data[i] << std::endl;
    }
    out.close();
}

template void tsne::debug::PrintArray<float>(
        const thrust::device_vector<float> &d_matrix,
        const int N, const int M);
template void tsne::debug::PrintArray<int64_t>(
        const thrust::device_vector<int64_t> &d_matrix,
        const int N, const int M);
template void tsne::debug::PrintArray<int32_t>(
        const thrust::device_vector<int32_t> &d_matrix,
        const int N, const int M);
template void tsne::debug::PrintArray<uint32_t>(
        const thrust::device_vector<uint32_t> &d_matrix,
        const int N, const int M);

template void tsne::debug::writeData<int>(const thrust::device_vector<int>& data, const int N, std::string filename);
template void tsne::debug::writeData<float>(const thrust::device_vector<float>& data, const int N, std::string filename);
template void tsne::debug::writeData<thrust::complex<float>>(const thrust::device_vector<thrust::complex<float>>& data, const int N, std::string filename);



////////////////////////////////////////////////////////////////////////////////
// FILE 10/27: debug_utils.h
// RELATIVE PATH: tsne-cuda/debug_utils.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Debugging Utilities
 * 
 * @file debug_utils.h
 * @author David chan
 * @date 2018-05-05
 * Copyright (c) 2018, Regents of the University of California
 */


#ifndef SRC_INCLUDE_UTIL_DEBUG_UTILS_H_
#define SRC_INCLUDE_UTIL_DEBUG_UTILS_H_

#include "common.h"

namespace tsne {
namespace debug {

/**
 * @brief Print the NxM device matrix
 * 
 * @tparam T The type of the device matrix
 * @param d_matrix The NxM matrix to print
 * @param N The number of rows in the matrix
 * @param M The number of columns in the matrix
 */
template <typename T>
void PrintArray(const thrust::device_vector<T> &d_matrix,
    const int N, const int M);

template <typename T>
void writeData(const thrust::device_vector<T>& data, const int N, std::string filename);

}  // namespace debug
}  // namespace tsne


#endif  // SRC_INCLUDE_UTIL_DEBUG_UTILS_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 11/27: distance_utils.cu
// RELATIVE PATH: tsne-cuda/distance_utils.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Implementation of different distances
 *
 * @file distance_utils.cu
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#include <chrono>
#include <future>
#include <fstream>
#include "distance_utils.h"

void tsne::utils::KNearestNeighbors(
    std::string data_folder,
    int64_t* indices,               // output indices
    float* distances,               // output distances
    const int num_dims,             // number of pixels per image = 784
    const int num_points,           // number of images
    const int num_near_neighbors)   // default value is 32
{
    std::cout << "num_points: " << num_points << std::endl;
    std::cout << "num_dims: " << num_dims << std::endl;
    std::cout << "num_near_neighbors: " << num_near_neighbors << std::endl;

    std::string distances_file = data_folder + "distances";
    std::ifstream dist_file(distances_file, std::ios::in | std::ios::binary);
    float dist_val = 0.0f;
    for (int i = 0 ; i < num_points*num_near_neighbors; ++i) {
        dist_file.read(reinterpret_cast<char*>(&dist_val), sizeof(float));
        if (dist_file.gcount() != 4) {
            std::cout << "E: distance file read error." << std::endl;
        }
        distances[i] = dist_val;
    }

    std::string indices_file = data_folder + "indices";
    std::ifstream ind_file(indices_file, std::ios::in | std::ios::binary);
    long ind_val = 0;
    for (int i = 0 ; i < num_points*num_near_neighbors; ++i) {
        ind_file.read(reinterpret_cast<char*>(&ind_val), sizeof(long));
        if (ind_file.gcount() != 8) {
            std::cout << "E: index file read error." << std::endl;
        }
        indices[i] = ind_val;
    }

    // std::cout << "distance values:\n";
    // for (int i = 0; i < 8; ++i) {
    //     std::cout << distances[i] << " ";
    // }
    // std::cout << "...\n";

    // std::cout << "index values:\n";
    // for (int i = 0; i < 8; ++i) {
    //     std::cout << indices[i] << " ";
    // }
    // std::cout << "...\n";
}

// TODO: Add -1 notification here... and how to deal with it if it happens
// TODO: Maybe think about getting FAISS to return integers (long-term todo)
__global__
void PostprocessNeighborIndicesKernel(
    volatile int* __restrict__ pij_indices,
    const long*   __restrict__ knn_indices,
    const int num_points,
    const int num_neighbors)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points * num_neighbors)
        return;
    pij_indices[tid] = (int)knn_indices[tid];
}

void tsne::utils::PostprocessNeighborIndices(
    thrust::device_vector<int>& pij_indices,
    thrust::device_vector<int64_t>& knn_indices,
    const int num_points,
    const int num_neighbors)
{
    const int num_threads = 256;
    const int num_blocks = iDivUp(num_points * num_neighbors, num_threads);
    PostprocessNeighborIndicesKernel<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(pij_indices.data()),
        thrust::raw_pointer_cast(knn_indices.data()),
        num_points,
        num_neighbors
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/27: distance_utils.h
// RELATIVE PATH: tsne-cuda/distance_utils.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Utilities for the computation of various distances
 *
 * @file distance_utils.h
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_UTIL_DISTANCE_UTILS_H_
#define SRC_INCLUDE_UTIL_DISTANCE_UTILS_H_

// CXX Includes
#include <stdint.h>

// Local Includes
#include "common.h"
#include "options.h"
#include "cuda_utils.h"
#include "math_utils.h"

namespace tsne
{
namespace utils
{

/**
* @brief Use FAISS to compute the k-nearest neighbors for the given points
*
* @param gpu_opt GPU Options object
* @param base_opt Base Options object
* @param indices The index array that goes with the distance array (N_POINTSxK) row-major (so I[K*i + j] gives the j'th nearest neighbor of the i'th point)
* @param distances The euclidean distance array (true euclidean distance, not squared) (N_POINTSxK) row-major
* @param points The points of which you want the k nearest neighbors (N_POINTSxN_DIMS) row-major (so points[N_DIM*i + j] gives the j'th dim of the i'th point)
* @param num_dims The number of dimensions of the input points
* @param num_points The number of input points
* @param K The number of nearest neighbors to return. If >=1024, this function uses the CPU instead of the GPU
*/
void KNearestNeighbors(
    std::string data_folder,
    int64_t* indices,
    float* distances,
    const int num_dims,
    const int num_points,
    const int num_near_neighbots);

void PostprocessNeighborIndices(
    thrust::device_vector<int>& pij_indices,
    thrust::device_vector<int64_t>& knn_indices,
    const int num_points,
    const int num_neighbors);

} // namespace utils
} // namespace tsne
#endif // SRC_INCLUDE_UTIL_DISTANCE_UTILS_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 13/27: fit_tsne.cu
// RELATIVE PATH: tsne-cuda/fit_tsne.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
    Compute t-SNE via Barnes-Hut for NlogN time.
*/

#include <chrono>
#include "fit_tsne.h"

// #ifndef DEBUG_TIME
// #define DEBUG_TIME
// #endif

#define TIMER_START_() time_start_ = std::chrono::steady_clock::now();
#define TIMER_END_()                                                                         \
    time_end_ = std::chrono::steady_clock::now();                                            \
    time_total_  += std::chrono::duration<double, std::milli>(time_end_ - time_start_).count();
#define TIMER_PRINT_(name) std::cout << name <<": " << time_total_ / 1e3 << " s\n";

#ifdef DEBUG_TIME

#define START_IL_TIMER() start = std::chrono::steady_clock::now();
#define END_IL_TIMER(x)                                                             \
    stop = std::chrono::steady_clock::now();                                        \
    duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start); \
    x += duration;                                                                  \
    total_time += duration;
#define PRINT_IL_TIMER(x) std::cout << #x << ": " << ((float)x.count()) / 1000000.0 << "s" << std::endl
#endif

double tsne::RunTsne(tsne::Options& opt)
{
    std::chrono::steady_clock::time_point time_start_;
    std::chrono::steady_clock::time_point time_end_;
    double time_total_ = 0.0;

#ifdef DEBUG_TIME
    auto start = std::chrono::steady_clock::now();
    auto stop  = std::chrono::steady_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(stop - start);

    auto total_time             = duration;
    auto _time_initialization   = duration;
    auto _time_knn              = duration;
    auto _time_symmetry         = duration;
    auto _time_init_low_dim     = duration;
    auto _time_init_fft         = duration;
    auto _time_precompute_2d    = duration;
    auto _time_nbodyfft         = duration;
    auto _time_compute_charges  = duration;
    auto _time_other            = duration;
    auto _time_repl             = duration;
    auto _time_attr             = duration;
    auto _time_apply_forces     = duration;
#endif

    // Check the validity of the options file
    if (!opt.validate()) {
        std::cout << "E: Invalid options file. Terminating." << std::endl;
        return 0.0;
    }

    // Get constants from options
    const int num_points            = opt.num_points;   // number of images
    const int high_dim              = opt.num_dims;     // number of pixels per image

    // TODO: Warn if the number of neighbors is more than the number of points
    const int num_neighbors                 = (opt.num_neighbors < num_points) ? opt.num_neighbors : num_points;
    const float perplexity                  = opt.perplexity;
    const float perplexity_search_epsilon   = opt.perplexity_search_epsilon;
    const float eta                         = opt.learning_rate;
    float momentum                          = opt.pre_exaggeration_momentum;
    float attr_exaggeration                 = opt.early_exaggeration;
    float normalization                     = 0.0f;

    // Allocate host memory
    // TODO: Pre-determine GPU/CPU memory requirements, since we will know them ahead of time, and can estimate
    // if you're going to run out of GPU memory
    // TODO: Investigate what it takes to use unified memory + Async fetch and execution
    long*  knn_indices      = new long[ num_points * num_neighbors];
    float* knn_distances    = new float[num_points * num_neighbors];
    memset(knn_distances, 0.0f, num_points * num_neighbors * sizeof(float));

    if (opt.verbosity > 0) {
        std::cout << "done.\nKNN Load...\n" << std::flush;
    }

    TIMER_START_()
    // Compute approximate K Nearest Neighbors and squared distances
    // TODO: See if we can gain some time here by updating FAISS, and building better indicies
    // TODO: Add suport for arbitrary metrics on GPU (Introduced by recent FAISS computation)
    // TODO: Expose Multi-GPU computation (+ Add streaming memory support for GPU optimization)
    std::string data_folder = "./data/mnist_faissed/";
    // std::string data_folder = "./data/cifar10_faissed/";
    tsne::utils::KNearestNeighbors(
        std::move(data_folder), // folder containing input files
        knn_indices,            // *** output indices   ***
        knn_distances,          // *** output distances ***
        high_dim,               // number of pixels per image = 784
        num_points,             // number of images
        num_neighbors);
    TIMER_END_()

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    GpuErrorCheck(cudaSetDevice(0));

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_initialization);
#endif

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    thrust::device_vector<long> knn_indices_device(knn_indices, knn_indices + num_points * num_neighbors);
    thrust::device_vector<int>  pij_indices_device(num_points * num_neighbors);

    tsne::utils::PostprocessNeighborIndices(    // pij_indices_device[i] = (int)knn_indices_device
        pij_indices_device,     // output
        knn_indices_device,     // input
        num_points,
        num_neighbors);

    // Max-norm the distances to avoid exponentiating by large numbers
    thrust::device_vector<float> knn_distances_device(knn_distances, knn_distances + num_points * num_neighbors);
    tsne::utils::MaxNormalizeDeviceVector(      // divide by max abs value
        knn_distances_device);           // input and output

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_knn);
#endif

    if (opt.verbosity > 0) {
        std::cout << "done.\nComputing Pij matrix... " << std::endl;
    }

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    // Search Perplexity
    thrust::device_vector<float> pij_nonsymmetric_device(num_points * num_neighbors);
    tsne::SearchPerplexity(
        pij_nonsymmetric_device,    // output
        knn_distances_device,       // input
        perplexity,
        perplexity_search_epsilon,
        num_points,
        num_neighbors);
    GpuErrorCheck(cudaDeviceSynchronize());

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_symmetry);
#endif

    // Clean up memory
    knn_indices_device.clear();
    knn_indices_device.shrink_to_fit();
    knn_distances_device.clear();
    knn_distances_device.shrink_to_fit();
    delete[] knn_indices;
    delete[] knn_distances;

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    // Symmetrize the pij matrix
    thrust::device_vector<float> pij_symmetric_device(num_points * num_neighbors);
    tsne::utils::SymmetrizeMatrixV2(
        pij_symmetric_device,       // output
        pij_nonsymmetric_device,    // input
        pij_indices_device,         // input
        num_points,
        num_neighbors);
    GpuErrorCheck(cudaDeviceSynchronize());

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_symmetry);
#endif

    // Clean up memory
    pij_nonsymmetric_device.clear();
    pij_nonsymmetric_device.shrink_to_fit();

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    // Declare memory
    thrust::device_vector<float> attractive_forces_device(opt.num_points * 2);
    thrust::device_vector<float> repulsive_forces_device( opt.num_points * 2);
    thrust::device_vector<float> gains_device(            opt.num_points * 2);
    thrust::device_vector<float> old_forces_device(       opt.num_points * 2);
    thrust::device_vector<float> ones_device(             opt.num_points * 2);
    thrust::device_vector<float> normalization_vec_device(opt.num_points);
    thrust::device_vector<float> pij_workspace_device(num_points * num_neighbors * 2);

    thrust::fill(gains_device.begin(),      gains_device.begin()      + opt.num_points * 2, 1.0f);
    thrust::fill(old_forces_device.begin(), old_forces_device.begin() + opt.num_points * 2, 0.0f);
    thrust::fill(ones_device.begin(),       ones_device.begin()       + opt.num_points * 2, 1.0f);

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_symmetry);
#endif

    if (opt.verbosity > 0) {
        std::cout << "done.\nInitializing low dim points... " << std::flush;
    }

    thrust::host_vector<float> points_host(num_points * 2);

    TIMER_START_()
    if (opt.initialization == tsne::TSNE_INIT::GAUSSIAN) { // Random gaussian initialization
        std::ifstream points_file;
        points_file.open("./data/points.txt");
        if (!points_file) std::cerr << "Can't open points.txt!";
        if (points_file.is_open()) {
            int i = 0;
            while (!points_file.eof()) {
                points_file >> points_host[i++];
            }
            points_file.close();
            i--;
            if (i != num_points * 2) {
                std::cout << "Number of data points read: " << i << std::endl;
                std::cout << "That is incorrect\n";
                exit(1);
            }
        } else {
            std::cout << "Can't read points file\n";
            exit(1);
        }
    } else { // Invalid initialization
        std::cerr << "E: Invalid initialization type specified." << std::endl;
        exit(1);
    }
    TIMER_END_()

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    // Initialize Low-Dim Points
    thrust::device_vector<float> points_device(num_points * 2);
    thrust::copy(points_host.begin(), points_host.end(), points_device.begin());

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_init_low_dim);
#endif

    points_host.clear();
    points_host.shrink_to_fit();

    // FIT-TNSE Parameters
    const int n_terms = 4;
    const int n_interp_points = 3;
    int n_boxes_per_dim = 125;

    // FFTW works faster on numbers that can be written as  2^a 3^b 5^c 7^d
    // 11^e 13^f, where e+f is either 0 or 1, and the other exponents are
    // arbitrary
    int allowed_n_boxes_per_dim[21] = {25, 36, 50, 55, 60, 65, 70, 75, 80, 85, 90, 96, 100, 110, 120, 130, 140, 150, 175, 200, 1125};
    if (n_boxes_per_dim < allowed_n_boxes_per_dim[20]) { //Round up to nearest grid point
        int chosen_i;
        for (chosen_i = 0; allowed_n_boxes_per_dim[chosen_i] < n_boxes_per_dim; chosen_i++)
            ;
        n_boxes_per_dim = allowed_n_boxes_per_dim[chosen_i];
    }

    int n_total_boxes       = n_boxes_per_dim * n_boxes_per_dim;
    int total_interp_points = n_interp_points * n_interp_points * n_total_boxes;
    int n_fft_coeffs_half   = n_interp_points * n_boxes_per_dim;
    int n_fft_coeffs        = n_interp_points * n_boxes_per_dim * 2;
    // int n_interp_points_1d  = n_interp_points * n_boxes_per_dim;
    int N = num_points;

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    // FIT-TSNE Device Vectors
    thrust::device_vector<int>   point_box_idx_device(N);
    thrust::device_vector<float> x_in_box_device(N);
    thrust::device_vector<float> y_in_box_device(N);
    thrust::device_vector<float> y_tilde_values(total_interp_points * n_terms);
    thrust::device_vector<float> x_interpolated_values_device(N * n_interp_points);
    thrust::device_vector<float> y_interpolated_values_device(N * n_interp_points);
    thrust::device_vector<float> potentialsQij_device(N * n_terms);
    thrust::device_vector<float> w_coefficients_device(total_interp_points * n_terms);
    thrust::device_vector<float> chargesQij_device(N * n_terms);
    thrust::device_vector<float> box_lower_bounds_device(2 * n_total_boxes);
    thrust::device_vector<float> box_upper_bounds_device(2 * n_total_boxes);

    thrust::device_vector<float> kernel_tilde_device(                     n_fft_coeffs * n_fft_coeffs);
    thrust::device_vector<thrust::complex<float>> fft_kernel_tilde_device(n_fft_coeffs * n_fft_coeffs);

    thrust::device_vector<thrust::complex<float>> fft_scratchpad_device(  n_fft_coeffs * n_fft_coeffs       * n_terms); // added

    thrust::device_vector<float> fft_input(                               n_fft_coeffs * n_fft_coeffs       * n_terms);
    thrust::device_vector<thrust::complex<float>> fft_w_coefficients(     n_fft_coeffs * (n_fft_coeffs/2+1) * n_terms);
    thrust::device_vector<float> fft_output(                              n_fft_coeffs * n_fft_coeffs       * n_terms);

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_init_fft);
#endif

    // Easier to compute denominator on CPU, so we should just calculate y_tilde_spacing on CPU also
    float h = 1 / (float)n_interp_points;
    float y_tilde_spacings[n_interp_points];
    y_tilde_spacings[0] = h / 2;
    for (int i = 1; i < n_interp_points; i++) {
        y_tilde_spacings[i] = y_tilde_spacings[i - 1] + h;
    }
    float denominator[n_interp_points];
    for (int i = 0; i < n_interp_points; i++) {
        denominator[i] = 1;
        for (int j = 0; j < n_interp_points; j++) {
            if (i != j) {
                denominator[i] *= y_tilde_spacings[i] - y_tilde_spacings[j];
            }
        }
    }

#ifdef DEBUG_TIME
    START_IL_TIMER();
#endif

    thrust::device_vector<float> y_tilde_spacings_device(y_tilde_spacings, y_tilde_spacings + n_interp_points);
    thrust::device_vector<float> denominator_device(denominator, denominator + n_interp_points);
    thrust::fill(fft_input.begin(), fft_input.begin() + n_fft_coeffs * n_fft_coeffs * n_terms, 0.0f);

#ifdef DEBUG_TIME
    END_IL_TIMER(_time_init_fft);
#endif

    if (opt.verbosity > 0) {
        std::cout << "done." << std::endl;
    }

    double duration_fft1 = 0.0, duration_fft2 = 0.0;

    // Support for infinite iteration
    for (size_t step = 0; step != opt.iterations; step++) {

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif
        // TODO: We might be able to write a kernel which does this more efficiently. It probably doesn't require much
        // TODO: but it could be done.
        thrust::fill(w_coefficients_device.begin(), w_coefficients_device.end(), 0.0f);
        thrust::fill(potentialsQij_device.begin(),  potentialsQij_device.end(),  0.0f);
#ifdef DEBUG_TIME
        END_IL_TIMER(_time_other);
#endif

        // Setup learning rate schedule
        if (step == opt.force_magnify_iters) {
            momentum = opt.post_exaggeration_momentum;
            attr_exaggeration = 1.0f;
        }

        // Prepare the terms that we'll use to compute the sum i.e. the repulsive forces
#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif
        tsne::ComputeChargesQij(
            chargesQij_device,      // output
            points_device,          // input
            num_points,
            n_terms);
#ifdef DEBUG_TIME
        END_IL_TIMER(_time_compute_charges);
#endif

        // Compute Minimax elements
#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif
        auto minimax_iter = thrust::minmax_element(points_device.begin(), points_device.end());
        float min_coord = minimax_iter.first[0];
        float max_coord = minimax_iter.second[0];
#ifdef DEBUG_TIME
        END_IL_TIMER(_time_precompute_2d);
#endif

        float box_width = (max_coord - min_coord) / (float)n_boxes_per_dim;
        if (step < 30) {
            std::cout << "step: " << step << " min_coord: " << min_coord << " max_coord: " << max_coord << std::endl;
            std::cout << " box_width: " << box_width << std::endl;
        }

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif

        // Compute the number of boxes in a single dimension and the total number of boxes in 2d
        tsne::PrecomputeFFT2D(
            max_coord,                  // input
            min_coord,                  // input
            max_coord,                  // input
            min_coord,                  // input
            n_boxes_per_dim,            // 130
            n_interp_points,            // 3
            box_lower_bounds_device,    // output: 2 * n_total_boxes size buffer [where n_total_boxes = 130 x 130]
            box_upper_bounds_device,    // output: 2 * n_total_boxes size buffer [where n_total_boxes = 130 x 130]
            kernel_tilde_device,        // output?: n_fft_coeffs * n_fft_coeffs size buffer [n_fft_coeffs = 2 x 3 x 130]
            fft_kernel_tilde_device,    // output:  n_fft_coeffs * n_fft_coeffs size buffer
            fft_scratchpad_device, duration_fft1);

#ifdef DEBUG_TIME
        END_IL_TIMER(_time_precompute_2d);
#endif

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif

        tsne::NbodyFFT2D(
            fft_kernel_tilde_device,            // input
            fft_w_coefficients,                 // intermediate value
            N,
            n_terms,
            n_boxes_per_dim,
            n_interp_points,
            n_total_boxes,
            total_interp_points,
            min_coord,
            box_width,
            n_fft_coeffs_half,
            n_fft_coeffs,
            fft_input,                          // intermediate value
            fft_output,                         // intermediate value
            point_box_idx_device,               // intermediate value
            x_in_box_device,                    // intermediate value
            y_in_box_device,                    // intermediate value
            points_device,                      // input
            box_lower_bounds_device,            // input
            y_tilde_spacings_device,            // input (calculated outside the loop)
            denominator_device,                 // input (calculated outside the loop)
            y_tilde_values,                     // intermediate value
            w_coefficients_device,
            chargesQij_device,                  // input
            x_interpolated_values_device,       // intermediate value
            y_interpolated_values_device,       // intermediate value
            potentialsQij_device,               // intermediate value
            fft_scratchpad_device, duration_fft2);

#ifdef DEBUG_TIME
        END_IL_TIMER(_time_nbodyfft);
#endif

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif

        // TODO: We can overlap the computation of the attractive and repulsive forces, this requires changing the
        // TODO: default streams of the code in both of these methods
        // TODO: See: https://stackoverflow.com/questions/24368197/getting-cuda-thrust-to-use-a-cuda-stream-of-your-choice
        // Make the negative term, or F_rep in the equation 3 of the paper

        // Calculate Repulsive Forces
        normalization = tsne::ComputeRepulsiveForces(
            repulsive_forces_device,    // num_points * 2                   (output: uninitialized)
            normalization_vec_device,   // num_points                       (output: uninitialized)
            points_device,              // num_points * 2                   (input: initially randomly generated)
            potentialsQij_device,       // N * n_terms = num_points * 4     (input)
            num_points,
            n_terms);

#ifdef DEBUG_TIME
        END_IL_TIMER(_time_repl);
#endif

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif

        // Calculate Attractive Forces
        tsne::ComputeAttractiveForcesV3(
            attractive_forces_device,   // num_points * 2                   (output: uninitialized)
            pij_symmetric_device,       // num_points * num_neighbors       (input: calculated using SymmetrizeMatrixV2)
            pij_indices_device,         // num_points * num_neighbors       (input: calculated using PostprocessNeighborIndices)
            pij_workspace_device,       // num_points * num_neighbors * 2   (output)
            points_device,              // num_points * 2                   (input: initially randomly generated)
            ones_device,                // num_points * 2                   (input: all 1.0f)
            num_points,
            num_neighbors);

#ifdef DEBUG_TIME
        END_IL_TIMER(_time_attr);
#endif

#ifdef DEBUG_TIME
        START_IL_TIMER();
#endif

        // TODO: Add stream synchronization here.

        // Apply Forces
        tsne::ApplyForces(
            points_device,              // num_points * 2                   (input/output: initially randomly generated)
            attractive_forces_device,   // num_points * 2                   (input/output: calculated using ComputeAttractiveForcesV3)
            repulsive_forces_device,    // num_points * 2                   (input/output: calculated using ComputeRepulsiveForces)
            gains_device,               // num_points * 2                   (input/output: all 1.0f)
            old_forces_device,          // num_points * 2                   (input/output: all 0.0f)
            eta,                        // scalar                           (learning rate)
            normalization,              // scalar                           (return value of ComputeRepulsiveForces)
            momentum,
            attr_exaggeration,
            num_points);

        // Compute the gradient norm
        float grad_norm = tsne::utils::L2NormDeviceVector(old_forces_device);

#ifdef DEBUG_TIME
        END_IL_TIMER(_time_apply_forces);
#endif

        if (grad_norm < opt.min_gradient_norm) {
            if (opt.verbosity >= 1) {
                std::cout << "Reached minimum gradient norm: " << grad_norm << std::endl;
            }
            break;
        }

        if (opt.verbosity >= 1 && step % opt.print_interval == 0) {
            std::cout << "[Step " << step << "] Avg. Gradient Norm: " << grad_norm << std::endl;
        }
    } // End for loop
    // std::cout << "DFT2D1gpu : duration_fft2: " << duration_fft2 << " ms" << std::endl;
#ifdef DEBUG_TIME
    if (opt.verbosity > 0) {
        PRINT_IL_TIMER(_time_initialization);
        PRINT_IL_TIMER(_time_knn);
        PRINT_IL_TIMER(_time_symmetry);
        PRINT_IL_TIMER(_time_init_low_dim);
        PRINT_IL_TIMER(_time_init_fft);
        PRINT_IL_TIMER(_time_compute_charges);
        PRINT_IL_TIMER(_time_precompute_2d);
        PRINT_IL_TIMER(_time_nbodyfft);
        PRINT_IL_TIMER(_time_repl);
        PRINT_IL_TIMER(_time_attr);
        PRINT_IL_TIMER(_time_apply_forces);
        PRINT_IL_TIMER(_time_other);
        // PRINT_IL_TIMER(total_time);
    }
#endif

    // Write output - not timed
    if (opt.get_dump_points()) {
        thrust::host_vector<float> host_ys(num_points * 2);
        thrust::copy(points_device.begin(), points_device.end(), host_ys.begin());

        TIMER_START_()
        std::ofstream dump_file;
        dump_file.open(opt.get_dump_file());
        dump_file << num_points << " " << 2 << std::endl;
        
        for (int i = 0; i < opt.num_points; i++) {
            dump_file << host_ys[i] << " " << host_ys[i + num_points] << std::endl;
        }
        dump_file.close();
        TIMER_END_()

        host_ys.clear();
        host_ys.shrink_to_fit();
    }

    // Return some final values
    opt.trained = true;
    opt.trained_norm = normalization;

    TIMER_PRINT_("time to subtract from total")
    return time_total_;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/27: fit_tsne.h
// RELATIVE PATH: tsne-cuda/fit_tsne.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Barnes-Hut T-SNE implementation O(Nlog(N))
  *
 * @file bh_tsne.h
 * @author David Chan
 * @date 2018-04-15
 */

#ifndef BH_TSNE_H
#define BH_TSNE_H

#include "common.h"

#include "options.h"
#include "cuda_utils.h"
#include "debug_utils.h"
#include "math_utils.h"
#include "matrix_broadcast_utils.h"
#include "distance_utils.h"

#include "apply_forces.h"
#include "attr_forces.h"
#include "perplexity_search.h"
#include "nbodyfft.h"
#include "rep_forces.h"

namespace tsne {
double RunTsne(tsne::Options& opt);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 15/27: main.cu
// RELATIVE PATH: tsne-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

// This file exposes a main file which does most of the testing with command line
// args, so we don't have to re-build to change options.

// Detailed includes
#include <time.h>
#include <string>
#include "fit_tsne.h"
#include "options.h"

// Option parser
#include "cxxopts.hpp"

#define TIMER_START() time_start = std::chrono::steady_clock::now();
#define TIMER_END()                                                                         \
    time_end = std::chrono::steady_clock::now();                                            \
    time_total  = std::chrono::duration<double, std::milli>(time_end - time_start).count();
#define TIMER_PRINT(name) std::cout << name <<": " << (time_total - time_total_) / 1e3 << " s\n";

// #ifndef DEBUG_TIME
// #define DEBUG_TIME
// #endif

#define STRINGIFY(X) #X

#define FOPT(x) result[STRINGIFY(x)].as<float>()
#define SOPT(x) result[STRINGIFY(x)].as<std::string>()
#define IOPT(x) result[STRINGIFY(x)].as<int>()
#define BOPT(x) result[STRINGIFY(x)].as<bool>()

int main(int argc, char** argv)
{
    std::chrono::steady_clock::time_point time_start;
    std::chrono::steady_clock::time_point time_end;
    double time_total = 0.0;
    double time_total_ = 0.0;

    TIMER_START()

    try {
    // Setup command line options
    cxxopts::Options options("TSNE-CUDA","Perform T-SNE in an optimized manner.");
    options.add_options()
        ("l,learning-rate",     "Learning Rate",                                        cxxopts::value<float>()->default_value("200"))
        ("p,perplexity",        "Perplexity",                                           cxxopts::value<float>()->default_value("50.0"))
        ("e,early-ex",          "Early Exaggeration Factor",                            cxxopts::value<float>()->default_value("12.0"))
        ("s,data",              "Which program to run on <cifar10,cifar100,mnist,sim>", cxxopts::value<std::string>()->default_value("sim"))
        ("k,num-points",        "How many simulated points to use",                     cxxopts::value<int>()->default_value("60000"))
        ("u,nearest-neighbors", "How many nearest neighbors should we use",             cxxopts::value<int>()->default_value("32"))
        ("n,num-steps",         "How many steps to take",                               cxxopts::value<int>()->default_value("1000"))
        ("i,viz",               "Use interactive visualization",                        cxxopts::value<bool>()->default_value("false"))
        ("d,dump",              "Dump the output points",                               cxxopts::value<bool>()->default_value("false"))
        ("m,magnitude-factor",  "Magnitude factor for KNN",                             cxxopts::value<float>()->default_value("5.0"))
        ("t,init",              "What kind of initialization to use <unif,gauss>",      cxxopts::value<std::string>()->default_value("gauss"))
        ("f,fname",             "File name for loaded data...",                         cxxopts::value<std::string>()->default_value("../train-images.idx3-ubyte"))
        ("c,connection",        "Address for connection to vis server",                 cxxopts::value<std::string>()->default_value("tcp://localhost:5556"))
        ("q,dim",               "Point Dimensions",                                     cxxopts::value<int>()->default_value("50"))
        ("j,device",            "Device to run on",                                     cxxopts::value<int>()->default_value("0"))
        ("h,help",              "Print help");

    // Parse command line options
    auto result = options.parse(argc, argv);

    if (result.count("help"))
    {
      std::cout << options.help({""}) << std::endl;
      exit(0);
    }

    tsne::TSNE_INIT init_type = tsne::TSNE_INIT::UNIFORM;
    if (SOPT(init).compare("unif") == 0) {
        init_type = tsne::TSNE_INIT::UNIFORM;
    } else {
        init_type = tsne::TSNE_INIT::GAUSSIAN;
    }

    // Do the T-SNE
    printf("Starting TSNE calculation with %u points.\n", IOPT(num-points));

    // Construct the options
    tsne::Options opt(nullptr, IOPT(num-points), IOPT(dim), nullptr);
    opt.perplexity              = FOPT(perplexity);
    opt.learning_rate           = FOPT(learning-rate);
    opt.early_exaggeration      = FOPT(early-ex);
    opt.iterations              = IOPT(num-steps);
    opt.iterations_no_progress  = IOPT(num-steps);
    opt.magnitude_factor        = FOPT(magnitude-factor);
    opt.num_neighbors           = IOPT(nearest-neighbors);
    opt.initialization          = init_type;

    if (BOPT(dump)) {
        opt.enable_dump("dump_ys.txt", 1);
    }
    if (BOPT(viz)) {
        opt.enable_viz(SOPT(connection));
    }

    // Do the t-SNE
    time_total_ = tsne::RunTsne(opt);
    std::cout << "\nDone!\n";
    } catch (std::exception const& e) {
        std::cout << "Exception: " << e.what() << "\n";
    }

    TIMER_END()
    TIMER_PRINT("tsne - total time for whole calculation")

    return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 16/27: math_utils.cu
// RELATIVE PATH: tsne-cuda/math_utils.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Implementation of the math_utils.h file
 *
 * @file math_utils.cu
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#include "math_utils.h"

float tsne::utils::L2NormDeviceVector(
    const thrust::device_vector<float>& d_vector)
{
    return std::sqrt(thrust::transform_reduce(
        d_vector.begin(),
        d_vector.end(),
        tsne::utils::FunctionalSquare(),
        0.0f,
        thrust::plus<float>()));
}

void tsne::utils::MaxNormalizeDeviceVector(
    thrust::device_vector<float>& d_vector)
{
    float max_val = thrust::transform_reduce(d_vector.begin(), d_vector.end(), tsne::utils::FunctionalAbs(), 0.0f, thrust::maximum<float>());

    thrust::constant_iterator<float> division_iterator(max_val);
    thrust::transform(d_vector.begin(), d_vector.end(), division_iterator, d_vector.begin(), thrust::divides<float>());
}

__global__
void syv2k(
          float* __restrict__ pij_sym,
    const float* __restrict__ pij_non_sym,
    const int*   __restrict__ pij_indices,
    const int num_points,
    const int num_neighbors)
{
    int tid, i, j, jend;
    float pij_acc;

    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points * num_neighbors) {
        return;
    }

    i = tid / num_neighbors;
    j = pij_indices[tid];

    pij_acc = pij_non_sym[tid];
    jend = (j + 1) * num_neighbors;
    for (int jidx = j * num_neighbors; jidx < jend; jidx++) {
        pij_acc += pij_indices[jidx] == i ? pij_non_sym[jidx] : 0.0f;
    }
    pij_sym[tid] = pij_acc / (2.0f * num_points);
}

void tsne::utils::SymmetrizeMatrixV2(
    thrust::device_vector<float>&   pij_symmetric,     // output
    thrust::device_vector<float>&   pij_nonsymmetric,  // input
    thrust::device_vector<int32_t>& pij_indices,       // input
    const int num_points,
    const int num_neighbors)
{
    const int num_threads = 256; //1024;
    const int num_blocks = iDivUp(num_points * num_neighbors, num_threads);

    syv2k<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(pij_symmetric.data()),
        thrust::raw_pointer_cast(pij_nonsymmetric.data()),
        thrust::raw_pointer_cast(pij_indices.data()),
        num_points,
        num_neighbors
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 17/27: math_utils.h
// RELATIVE PATH: tsne-cuda/math_utils.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Utilities for doing math of different sorts
 *
 * @file math_utils.h
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_UTIL_MATH_UTILS_H_
#define SRC_INCLUDE_UTIL_MATH_UTILS_H_

#include "common.h"
#include "options.h"
#include "matrix_broadcast_utils.h"
#include "thrust_transform_functions.h"

namespace tsne
{
    namespace utils
    {

        /**
         * @brief Compute the L2 Norm of a device vector
         *
         * @param d_vector The vector to compute the norm of
         * @return float The L2 Norm
         */
        float L2NormDeviceVector(const thrust::device_vector<float>& d_vector);

        /**
         * @brief Max-normalize a device vector in place
         *
         * @param d_vector The vector to normalize
         */
        void MaxNormalizeDeviceVector(thrust::device_vector<float>& d_vector);

        // V2 Symmetrization
        void SymmetrizeMatrixV2(
            thrust::device_vector<float>&   pij_symmetric,
            thrust::device_vector<float>&   pij_nonsymmetric,
            thrust::device_vector<int32_t>& pij_indices,
            const int num_points,
            const int num_neighbors);

    } // namespace utils
} // namespace tsne

#endif // SRC_INCLUDE_UTIL_MATH_UTILS_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 18/27: matrix_broadcast_utils.cu
// RELATIVE PATH: tsne-cuda/matrix_broadcast_utils.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Implementation file for matrix broadcasting
 * 
 * @file matrix_broadcast.cu
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#include <thrust/complex.h>
#include "matrix_broadcast_utils.h"

// Performs the operation matrix[i, :] = binary_op(matrix[i, :],
// alpha * vector) for each row i in the matrix
template<typename BinaryFunction, typename T>
__global__ void tsne::utils::BroadcastRowVector(
          T* __restrict__ d_matrix,
    const T* __restrict__ d_vector,
    const int N,
    const int M,
    BinaryFunction binary_operation,
    const T alpha)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int i = tid % N;
    const int j = tid / N;
    if (j < M) {
        d_matrix[j * N + i] = binary_operation(d_matrix[j * N + i], alpha * d_vector[j]);
    }
}

// Performs the operation matrix[:, j] = binary_op(matrix[:, j],
// alpha * vector) for each col i in the matrix
template<typename BinaryFunction, typename T>
__global__ void tsne::utils::BroadcastColumnVector(
          T* __restrict__ d_matrix,     // 4 x 780 x (780 / 2 + 1) = 4 x 304980 = 1219920
    const T* __restrict__ d_vector,     // 780 x 780 = 608400
    const int N,                        // 780 x (780 / 2 + 1) = 304980
    const int M,                        // 4
    BinaryFunction binary_operation,
    const T alpha)
{
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    const int i = tid % N;
    const int j = tid / N;

    if (j < M) {    // condition makes sure tid < size of d_matrix
        d_matrix[j * N + i] = binary_operation(d_matrix[j * N + i], alpha * d_vector[i]);
    }
}

template<typename BinaryFunction, typename T>
void tsne::utils::BroadcastMatrixVector(
          thrust::device_vector<T>& d_matrix,
    const thrust::device_vector<T>& d_vector,
    const int N,
    const int M,
    BinaryFunction binary_operation,
    const int axis,
    const T alpha)
{
    // // Checks to make sure dimensions are correct
    // assert(d_matrix.size() >= N * M);
    // assert((axis == 0 && d_vector.size() >= N) ||
    //        (axis == 1 && d_vector.size() >= M));

    const int kBlockSize = 256;
    const int kNumBlocks = iDivUp(N * M, kBlockSize);

    // if (axis == 0) {
    tsne::utils::BroadcastColumnVector<<<kNumBlocks, kBlockSize>>>(
        thrust::raw_pointer_cast(d_matrix.data()),
        thrust::raw_pointer_cast(d_vector.data()),
        N,
        M,
        binary_operation,
        alpha);
    // } else {
    // tsne::utils::BroadcastRowVector<<<kNumBlocks, kBlockSize>>>(
    //     thrust::raw_pointer_cast(d_matrix.data()),
    //     thrust::raw_pointer_cast(d_vector.data()),
    //     N,
    //     M,
    //     binary_operation,
    //     alpha);
    // }
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}

// Explicit instantiations of the method
template void tsne::utils::BroadcastMatrixVector<thrust::divides<float>, float>(
          thrust::device_vector<float>& d_matrix,
    const thrust::device_vector<float>& d_vector,
    const int N,
    const int M,
    thrust::divides<float> binary_operation,
    const int axis,
    const float alpha);

template void tsne::utils::BroadcastMatrixVector<thrust::minus<float>, float>(
          thrust::device_vector<float>& d_matrix,
    const thrust::device_vector<float>& d_vector,
    const int N,
    const int M,
    thrust::minus<float> binary_operation,
    const int axis,
    const float alpha);

template void tsne::utils::BroadcastMatrixVector<thrust::multiplies<thrust::complex<float>>, thrust::complex<float>>(
          thrust::device_vector<thrust::complex<float>>& d_matrix,
    const thrust::device_vector<thrust::complex<float>>& d_vector,
    const int N,
    const int M,
    thrust::multiplies<thrust::complex<float>> binary_operation,
    const int axis,
    const thrust::complex<float> alpha);



////////////////////////////////////////////////////////////////////////////////
// FILE 19/27: matrix_broadcast_utils.h
// RELATIVE PATH: tsne-cuda/matrix_broadcast_utils.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Utilities for broadcasting across a GPU matrix
 * 
 * @file matrix_broadcast.h
 * @author David Chan
 * @date 2018-04-04
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_UTIL_MATRIX_BROADCAST_UTILS_H_
#define SRC_INCLUDE_UTIL_MATRIX_BROADCAST_UTILS_H_

#include "common.h"
#include "cuda_utils.h"

namespace tsne {
namespace utils {

/// @private
template<typename BinaryFunction, typename T>
__global__ void BroadcastRowVector(
    T*       __restrict__ matrix,
    const T* __restrict__ vector,
    const int N,
    const int M,
    BinaryFunction binary_operation,
    const T alpha);

/// @private
template<typename BinaryFunction, typename T>
__global__ void BroadcastColumnVector(
    T*       __restrict__ matrix,
    const T* __restrict__ vector,
    const int N,
    const int M,
    BinaryFunction binary_operation,
    const T alpha);


/**
* @brief Function for broadcasting a vector across a matrix
* 
* @tparam BinaryFunction The function to broadcast with
* @tparam T Matrix format
* @param matrix (N x M) matrix stored in column major order
* @param vector Length N vector if axis == 0, length M vector if axis == 1
* @param N,M dimensions of matrix
* @param binary_operation an operation that takes in two arguments of type T and returns a type T
* @param axis 0 or 1, controlls whether this runs a column or row broadcast
* @param alpha scalar multiple for vector
* 
* @note 
* should axis == 0 be row or column broadcasting? and vice versa for axis == 1?
*/
template<typename BinaryFunction, typename T>
void BroadcastMatrixVector(
    thrust::device_vector<T>& d_matrix,
    const thrust::device_vector<T>& d_vector,
    const int N,
    const int M,
    BinaryFunction binary_operation,
    const int axis,
    const T alpha);
}  // namespace utils
}  // namespace tsne

#endif  // SRC_INCLUDE_UTIL_MATRIX_BROADCAST_UTILS_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 20/27: nbodyfft.cu
// RELATIVE PATH: tsne-cuda/nbodyfft.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "nbodyfft.h"

const float PI = 3.14159265358979f;
// const float twoPI = 3.14159265358979f * 2;

// #define CUDA_CHECK_LAST_ERROR() {                                           \
//     if( cudaSuccess != cudaGetLastError()) {                                \
//         fprintf(stderr, "Cuda error in file '%s' in line %i : %s.\n",       \
//             __FILE__, __LINE__, cudaGetErrorString( cudaGetLastError() ) ); \
//         exit(EXIT_FAILURE);                                                 \
//     } }

#define BS1 16
#define BS2 16

#define TWIDDLE()                                   \
    sincosf(angle * k, &sinf, &cosf);               \
    twiddle = thrust::complex<float>(cosf, sinf);

__global__
void copy_to_fft_input(
    volatile float* __restrict__ fft_input,
    const    float* w_coefficients_device,
    const int n_fft_coeffs,
    const int n_fft_coeffs_half,
    const int n_terms)
{
    int i, j;
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_terms * n_fft_coeffs_half * n_fft_coeffs_half)
        return;

    int current_term = tid / (n_fft_coeffs_half * n_fft_coeffs_half);
    int current_loc  = tid % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half;

    fft_input[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] = w_coefficients_device[current_term + current_loc * n_terms];
}

__global__
void copy_from_fft_output(
    volatile float* __restrict__ y_tilde_values,
    const    float* fft_output,
    const int n_fft_coeffs,
    const int n_fft_coeffs_half,
    const int n_terms)
{
    int i, j;
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_terms * n_fft_coeffs_half * n_fft_coeffs_half)
        return;

    int current_term = tid / (n_fft_coeffs_half * n_fft_coeffs_half);
    int current_loc  = tid % (n_fft_coeffs_half * n_fft_coeffs_half);

    i = current_loc / n_fft_coeffs_half + n_fft_coeffs_half;
    j = current_loc % n_fft_coeffs_half + n_fft_coeffs_half;

    y_tilde_values[current_term + n_terms * current_loc] = fft_output[current_term * (n_fft_coeffs * n_fft_coeffs) + i * n_fft_coeffs + j] / (float)(n_fft_coeffs * n_fft_coeffs);
}

__global__
void compute_point_box_idx(
    volatile int*   __restrict__ point_box_idx,
    volatile float* __restrict__ x_in_box,
    volatile float* __restrict__ y_in_box,
    const float* const xs,
    const float* const ys,
    const float* const box_lower_bounds,
    const float min_coord,
    const float box_width,
    const int n_boxes,
    const int n_total_boxes,
    const int N)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N)
        return;

    int x_idx = (int)((xs[tid] - min_coord) / box_width);
    int y_idx = (int)((ys[tid] - min_coord) / box_width);

    x_idx = max(0, x_idx);
    x_idx = min((int)(n_boxes - 1), x_idx);

    y_idx = max(0, y_idx);
    y_idx = min((int)(n_boxes - 1), y_idx);

    int box_idx = y_idx * n_boxes + x_idx;
    point_box_idx[tid] = box_idx;

    x_in_box[tid] = (xs[tid] - box_lower_bounds[box_idx])                 / box_width;
    y_in_box[tid] = (ys[tid] - box_lower_bounds[n_total_boxes + box_idx]) / box_width;
}

__global__
void interpolate_device(
    volatile float* __restrict__ interpolated_values,
    const    float* const y_in_box,
    const    float* const y_tilde_spacings,
    const    float* const denominator,
    const int n_interpolation_points,
    const int N)
{
    int tid, i, j, k;
    float value, ybox_i;

    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= N * n_interpolation_points)
        return;

    i = tid % N;
    j = tid / N;

    value = 1;
    ybox_i = y_in_box[i];

    for (k = 0; k < n_interpolation_points; k++) {
        if (j != k) {
            value *= ybox_i - y_tilde_spacings[k];
        }
    }

    interpolated_values[j * N + i] = value / denominator[j];
}

__global__
void compute_interpolated_indices(
          float* __restrict__ w_coefficients_device,
    const int*   const point_box_indices,
    const float* const chargesQij,
    const float* const x_interpolated_values,
    const float* const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    int tid, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_terms * n_interpolation_points * n_interpolation_points * N)
        return;

    current_term = tid % n_terms;
    i = (tid / n_terms) % N;
    interp_j = ((tid / n_terms) / N) % n_interpolation_points;
    interp_i = ((tid / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points  + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;

    atomicAdd(
        w_coefficients_device + idx * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * chargesQij[i * n_terms + current_term]);
}

__global__
void compute_potential_indices(
          float* __restrict__ potentialsQij,
    const int*   const point_box_indices,
    const float* const y_tilde_values,
    const float* const x_interpolated_values,
    const float* const y_interpolated_values,
    const int N,
    const int n_interpolation_points,
    const int n_boxes,
    const int n_terms)
{
    int tid, current_term, i, interp_i, interp_j, box_idx, box_i, box_j, idx;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_terms * n_interpolation_points * n_interpolation_points * N)
        return;

    current_term = tid % n_terms;
    i = (tid / n_terms) % N;
    interp_j = ((tid / n_terms) / N) % n_interpolation_points;
    interp_i = ((tid / n_terms) / N) / n_interpolation_points;

    box_idx = point_box_indices[i];
    box_i = box_idx % n_boxes;
    box_j = box_idx / n_boxes;

    idx = (box_i * n_interpolation_points + interp_i) * (n_boxes * n_interpolation_points) +
          (box_j * n_interpolation_points) + interp_j;

    atomicAdd(
        potentialsQij + i * n_terms + current_term,
        x_interpolated_values[i + interp_i * N] * y_interpolated_values[i + interp_j * N] * y_tilde_values[idx * n_terms + current_term]);
}

__host__ __device__
float squared_cauchy_2d(float x1, float x2, float y1, float y2)
{
    return powf(1.0f + (x1 - y1) * (x1 - y1) + (x2 - y2) * (x2 - y2), -2.f);
}

__global__
void compute_kernel_tilde(
    volatile float* __restrict__ kernel_tilde,   // 780 x 780
    const    float x_min,
    const    float y_min,
    const    float h,
    const    int   n_interpolation_points_1d,    // 390
    const    int   n_fft_coeffs)                 // 390 x 2 = 780
{
    int tid, i, j;
    float tmp;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_interpolation_points_1d * n_interpolation_points_1d)
        return;

    i = tid / n_interpolation_points_1d;
    j = tid % n_interpolation_points_1d;

    // TODO: Possibly issuing a memory pre-fetch here could help the code.
    tmp = squared_cauchy_2d(y_min + h / 2, x_min + h / 2, y_min + h / 2 + i * h, x_min + h / 2 + j * h);
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d + j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d + i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
    kernel_tilde[(n_interpolation_points_1d - i) * n_fft_coeffs + (n_interpolation_points_1d - j)] = tmp;
}

__global__
void compute_upper_and_lower_bounds(
    volatile float* __restrict__ box_upper_bounds,
    volatile float* __restrict__ box_lower_bounds,
    const    float box_width,
    const    float x_min,
    const    float y_min,
    const    int   n_boxes,
    const    int   n_total_boxes)
{
    int tid, i, j;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= n_boxes * n_boxes)
        return;

    i = tid / n_boxes;
    j = tid % n_boxes;

    box_lower_bounds[i * n_boxes + j] =  j      * box_width + x_min;
    box_upper_bounds[i * n_boxes + j] = (j + 1) * box_width + x_min;

    box_lower_bounds[n_total_boxes + i * n_boxes + j] =  i      * box_width + y_min;
    box_upper_bounds[n_total_boxes + i * n_boxes + j] = (i + 1) * box_width + y_min;
}

// real to complex
__global__
void DFT2D1gpu(float* din, thrust::complex<float>* dout, int num_rows, int num_cols)
{
	int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_rows || i >= num_cols) {
        return;
    }
    
    float angle, cosf, sinf; 
    thrust::complex<float> sum, twiddle;
    angle = -2.0f * PI * fdividef((float)i, (float)num_cols);
    sum = 0.0f;
    for (int k = 0; k < num_cols; ++k) {
        TWIDDLE();
        sum = sum + din[j * num_cols + k] * twiddle;
    }

    dout[i * num_rows + j] = sum;
}

// complex to complex
__global__
void DFT2D2gpu(thrust::complex<float>* din, thrust::complex<float>* dout, int num_rows, int num_cols)
{
	int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_rows || i >= num_cols) {
        return;
    }
    
    float angle, cosf, sinf;
    thrust::complex<float> sum, twiddle;
    angle = -2.0f * PI * fdividef((float)i, (float)num_cols);
    sum = 0.0f;
    for (int k = 0; k < num_cols; ++k) {
        // sincosf(angle * k, &sinf, &cosf);
        // twiddle = thrust::complex<float>(cosf, sinf);
        TWIDDLE();
        sum = sum + din[j * num_cols + k] * twiddle;
    }

    dout[i * num_rows + j] = sum;
}

// complex to complex
__global__
void iDFT2D1gpu(thrust::complex<float>* din, thrust::complex<float>* dout, int num_rows, int num_cols)
{
	int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_rows || i >= num_cols) {
        return;
    }
    
    float angle, cosf, sinf; 
    thrust::complex<float> sum, twiddle;
    angle = 2.0f * PI * fdividef((float)i, (float)num_cols);
    sum = 0.0f;
    for (int k = 0; k < num_cols/2+1; ++k) {
        // sincosf(angle * k, &sinf, &cosf);
        // twiddle = thrust::complex<float>(cosf, sinf);
        TWIDDLE();
        sum += din[j * (num_cols/2+1) + k] * twiddle;
    }
    for (int k = num_cols/2+1; k < num_cols; ++k) {
        TWIDDLE();
        sum += thrust::conj(din[((num_rows-j)%num_rows) * (num_cols/2+1) + ((num_cols-k)%num_cols)]) * twiddle;
    }

    dout[i * num_rows + j] = sum;
}

// complex to real
__global__
void iDFT2D2gpu(thrust::complex<float>* din, float* dout, int num_rows, int num_cols)
{
	int j = blockIdx.y * blockDim.y + threadIdx.y;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= num_rows || i >= num_cols) {
        return;
    }
    
    float angle, sum, cosf, sinf;
    thrust::complex<float> twiddle;
    angle = 2.0f * PI * fdividef((float)i, (float)num_cols);
    sum = 0.0f;
    for (int k = 0; k < num_cols; ++k) {
        // sincosf(angle * k, &sinf, &cosf);
        // twiddle = thrust::complex<float>(cosf, sinf);
        TWIDDLE();
        sum = sum + (din[j * num_cols + k] * twiddle).real();
    }

    dout[i * num_rows + j] = sum;
}

void tsne::PrecomputeFFT2D(
    // cufftHandle& plan_tilde,
    float  x_max,
    float  x_min,
    float  y_max,
    float  y_min,
    int    n_boxes,
    int    n_interpolation_points,
    thrust::device_vector<float>& box_lower_bounds_device,
    thrust::device_vector<float>& box_upper_bounds_device,
    thrust::device_vector<float>& kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_scratchpad_device, double& duration)   // added
{
    const int num_threads = 256;
    int num_blocks = (n_boxes * n_boxes + num_threads - 1) / num_threads;
    /*
     * Set up the boxes
     */
    int n_total_boxes = n_boxes * n_boxes;
    float box_width   = (x_max - x_min) / (float)n_boxes;

    // Left and right bounds of each box, first the lower bounds in the x direction, then in the y direction
    compute_upper_and_lower_bounds<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(box_upper_bounds_device.data()),
        thrust::raw_pointer_cast(box_lower_bounds_device.data()),
        box_width,
        x_min,
        y_min,
        n_boxes,
        n_total_boxes
    );  // wait() not needed as this and next kernels can run simultaneously
    CUDA_CHECK_LAST_ERROR()

    // Coordinates of all the equispaced interpolation points
    int n_interpolation_points_1d = n_interpolation_points    * n_boxes;
    int n_fft_coeffs              = n_interpolation_points_1d * 2;

    float h = box_width / (float)n_interpolation_points;

    /*
     * Evaluate the kernel at the interpolation nodes and form the embedded generating kernel vector for a circulant
     * matrix
     */
    num_blocks = (n_interpolation_points_1d * n_interpolation_points_1d + num_threads - 1) / num_threads;
    compute_kernel_tilde<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(kernel_tilde_device.data()),
        x_min,
        y_min,
        h,
        n_interpolation_points_1d,
        n_fft_coeffs
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    // // Precompute the FFT of the kernel generating matrix
    // cufftExecR2C(plan_tilde,
    //              reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(kernel_tilde_device.data())),
    //              reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_kernel_tilde_device.data())));

    int num_rows = n_interpolation_points * n_boxes * 2;
    int num_cols = num_rows;

    dim3 block_size(BS1, BS2);
    dim3 grid_size1((num_cols + block_size.x - 1) / block_size.x, (num_rows       + block_size.y - 1) / block_size.y);
    dim3 grid_size2((num_rows + block_size.x - 1) / block_size.x, ((num_cols/2+1) + block_size.y - 1) / block_size.y);

    DFT2D1gpu <<<grid_size1, block_size>>> (
        reinterpret_cast<float*>(thrust::raw_pointer_cast(kernel_tilde_device.data())),
        reinterpret_cast<thrust::complex<float>*>(thrust::raw_pointer_cast(fft_scratchpad_device.data())),
        num_rows,
        num_cols);
    CUDA_CHECK_LAST_ERROR();
    GpuErrorCheck(cudaDeviceSynchronize());

    DFT2D2gpu <<<grid_size2, block_size>>> (
        reinterpret_cast<thrust::complex<float>*>(thrust::raw_pointer_cast(fft_scratchpad_device.data())),
        reinterpret_cast<thrust::complex<float>*>(thrust::raw_pointer_cast(fft_kernel_tilde_device.data())),
        (num_cols/2+1),
        num_rows);
    CUDA_CHECK_LAST_ERROR();
    GpuErrorCheck(cudaDeviceSynchronize());
}

void tsne::NbodyFFT2D(
    thrust::device_vector<thrust::complex<float>>& fft_kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_w_coefficients,
    int    N,
    int    n_terms,
    int    n_boxes,
    int    n_interpolation_points,
    int    n_total_boxes,
    int    total_interpolation_points,
    float  min_coord,
    float  box_width,
    int    n_fft_coeffs_half,
    int    n_fft_coeffs,
    thrust::device_vector<float>& fft_input,
    thrust::device_vector<float>& fft_output,
    thrust::device_vector<int>&   point_box_idx_device,
    thrust::device_vector<float>& x_in_box_device,
    thrust::device_vector<float>& y_in_box_device,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& box_lower_bounds_device,
    thrust::device_vector<float>& y_tilde_spacings_device,
    thrust::device_vector<float>& denominator_device,
    thrust::device_vector<float>& y_tilde_values,
    thrust::device_vector<float>& w_coefficients_device,
    thrust::device_vector<float>& chargesQij_device,
    thrust::device_vector<float>& x_interpolated_values_device,
    thrust::device_vector<float>& y_interpolated_values_device,
    thrust::device_vector<float>& potentialsQij_device,
    thrust::device_vector<thrust::complex<float>>& fft_scratchpad_device, double& duration) // added
{
    const int num_threads = 128;
    int num_blocks = (N + num_threads - 1) / num_threads;

    // Compute box indices and the relative position of each point in its box in the interval [0, 1]
    compute_point_box_idx<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(point_box_idx_device.data()),
        thrust::raw_pointer_cast(x_in_box_device.data()),
        thrust::raw_pointer_cast(y_in_box_device.data()),
        thrust::raw_pointer_cast(points_device.data()),
        thrust::raw_pointer_cast(points_device.data() + N),
        thrust::raw_pointer_cast(box_lower_bounds_device.data()),
        min_coord,
        box_width,
        n_boxes,
        n_total_boxes,
        N
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    /*
     * Step 1: Interpolate kernel using Lagrange polynomials and compute the w coefficients
     */
    // TODO: We can stream-parallelize these two interpolation functions
    // Compute the interpolated values at each real point with each Lagrange polynomial in the `x` direction
    num_blocks = (N * n_interpolation_points + num_threads - 1) / num_threads;
    interpolate_device<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(x_interpolated_values_device.data()),
        thrust::raw_pointer_cast(x_in_box_device.data()),
        thrust::raw_pointer_cast(y_tilde_spacings_device.data()),
        thrust::raw_pointer_cast(denominator_device.data()),
        n_interpolation_points,
        N
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize()); // TODO: Remove the synchronization here

    // Compute the interpolated values at each real point with each Lagrange polynomial in the `y` direction
    interpolate_device<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(y_interpolated_values_device.data()),
        thrust::raw_pointer_cast(y_in_box_device.data()),
        thrust::raw_pointer_cast(y_tilde_spacings_device.data()),
        thrust::raw_pointer_cast(denominator_device.data()),
        n_interpolation_points,
        N
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    //TODO: Synchronization required here

    // TODO: This section has an atomic-add, can we remove it?
    num_blocks = (n_terms * n_interpolation_points * n_interpolation_points * N + num_threads - 1) / num_threads;
    compute_interpolated_indices<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(w_coefficients_device.data()),
        thrust::raw_pointer_cast(point_box_idx_device.data()),
        thrust::raw_pointer_cast(chargesQij_device.data()),
        thrust::raw_pointer_cast(x_interpolated_values_device.data()),
        thrust::raw_pointer_cast(y_interpolated_values_device.data()),
        N,
        n_interpolation_points,
        n_boxes,
        n_terms
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    /*
     * Step 2: Compute the values v_{m, n} at the equispaced nodes, multiply the kernel matrix with the coefficients w
     */
    num_blocks = ((n_terms * n_fft_coeffs_half * n_fft_coeffs_half) + num_threads - 1) / num_threads;
    copy_to_fft_input<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(fft_input.data()),
        thrust::raw_pointer_cast(w_coefficients_device.data()),
        n_fft_coeffs,
        n_fft_coeffs_half,
        n_terms
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    // // Compute fft values at interpolated nodes
    // cufftExecR2C(plan_dft,
    //              reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_input.data())),
    //              reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients.data())));
    // GpuErrorCheck(cudaDeviceSynchronize());

    int num_rows = n_fft_coeffs;
    int num_cols = n_fft_coeffs;

    dim3 block_size(BS1, BS2);
    dim3 grid_size1((num_cols + block_size.x - 1) / block_size.x, (num_rows       + block_size.y - 1) / block_size.y);
    dim3 grid_size2((num_rows + block_size.x - 1) / block_size.x, ((num_cols/2+1) + block_size.y - 1) / block_size.y);

    float* din  = reinterpret_cast<float*>(thrust::raw_pointer_cast(fft_input.data()));
    thrust::complex<float>* temp = reinterpret_cast<thrust::complex<float>*>(thrust::raw_pointer_cast(fft_scratchpad_device.data()));
    thrust::complex<float>* dout = reinterpret_cast<thrust::complex<float>*>(thrust::raw_pointer_cast(fft_w_coefficients.data()));

    for (int f = 0; f < n_terms; ++f) {
        DFT2D1gpu <<<grid_size1, block_size>>> (
            din  + f * num_rows * num_cols,
            temp + f * num_rows * num_cols,
            num_rows,
            num_cols
        );
        CUDA_CHECK_LAST_ERROR();
        GpuErrorCheck(cudaDeviceSynchronize());

        DFT2D2gpu <<<grid_size2, block_size>>> (
            temp + f * num_rows * num_cols,
            dout + f * num_rows * (num_cols/2+1),
            (num_cols/2+1),
            num_rows
        );
        CUDA_CHECK_LAST_ERROR();
        GpuErrorCheck(cudaDeviceSynchronize());
    }

    // Take the broadcasted Hadamard product of a complex matrix and a complex vector
    // TODO: Check timing on this kernel
    tsne::utils::BroadcastMatrixVector(
        fft_w_coefficients,                     // 4 x 780 x (780 / 2 + 1) = 4 x 304980 = 1219920 (input/output)
        fft_kernel_tilde_device,                //     780 x  780 = 608400                        (input)
        n_fft_coeffs * (n_fft_coeffs / 2 + 1),  //     780 x (780 / 2 + 1) = 304980
        n_terms,                                // 4
        thrust::multiplies<thrust::complex<float>>(),
        0,
        thrust::complex<float>(1.0f));

    // Invert the computed values at the interpolated nodes
    // cufftExecC2R(plan_idft,
    //              reinterpret_cast<cufftComplex *>(thrust::raw_pointer_cast(fft_w_coefficients.data())),
    //              reinterpret_cast<cufftReal *>(thrust::raw_pointer_cast(fft_output.data())));
    // GpuErrorCheck(cudaDeviceSynchronize());

    din  = reinterpret_cast<float*>(thrust::raw_pointer_cast(fft_output.data()));

    for (int f = 0; f < n_terms; ++f) {
        iDFT2D1gpu <<<grid_size1, block_size>>> (
            dout + f * num_rows * (num_cols/2+1),
            temp + f * num_rows * num_cols,
            num_rows,
            num_cols
        );
        CUDA_CHECK_LAST_ERROR();
        GpuErrorCheck(cudaDeviceSynchronize());

        iDFT2D2gpu <<<grid_size1, block_size>>> (
            temp + f * num_rows * num_cols,
            din  + f * num_rows * num_cols,
            num_cols,
            num_rows
        );
        CUDA_CHECK_LAST_ERROR();
        GpuErrorCheck(cudaDeviceSynchronize());
    }

    copy_from_fft_output<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(y_tilde_values.data()),    // output
        thrust::raw_pointer_cast(fft_output.data()),
        n_fft_coeffs,
        n_fft_coeffs_half,
        n_terms
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());

    /*
     * Step 3: Compute the potentials \tilde{\phi}
     */
    // TODO: Depending on the profiling here, we should check to see if we can split this code
    num_blocks = (n_terms * n_interpolation_points * n_interpolation_points * N + num_threads - 1) / num_threads;
    compute_potential_indices<<<num_blocks, num_threads>>>(
        thrust::raw_pointer_cast(potentialsQij_device.data()),          // output
        thrust::raw_pointer_cast(point_box_idx_device.data()),
        thrust::raw_pointer_cast(y_tilde_values.data()),
        thrust::raw_pointer_cast(x_interpolated_values_device.data()),
        thrust::raw_pointer_cast(y_interpolated_values_device.data()),
        N,
        n_interpolation_points,
        n_boxes,
        n_terms
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 21/27: nbodyfft.h
// RELATIVE PATH: tsne-cuda/nbodyfft.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef NBODYFFT_H
#define NBODYFFT_H

#include <chrono>
#include <complex>
#include <thrust/complex.h>
#include "common.h"
#include "cuda_utils.h"
#include "debug_utils.h"
#include "matrix_broadcast_utils.h"

namespace tsne
{

void PrecomputeFFT2D(
    // cufftHandle& plan_kernel_tilde,
    float x_max,
    float x_min,
    float y_max,
    float y_min,
    int n_boxes,
    int n_interpolation_points,
    thrust::device_vector<float>& box_lower_bounds_device,
    thrust::device_vector<float>& box_upper_bounds_device,
    thrust::device_vector<float>& kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_scratchpad_device, double& duration); // added

void NbodyFFT2D(
    // cufftHandle& plan_dft,
    // cufftHandle& plan_idft,
    thrust::device_vector<thrust::complex<float>>& fft_kernel_tilde_device,
    thrust::device_vector<thrust::complex<float>>& fft_w_coefficients,
    int   N,
    int   n_terms,
    int   n_boxes,
    int   n_interpolation_points,
    int   n_total_boxes,
    int   total_interpolation_points,
    float coord_min,
    float box_width,
    int   n_fft_coeffs_half,
    int   n_fft_coeffs,
    thrust::device_vector<float>& fft_input,
    thrust::device_vector<float>& fft_output,
    thrust::device_vector<int>&   point_box_idx_device,
    thrust::device_vector<float>& x_in_box_device,
    thrust::device_vector<float>& y_in_box_device,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& box_lower_bounds_device,
    thrust::device_vector<float>& y_tilde_spacings_device,
    thrust::device_vector<float>& denominator_device,
    thrust::device_vector<float>& y_tilde_values,
    // thrust::device_vector<float>& all_interpolated_values_device,
    // thrust::device_vector<float>& output_values,
    // thrust::device_vector<int>&   all_interpolated_indices,
    // thrust::device_vector<int>&   output_indices,
    thrust::device_vector<float>& w_coefficients_device,
    thrust::device_vector<float>& chargesQij_device,
    thrust::device_vector<float>& x_interpolated_values_device,
    thrust::device_vector<float>& y_interpolated_values_device,
    thrust::device_vector<float>& potentialsQij_device,
    thrust::device_vector<thrust::complex<float>>& fft_scratchpad_device, double& duration); // added

} // namespace tsne

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 22/27: options.h
// RELATIVE PATH: tsne-cuda/options.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Options header containing both options objects
  *
 * @file options.h
 * @author David Chan
 * @date 2018-05-11
 */

#ifndef SRC_INCLUDE_OPTIONS_H_
#define SRC_INCLUDE_OPTIONS_H_

#include <random>
#include <time.h>
#include <iostream>
#include "cuda_utils.h"

namespace faiss {
/// The metric space for vector comparison for Faiss indices and algorithms.
///
/// Most algorithms support both inner product and L2, with the flat
/// (brute-force) indices supporting additional metric types for vector
/// comparison.
enum MetricType {
    METRIC_INNER_PRODUCT = 0, ///< maximum inner product search
    METRIC_L2 = 1,            ///< squared L2 search
    METRIC_L1,                ///< L1 (aka cityblock)
    METRIC_Linf,              ///< infinity distance
    METRIC_Lp,                ///< L_p distance, p is given by a faiss::Index
                              /// metric_arg

    /// some additional metrics defined in scipy.spatial.distance
    METRIC_Canberra = 20,
    METRIC_BrayCurtis,
    METRIC_JensenShannon,
};
}

namespace tsne
{
    enum TSNE_INIT
    {
        UNIFORM,
        GAUSSIAN,
        RESUME,
        VECTOR
    };

    enum RETURN_STYLE
    {
        ONCE,
        SNAPSHOT
    };

    enum DISTANCE_METRIC
    {
        INNER_PRODUCT,
        L2,
        L1,
        LINF,
        CANBERRA,
        BRAYCURTIS,
        JENSENSHANNON,
    };

    class Options
    {

    private:
        // Dump Points Output
        bool dump_points        = true;
        int dump_interval       = 999;
        std::string dump_file   = "tsne_mnist_output.txt";

        // Visualization
        bool use_interactive    = false;
        std::string viz_server  = "tcp://localhost:5556";
        int viz_timeout         = 10000;

    public:
        // Point information
        float *points   = nullptr;  /*NECESSARY*/
        int num_points  = 0;        /*NECESSARY*/
        int num_dims    = 0;        /*NECESSARY*/

        // Algorithm options
        float perplexity                    = 50.0f;
        float learning_rate                 = 200.0f;
        float early_exaggeration            = 12.0f;
        float magnitude_factor              = 5.0f;
        int num_neighbors                   = 1023;
        int iterations                      = 1000;
        int iterations_no_progress          = 1000;
        int force_magnify_iters             = 250;
        float perplexity_search_epsilon     = 1e-4f;
        float pre_exaggeration_momentum     = 0.5f;
        float post_exaggeration_momentum    = 0.8f;
        float theta                         = 0.5f;
        float epssq                         = 0.05f * 0.05f;
        float min_gradient_norm             = 0.0f;

        // Distances
        faiss::MetricType distance_metric = faiss::METRIC_INNER_PRODUCT;

        // Initialization
        TSNE_INIT initialization    = TSNE_INIT::GAUSSIAN;
        float *preinit_data         = nullptr;

        // Verbosity control
        int verbosity       = 20;
        int print_interval  = 10;

        // Return methods
        RETURN_STYLE return_style   = RETURN_STYLE::ONCE;
        float *return_data          = nullptr;  /*NECESSARY*/
        int num_snapshots           = 0;        //TODO: Allow for evenly spaced snapshots

        // Editable by the tsne method
        float trained_norm  = -1.0f;
        bool trained        = false;

        // Random information
        int64_t random_seed = 0;

        // Various Constructors
        Options() {}

        Options(
            float* points,      // image data
            int num_points,     // number of images
            int num_dims,       // number of data points (pixels) per image
            float* return_data) :
                points(points),
                num_points(num_points),
                num_dims(num_dims),
                return_data(return_data)
        { this->random_seed = 123; }

        Options(
            bool dump_points,
            int dump_interval,
            bool use_interactive,
            std::string viz_server,
            float* points,
            int num_points,
            int num_dims,
            float perplexity,
            float learning_rate,
            float magnitude_factor,
            int num_neighbors,
            int iterations,
            int iterations_no_progress,
            int force_magnify_iters,
            float perplexity_search_epsilon,
            float pre_exaggeration_momentum,
            float post_exaggeration_momentum,
            float theta,
            float epssq,
            float min_gradient_norm,
            faiss::MetricType distance_metric,
            TSNE_INIT initialization,
            float* preinit_data,
            int verbosity,
            int print_interval,
            RETURN_STYLE return_style,
            float *return_data,
            int num_snapshots) :
                dump_points(dump_points),
                dump_interval(dump_interval),
                use_interactive(use_interactive),
                viz_server(viz_server),
                points(points),
                num_points(num_points),
                num_dims(num_dims),
                perplexity(perplexity),
                learning_rate(learning_rate),
                magnitude_factor(magnitude_factor),
                num_neighbors(num_neighbors),
                iterations(iterations),
                iterations_no_progress(iterations_no_progress),
                force_magnify_iters(force_magnify_iters),
                perplexity_search_epsilon(perplexity_search_epsilon),
                pre_exaggeration_momentum(pre_exaggeration_momentum),
                post_exaggeration_momentum(post_exaggeration_momentum),
                theta(theta),
                epssq(epssq),
                min_gradient_norm(min_gradient_norm),
                distance_metric(distance_metric),
                initialization(initialization),
                preinit_data(preinit_data),
                verbosity(verbosity),
                print_interval(print_interval),
                return_style(return_style),
                return_data(return_data),
                num_snapshots(num_snapshots)
        { this->random_seed = 123; }

        bool enable_dump(std::string filename, int interval = 1)
        {
            this->dump_points = true;
            this->dump_file = std::move(filename);
            this->dump_interval = interval;
            return true;
        }

        bool enable_viz(std::string server_address = "tcp://localhost:5556", int viz_timeout = 10000)
        {
            this->use_interactive = true;
            this->viz_server = std::move(server_address);
            this->viz_timeout = viz_timeout;
            return true;
        }

        bool validate()
        {
            if (this->num_points == 0)
                return false;
            if (this->num_dims == 0)
                return false;
            if (this->num_snapshots < 2 && this->return_style == RETURN_STYLE::SNAPSHOT)
            {
                std::cout << "E: Need to record more than 1 snapshot when using snapshot capture. "
                          << "Use 'once' capture if you only want one return." << std::endl;
                return false;
            }

            // Perhaps in the future this will be more exciting
            // and do much cleaner evaluation
            return true;
        }

        // Accessors for private members
        bool        get_dump_points()       { return this->dump_points;     }
        std::string get_dump_file()         { return this->dump_file;       }
        int         get_dump_interval()     { return this->dump_interval;   }
        bool        get_use_interactive()   { return this->use_interactive; }
        int         get_viz_timeout()       { return this->viz_timeout;     }
        std::string get_viz_server()        { return this->viz_server;      }

    }; // End Options

} // namespace tsne

#endif // SRC_INCLUDE_OPTIONS_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 23/27: perplexity_search.cu
// RELATIVE PATH: tsne-cuda/perplexity_search.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/*
    Compute the unnormalized pij matrix given a squared distance matrix and a target perplexity.
    pij = exp(-beta * dist ** 2)

    Note that FAISS returns the first row as the same point, with distance = 0. pii is defined as zero.
*/

#include "perplexity_search.h"

__global__
void ComputePijKernel(
    volatile float* __restrict__ pij,
    const    float* __restrict__ squared_dist,
    const    float* __restrict__ betas,
    const unsigned int num_points,
    const unsigned int num_neighbors)
{
    int tid, i, j;
    float dist, beta;

    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points * num_neighbors)
        return;

    i = tid / num_neighbors;
    j = tid % num_neighbors;

    beta = betas[i];
    dist = squared_dist[tid];

    // condition deals with evaluation of pii
    // FAISS neighbor zero is i so ignore it
    pij[tid] = (j == 0 & dist == 0.0f) ? 0.0f : __expf(-beta * dist); //TODO: This probably never evaluates to true
}

__global__
void RowSumKernel(
    volatile float* __restrict__ row_sum,
    const    float* __restrict__ pij,
    const unsigned int num_points,
    const unsigned int num_neighbors)
{
    int tid;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points) {
        return;
    }

    float temp_sum = 0.0f;
    for (int j = 0; j < num_neighbors; ++j) {
        temp_sum += pij[tid * num_neighbors + j];
    }
    row_sum[tid] = temp_sum;
}

__global__
void NegEntropyKernel(
    volatile float* __restrict__ neg_entropy,
    const    float* __restrict__ pij,
    const unsigned int num_points,
    const unsigned int num_neighbors)
{
    int tid;
    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points) {
        return;
    }

    float temp_sum = 0.0f;
    for (int j = 0; j < num_neighbors; ++j) {
        float x = pij[tid * num_neighbors + j];
        temp_sum += (x == 0.0f ? 0.0f : x * __logf(x));
    }
    neg_entropy[tid] = -1.0f * temp_sum;
}

__global__
void PerplexitySearchKernel(
    volatile float* __restrict__ betas,
    volatile float* __restrict__ lower_bound,
    volatile float* __restrict__ upper_bound,
    volatile int*   __restrict__ found,
    const    float* __restrict__ neg_entropy,
    const    float* __restrict__ row_sum,
    const float perplexity_target,  // 50.0f
    const float epsilon,            // 1e-4
    const int num_points)
{
    int tid, is_found;
    float perplexity, neg_ent, sum_P, perplexity_diff, beta, min_beta, max_beta;

    tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points)
        return;

    neg_ent  = neg_entropy[tid];
    sum_P    = row_sum[tid];
    beta     = betas[tid];
    min_beta = lower_bound[tid];
    max_beta = upper_bound[tid];

    perplexity      = (neg_ent / sum_P) + __logf(sum_P);
    perplexity_diff = perplexity - __logf(perplexity_target);
    is_found        = (perplexity_diff < epsilon && -perplexity_diff < epsilon);
    if (!is_found)
    {
        if (perplexity_diff > 0)
        {
            min_beta = beta;
            beta = (max_beta == FLT_MAX || max_beta == -FLT_MAX) ? beta * 2.0f : (beta + max_beta) / 2.0f;
        }
        else
        {
            max_beta = beta;
            beta = (min_beta == -FLT_MAX || min_beta == FLT_MAX) ? beta / 2.0f : (beta + min_beta) / 2.0f;
        }
        betas[tid] = beta;
        lower_bound[tid] = min_beta;
        upper_bound[tid] = max_beta;
    }
    found[tid] = is_found;
}

void tsne::SearchPerplexity(
    thrust::device_vector<float>& pij,          // output array
    thrust::device_vector<float>& squared_dist, // input array
    const float perplexity_target,
    const float epsilon,
    const int num_points,
    const int num_neighbors)
{
    // use beta instead of sigma (this matches the bhtsne code but not the paper)
    // beta is just multiplicative instead of divisive (changes the way binary search works)
    thrust::device_vector<float> betas(num_points, 1.0f);
    thrust::device_vector<float> lower_bound_beta(num_points, -FLT_MAX);
    thrust::device_vector<float> upper_bound_beta(num_points,  FLT_MAX);
    thrust::device_vector<float> entropy(num_points * num_neighbors);
    thrust::device_vector<int>   found(num_points);

    // TODO: this doesn't really fit with the style
    const int BLOCKSIZE1 = 256;
    const int NBLOCKS1 = iDivUp(num_points * num_neighbors, BLOCKSIZE1);

    const int BLOCKSIZE2 = 256;
    const int NBLOCKS2 = iDivUp(num_points, BLOCKSIZE2);

    size_t iters  = 0;
    int all_found = 0;

    thrust::device_vector<float> row_sum (num_points);
    thrust::device_vector<float> neg_entropy (num_points);;

    do {
        // compute Gaussian Kernel row
        ComputePijKernel<<<NBLOCKS1, BLOCKSIZE1>>>(
            thrust::raw_pointer_cast(pij.data()),           // output
            thrust::raw_pointer_cast(squared_dist.data()),
            thrust::raw_pointer_cast(betas.data()),
            num_points,
            num_neighbors
        );

        // compute entropy of current row
        RowSumKernel<<<NBLOCKS2, BLOCKSIZE2>>>(
            thrust::raw_pointer_cast(row_sum.data()),
            thrust::raw_pointer_cast(pij.data()),
            num_points,
            num_neighbors
        );

        // compute negative entropy
        NegEntropyKernel<<<NBLOCKS2, BLOCKSIZE2>>>(
            thrust::raw_pointer_cast(neg_entropy.data()),
            thrust::raw_pointer_cast(pij.data()),
            num_points,
            num_neighbors
        );

        // binary search for beta
        PerplexitySearchKernel<<<NBLOCKS2, BLOCKSIZE2>>>(
            thrust::raw_pointer_cast(betas.data()),
            thrust::raw_pointer_cast(lower_bound_beta.data()),
            thrust::raw_pointer_cast(upper_bound_beta.data()),
            thrust::raw_pointer_cast(found.data()),
            thrust::raw_pointer_cast(neg_entropy.data()),
            thrust::raw_pointer_cast(row_sum.data()),
            perplexity_target,
            epsilon,
            num_points
        );
        GpuErrorCheck(cudaDeviceSynchronize());

        // Check if searching is done
        all_found = thrust::reduce(found.begin(), found.end(), 1, thrust::minimum<int>());

        iters++;
    } while (!all_found && iters < 200);
    // TODO: Warn if iters == 200 because perplexity not found?

    tsne::utils::BroadcastMatrixVector(pij, row_sum, num_neighbors, num_points, thrust::divides<float>(), 1, 1.0f);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 24/27: perplexity_search.h
// RELATIVE PATH: tsne-cuda/perplexity_search.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Kernels for computing t-SNE perplexity and unnormalized pij.
 *
 * @file apply_forces.cu
 * @author Roshan Rao
 * @date 2018-05-08
 * Copyright (c) 2018, Regents of the University of California
 */
#ifndef SRC_INCLUDE_KERNELS_PERPLEXITY_SEARCH_H_
#define SRC_INCLUDE_KERNELS_PERPLEXITY_SEARCH_H_

#include "common.h"
#include "options.h"
#include "cuda_utils.h"
#include "matrix_broadcast_utils.h"
#include "thrust_transform_functions.h"

namespace tsne {

void SearchPerplexity(
    thrust::device_vector<float>& pij,
    thrust::device_vector<float>& squared_dist,
    const float perplexity_target,
    const float epsilon,
    const int num_points,
    const int num_neighbors);

}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 25/27: rep_forces.cu
// RELATIVE PATH: tsne-cuda/rep_forces.cu
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#include "rep_forces.h"

__global__ void compute_repulsive_forces_kernel(
    volatile float* __restrict__ repulsive_forces,
    volatile float* __restrict__ normalization_vec,
    const float* const xs,
    const float* const ys,
    const float* const potentialsQij,
    const int num_points,
    const int n_terms)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points)
        return;

    float phi1, phi2, phi3, phi4, x_pt, y_pt;

    phi1 = potentialsQij[tid * n_terms + 0];
    phi2 = potentialsQij[tid * n_terms + 1];
    phi3 = potentialsQij[tid * n_terms + 2];
    phi4 = potentialsQij[tid * n_terms + 3];

    x_pt = xs[tid];
    y_pt = ys[tid];

    normalization_vec[tid] = (1 + x_pt * x_pt + y_pt * y_pt) * phi1 - 2 * (x_pt * phi2 + y_pt * phi3) + phi4;

    repulsive_forces[tid] = x_pt * phi1 - phi2;
    repulsive_forces[tid + num_points] = y_pt * phi1 - phi3;
}

float tsne::ComputeRepulsiveForces(
    thrust::device_vector<float>& repulsive_forces,
    thrust::device_vector<float>& normalization_vec,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& potentialsQij,
    const int num_points,
    const int n_terms)
{
    const int BLOCKSIZE = 256; //1024;
    const int NBLOCKS = (num_points + BLOCKSIZE - 1) / BLOCKSIZE;

    compute_repulsive_forces_kernel<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(repulsive_forces.data()),
        thrust::raw_pointer_cast(normalization_vec.data()),
        thrust::raw_pointer_cast(points_device.data()),
        thrust::raw_pointer_cast(points_device.data() + num_points),
        thrust::raw_pointer_cast(potentialsQij.data()),
        num_points,
        n_terms
    );
    GpuErrorCheck(cudaDeviceSynchronize());

    float sumQ = thrust::reduce(
        normalization_vec.begin(), normalization_vec.end(), 0.0f,
        thrust::plus<float>());
    return sumQ - num_points;
}

__global__ void compute_chargesQij_kernel(
    volatile float* __restrict__ chargesQij,
    const float* const xs,
    const float* const ys,
    const int num_points,
    const int n_terms)
{
    int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= num_points)
        return;

    float x_pt, y_pt;
    x_pt = xs[tid];
    y_pt = ys[tid];

    chargesQij[tid * n_terms + 0] = 1;
    chargesQij[tid * n_terms + 1] = x_pt;
    chargesQij[tid * n_terms + 2] = y_pt;
    chargesQij[tid * n_terms + 3] = x_pt * x_pt + y_pt * y_pt;
}

void tsne::ComputeChargesQij(
    thrust::device_vector<float>& chargesQij,
    thrust::device_vector<float>& points_device,
    const int num_points,
    const int n_terms)
{
    const int BLOCKSIZE = 256; //1024;
    const int NBLOCKS = (num_points + BLOCKSIZE - 1) / BLOCKSIZE;

    compute_chargesQij_kernel<<<NBLOCKS, BLOCKSIZE>>>(
        thrust::raw_pointer_cast(chargesQij.data()),
        thrust::raw_pointer_cast(points_device.data()),
        thrust::raw_pointer_cast(points_device.data() + num_points),
        num_points,
        n_terms
    );
    CUDA_CHECK_LAST_ERROR()
    GpuErrorCheck(cudaDeviceSynchronize());
}



////////////////////////////////////////////////////////////////////////////////
// FILE 26/27: rep_forces.h
// RELATIVE PATH: tsne-cuda/rep_forces.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

#ifndef SRC_INCLUDE_KERNELS_REP_FORCES_H_
#define SRC_INCLUDE_KERNELS_REP_FORCES_H_

#include "common.h"
#include "options.h"
#include "cuda_utils.h"

namespace tsne
{

float ComputeRepulsiveForces(
    thrust::device_vector<float>& repulsive_forces_device,
    thrust::device_vector<float>& normalization_vec_device,
    thrust::device_vector<float>& points_device,
    thrust::device_vector<float>& potentialsQij,
    const int num_points,
    const int n_terms);

void ComputeChargesQij(
    thrust::device_vector<float>& chargesQij,
    thrust::device_vector<float>& points_device,
    const int num_points,
    const int n_terms);

} // namespace tsne

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 27/27: thrust_transform_functions.h
// RELATIVE PATH: tsne-cuda/thrust_transform_functions.h
////////////////////////////////////////////////////////////////////////////////

/* Modifications Copyright (C) 2023 Intel Corporation
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 *    this list of conditions and the following disclaimer.
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 * 3. Neither the name of the copyright holder nor the names of its contributors
 *   may be used to endorse or promote products derived from this software
 *   without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
 * THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS
 * BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY,
 * OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT
 * OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
 * OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
 * WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
 * OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE,
 * EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 *
 * SPDX-License-Identifier: BSD-3-Clause
 */

/**
 * @brief Various transformations for thrust::transform
 * 
 * @file thrust_transform_functions.h
 * @author David Chan
 * @date 2018-05-05
 * Copyright (c) 2018, Regents of the University of California
 */

#ifndef SRC_INCLUDE_UTIL_THRUST_TRANSFORM_FUNCTIONS_H_
#define SRC_INCLUDE_UTIL_THRUST_TRANSFORM_FUNCTIONS_H_

namespace tsne {
namespace utils {

struct FunctionalEntropy {
  __host__ __device__
  float operator()(const float& x) const {
      float val = x * log(x);
      return (val != val || isinf(val)) ? 0 : val;
    }
};

struct FunctionalSquare {
    __host__ __device__
    float operator()(const float& x) const {
        return x * x;
    }
};

struct FunctionalAbs {
    __host__ __device__
    float operator()(const float& x) const {
        return fabsf(x);
    }
};

}  // namespace utils
}  // namespace tsne

#endif  // SRC_INCLUDE_UTIL_THRUST_TRANSFORM_FUNCTIONS_H_


