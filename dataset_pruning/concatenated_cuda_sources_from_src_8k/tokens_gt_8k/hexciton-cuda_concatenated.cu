================================================================================
PROGRAM: hexciton-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: helper_math.h
// RELATIVE PATH: hexciton-cuda/helper_math.h
////////////////////////////////////////////////////////////////////////////////

/* Copyright (c) 2019, NVIDIA CORPORATION. All rights reserved.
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

/*
 *  This file implements common mathematical operations on vector types
 *  (float3, float4 etc.) since these are not provided as standard by CUDA.
 *
 *  The syntax is modeled on the Cg standard library.
 *
 *  This is part of the Helper library includes
 *
 *    Thanks to Linh Hah for additions and fixes.
 */

#ifndef HELPER_MATH_H
#define HELPER_MATH_H

#include "cuda_runtime.h"

typedef unsigned int uint;
typedef unsigned short ushort;

#ifndef EXIT_WAIVED
#define EXIT_WAIVED 2
#endif

#ifndef __CUDACC__
#include <math.h>

////////////////////////////////////////////////////////////////////////////////
// host implementations of CUDA functions
////////////////////////////////////////////////////////////////////////////////

inline float fminf(float a, float b)
{
    return a < b ? a : b;
}

inline float fmaxf(float a, float b)
{
    return a > b ? a : b;
}

inline int max(int a, int b)
{
    return a > b ? a : b;
}

inline int min(int a, int b)
{
    return a < b ? a : b;
}

inline float rsqrtf(float x)
{
    return 1.0f / sqrtf(x);
}
#endif

////////////////////////////////////////////////////////////////////////////////
// constructors
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 make_float2(float s)
{
    return make_float2(s, s);
}
inline __host__ __device__ float2 make_float2(float3 a)
{
    return make_float2(a.x, a.y);
}
inline __host__ __device__ float2 make_float2(int2 a)
{
    return make_float2(float(a.x), float(a.y));
}
inline __host__ __device__ float2 make_float2(uint2 a)
{
    return make_float2(float(a.x), float(a.y));
}

inline __host__ __device__ int2 make_int2(int s)
{
    return make_int2(s, s);
}
inline __host__ __device__ int2 make_int2(int3 a)
{
    return make_int2(a.x, a.y);
}
inline __host__ __device__ int2 make_int2(uint2 a)
{
    return make_int2(int(a.x), int(a.y));
}
inline __host__ __device__ int2 make_int2(float2 a)
{
    return make_int2(int(a.x), int(a.y));
}

inline __host__ __device__ uint2 make_uint2(uint s)
{
    return make_uint2(s, s);
}
inline __host__ __device__ uint2 make_uint2(uint3 a)
{
    return make_uint2(a.x, a.y);
}
inline __host__ __device__ uint2 make_uint2(int2 a)
{
    return make_uint2(uint(a.x), uint(a.y));
}

inline __host__ __device__ float3 make_float3(float s)
{
    return make_float3(s, s, s);
}
inline __host__ __device__ float3 make_float3(float2 a)
{
    return make_float3(a.x, a.y, 0.0f);
}
inline __host__ __device__ float3 make_float3(float2 a, float s)
{
    return make_float3(a.x, a.y, s);
}
inline __host__ __device__ float3 make_float3(float4 a)
{
    return make_float3(a.x, a.y, a.z);
}
inline __host__ __device__ float3 make_float3(int3 a)
{
    return make_float3(float(a.x), float(a.y), float(a.z));
}
inline __host__ __device__ float3 make_float3(uint3 a)
{
    return make_float3(float(a.x), float(a.y), float(a.z));
}

inline __host__ __device__ int3 make_int3(int s)
{
    return make_int3(s, s, s);
}
inline __host__ __device__ int3 make_int3(int2 a)
{
    return make_int3(a.x, a.y, 0);
}
inline __host__ __device__ int3 make_int3(int2 a, int s)
{
    return make_int3(a.x, a.y, s);
}
inline __host__ __device__ int3 make_int3(uint3 a)
{
    return make_int3(int(a.x), int(a.y), int(a.z));
}
inline __host__ __device__ int3 make_int3(float3 a)
{
    return make_int3(int(a.x), int(a.y), int(a.z));
}

inline __host__ __device__ uint3 make_uint3(uint s)
{
    return make_uint3(s, s, s);
}
inline __host__ __device__ uint3 make_uint3(uint2 a)
{
    return make_uint3(a.x, a.y, 0);
}
inline __host__ __device__ uint3 make_uint3(uint2 a, uint s)
{
    return make_uint3(a.x, a.y, s);
}
inline __host__ __device__ uint3 make_uint3(uint4 a)
{
    return make_uint3(a.x, a.y, a.z);
}
inline __host__ __device__ uint3 make_uint3(int3 a)
{
    return make_uint3(uint(a.x), uint(a.y), uint(a.z));
}

inline __host__ __device__ float4 make_float4(float s)
{
    return make_float4(s, s, s, s);
}
inline __host__ __device__ float4 make_float4(float3 a)
{
    return make_float4(a.x, a.y, a.z, 0.0f);
}
inline __host__ __device__ float4 make_float4(float3 a, float w)
{
    return make_float4(a.x, a.y, a.z, w);
}
inline __host__ __device__ float4 make_float4(int4 a)
{
    return make_float4(float(a.x), float(a.y), float(a.z), float(a.w));
}
inline __host__ __device__ float4 make_float4(uint4 a)
{
    return make_float4(float(a.x), float(a.y), float(a.z), float(a.w));
}

inline __host__ __device__ int4 make_int4(int s)
{
    return make_int4(s, s, s, s);
}
inline __host__ __device__ int4 make_int4(int3 a)
{
    return make_int4(a.x, a.y, a.z, 0);
}
inline __host__ __device__ int4 make_int4(int3 a, int w)
{
    return make_int4(a.x, a.y, a.z, w);
}
inline __host__ __device__ int4 make_int4(uint4 a)
{
    return make_int4(int(a.x), int(a.y), int(a.z), int(a.w));
}
inline __host__ __device__ int4 make_int4(float4 a)
{
    return make_int4(int(a.x), int(a.y), int(a.z), int(a.w));
}


inline __host__ __device__ uint4 make_uint4(uint s)
{
    return make_uint4(s, s, s, s);
}
inline __host__ __device__ uint4 make_uint4(uint3 a)
{
    return make_uint4(a.x, a.y, a.z, 0);
}
inline __host__ __device__ uint4 make_uint4(uint3 a, uint w)
{
    return make_uint4(a.x, a.y, a.z, w);
}
inline __host__ __device__ uint4 make_uint4(int4 a)
{
    return make_uint4(uint(a.x), uint(a.y), uint(a.z), uint(a.w));
}

////////////////////////////////////////////////////////////////////////////////
// negate
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 operator-(float2 &a)
{
    return make_float2(-a.x, -a.y);
}
inline __host__ __device__ int2 operator-(int2 &a)
{
    return make_int2(-a.x, -a.y);
}
inline __host__ __device__ float3 operator-(float3 &a)
{
    return make_float3(-a.x, -a.y, -a.z);
}
inline __host__ __device__ int3 operator-(int3 &a)
{
    return make_int3(-a.x, -a.y, -a.z);
}
inline __host__ __device__ float4 operator-(float4 &a)
{
    return make_float4(-a.x, -a.y, -a.z, -a.w);
}
inline __host__ __device__ int4 operator-(int4 &a)
{
    return make_int4(-a.x, -a.y, -a.z, -a.w);
}

////////////////////////////////////////////////////////////////////////////////
// addition
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 operator+(float2 a, float2 b)
{
    return make_float2(a.x + b.x, a.y + b.y);
}
inline __host__ __device__ void operator+=(float2 &a, float2 b)
{
    a.x += b.x;
    a.y += b.y;
}
inline __host__ __device__ float2 operator+(float2 a, float b)
{
    return make_float2(a.x + b, a.y + b);
}
inline __host__ __device__ float2 operator+(float b, float2 a)
{
    return make_float2(a.x + b, a.y + b);
}
inline __host__ __device__ void operator+=(float2 &a, float b)
{
    a.x += b;
    a.y += b;
}

inline __host__ __device__ int2 operator+(int2 a, int2 b)
{
    return make_int2(a.x + b.x, a.y + b.y);
}
inline __host__ __device__ void operator+=(int2 &a, int2 b)
{
    a.x += b.x;
    a.y += b.y;
}
inline __host__ __device__ int2 operator+(int2 a, int b)
{
    return make_int2(a.x + b, a.y + b);
}
inline __host__ __device__ int2 operator+(int b, int2 a)
{
    return make_int2(a.x + b, a.y + b);
}
inline __host__ __device__ void operator+=(int2 &a, int b)
{
    a.x += b;
    a.y += b;
}

inline __host__ __device__ uint2 operator+(uint2 a, uint2 b)
{
    return make_uint2(a.x + b.x, a.y + b.y);
}
inline __host__ __device__ void operator+=(uint2 &a, uint2 b)
{
    a.x += b.x;
    a.y += b.y;
}
inline __host__ __device__ uint2 operator+(uint2 a, uint b)
{
    return make_uint2(a.x + b, a.y + b);
}
inline __host__ __device__ uint2 operator+(uint b, uint2 a)
{
    return make_uint2(a.x + b, a.y + b);
}
inline __host__ __device__ void operator+=(uint2 &a, uint b)
{
    a.x += b;
    a.y += b;
}


inline __host__ __device__ float3 operator+(float3 a, float3 b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline __host__ __device__ void operator+=(float3 &a, float3 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}
inline __host__ __device__ float3 operator+(float3 a, float b)
{
    return make_float3(a.x + b, a.y + b, a.z + b);
}
inline __host__ __device__ void operator+=(float3 &a, float b)
{
    a.x += b;
    a.y += b;
    a.z += b;
}

inline __host__ __device__ int3 operator+(int3 a, int3 b)
{
    return make_int3(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline __host__ __device__ void operator+=(int3 &a, int3 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}
inline __host__ __device__ int3 operator+(int3 a, int b)
{
    return make_int3(a.x + b, a.y + b, a.z + b);
}
inline __host__ __device__ void operator+=(int3 &a, int b)
{
    a.x += b;
    a.y += b;
    a.z += b;
}

inline __host__ __device__ uint3 operator+(uint3 a, uint3 b)
{
    return make_uint3(a.x + b.x, a.y + b.y, a.z + b.z);
}
inline __host__ __device__ void operator+=(uint3 &a, uint3 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
}
inline __host__ __device__ uint3 operator+(uint3 a, uint b)
{
    return make_uint3(a.x + b, a.y + b, a.z + b);
}
inline __host__ __device__ void operator+=(uint3 &a, uint b)
{
    a.x += b;
    a.y += b;
    a.z += b;
}

inline __host__ __device__ int3 operator+(int b, int3 a)
{
    return make_int3(a.x + b, a.y + b, a.z + b);
}
inline __host__ __device__ uint3 operator+(uint b, uint3 a)
{
    return make_uint3(a.x + b, a.y + b, a.z + b);
}
inline __host__ __device__ float3 operator+(float b, float3 a)
{
    return make_float3(a.x + b, a.y + b, a.z + b);
}

inline __host__ __device__ float4 operator+(float4 a, float4 b)
{
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}
inline __host__ __device__ void operator+=(float4 &a, float4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}
inline __host__ __device__ float4 operator+(float4 a, float b)
{
    return make_float4(a.x + b, a.y + b, a.z + b, a.w + b);
}
inline __host__ __device__ float4 operator+(float b, float4 a)
{
    return make_float4(a.x + b, a.y + b, a.z + b, a.w + b);
}
inline __host__ __device__ void operator+=(float4 &a, float b)
{
    a.x += b;
    a.y += b;
    a.z += b;
    a.w += b;
}

inline __host__ __device__ int4 operator+(int4 a, int4 b)
{
    return make_int4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}
inline __host__ __device__ void operator+=(int4 &a, int4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}
inline __host__ __device__ int4 operator+(int4 a, int b)
{
    return make_int4(a.x + b, a.y + b, a.z + b,  a.w + b);
}
inline __host__ __device__ int4 operator+(int b, int4 a)
{
    return make_int4(a.x + b, a.y + b, a.z + b,  a.w + b);
}
inline __host__ __device__ void operator+=(int4 &a, int b)
{
    a.x += b;
    a.y += b;
    a.z += b;
    a.w += b;
}

inline __host__ __device__ uint4 operator+(uint4 a, uint4 b)
{
    return make_uint4(a.x + b.x, a.y + b.y, a.z + b.z,  a.w + b.w);
}
inline __host__ __device__ void operator+=(uint4 &a, uint4 b)
{
    a.x += b.x;
    a.y += b.y;
    a.z += b.z;
    a.w += b.w;
}
inline __host__ __device__ uint4 operator+(uint4 a, uint b)
{
    return make_uint4(a.x + b, a.y + b, a.z + b,  a.w + b);
}
inline __host__ __device__ uint4 operator+(uint b, uint4 a)
{
    return make_uint4(a.x + b, a.y + b, a.z + b,  a.w + b);
}
inline __host__ __device__ void operator+=(uint4 &a, uint b)
{
    a.x += b;
    a.y += b;
    a.z += b;
    a.w += b;
}

////////////////////////////////////////////////////////////////////////////////
// subtract
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 operator-(float2 a, float2 b)
{
    return make_float2(a.x - b.x, a.y - b.y);
}
inline __host__ __device__ void operator-=(float2 &a, float2 b)
{
    a.x -= b.x;
    a.y -= b.y;
}
inline __host__ __device__ float2 operator-(float2 a, float b)
{
    return make_float2(a.x - b, a.y - b);
}
inline __host__ __device__ float2 operator-(float b, float2 a)
{
    return make_float2(b - a.x, b - a.y);
}
inline __host__ __device__ void operator-=(float2 &a, float b)
{
    a.x -= b;
    a.y -= b;
}

inline __host__ __device__ int2 operator-(int2 a, int2 b)
{
    return make_int2(a.x - b.x, a.y - b.y);
}
inline __host__ __device__ void operator-=(int2 &a, int2 b)
{
    a.x -= b.x;
    a.y -= b.y;
}
inline __host__ __device__ int2 operator-(int2 a, int b)
{
    return make_int2(a.x - b, a.y - b);
}
inline __host__ __device__ int2 operator-(int b, int2 a)
{
    return make_int2(b - a.x, b - a.y);
}
inline __host__ __device__ void operator-=(int2 &a, int b)
{
    a.x -= b;
    a.y -= b;
}

inline __host__ __device__ uint2 operator-(uint2 a, uint2 b)
{
    return make_uint2(a.x - b.x, a.y - b.y);
}
inline __host__ __device__ void operator-=(uint2 &a, uint2 b)
{
    a.x -= b.x;
    a.y -= b.y;
}
inline __host__ __device__ uint2 operator-(uint2 a, uint b)
{
    return make_uint2(a.x - b, a.y - b);
}
inline __host__ __device__ uint2 operator-(uint b, uint2 a)
{
    return make_uint2(b - a.x, b - a.y);
}
inline __host__ __device__ void operator-=(uint2 &a, uint b)
{
    a.x -= b;
    a.y -= b;
}

inline __host__ __device__ float3 operator-(float3 a, float3 b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline __host__ __device__ void operator-=(float3 &a, float3 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
}
inline __host__ __device__ float3 operator-(float3 a, float b)
{
    return make_float3(a.x - b, a.y - b, a.z - b);
}
inline __host__ __device__ float3 operator-(float b, float3 a)
{
    return make_float3(b - a.x, b - a.y, b - a.z);
}
inline __host__ __device__ void operator-=(float3 &a, float b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
}

inline __host__ __device__ int3 operator-(int3 a, int3 b)
{
    return make_int3(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline __host__ __device__ void operator-=(int3 &a, int3 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
}
inline __host__ __device__ int3 operator-(int3 a, int b)
{
    return make_int3(a.x - b, a.y - b, a.z - b);
}
inline __host__ __device__ int3 operator-(int b, int3 a)
{
    return make_int3(b - a.x, b - a.y, b - a.z);
}
inline __host__ __device__ void operator-=(int3 &a, int b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
}

inline __host__ __device__ uint3 operator-(uint3 a, uint3 b)
{
    return make_uint3(a.x - b.x, a.y - b.y, a.z - b.z);
}
inline __host__ __device__ void operator-=(uint3 &a, uint3 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
}
inline __host__ __device__ uint3 operator-(uint3 a, uint b)
{
    return make_uint3(a.x - b, a.y - b, a.z - b);
}
inline __host__ __device__ uint3 operator-(uint b, uint3 a)
{
    return make_uint3(b - a.x, b - a.y, b - a.z);
}
inline __host__ __device__ void operator-=(uint3 &a, uint b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
}

inline __host__ __device__ float4 operator-(float4 a, float4 b)
{
    return make_float4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}
inline __host__ __device__ void operator-=(float4 &a, float4 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
    a.w -= b.w;
}
inline __host__ __device__ float4 operator-(float4 a, float b)
{
    return make_float4(a.x - b, a.y - b, a.z - b,  a.w - b);
}
inline __host__ __device__ void operator-=(float4 &a, float b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
    a.w -= b;
}

inline __host__ __device__ int4 operator-(int4 a, int4 b)
{
    return make_int4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}
inline __host__ __device__ void operator-=(int4 &a, int4 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
    a.w -= b.w;
}
inline __host__ __device__ int4 operator-(int4 a, int b)
{
    return make_int4(a.x - b, a.y - b, a.z - b,  a.w - b);
}
inline __host__ __device__ int4 operator-(int b, int4 a)
{
    return make_int4(b - a.x, b - a.y, b - a.z, b - a.w);
}
inline __host__ __device__ void operator-=(int4 &a, int b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
    a.w -= b;
}

inline __host__ __device__ uint4 operator-(uint4 a, uint4 b)
{
    return make_uint4(a.x - b.x, a.y - b.y, a.z - b.z,  a.w - b.w);
}
inline __host__ __device__ void operator-=(uint4 &a, uint4 b)
{
    a.x -= b.x;
    a.y -= b.y;
    a.z -= b.z;
    a.w -= b.w;
}
inline __host__ __device__ uint4 operator-(uint4 a, uint b)
{
    return make_uint4(a.x - b, a.y - b, a.z - b,  a.w - b);
}
inline __host__ __device__ uint4 operator-(uint b, uint4 a)
{
    return make_uint4(b - a.x, b - a.y, b - a.z, b - a.w);
}
inline __host__ __device__ void operator-=(uint4 &a, uint b)
{
    a.x -= b;
    a.y -= b;
    a.z -= b;
    a.w -= b;
}

////////////////////////////////////////////////////////////////////////////////
// multiply
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 operator*(float2 a, float2 b)
{
    return make_float2(a.x * b.x, a.y * b.y);
}
inline __host__ __device__ void operator*=(float2 &a, float2 b)
{
    a.x *= b.x;
    a.y *= b.y;
}
inline __host__ __device__ float2 operator*(float2 a, float b)
{
    return make_float2(a.x * b, a.y * b);
}
inline __host__ __device__ float2 operator*(float b, float2 a)
{
    return make_float2(b * a.x, b * a.y);
}
inline __host__ __device__ void operator*=(float2 &a, float b)
{
    a.x *= b;
    a.y *= b;
}

inline __host__ __device__ int2 operator*(int2 a, int2 b)
{
    return make_int2(a.x * b.x, a.y * b.y);
}
inline __host__ __device__ void operator*=(int2 &a, int2 b)
{
    a.x *= b.x;
    a.y *= b.y;
}
inline __host__ __device__ int2 operator*(int2 a, int b)
{
    return make_int2(a.x * b, a.y * b);
}
inline __host__ __device__ int2 operator*(int b, int2 a)
{
    return make_int2(b * a.x, b * a.y);
}
inline __host__ __device__ void operator*=(int2 &a, int b)
{
    a.x *= b;
    a.y *= b;
}

inline __host__ __device__ uint2 operator*(uint2 a, uint2 b)
{
    return make_uint2(a.x * b.x, a.y * b.y);
}
inline __host__ __device__ void operator*=(uint2 &a, uint2 b)
{
    a.x *= b.x;
    a.y *= b.y;
}
inline __host__ __device__ uint2 operator*(uint2 a, uint b)
{
    return make_uint2(a.x * b, a.y * b);
}
inline __host__ __device__ uint2 operator*(uint b, uint2 a)
{
    return make_uint2(b * a.x, b * a.y);
}
inline __host__ __device__ void operator*=(uint2 &a, uint b)
{
    a.x *= b;
    a.y *= b;
}

inline __host__ __device__ float3 operator*(float3 a, float3 b)
{
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}
inline __host__ __device__ void operator*=(float3 &a, float3 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
}
inline __host__ __device__ float3 operator*(float3 a, float b)
{
    return make_float3(a.x * b, a.y * b, a.z * b);
}
inline __host__ __device__ float3 operator*(float b, float3 a)
{
    return make_float3(b * a.x, b * a.y, b * a.z);
}
inline __host__ __device__ void operator*=(float3 &a, float b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
}

inline __host__ __device__ int3 operator*(int3 a, int3 b)
{
    return make_int3(a.x * b.x, a.y * b.y, a.z * b.z);
}
inline __host__ __device__ void operator*=(int3 &a, int3 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
}
inline __host__ __device__ int3 operator*(int3 a, int b)
{
    return make_int3(a.x * b, a.y * b, a.z * b);
}
inline __host__ __device__ int3 operator*(int b, int3 a)
{
    return make_int3(b * a.x, b * a.y, b * a.z);
}
inline __host__ __device__ void operator*=(int3 &a, int b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
}

inline __host__ __device__ uint3 operator*(uint3 a, uint3 b)
{
    return make_uint3(a.x * b.x, a.y * b.y, a.z * b.z);
}
inline __host__ __device__ void operator*=(uint3 &a, uint3 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
}
inline __host__ __device__ uint3 operator*(uint3 a, uint b)
{
    return make_uint3(a.x * b, a.y * b, a.z * b);
}
inline __host__ __device__ uint3 operator*(uint b, uint3 a)
{
    return make_uint3(b * a.x, b * a.y, b * a.z);
}
inline __host__ __device__ void operator*=(uint3 &a, uint b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
}

inline __host__ __device__ float4 operator*(float4 a, float4 b)
{
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w);
}
inline __host__ __device__ void operator*=(float4 &a, float4 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
    a.w *= b.w;
}
inline __host__ __device__ float4 operator*(float4 a, float b)
{
    return make_float4(a.x * b, a.y * b, a.z * b,  a.w * b);
}
inline __host__ __device__ float4 operator*(float b, float4 a)
{
    return make_float4(b * a.x, b * a.y, b * a.z, b * a.w);
}
inline __host__ __device__ void operator*=(float4 &a, float b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
    a.w *= b;
}

inline __host__ __device__ int4 operator*(int4 a, int4 b)
{
    return make_int4(a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w);
}
inline __host__ __device__ void operator*=(int4 &a, int4 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
    a.w *= b.w;
}
inline __host__ __device__ int4 operator*(int4 a, int b)
{
    return make_int4(a.x * b, a.y * b, a.z * b,  a.w * b);
}
inline __host__ __device__ int4 operator*(int b, int4 a)
{
    return make_int4(b * a.x, b * a.y, b * a.z, b * a.w);
}
inline __host__ __device__ void operator*=(int4 &a, int b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
    a.w *= b;
}

inline __host__ __device__ uint4 operator*(uint4 a, uint4 b)
{
    return make_uint4(a.x * b.x, a.y * b.y, a.z * b.z,  a.w * b.w);
}
inline __host__ __device__ void operator*=(uint4 &a, uint4 b)
{
    a.x *= b.x;
    a.y *= b.y;
    a.z *= b.z;
    a.w *= b.w;
}
inline __host__ __device__ uint4 operator*(uint4 a, uint b)
{
    return make_uint4(a.x * b, a.y * b, a.z * b,  a.w * b);
}
inline __host__ __device__ uint4 operator*(uint b, uint4 a)
{
    return make_uint4(b * a.x, b * a.y, b * a.z, b * a.w);
}
inline __host__ __device__ void operator*=(uint4 &a, uint b)
{
    a.x *= b;
    a.y *= b;
    a.z *= b;
    a.w *= b;
}

////////////////////////////////////////////////////////////////////////////////
// divide
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 operator/(float2 a, float2 b)
{
    return make_float2(a.x / b.x, a.y / b.y);
}
inline __host__ __device__ void operator/=(float2 &a, float2 b)
{
    a.x /= b.x;
    a.y /= b.y;
}
inline __host__ __device__ float2 operator/(float2 a, float b)
{
    return make_float2(a.x / b, a.y / b);
}
inline __host__ __device__ void operator/=(float2 &a, float b)
{
    a.x /= b;
    a.y /= b;
}
inline __host__ __device__ float2 operator/(float b, float2 a)
{
    return make_float2(b / a.x, b / a.y);
}

inline __host__ __device__ float3 operator/(float3 a, float3 b)
{
    return make_float3(a.x / b.x, a.y / b.y, a.z / b.z);
}
inline __host__ __device__ void operator/=(float3 &a, float3 b)
{
    a.x /= b.x;
    a.y /= b.y;
    a.z /= b.z;
}
inline __host__ __device__ float3 operator/(float3 a, float b)
{
    return make_float3(a.x / b, a.y / b, a.z / b);
}
inline __host__ __device__ void operator/=(float3 &a, float b)
{
    a.x /= b;
    a.y /= b;
    a.z /= b;
}
inline __host__ __device__ float3 operator/(float b, float3 a)
{
    return make_float3(b / a.x, b / a.y, b / a.z);
}

inline __host__ __device__ float4 operator/(float4 a, float4 b)
{
    return make_float4(a.x / b.x, a.y / b.y, a.z / b.z,  a.w / b.w);
}
inline __host__ __device__ void operator/=(float4 &a, float4 b)
{
    a.x /= b.x;
    a.y /= b.y;
    a.z /= b.z;
    a.w /= b.w;
}
inline __host__ __device__ float4 operator/(float4 a, float b)
{
    return make_float4(a.x / b, a.y / b, a.z / b,  a.w / b);
}
inline __host__ __device__ void operator/=(float4 &a, float b)
{
    a.x /= b;
    a.y /= b;
    a.z /= b;
    a.w /= b;
}
inline __host__ __device__ float4 operator/(float b, float4 a)
{
    return make_float4(b / a.x, b / a.y, b / a.z, b / a.w);
}

////////////////////////////////////////////////////////////////////////////////
// min
////////////////////////////////////////////////////////////////////////////////

inline  __host__ __device__ float2 fminf(float2 a, float2 b)
{
    return make_float2(fminf(a.x,b.x), fminf(a.y,b.y));
}
inline __host__ __device__ float3 fminf(float3 a, float3 b)
{
    return make_float3(fminf(a.x,b.x), fminf(a.y,b.y), fminf(a.z,b.z));
}
inline  __host__ __device__ float4 fminf(float4 a, float4 b)
{
    return make_float4(fminf(a.x,b.x), fminf(a.y,b.y), fminf(a.z,b.z), fminf(a.w,b.w));
}

inline __host__ __device__ int2 min(int2 a, int2 b)
{
    return make_int2(min(a.x,b.x), min(a.y,b.y));
}
inline __host__ __device__ int3 min(int3 a, int3 b)
{
    return make_int3(min(a.x,b.x), min(a.y,b.y), min(a.z,b.z));
}
inline __host__ __device__ int4 min(int4 a, int4 b)
{
    return make_int4(min(a.x,b.x), min(a.y,b.y), min(a.z,b.z), min(a.w,b.w));
}

inline __host__ __device__ uint2 min(uint2 a, uint2 b)
{
    return make_uint2(min(a.x,b.x), min(a.y,b.y));
}
inline __host__ __device__ uint3 min(uint3 a, uint3 b)
{
    return make_uint3(min(a.x,b.x), min(a.y,b.y), min(a.z,b.z));
}
inline __host__ __device__ uint4 min(uint4 a, uint4 b)
{
    return make_uint4(min(a.x,b.x), min(a.y,b.y), min(a.z,b.z), min(a.w,b.w));
}

////////////////////////////////////////////////////////////////////////////////
// max
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 fmaxf(float2 a, float2 b)
{
    return make_float2(fmaxf(a.x,b.x), fmaxf(a.y,b.y));
}
inline __host__ __device__ float3 fmaxf(float3 a, float3 b)
{
    return make_float3(fmaxf(a.x,b.x), fmaxf(a.y,b.y), fmaxf(a.z,b.z));
}
inline __host__ __device__ float4 fmaxf(float4 a, float4 b)
{
    return make_float4(fmaxf(a.x,b.x), fmaxf(a.y,b.y), fmaxf(a.z,b.z), fmaxf(a.w,b.w));
}

inline __host__ __device__ int2 max(int2 a, int2 b)
{
    return make_int2(max(a.x,b.x), max(a.y,b.y));
}
inline __host__ __device__ int3 max(int3 a, int3 b)
{
    return make_int3(max(a.x,b.x), max(a.y,b.y), max(a.z,b.z));
}
inline __host__ __device__ int4 max(int4 a, int4 b)
{
    return make_int4(max(a.x,b.x), max(a.y,b.y), max(a.z,b.z), max(a.w,b.w));
}

inline __host__ __device__ uint2 max(uint2 a, uint2 b)
{
    return make_uint2(max(a.x,b.x), max(a.y,b.y));
}
inline __host__ __device__ uint3 max(uint3 a, uint3 b)
{
    return make_uint3(max(a.x,b.x), max(a.y,b.y), max(a.z,b.z));
}
inline __host__ __device__ uint4 max(uint4 a, uint4 b)
{
    return make_uint4(max(a.x,b.x), max(a.y,b.y), max(a.z,b.z), max(a.w,b.w));
}

////////////////////////////////////////////////////////////////////////////////
// lerp
// - linear interpolation between a and b, based on value t in [0, 1] range
////////////////////////////////////////////////////////////////////////////////

inline __device__ __host__ float lerp(float a, float b, float t)
{
    return a + t*(b-a);
}
inline __device__ __host__ float2 lerp(float2 a, float2 b, float t)
{
    return a + t*(b-a);
}
inline __device__ __host__ float3 lerp(float3 a, float3 b, float t)
{
    return a + t*(b-a);
}
inline __device__ __host__ float4 lerp(float4 a, float4 b, float t)
{
    return a + t*(b-a);
}

////////////////////////////////////////////////////////////////////////////////
// clamp
// - clamp the value v to be in the range [a, b]
////////////////////////////////////////////////////////////////////////////////

inline __device__ __host__ float clamp(float f, float a, float b)
{
    return fmaxf(a, fminf(f, b));
}
inline __device__ __host__ int clamp(int f, int a, int b)
{
    return max(a, min(f, b));
}
inline __device__ __host__ uint clamp(uint f, uint a, uint b)
{
    return max(a, min(f, b));
}

inline __device__ __host__ float2 clamp(float2 v, float a, float b)
{
    return make_float2(clamp(v.x, a, b), clamp(v.y, a, b));
}
inline __device__ __host__ float2 clamp(float2 v, float2 a, float2 b)
{
    return make_float2(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y));
}
inline __device__ __host__ float3 clamp(float3 v, float a, float b)
{
    return make_float3(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b));
}
inline __device__ __host__ float3 clamp(float3 v, float3 a, float3 b)
{
    return make_float3(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z));
}
inline __device__ __host__ float4 clamp(float4 v, float a, float b)
{
    return make_float4(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b), clamp(v.w, a, b));
}
inline __device__ __host__ float4 clamp(float4 v, float4 a, float4 b)
{
    return make_float4(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z), clamp(v.w, a.w, b.w));
}

inline __device__ __host__ int2 clamp(int2 v, int a, int b)
{
    return make_int2(clamp(v.x, a, b), clamp(v.y, a, b));
}
inline __device__ __host__ int2 clamp(int2 v, int2 a, int2 b)
{
    return make_int2(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y));
}
inline __device__ __host__ int3 clamp(int3 v, int a, int b)
{
    return make_int3(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b));
}
inline __device__ __host__ int3 clamp(int3 v, int3 a, int3 b)
{
    return make_int3(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z));
}
inline __device__ __host__ int4 clamp(int4 v, int a, int b)
{
    return make_int4(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b), clamp(v.w, a, b));
}
inline __device__ __host__ int4 clamp(int4 v, int4 a, int4 b)
{
    return make_int4(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z), clamp(v.w, a.w, b.w));
}

inline __device__ __host__ uint2 clamp(uint2 v, uint a, uint b)
{
    return make_uint2(clamp(v.x, a, b), clamp(v.y, a, b));
}
inline __device__ __host__ uint2 clamp(uint2 v, uint2 a, uint2 b)
{
    return make_uint2(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y));
}
inline __device__ __host__ uint3 clamp(uint3 v, uint a, uint b)
{
    return make_uint3(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b));
}
inline __device__ __host__ uint3 clamp(uint3 v, uint3 a, uint3 b)
{
    return make_uint3(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z));
}
inline __device__ __host__ uint4 clamp(uint4 v, uint a, uint b)
{
    return make_uint4(clamp(v.x, a, b), clamp(v.y, a, b), clamp(v.z, a, b), clamp(v.w, a, b));
}
inline __device__ __host__ uint4 clamp(uint4 v, uint4 a, uint4 b)
{
    return make_uint4(clamp(v.x, a.x, b.x), clamp(v.y, a.y, b.y), clamp(v.z, a.z, b.z), clamp(v.w, a.w, b.w));
}

////////////////////////////////////////////////////////////////////////////////
// dot product
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float dot(float2 a, float2 b)
{
    return a.x * b.x + a.y * b.y;
}
inline __host__ __device__ float dot(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline __host__ __device__ float dot(float4 a, float4 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline __host__ __device__ int dot(int2 a, int2 b)
{
    return a.x * b.x + a.y * b.y;
}
inline __host__ __device__ int dot(int3 a, int3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline __host__ __device__ int dot(int4 a, int4 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

inline __host__ __device__ uint dot(uint2 a, uint2 b)
{
    return a.x * b.x + a.y * b.y;
}
inline __host__ __device__ uint dot(uint3 a, uint3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline __host__ __device__ uint dot(uint4 a, uint4 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

////////////////////////////////////////////////////////////////////////////////
// length
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float length(float2 v)
{
    return sqrtf(dot(v, v));
}
inline __host__ __device__ float length(float3 v)
{
    return sqrtf(dot(v, v));
}
inline __host__ __device__ float length(float4 v)
{
    return sqrtf(dot(v, v));
}

////////////////////////////////////////////////////////////////////////////////
// normalize
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 normalize(float2 v)
{
    float invLen = rsqrtf(dot(v, v));
    return v * invLen;
}
inline __host__ __device__ float3 normalize(float3 v)
{
    float invLen = rsqrtf(dot(v, v));
    return v * invLen;
}
inline __host__ __device__ float4 normalize(float4 v)
{
    float invLen = rsqrtf(dot(v, v));
    return v * invLen;
}

////////////////////////////////////////////////////////////////////////////////
// floor
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 floorf(float2 v)
{
    return make_float2(floorf(v.x), floorf(v.y));
}
inline __host__ __device__ float3 floorf(float3 v)
{
    return make_float3(floorf(v.x), floorf(v.y), floorf(v.z));
}
inline __host__ __device__ float4 floorf(float4 v)
{
    return make_float4(floorf(v.x), floorf(v.y), floorf(v.z), floorf(v.w));
}

////////////////////////////////////////////////////////////////////////////////
// frac - returns the fractional portion of a scalar or each vector component
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float fracf(float v)
{
    return v - floorf(v);
}
inline __host__ __device__ float2 fracf(float2 v)
{
    return make_float2(fracf(v.x), fracf(v.y));
}
inline __host__ __device__ float3 fracf(float3 v)
{
    return make_float3(fracf(v.x), fracf(v.y), fracf(v.z));
}
inline __host__ __device__ float4 fracf(float4 v)
{
    return make_float4(fracf(v.x), fracf(v.y), fracf(v.z), fracf(v.w));
}

////////////////////////////////////////////////////////////////////////////////
// fmod
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 fmodf(float2 a, float2 b)
{
    return make_float2(fmodf(a.x, b.x), fmodf(a.y, b.y));
}
inline __host__ __device__ float3 fmodf(float3 a, float3 b)
{
    return make_float3(fmodf(a.x, b.x), fmodf(a.y, b.y), fmodf(a.z, b.z));
}
inline __host__ __device__ float4 fmodf(float4 a, float4 b)
{
    return make_float4(fmodf(a.x, b.x), fmodf(a.y, b.y), fmodf(a.z, b.z), fmodf(a.w, b.w));
}

////////////////////////////////////////////////////////////////////////////////
// absolute value
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float2 fabs(float2 v)
{
    return make_float2(fabs(v.x), fabs(v.y));
}
inline __host__ __device__ float3 fabs(float3 v)
{
    return make_float3(fabs(v.x), fabs(v.y), fabs(v.z));
}
inline __host__ __device__ float4 fabs(float4 v)
{
    return make_float4(fabs(v.x), fabs(v.y), fabs(v.z), fabs(v.w));
}

inline __host__ __device__ int2 abs(int2 v)
{
    return make_int2(abs(v.x), abs(v.y));
}
inline __host__ __device__ int3 abs(int3 v)
{
    return make_int3(abs(v.x), abs(v.y), abs(v.z));
}
inline __host__ __device__ int4 abs(int4 v)
{
    return make_int4(abs(v.x), abs(v.y), abs(v.z), abs(v.w));
}

////////////////////////////////////////////////////////////////////////////////
// reflect
// - returns reflection of incident ray I around surface normal N
// - N should be normalized, reflected vector's length is equal to length of I
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float3 reflect(float3 i, float3 n)
{
    return i - 2.0f * n * dot(n,i);
}

////////////////////////////////////////////////////////////////////////////////
// cross product
////////////////////////////////////////////////////////////////////////////////

inline __host__ __device__ float3 cross(float3 a, float3 b)
{
    return make_float3(a.y*b.z - a.z*b.y, a.z*b.x - a.x*b.z, a.x*b.y - a.y*b.x);
}

////////////////////////////////////////////////////////////////////////////////
// smoothstep
// - returns 0 if x < a
// - returns 1 if x > b
// - otherwise returns smooth interpolation between 0 and 1 based on x
////////////////////////////////////////////////////////////////////////////////

inline __device__ __host__ float smoothstep(float a, float b, float x)
{
    float y = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return (y*y*(3.0f - (2.0f*y)));
}
inline __device__ __host__ float2 smoothstep(float2 a, float2 b, float2 x)
{
    float2 y = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return (y*y*(make_float2(3.0f) - (make_float2(2.0f)*y)));
}
inline __device__ __host__ float3 smoothstep(float3 a, float3 b, float3 x)
{
    float3 y = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return (y*y*(make_float3(3.0f) - (make_float3(2.0f)*y)));
}
inline __device__ __host__ float4 smoothstep(float4 a, float4 b, float4 x)
{
    float4 y = clamp((x - a) / (b - a), 0.0f, 1.0f);
    return (y*y*(make_float4(3.0f) - (make_float4(2.0f)*y)));
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: kernels.cu
// RELATIVE PATH: hexciton-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

__global__ 
void comm_empty(
    real_2_t *__restrict__ sigma_in,
    real_2_t *__restrict__ sigma_out, 
    real_2_t *__restrict__ hamiltonian)
{ 
}


__global__ 
void comm_init (
    const real_2_t *__restrict__ sigma_in,
          real_2_t *__restrict__ sigma_out, 
    const real_2_t *__restrict__ hamiltonian,
    const int dim)
{

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int sigma_id = gid * dim * dim;
  // compute commutator: -i * dt/hbar * (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      real_2_t tmp;
      tmp.x = 0.0;
      tmp.y = 0.0;
      for (int k = 0; k < dim; ++k) {
        // z=(x,y), w=(u,v)  z*w = (xu-yv, xv+yu)
        tmp.x += (hamiltonian[i * dim + k].x * sigma_in[sigma_id + k * dim + j].x - 
            sigma_in[sigma_id + i * dim + k].x * hamiltonian[k * dim + j].x);
        tmp.x -= (hamiltonian[i * dim + k].y * sigma_in[sigma_id + k * dim + j].y - 
            sigma_in[sigma_id + i * dim + k].y * hamiltonian[k * dim + j].y);
        tmp.y += (hamiltonian[i * dim + k].x * sigma_in[sigma_id + k * dim + j].y - 
            sigma_in[sigma_id + i * dim + k].x * hamiltonian[k * dim + j].y);
        tmp.y += (hamiltonian[i * dim + k].y * sigma_in[sigma_id + k * dim + j].x -
            sigma_in[sigma_id + i * dim + k].y * hamiltonian[k * dim + j].x);
      }
      // multiply with -i * dt / hbar
      sigma_out[sigma_id + i * dim + j].x += hdt * tmp.y;
      sigma_out[sigma_id + i * dim + j].y -= hdt * tmp.x;
    }
  }
}

__global__
void comm_refactor(
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
#define sigma_real(i, j) (sigma_id + 2 * ((i) * dim + (j)))
#define sigma_imag(i, j) (sigma_id + 2 * ((i) * dim + (j)) + 1)

#define ham_real(i, j) (2 * ((i) * dim + (j)))
#define ham_imag(i, j) (2 * ((i) * dim + (k)) + 1)
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int sigma_id = gid * dim * dim * 2;

  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      real_t tmp_real = 0.0;
      real_t tmp_imag = 0.0;
      for (int k = 0; k < dim; ++k) {
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_real -= hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real += sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_imag += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)]; 
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      // multiply with -i dt/hbar
      sigma_out[sigma_real(i, j)] += hdt * tmp_imag;
      sigma_out[sigma_imag(i, j)] -= hdt * tmp_real;
    }
  }
}

__global__
void comm_refactor_direct_store(
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
#define sigma_real(i, j) (sigma_id + 2 * ((i) * dim + (j)))
#define sigma_imag(i, j) (sigma_id + 2 * ((i) * dim + (j)) + 1)
#define ham_real(i, j) (2 * ((i) * dim + (j)))
#define ham_imag(i, j) (2 * ((i) * dim + (k)) + 1)

  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int sigma_id = gid * dim * dim * 2;

  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      for (int k = 0; k < dim; ++k) {
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa_naive(
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;

#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * dim * dim)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * dim + (j))
#define ham_imag(i, j) (dim * dim + (i) * dim + (j))

  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      real_t tmp_real = 0.0;
      real_t tmp_imag = 0.0;
      for (int k = 0; k < dim; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_aosoa_naive_constants (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;

#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      real_t tmp_real = 0.0;
      real_t tmp_imag = 0.0;
      for (int k = 0; k < DIM; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_aosoa_naive_constants_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
      real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
      real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
#ifdef USE_INITZERO
        real_t tmp_real = 0.0;
        real_t tmp_imag = 0.0;
#else
        real_t tmp_real = sigma_out[sigma_real(i, j)];
        real_t tmp_imag = sigma_out[sigma_imag(i, j)];
#endif
        tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
#ifdef USE_INITZERO
        sigma_out[sigma_real(i, j)] += tmp_real;
        sigma_out[sigma_imag(i, j)] += tmp_imag;
#else
        sigma_out[sigma_real(i, j)] = tmp_real;
        sigma_out[sigma_imag(i, j)] = tmp_imag;
#endif
      }
    }
  }
}

__global__ 
void comm_aosoa_naive_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;

#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * dim * dim)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * dim + (j))
#define ham_imag(i, j) (dim * dim + (i) * dim + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      for (int k = 0; k < dim; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa_naive_constants_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      for (int k = 0; k < DIM; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa_naive_constants_direct_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
#define package_id ((gid / VEC_LENGTH_AUTO) * VEC_LENGTH_AUTO * 2 * DIM * DIM)
#define sigma_id (gid % VEC_LENGTH_AUTO)

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + (sigma_id))
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + (sigma_id))

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
      real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
      real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
        sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * dim * dim))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)

#define ham_real(i, j) ((i) * dim + (j))
#define ham_imag(i, j) (dim * dim + (i) * dim + (j))

  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      real_t tmp_real = 0.0;
      real_t tmp_imag = 0.0;
      for (int k = 0; k < dim; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_aosoa_constants (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      real_t tmp_real = 0.0;
      real_t tmp_imag = 0.0;
      for (int k = 0; k < DIM; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_aosoa_constants_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
      real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
      real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
#ifdef USE_INITZERO
        real_t tmp_real = 0.0;
        real_t tmp_imag = 0.0;
#else
        real_t tmp_real = sigma_out[sigma_real(i, j)];
        real_t tmp_imag = sigma_out[sigma_imag(i, j)];
#endif
        tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
#ifdef USE_INITZERO
        sigma_out[sigma_real(i, j)] += tmp_real;
        sigma_out[sigma_imag(i, j)] += tmp_imag;
#else
        sigma_out[sigma_real(i, j)] = tmp_real;
        sigma_out[sigma_imag(i, j)] = tmp_imag;
#endif
      }
    }
  }
}

__global__ 
void comm_aosoa_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;
#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * dim * dim))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (dim * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)

#define ham_real(i, j) ((i) * dim + (j))
#define ham_imag(i, j) (dim * dim + (i) * dim + (j))

  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      for (int k = 0; k < dim; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa_constants_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)
#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      for (int k = 0; k < DIM; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_aosoa_constants_direct_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_t *__restrict__ sigma_in = (real_t*) sigma2_in;
  real_t *__restrict__ sigma_out = (real_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

#define package_id ((PACKAGES_PER_WG * blockIdx.y + threadIdx.y) * (VEC_LENGTH_AUTO * 2 * DIM * DIM))
#define sigma_id threadIdx.x

#define sigma_real(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + sigma_id)
#define sigma_imag(i, j) (package_id + 2 * VEC_LENGTH_AUTO * (DIM * (i) + (j)) + VEC_LENGTH_AUTO + sigma_id)

#define ham_real(i, j) ((i) * DIM + (j))
#define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_t ham_real_tmp = hamiltonian[ham_real(i, k)];
      real_t ham_imag_tmp = hamiltonian[ham_imag(i, k)];
      real_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
        sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_manual_aosoa (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  // number of package to process == get_global_id(0)
#define package_id (gid * dim * dim * 2)

#define sigma_real(i, j) (package_id + 2 * (dim * (i) + (j)))
#define sigma_imag(i, j) (package_id + 2 * (dim * (i) + (j)) + 1)

#define ham_real(i, j) ((i) * dim + (j))
#define ham_imag(i, j) (dim * dim + (i) * dim + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      real_vec_t tmp_real = v(0.0);
      real_vec_t tmp_imag = v(0.0);
      for (int k = 0; k < dim; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_manual_aosoa_constants (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
  
  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      real_vec_t tmp_real = v(0.0);
      real_vec_t tmp_imag = v(0.0);
      for (int k = 0; k < DIM; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_manual_aosoa_constants_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
  
  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_vec_t ham_real_tmp = v(hamiltonian[ham_real(i, k)]);
      real_vec_t ham_imag_tmp = v(hamiltonian[ham_imag(i, k)]);
      real_vec_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_vec_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
        #ifdef USE_INITZERO
        real_vec_t tmp_real = v(0.0);
        real_vec_t tmp_imag = v(0.0);
        #else
        real_vec_t tmp_real = sigma_out[sigma_real(i, j)];
        real_vec_t tmp_imag = sigma_out[sigma_imag(i, j)];
        #endif
        tmp_imag -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        tmp_imag += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        tmp_real += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
        #ifdef USE_INITZERO
        sigma_out[sigma_real(i, j)] += tmp_real;
        sigma_out[sigma_imag(i, j)] += tmp_imag;
        #else
        sigma_out[sigma_real(i, j)] = tmp_real;
        sigma_out[sigma_imag(i, j)] = tmp_imag;
        #endif
      }
    }
  }
}

__global__ 
void comm_manual_aosoa_constants_perm_prefetch (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))

  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    int j = 0;
    //(sigma_out.get_pointer() + sigma_real(i, j)).prefetch(2 * DIM);
    for (j = 0; j < DIM; ++j) {
      real_vec_t tmp_real = v(0.0);
      real_vec_t tmp_imag = v(0.0);
      for (int k = 0; k < DIM; ++k) {
        tmp_imag -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_imag += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        tmp_imag += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_imag -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        tmp_real -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        tmp_real += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        tmp_real -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
      sigma_out[sigma_real(i, j)] += tmp_real;
      sigma_out[sigma_imag(i, j)] += tmp_imag;
    }
  }
}

__global__ 
void comm_manual_aosoa_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2,
    const int dim)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;

  #define package_id (gid * dim * dim * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (dim * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (dim * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * dim + (j))
  #define ham_imag(i, j) (dim * dim + (i) * dim + (j))
  
  for (int i = 0; i < dim; ++i) {
    for (int j = 0; j < dim; ++j) {
      for (int k = 0; k < dim; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_manual_aosoa_constants_direct (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
  
  for (int i = 0; i < DIM; ++i) {
    for (int j = 0; j < DIM; ++j) {
      for (int k = 0; k < DIM; ++k) {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_manual_aosoa_constants_direct_prefetch (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
  
  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    // prefetch result memory for the next inner loops 
    int j = 0;
    //prefetch(&sigma_out[sigma_real(i, j)], 2 * DIM);
    //(sigma_out.get_pointer() + sigma_real(i, j)).prefetch(2 * DIM);
    for (j = 0; j < DIM; ++j) {
      for (int k = 0; k < DIM; ++k)
      {
        sigma_out[sigma_imag(i, j)] -= hamiltonian[ham_real(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_in[sigma_real(i, k)] * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_real(i, k)] * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_real(i, k)] * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += hamiltonian[ham_imag(i, k)] * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_in[sigma_imag(i, k)] * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void comm_manual_aosoa_constants_direct_perm (
    const real_2_t *__restrict__ sigma2_in,
          real_2_t *__restrict__ sigma2_out, 
    const real_2_t *__restrict__ hamiltonian2)
{
  real_vec_t *__restrict__ sigma_in = (real_vec_t*) sigma2_in;
  real_vec_t *__restrict__ sigma_out = (real_vec_t*) sigma2_out;
  real_t *__restrict__ hamiltonian = (real_t*) hamiltonian2;

  int gid = blockIdx.x * blockDim.x + threadIdx.x;
  #define package_id (gid * DIM * DIM * 2)
  
  #define sigma_real(i, j) (package_id + 2 * (DIM * (i) + (j)))
  #define sigma_imag(i, j) (package_id + 2 * (DIM * (i) + (j)) + 1)
  
  #define ham_real(i, j) ((i) * DIM + (j))
  #define ham_imag(i, j) (DIM * DIM + (i) * DIM + (j))
  
  // compute commutator: (hamiltonian * sigma_in[sigma_id] - sigma_in[sigma_id] * hamiltonian)
  for (int i = 0; i < DIM; ++i) {
    for (int k = 0; k < DIM; ++k) {
      real_vec_t ham_real_tmp = v(hamiltonian[ham_real(i, k)]);
      real_vec_t ham_imag_tmp = v(hamiltonian[ham_imag(i, k)]);
      real_vec_t sigma_real_tmp = sigma_in[sigma_real(i, k)];
      real_vec_t sigma_imag_tmp = sigma_in[sigma_imag(i, k)];
      for (int j = 0; j < DIM; ++j) {
        sigma_out[sigma_imag(i, j)] -= ham_real_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_imag(i, j)] += sigma_real_tmp * hamiltonian[ham_real(k, j)];
        sigma_out[sigma_imag(i, j)] += ham_imag_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_imag(i, j)] -= sigma_imag_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_real_tmp * sigma_in[sigma_imag(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_real_tmp * hamiltonian[ham_imag(k, j)];
        sigma_out[sigma_real(i, j)] += ham_imag_tmp * sigma_in[sigma_real(k, j)];
        sigma_out[sigma_real(i, j)] -= sigma_imag_tmp * hamiltonian[ham_real(k, j)];
      }
    }
  }
}

__global__ 
void final_gpu_kernel (
    const real_2_t *__restrict__ sigma_in,
          real_2_t *__restrict__ sigma_out, 
    const real_2_t *__restrict__ hamiltonian,
    const int num)
{
  #define id_2d_to_1d(i,j) ((i) * DIM + (j))
  #define sigma_id(i,j,m) ((m) * DIM * DIM + ((i) * DIM + (j)))
  #define MIN(X,Y) ((X) < (Y) ? (X) : (Y))
  // Local memory: shared between all work items in the same work group
  // 2-way shared memory bank conflicts will occur for real_t = double
  // real parts and imaginary parts are stored separately to avoid 4-way bank conflicts in case of real_2_t = double2
  // Input sigma matrix: real part (2 matrices are processed at once)
  // Input sigma matrix: imag part (2 matrices are processed at once)
  __shared__ real_t ham_local_real[DIM*DIM];
  __shared__ real_t ham_local_imag[DIM*DIM];
  __shared__ real_t sigma_local_real[2][NUM_SUB_GROUPS][DIM*DIM];
  __shared__ real_t sigma_local_imag[2][NUM_SUB_GROUPS][DIM*DIM];

  // Determine matrix index (i,j) this work item is responsible for
  int ij = threadIdx.x;
  int i = ij / DIM; // Matrix index 'i' to be processed by this work item in any of 'start -> stop' matrices
  int j = ij % DIM; // Matrix index 'j' to be processed by this work item in any of 'start -> stop' matrices

  // Determine working set : Each work item participates in processing CHUNK_SIZE matrices : 'start -> stop'
  int sub_group_id = threadIdx.y; // Local matrix ID within work group
  int start = blockIdx.x * NUM_SUB_GROUPS * CHUNK_SIZE + sub_group_id * CHUNK_SIZE; // Global matrix ID : start
  int stop = MIN(num, start + CHUNK_SIZE); // Global matrix ID : stop

  // Local variables
  real_2_t snew1_ij, snew2_ij;
  real_2_t s1, s2;

  // Load Hamiltonian into local memory: only the first sub-group participates
  if (ij < (DIM * DIM) && sub_group_id == 0)
  {
    const real_2_t h = hamiltonian[ij];
    ham_local_real[ij] = h.x;
    ham_local_imag[ij] = h.y;
  }

  // Process all CHUNK_SIZE matrices: two matrices are processed at once (therefore increment 2)
  for (int m = start; m < stop; m += 2)
  {
    __syncthreads();
    if (ij < (DIM * DIM)) 
    { // Load input sigma matrix into local memory: only threads with valid IDs participate
      s1 = sigma_in[sigma_id(i, j, m)]; // Real and imaginary part of matrix 'm', element (i,j)
      sigma_local_real[0][sub_group_id][ij] = s1.x;
      sigma_local_imag[0][sub_group_id][ij] = s1.y;

      s2 = sigma_in[sigma_id(i, j, m + 1)]; // Real and imaginary part of matrix 'm+1', element (i,j)
      sigma_local_real[1][sub_group_id][ij] = s2.x;
      sigma_local_imag[1][sub_group_id][ij] = s2.y;

      s1 = sigma_out[sigma_id(i, j, m)]; // Prefetch real and imaginary part of output sigma matrix 'm', element (i,j)
      snew1_ij.x = s1.x;
      snew2_ij.x = s1.y;

      s2 = sigma_out[sigma_id(i, j, m + 1)]; // Prefetch real and imaginary part of output sigma matrix 'm+1', element (i,j)
      snew1_ij.y = s2.x;
      snew2_ij.y = s2.y;
    }
    __syncthreads();

    if (ij < (DIM * DIM))
    {
      // Compute commutator: [H,sigma] = H * sigma - sigma * H <=> [H,sigma]_ij = \sum_k ( H_ik * sigma_kj - sigma_ik * H_kj )
      for (int k = 0; k < DIM; ++k)
      {
        const int ik = id_2d_to_1d(i, k);
        const int kj = id_2d_to_1d(k, j);

        // Reassemble real_2_t elements from local memory: 'vector processing' gives better performance here
        s1 = {sigma_local_real[0][sub_group_id][kj], sigma_local_real[1][sub_group_id][kj]};
        s2 = {sigma_local_imag[0][sub_group_id][kj], sigma_local_imag[1][sub_group_id][kj]};
        snew1_ij += ham_local_real[ik] * s2;
        snew1_ij += ham_local_imag[ik] * s1;
        snew2_ij -= ham_local_real[ik] * s1;
        snew2_ij += ham_local_imag[ik] * s2;

        // Reassemble real_2_t elements from local memory: 'vector processing' gives better performance here
        s1 = {sigma_local_real[0][sub_group_id][ik], sigma_local_real[1][sub_group_id][ik]};
        s2 = {sigma_local_imag[0][sub_group_id][ik], sigma_local_imag[1][sub_group_id][ik]};
        snew1_ij -= ham_local_real[kj] * s2;
        snew1_ij += ham_local_imag[kj] * s1;
        snew2_ij += ham_local_real[kj] * s1;
        snew2_ij -= ham_local_imag[kj] * s2;
      }

      // Write output sigma matrices 'm' and 'm+1', element (i,j)
      sigma_out[sigma_id(i, j, m)] = {snew1_ij.x, snew2_ij.x};
      sigma_out[sigma_id(i, j, m + 1)] = {snew1_ij.y, snew2_ij.y};
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: main.cu
// RELATIVE PATH: hexciton-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "utils.hpp"
#include "kernels.cu"

long benchmark(
    complex_t *sigma_in,
    complex_t *sigma_out,
    complex_t *hamiltonian,
    size_t size_sigma,
    size_t size_hamiltonian,
    complex_t *sigma_reference,
    complex_t *sigma_reference_transformed ,
    const int dim, 
    const int num, // global_work_size
    const int kernel_id, 
    size_t vec_length, 
    decltype(&transform_matrices_aos_to_aosoa) transformation_sigma,
    bool scale_hamiltonian,
    decltype(&transform_matrix_aos_to_soa) transformation_hamiltonian)
{
  initialise_hamiltonian(hamiltonian, dim);

  if (scale_hamiltonian) 
    transform_matrix_scale_aos(hamiltonian, dim); // pre-scale hamiltonian

  if (transformation_hamiltonian)
    transformation_hamiltonian(hamiltonian, dim);  

  initialise_sigma(sigma_in, sigma_out, dim, num);

  std::memcpy(sigma_reference_transformed, sigma_reference, size_sigma * sizeof(complex_t));

  // transform memory layout if a transformation is specified
  if (transformation_sigma) {
    // transform reference for comparison
    transformation_sigma(sigma_reference_transformed, dim, num, vec_length);

    // transform sigma
    transformation_sigma(sigma_in, dim, num, vec_length);
  }

  // extract the real and imag data 
  real_2_t* ham = allocate_aligned<real_2_t>(size_hamiltonian);
  real_2_t* sin = allocate_aligned<real_2_t>(size_sigma);
  real_2_t* sout = allocate_aligned<real_2_t>(size_sigma);
  
  for (size_t i = 0; i < size_hamiltonian; i++) {
    ham[i].x = hamiltonian[i].real(); 
    ham[i].y = hamiltonian[i].imag(); 
  }

  for (size_t i = 0; i < size_sigma; i++) {
    sin[i].x = sigma_in[i].real(); 
    sin[i].y = sigma_in[i].imag(); 
  }

  for (size_t i = 0; i < size_sigma; i++) {
    sout[i].x = sigma_out[i].real(); 
    sout[i].y = sigma_out[i].imag(); 
  }

  // allocate device memory
  real_2_t *d_hamiltonian;
  real_2_t *d_sigma_in;
  real_2_t *d_sigma_out;

  cudaMalloc((void**)&d_hamiltonian, sizeof(real_2_t) * size_hamiltonian);
  cudaMemcpy(d_hamiltonian, ham, sizeof(real_2_t) * size_hamiltonian,
             cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_sigma_in, sizeof(real_2_t) * size_sigma);
  cudaMemcpy(d_sigma_in, sin, sizeof(real_2_t) * size_sigma,
             cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_sigma_out, sizeof(real_2_t) * size_sigma);

  long total_time = 0;

  // benchmark loop
  for (size_t i = 0; i < NUM_ITERATIONS; ++i) {

    // clear output 
    cudaMemcpy(d_sigma_out, sout, sizeof(real_2_t) * size_sigma,
               cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    auto start = std::chrono::steady_clock::now();

    // empty kernel
    switch(kernel_id) {
      case 0:  {
        dim3 k0_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k0_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_empty<<<k0_gws, k0_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // initial kernel
      case 1: {
        dim3 k1_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k1_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_init<<<k1_gws, k1_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // refactored initial kernel
      case 2: {
        dim3 k2_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k2_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_refactor<<<k2_gws, k2_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // refactored initial kernel with direct store
      case 3: {
        dim3 k3_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k3_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_refactor_direct_store<<<k3_gws, k3_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 1D range
      case 4: {
        dim3 k4_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k4_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive<<<k4_gws, k4_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 1D range and compile time constants
      case 5: {
        dim3 k5_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k5_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive_constants<<<k5_gws, k5_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 1D range, compile time constants, and permuted loops with temporaries
      case 6: {
        dim3 k6_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k6_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive_constants_perm<<<k6_gws, k6_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with 1D range and direct store
      case 7: {
        dim3 k7_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k7_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive_direct<<<k7_gws, k7_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 1D range, compile time constants, and direct store
      case 8: {
        dim3 k8_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k8_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive_constants_direct<<<k8_gws, k8_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with 1D range, compile time constants, direct store, and permuted loops with temporaries
      case 9: {
        dim3 k9_gws (num / (VEC_LENGTH_AUTO * PACKAGES_PER_WG));
        dim3 k9_lws (VEC_LENGTH_AUTO * PACKAGES_PER_WG);
        comm_aosoa_naive_constants_direct_perm<<<k9_gws, k9_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with 2D-range
      case 10: {
        dim3 k10_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k10_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa<<<k10_gws, k10_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 2D-range and compile-time constants
      case 11: {
        dim3 k11_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k11_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa_constants<<<k11_gws, k11_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with 2D-range, compile-time constants, and permuted loops with temporaries
      case 12: {
        dim3 k12_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k12_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa_constants_perm<<<k12_gws, k12_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with 2D range and direct store
      case 13: {
        dim3 k13_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k13_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa_direct<<<k13_gws, k13_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // vectorised kernel with 2D range, compile-time constants, and direct store
      case 14: {
        dim3 k14_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k14_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa_constants_direct<<<k14_gws, k14_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // vectorised kernel with compile-time constants, direct store, and permuted loops with temporaries
      case 15: {
        dim3 k15_gws (1, num / VEC_LENGTH_AUTO / PACKAGES_PER_WG);
        dim3 k15_lws (VEC_LENGTH_AUTO, PACKAGES_PER_WG);
        comm_aosoa_constants_direct_perm<<<k15_gws, k15_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // manually vectorised kernel
      case 16: {
        dim3 k16_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k16_lws (VEC_LENGTH);
        comm_manual_aosoa<<<k16_gws, k16_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // manually vectorised kernel with compile-time constants
      case 17: {
        dim3 k17_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k17_lws (VEC_LENGTH);
        comm_manual_aosoa_constants<<<k17_gws, k17_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // manually vectorised kernel with compile-time constants and permuted loops with temporaries
      case 18: {
        dim3 k18_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k18_lws (VEC_LENGTH);
        comm_manual_aosoa_constants_perm<<<k18_gws, k18_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // manually vectorised kernel with compile-time constants and prefetch
      case 19: {
        dim3 k19_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k19_lws (VEC_LENGTH);
        comm_manual_aosoa_constants_perm_prefetch<<<k19_gws, k19_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // manually vectorised kernel with direct store
      case 20: {
        dim3 k20_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k20_lws (VEC_LENGTH);
        comm_manual_aosoa_direct<<<k20_gws, k20_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, dim);
        break;
      }

      // manually vectorised kernel with compile time constants and direct store
      case 21: {
        dim3 k21_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k21_lws (VEC_LENGTH);
        comm_manual_aosoa_constants_direct<<<k21_gws, k21_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // manually vectorised kernel with compile time constants, direct store, and prefetch
      case 22: {
        dim3 k22_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k22_lws (VEC_LENGTH);
        comm_manual_aosoa_constants_direct_prefetch<<<k22_gws, k22_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

       // manually vectorised kernel with compile time constants, direct store, and permuted loops with temporaries
      case 23: {
        dim3 k23_gws (num / (VEC_LENGTH * VEC_LENGTH));
        dim3 k23_lws (VEC_LENGTH);
        comm_manual_aosoa_constants_direct_perm<<<k23_gws, k23_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian);
        break;
      }

      // final GPGPU kernel optimised for an Nvidia GPU
      case 24: {
        size_t block_dim_x = (dim * dim + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE;
        size_t block_dim_y = NUM_SUB_GROUPS;
        dim3 k24_gws (num / (block_dim_y * CHUNK_SIZE), 1);
        dim3 k24_lws (block_dim_x, block_dim_y);
        final_gpu_kernel<<<k24_gws, k24_lws>>>(d_sigma_in, d_sigma_out, d_hamiltonian, num);
        break;
      }
      default: std::cerr << "ERROR: **** benchmark kernel unavailable **** \n";
    }

    cudaDeviceSynchronize();
    auto end = std::chrono::steady_clock::now();
    auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    total_time += time;
  }

  std::cout << "Total execution time of kernel "
            << look_up(kernel_id)  << " : " << total_time * 1e-9 << " (s)" << std::endl;

  real_t deviation = 0;

  if (kernel_id > 0)  {

    cudaMemcpy(sout, d_sigma_out, sizeof(real_2_t) * size_sigma, cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < size_sigma; i++) {
      sigma_out[i] = {sout[i].x, sout[i].y};
    }

    // measure the differences between the CPU and GPU results 
    deviation = compare_matrices(sigma_out, sigma_reference_transformed, dim, num);

    std::cout << "Deviation of kernel " << look_up(kernel_id) << ": " << deviation;

  } else {
    // the deviation of an empty kernel does not make sense
    std::cout << "Deviation of kernel " << look_up(kernel_id) << "N/A";
  }

  std::cout << std::endl << std::endl;

  cudaFree(d_hamiltonian);
  cudaFree(d_sigma_in);
  cudaFree(d_sigma_out);
  free(sin);
  free(sout);
  free(ham);

  return total_time;
}

int main(int argc, char* argv[])
{
  // debugging
  print_compile_config(std::cout);

  // constants
  const size_t dim = DIM;
  const size_t num = NUM;

  // allocate host memory
  size_t size_hamiltonian = dim * dim;
  size_t size_sigma = size_hamiltonian * num;
  size_t size_sigma_byte = sizeof(complex_t) * size_sigma;

  complex_t* hamiltonian = allocate_aligned<complex_t>(size_hamiltonian);
  complex_t* sigma_in = allocate_aligned<complex_t>(size_sigma);
  complex_t* sigma_out = allocate_aligned<complex_t>(size_sigma);
  complex_t* sigma_reference = allocate_aligned<complex_t>(size_sigma);
  complex_t* sigma_reference_transformed = allocate_aligned<complex_t>(size_sigma);

  // perform reference computation for correctness analysis
  initialise_hamiltonian(hamiltonian, dim);
  initialise_sigma(sigma_in, sigma_out, dim, num);
  commutator_reference(sigma_in, sigma_out, hamiltonian, dim, num);

  // copy reference results
  std::memcpy(sigma_reference, sigma_out, size_sigma_byte);

  // total kernel time for all benchmarks 
  long ktime = 0;

  // The macro "BENCHMARK(...)" is defined in utils.hpp
  ktime += BENCHMARK(0, VEC_LENGTH, NO_TRANSFORM, NO_SCALE_HAMILT, NO_TRANSFORM);

  ktime += BENCHMARK(1, VEC_LENGTH, NO_TRANSFORM, NO_SCALE_HAMILT, NO_TRANSFORM);

  ktime += BENCHMARK(2, VEC_LENGTH, NO_TRANSFORM, NO_SCALE_HAMILT, NO_TRANSFORM);

  ktime += BENCHMARK(3, VEC_LENGTH, NO_TRANSFORM, SCALE_HAMILT, NO_TRANSFORM);

  ktime += BENCHMARK(4, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(5, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(6, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(7, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(8, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(9, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(10, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(11, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(12, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(13, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(14, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(15, VEC_LENGTH_AUTO, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(16, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(17, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(18, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(19, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(20, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(21, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(22, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(23, VEC_LENGTH, &transform_matrices_aos_to_aosoa, SCALE_HAMILT, &transform_matrix_aos_to_soa);

  ktime += BENCHMARK(24, 2, NO_TRANSFORM, SCALE_HAMILT, NO_TRANSFORM);

  printf("Total kernel time for all benchmarks %lf (s)\n", ktime * 1e-9);

  free(hamiltonian);
  free(sigma_in);
  free(sigma_out);
  free(sigma_reference);
  free(sigma_reference_transformed);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: reference.cu
// RELATIVE PATH: hexciton-cuda/reference.cu
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "utils.hpp"

// unoptimised/readable reference implementation for correctness validation
void commutator_reference(complex_t* sigma_in, complex_t* sigma_out, 
                          complex_t* hamiltonian, size_t dim, size_t num_sigma)
{
  const size_t size_sigma = dim * dim;

  // iterate over all sigma matrices
  #pragma omp parallel for
  for (size_t n = 0; n < num_sigma; ++n)
  {
    size_t sigma_id = n * size_sigma;
    // compute commutator term: i * dt / hbar * (hamiltonian * sigma - sigma * hamiltonian)
    #pragma novector
    for (size_t i = 0; i < dim; ++i)
    {
      #pragma novector
      for (size_t j = 0; j < dim; ++j)
      {
        complex_t tmp = 0.0; //(0.0, 0.0);
        #pragma novector
        for (size_t k = 0; k < dim; ++k)
        {
          tmp += hamiltonian[i * dim + k] * sigma_in[sigma_id + k * dim + j]
            - sigma_in[sigma_id + i * dim + k] * hamiltonian[k * dim + j];
        }
        sigma_out[sigma_id + i * dim + j] -= complex_t(0.0,1.0) * hdt * tmp;
      }
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: utils.cu
// RELATIVE PATH: hexciton-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#include "utils.hpp"

#include <cstring> // memcpy
#include <cmath>   // abs
#include <iostream>


void print_compile_config(std::ostream& out)
{
  out << "VEC_LENGTH_AUTO:      " << VEC_LENGTH_AUTO << std::endl;
  out << "VEC_LENGTH:           " << VEC_LENGTH << std::endl;
  out << "PACKAGES_PER_WG:      " << PACKAGES_PER_WG << std::endl;
  out << "NUM_SUB_GROUPS:       " << NUM_SUB_GROUPS << std::endl;
  out << "CHUNK_SIZE:           " << CHUNK_SIZE << std::endl;
  out << "WARP_SIZE:            " << WARP_SIZE << std::endl;
  out << "NAIVE_WG_LIMIT:       "
#ifdef NAIVE_WG_LIMIT
    << "defined"
#else
    << "undefined"
#endif
    << std::endl;

  out << "DIM:                  " << DIM << std::endl;
  out << "NUM:                  " << NUM << std::endl;
  out << "NUM_ITERATIONS:       " << NUM_ITERATIONS << std::endl;
  out << "NUM_WARMUP:           " << NUM_WARMUP << std::endl;

  out << "DEFAULT_ALIGNMENT:    " << DEFAULT_ALIGNMENT << std::endl;

  out << "VEC_LIB:              "
#if defined(VEC_INTEL)
    << "VEC_INTEL"
#elif defined(VEC_VC)
    << "VEC_VC"
#elif defined(VEC_VCL)
    << "VEC_VCL"
#else
    << "NO_VEC_LIB"
#endif
    << std::endl;

  out << "USE_VCL_ORIGINAL      "
#ifdef USE_VCL_ORIGINAL
    << "defined" 
#else
    << "undefined"
#endif
    << std::endl;

  out << "USE_INITZERO:         "
#if defined(USE_INITZERO)
    << "defined" 
#else
    << "undefined"
#endif
    << std::endl;
}

void initialise_sigma(complex_t* sigma_in, complex_t* sigma_out, size_t dim, size_t num)
{
  size_t size_sigma = dim * dim;
  #pragma omp parallel for
  for (size_t sigma_id = 0; sigma_id < num; ++sigma_id)
    for (size_t i = 0; i < size_sigma; ++i)
    {
      real_t x = static_cast<real_t>(sigma_id) / num;
      real_t y = static_cast<real_t>(i) / size_sigma;
      sigma_in[sigma_id * size_sigma + i] = complex_t(x - y, y - x);
      sigma_out[sigma_id * size_sigma + i] = complex_t(0.0, 0.0);
    }
}

void initialise_hamiltonian(complex_t* hamiltonian, size_t dim)
{
  size_t size = dim * dim;
  for (size_t i = 0; i < size; ++i)
  {
    hamiltonian[i] = 1.0 - static_cast<real_t>(i) / size;
  }
}

void transform_matrix_scale_aos(complex_t* matrix, size_t dim)
{
  for (size_t i = 0; i < dim * dim; ++i)
    matrix[i] *= hdt;
}

void transform_matrix_aos_to_soa(complex_t* matrix, size_t dim)
{
  size_t size = dim * dim;

  // create a temporary copy of matrix
  complex_t* matrix_tmp = new complex_t[size];
  std::memcpy(matrix_tmp, matrix, sizeof(complex_t) * size);

  // copy back with new layout
  real_t* matrix_r = reinterpret_cast<real_t*>(matrix);
  #pragma omp parallel for
  for (size_t i = 0; i < dim; ++i)
    for (size_t j = 0; j < dim; ++j)
    {
      // NOTE: matrix_r is real, matrix_tmp is complex (i.e. a tuple of 2 reals)
      matrix_r[i * dim + j] = matrix_tmp[i * dim + j].real();
      matrix_r[size + i * dim + j] = matrix_tmp[i * dim + j].imag();
    }

  delete [] matrix_tmp;
}

void transform_matrices_aos_to_aosoa(complex_t* matrices, size_t dim, size_t num, size_t vec_length)
{
  // indexing macros for the transformed data layout
  //#define package_id ((n / vec_length) * vec_length * 2 * dim * dim)
  auto package_id = [&](size_t m) { return (m / vec_length) * vec_length * 2 * dim * dim; };
  //#define sigma_id (n % vec_length)
  auto sigma_id = [&](size_t m) { return m % vec_length; };
  //#define sigma_real(i, j) (package_id + 2 * vec_length * (dim * (i) + (j)) + sigma_id)
  auto sigma_real = [&](size_t i, size_t j, size_t m) { return package_id(m) + 2 * vec_length * (dim * i + j) + sigma_id(m); };
  //#define sigma_imag(i, j) (package_id + 2 * vec_length * (dim * (i) + (j)) + vec_length + sigma_id)
  auto sigma_imag = [&](size_t i, size_t j, size_t m) { return package_id(m) + 2 * vec_length * (dim * i + j) + vec_length + sigma_id(m); };

  size_t size = num * dim * dim;

  // create a temporary copy of matrix
  complex_t* matrices_tmp = new complex_t[size];
  std::memcpy(matrices_tmp, matrices, sizeof(complex_t) * size);

  // copy back with new layout
  real_t* matrices_r = reinterpret_cast<real_t*>(matrices);
  #pragma omp parallel for
  for (size_t m = 0; m < num; ++m)
  {
    for (size_t i = 0; i < dim; ++i)
    {
      for (size_t j = 0; j < dim; ++j)
      {
        matrices_r[sigma_real(i, j, m)] = matrices_tmp[m * dim * dim + i * dim + j].real();
        matrices_r[sigma_imag(i, j, m)] = matrices_tmp[m * dim * dim + i * dim + j].imag();        
      }
    }
  }

  delete [] matrices_tmp;
}

void transform_matrices_aos_to_aosoa_gpu(complex_t* matrices, size_t dim, size_t num, size_t vec_length)
{
  // lambdas for indexing
  auto package_id = [&](size_t m) { return (m / vec_length) * vec_length * 2 * dim * dim; };
  auto sigma_id = [&](size_t m) { return m % vec_length; };
  auto sigma_real = [&](size_t i, size_t j, size_t m) { return package_id(m) + vec_length * (dim * i + j) + sigma_id(m); };
  auto sigma_imag = [&](size_t i, size_t j, size_t m) { return package_id(m) + dim * dim * vec_length + vec_length * (dim * i + j) + sigma_id(m); };

  size_t size = num * dim * dim;

  // create a temporary copy of matrix
  complex_t* matrices_tmp = new complex_t[size];
  std::memcpy(matrices_tmp, matrices, sizeof(complex_t) * size);

  // copy back with new layout
  real_t* matrices_r = reinterpret_cast<real_t*>(matrices);
  #pragma omp parallel for
  for (size_t m = 0; m < num; ++m)
  {
    for (size_t i = 0; i < dim; ++i)
    {
      for (size_t j = 0; j < dim; ++j)
      {
        matrices_r[sigma_real(i, j, m)] = matrices_tmp[m * dim * dim + i * dim + j].real();
        matrices_r[sigma_imag(i, j, m)] = matrices_tmp[m * dim * dim + i * dim + j].imag();        
      }
    }
  }

  delete [] matrices_tmp;
}

real_t compare_matrices(complex_t* a, complex_t* b, size_t dim, size_t num)
{
  real_t deviation = 0.0;
  size_t size = num * dim * dim;

  // add up absolute values of the element-wise differences
  for (size_t i = 0; i < size; ++i)
  {
    deviation += abs(a[i] - b[i]);
  }

  return deviation;
}

std::string look_up (const int kid) 
{
  switch (kid) {
    case 0: return "comm_empty";
    case 1: return "comm_init";
    case 2: return "comm_refactor";
    case 3: return "comm_refactor_direct_store";
    case 4: return "comm_aosoa_naive";
    case 5: return "comm_aosoa_naive_constants";
    case 6: return "comm_aosoa_naive_constants_perm";
    case 7: return "comm_aosoa_naive_direct";
    case 8: return "comm_aosoa_naive_constants_direct";
    case 9: return "comm_aosoa_naive_constants_direct_perm";
    case 10: return "comm_aosoa";
    case 11: return "comm_aosoa_constants";
    case 12: return "comm_aosoa_constants_perm";
    case 13: return "comm_aosoa_direct";
    case 14: return "comm_aosoa_constants_direct";
    case 15: return "comm_aosoa_constants_direct_perm";
    case 16: return "comm_manual_aosoa";
    case 17: return "comm_manual_aosoa_constants";
    case 18: return "comm_manual_aosoa_constants_perm";
    case 19: return "comm_manual_aosoa_constants_prefetch";
    case 20: return "comm_manual_aosoa_direct";
    case 21: return "comm_manual_aosoa_constants_direct";
    case 22: return "comm_manual_aosoa_constants_direct_prefetch";
    case 23: return "comm_manual_aosoa_constants_direct_perm";
    case 24: return "final_gpu_kernel";
    default: return "unknown";
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: utils.hpp
// RELATIVE PATH: hexciton-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

// Copyright (c) 2015 Matthias Noack (ma.noack.pr@gmail.com)
//
// Distributed under the Boost Software License, Version 1.0. (See accompanying
// file LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

#ifndef UTILS_HPP
#define UTILS_HPP

#include <complex>
#include <iostream>
#include <cstring> // memcpy
#include <cstdlib>
#include <chrono>
#include <cuda.h>

#define SINGLE_PRECISION

#ifdef SINGLE_PRECISION
using real_t = float;
using real_2_t = float2;
// == 1 / Pi
#define hbar  (1.0f / acosf(-1.f)) 
#define dt  1.0e-3f
#define hdt  (dt / hbar)


#else
using real_t = double;
using real_2_t = double2;
#define hbar  (1.0 / acos(-1.0))
#define dt  1.0e-3
#define hdt  (dt / hbar)

#endif

using complex_t = std::complex<real_t>;

#define VEC_LENGTH_AUTO 4

#ifndef VEC_LENGTH 
#define VEC_LENGTH VEC_LENGTH_AUTO  
#endif

#include "helper_math.h"

#ifdef SINGLE_PRECISION
#if  VEC_LENGTH == 2
  #define real_vec_t float2
  #define v(x) make_float2(x, x)
#elif VEC_LENGTH == 4
  #define real_vec_t float4
  #define v(x) make_float4(x, x, x, x)
#else  // float8 and float16 are undefined in CUDA/HIP
  #define real_vec_t float4
  #define v(x) make_float4(x, x, x, x)
#endif
#else
#if  VEC_LENGTH == 2
  #define real_vec_t double2
  #define v(x) make_double2(x, x)
#elif VEC_LENGTH == 4
  #define real_vec_t double4
  #define v(x) make_double4(x, x, x, x)
#else  // double8 and double16 are undefined in CUDA/HIP
  #define real_vec_t double4
  #define v(x) make_double4(x, x, x, x)
#endif
#endif

#ifndef PACKAGES_PER_WG 
#define PACKAGES_PER_WG 64
#endif

// alignment for memory allocations
#ifndef DEFAULT_ALIGNMENT
#define DEFAULT_ALIGNMENT 64
#endif

// number of kernel iterations (including warmup)
#ifndef NUM_ITERATIONS
#define NUM_ITERATIONS 1001
#endif

// number of warmup iterations not taken into statistics
#ifndef NUM_WARMUP
#define NUM_WARMUP 1
#endif  

// matrix dimension (based on actual application value)
#ifndef DIM
#define DIM 7
#endif

// number of matrices in the sigma vectors (based on actual application value)
#ifndef NUM
//#define NUM 512*1024
#define NUM 2048
#endif

#ifndef PACKAGES_PER_WG
#define PACKAGES_PER_WG 4
#endif
#ifndef NUM_SUB_GROUPS
#define NUM_SUB_GROUPS 2
#endif
#ifndef CHUNK_SIZE
#define CHUNK_SIZE 16
#endif
#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

#define STR_HELPER(x) #x
#define STR(x) STR_HELPER(x)

// kernel identifier, vector length, transform and scale
#define BENCHMARK(KID, VLEN, X1, SCALE, X2) \
  benchmark(sigma_in, sigma_out, hamiltonian, size_sigma, size_hamiltonian, \
            sigma_reference, sigma_reference_transformed,\
            dim, num, KID, VLEN, X1, SCALE, X2)
 

constexpr std::nullptr_t NO_TRANSFORM = nullptr;
constexpr bool NO_SCALE_HAMILT = false;
constexpr bool SCALE_HAMILT = true;

void print_compile_config(std::ostream& out);

// aligned_alloc from C++11 is not available for the Phi
  template<typename T>
T* allocate_aligned(size_t size, size_t alignment = DEFAULT_ALIGNMENT)
{
  T* ptr = nullptr;
  int err = 0;
  if ((err = posix_memalign((void**)&ptr, alignment, size * sizeof(T))))
    std::cerr << "Error: posix_memalign() returned: " << err << std::endl;
  return ptr;
}

// reference kernel signature
void commutator_reference(complex_t* sigma_in, complex_t* sigma_out, complex_t* hamiltonian, size_t dim, size_t num_sigma);

// intitialise sigma matrices
void initialise_sigma(complex_t* sigma_in, complex_t* sigma_out, size_t dim, size_t num);

// initialise hamiltonian
void initialise_hamiltonian(complex_t* hamiltonian, size_t dim);

// scale matrix by factor
void transform_matrix_scale_aos(complex_t* matrix, size_t dim);

// transform matrix format of a complex matrix from array of structs (AoS)
// RIRIRI... to struct of array (SoA) RRR...III...
// AoS: 
//     struct complex_t { real x, y; };
//     complex_t matrix[size];
// SoA: 
//     struct { real x[size], y[size]; } matrix;
void transform_matrix_aos_to_soa(complex_t* matrix, size_t dim);

// transform a vector of complex AoS matrices into an interleaved hybrid SoA
// format (AoSoA) with an inner size of the SIMD-width specified by VEC_LENGTH
// RIRIRI...RIRIRI... => RRR...III...RRR...III..
// AoS:
//     struct complex_t { real x, y; }; 
//     complex_t matrices[size * num];
// AoSoA: 
//     struct complex_t { real x[VEC_LENGTH], y[VEC_LENGTH]; }; 
//     complex_t matrix[size * num / VEC_LENGTH];
void transform_matrices_aos_to_aosoa(complex_t* matrices, size_t dim, size_t num, size_t vec_length = VEC_LENGTH);

// similar to transform_matrices_aos_to_aosoa, but packs real and imaginary
// parts of complex numbers differently:
// stores packages of interleaved matrices, with all real parts of the package
// preceding all the imaginare parts
void transform_matrices_aos_to_aosoa_gpu(complex_t* matrices, size_t dim, size_t num, size_t vec_length = VEC_LENGTH);

// returns the sum of the absolute values of the element-wise differences as
// measure of deviation
real_t compare_matrices(complex_t* a, complex_t* b, size_t dim, size_t num);

// look up the name corresponding to the kernel id
std::string look_up(const int kid);


#endif // UTILS_HPP



