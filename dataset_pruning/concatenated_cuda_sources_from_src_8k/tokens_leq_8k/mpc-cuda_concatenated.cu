================================================================================
PROGRAM: mpc-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: fpc.c
// RELATIVE PATH: mpc-cuda/fpc.c
////////////////////////////////////////////////////////////////////////////////

/* 

Copyright  2006 Cornell Research Foundation, Inc.  All rights reserved.
Author: Professor Martin Burtscher

Software License Terms and Conditions

1. SOFTWARE shall mean the FPC code, or portions thereof, available via the web page http://www.csl.cornell.edu/~burtscher/research/FPC/ and described in Cornell Research Foundation, Inc. (CRF) file D-3944.  SOFTWARE includes, but is not limited to, source code, object code and executable code.

2. CRF is a wholly owned subsidiary of Cornell University, is a fiduciary of Cornell University in intellectual property matters and holds all intellectual property rights in SOFTWARE.

3. LICENSEE means the party to this Agreement and the user of SOFTWARE.  By using SOFTWARE, LICENSEE enters into this Agreement with CRF.

4. SOFTWARE is made available under this Agreement to allow certain non-commercial research and teaching use.  CRF reserves all commercial rights to SOFTWARE and these rights may be licensed by CRF to third parties.

5. LICENSEE is hereby granted permission to: a) use SOFTWARE for non-commercial research or teaching purposes, and b) download, compile, execute, copy, and modify SOFTWARE for non-commercial research or teaching purposes provided that this notice accompanies all copies of SOFTWARE.  Copies of modified SOFTWARE may be distributed only for non-commercial research or teaching purposes (i) if this notice accompanies those copies, (ii) if said copies carry prominent notices stating that SOFTWARE has been changed, and (iii) the date of any changes are clearly identified in SOFTWARE.

6. CRF may terminate this Agreement at any time if LICENSEE breaches a material provision of this Agreement.  CRF may also terminate this Agreement if the SOFTWARE becomes subject to any claim of infringement of patent, copyright or trade secret, or if in CRFs opinion such a claim is likely to occur.

7. LICENSEE agrees that the export of SOFTWARE from the United States may require approval from the U.S. government and failure to obtain such approval will result in the immediate termination of this license and may result in criminal liability under U.S. laws.

8. The work leading to the development of SOFTWARE was supported in part by various grants from an agency of the U.S. Government, and CRF is obligated to comply with U.S. OMB Circular A-124 and 37 CFR Part 401.  This license is subject to the applicable terms of U.S. Government regulations concerning Government funded inventions.

9. CRF provides SOFTWARE on an as is basis.  CRF does not warrant, guarantee, or make any representations regarding the use or results of SOFTWARE with respect to its correctness, accuracy, reliability or performance.  The entire risk of the use and performance of SOFTWARE is assumed by LICENSEE.  ALL WARRANTIES INCLUDING, WITHOUT LIMITATION, ANY WARRANTY OF FITNESS FOR A PARTICULAR PURPOSE OR MERCHANTABILITY AND ANY WARRANTY OF NONINFRINGEMENT OF PATENTS, COPYRIGHTS, OR ANY OTHER INTELLECTUAL PROPERTY RIGHT ARE HEREBY EXCLUDED.

10. LICENSEE understands and agrees that neither CRF nor Cornell University is under any obligation to provide maintenance, support or update services, notices of latent defects, correction of defects, or future versions for SOFTWARE.

11. Even if advised of the possibility of damages, under no circumstances shall CRF or Cornell University individually or jointly be liable to LICENSEE or any third party for damages of any character, including, without limitation, direct, indirect, incidental, consequential or special damages, loss of profits, loss of use, loss of goodwill, computer failure or malfunction.  LICENSEE agrees to indemnify and hold harmless CRF and Cornell University for any and all liability CRF or Cornell University may incur as a result of use of SOFTWARE by LICENSEE.

*/


#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

#define SIZE 32768

static const long long mask[8] =
{0x0000000000000000LL,
 0x00000000000000ffLL,
 0x000000000000ffffLL,
 0x0000000000ffffffLL,
 0x000000ffffffffffLL,
 0x0000ffffffffffffLL,
 0x00ffffffffffffffLL,
 0xffffffffffffffffLL};

static void Compress(long predsizem1)
{
  register long i, out, intot, hash, dhash, code, bcode, ioc;
  register long long val, lastval, stride, pred1, pred2, xor1, xor2;
  register long long *fcm, *dfcm;
  unsigned long long inbuf[SIZE + 1];
  unsigned char outbuf[6 + (SIZE / 2) + (SIZE * 8) + 2];

  assert(0 == ((long)outbuf & 0x7));

  outbuf[0] = predsizem1;
  ioc = fwrite(outbuf, 1, 1, stdout);
  assert(1 == ioc);
  predsizem1 = (1L << predsizem1) - 1;

  hash = 0;
  dhash = 0;
  lastval = 0;
  pred1 = 0;
  pred2 = 0;
  fcm = (long long *)calloc(predsizem1 + 1, 8);
  assert(NULL != fcm);
  dfcm = (long long *)calloc(predsizem1 + 1, 8);
  assert(NULL != dfcm);

  intot = fread(inbuf, 8, SIZE, stdin);
  while (0 < intot) {
    val = inbuf[0];
    out = 6 + ((intot + 1) >> 1);
    *((long long *)&outbuf[(out >> 3) << 3]) = 0;
    for (i = 0; i < intot; i += 2) {
      xor1 = val ^ pred1;
      fcm[hash] = val;
      hash = ((hash << 6) ^ ((unsigned long long)val >> 48)) & predsizem1;
      pred1 = fcm[hash];

      stride = val - lastval;
      xor2 = val ^ (lastval + pred2);
      lastval = val;
      val = inbuf[i + 1];
      dfcm[dhash] = stride;
      dhash = ((dhash << 2) ^ ((unsigned long long)stride >> 40)) & predsizem1;
      pred2 = dfcm[dhash];

      code = 0;
      if ((unsigned long long)xor1 > (unsigned long long)xor2) {
        code = 0x80;
        xor1 = xor2;
      }
      bcode = 7;                // 8 bytes
      if (0 == (xor1 >> 56))
        bcode = 6;              // 7 bytes
      if (0 == (xor1 >> 48))
        bcode = 5;              // 6 bytes
      if (0 == (xor1 >> 40))
        bcode = 4;              // 5 bytes
      if (0 == (xor1 >> 24))
        bcode = 3;              // 3 bytes
      if (0 == (xor1 >> 16))
        bcode = 2;              // 2 bytes
      if (0 == (xor1 >> 8))
        bcode = 1;              // 1 byte
      if (0 == xor1)
        bcode = 0;              // 0 bytes

      *((long long *)&outbuf[(out >> 3) << 3]) |= xor1 << ((out & 0x7) << 3);
      if (0 == (out & 0x7))
        xor1 = 0;
      *((long long *)&outbuf[((out >> 3) << 3) + 8]) = (unsigned long long)xor1 >> (64 - ((out & 0x7) << 3));

      out += bcode + (bcode >> 2);
      code |= bcode << 4;

      xor1 = val ^ pred1;
      fcm[hash] = val;
      hash = ((hash << 6) ^ ((unsigned long long)val >> 48)) & predsizem1;
      pred1 = fcm[hash];

      stride = val - lastval;
      xor2 = val ^ (lastval + pred2);
      lastval = val;
      val = inbuf[i + 2];
      dfcm[dhash] = stride;
      dhash = ((dhash << 2) ^ ((unsigned long long)stride >> 40)) & predsizem1;
      pred2 = dfcm[dhash];

      bcode = code | 0x8;
      if ((unsigned long long)xor1 > (unsigned long long)xor2) {
        code = bcode;
        xor1 = xor2;
      }
      bcode = 7;                // 8 bytes
      if (0 == (xor1 >> 56))
        bcode = 6;              // 7 bytes
      if (0 == (xor1 >> 48))
        bcode = 5;              // 6 bytes
      if (0 == (xor1 >> 40))
        bcode = 4;              // 5 bytes
      if (0 == (xor1 >> 24))
        bcode = 3;              // 3 bytes
      if (0 == (xor1 >> 16))
        bcode = 2;              // 2 bytes
      if (0 == (xor1 >> 8))
        bcode = 1;              // 1 byte
      if (0 == xor1)
        bcode = 0;              // 0 bytes

      *((long long *)&outbuf[(out >> 3) << 3]) |= xor1 << ((out & 0x7) << 3);
      if (0 == (out & 0x7))
        xor1 = 0;
      *((long long *)&outbuf[((out >> 3) << 3) + 8]) = (unsigned long long)xor1 >> (64 - ((out & 0x7) << 3));

      out += bcode + (bcode >> 2);
      outbuf[6 + (i >> 1)] = code | bcode;
    }
    if (0 != (intot & 1)) {
      out -= bcode + (bcode >> 2);
    }
    outbuf[0] = intot;
    outbuf[1] = intot >> 8;
    outbuf[2] = intot >> 16;
    outbuf[3] = out;
    outbuf[4] = out >> 8;
    outbuf[5] = out >> 16;
    ioc = fwrite(outbuf, 1, out, stdout);
    assert(ioc == out);
    intot = fread(inbuf, 8, SIZE, stdin);
  }
}

static void Decompress()
{
  register long i, in, intot, hash, dhash, code, bcode, predsizem1, end, tmp, ioc;
  register long long val, lastval, stride, pred1, pred2, next;
  register long long *fcm, *dfcm;
  long long outbuf[SIZE];
  unsigned char inbuf[(SIZE / 2) + (SIZE * 8) + 6 + 2];

  assert(0 == ((long)inbuf & 0x7));

  ioc = fread(inbuf, 1, 7, stdin);
  if (1 != ioc) {
    assert(7 == ioc);
    predsizem1 = inbuf[0];
    predsizem1 = (1L << predsizem1) - 1;

    hash = 0;
    dhash = 0;
    lastval = 0;
    pred1 = 0;
    pred2 = 0;
    fcm = (long long *)calloc(predsizem1 + 1, 8);
    assert(NULL != fcm);
    dfcm = (long long *)calloc(predsizem1 + 1, 8);
    assert(NULL != dfcm);

    intot = inbuf[3];
    intot = (intot << 8) | inbuf[2];
    intot = (intot << 8) | inbuf[1];
    in = inbuf[6];
    in = (in << 8) | inbuf[5];
    in = (in << 8) | inbuf[4];
    assert(SIZE >= intot);
    do {
      end = fread(inbuf, 1, in, stdin);
      assert((end + 6) >= in);
      in = (intot + 1) >> 1;
      for (i = 0; i < intot; i += 2) {
        code = inbuf[i >> 1];

        val = *((long long *)&inbuf[(in >> 3) << 3]);
        next = *((long long *)&inbuf[((in >> 3) << 3) + 8]);
        tmp = (in & 0x7) << 3;
        val = (unsigned long long)val >> tmp;
        next <<= 64 - tmp;
        if (0 == tmp)
          next = 0;
        val |= next;

        bcode = (code >> 4) & 0x7;
        val &= mask[bcode];
        in += bcode + (bcode >> 2);

        if (0 != (code & 0x80))
          pred1 = pred2;
        val ^= pred1;

        fcm[hash] = val;
        hash = ((hash << 6) ^ ((unsigned long long)val >> 48)) & predsizem1;
        pred1 = fcm[hash];

        stride = val - lastval;
        dfcm[dhash] = stride;
        dhash = ((dhash << 2) ^ ((unsigned long long)stride >> 40)) & predsizem1;
        pred2 = val + dfcm[dhash];
        lastval = val;

        outbuf[i] = val;

        val = *((long long *)&inbuf[(in >> 3) << 3]);
        next = *((long long *)&inbuf[((in >> 3) << 3) + 8]);
        tmp = (in & 0x7) << 3;
        val = (unsigned long long)val >> tmp;
        next <<= 64 - tmp;
        if (0 == tmp)
          next = 0;
        val |= next;

        bcode = code & 0x7;
        val &= mask[bcode];
        in += bcode + (bcode >> 2);

        if (0 != (code & 0x8))
          pred1 = pred2;
        val ^= pred1;

        fcm[hash] = val;
        hash = ((hash << 6) ^ ((unsigned long long)val >> 48)) & predsizem1;
        pred1 = fcm[hash];

        stride = val - lastval;
        dfcm[dhash] = stride;
        dhash = ((dhash << 2) ^ ((unsigned long long)stride >> 40)) & predsizem1;
        pred2 = val + dfcm[dhash];
        lastval = val;

        outbuf[i + 1] = val;
      }
      ioc = fwrite(outbuf, 8, intot, stdout);
      assert(ioc == intot);
      intot = 0;
      if ((end - 6) >= in) {
        intot = inbuf[in + 2];
        intot = (intot << 8) | inbuf[in + 1];
        intot = (intot << 8) | inbuf[in];
        end = inbuf[in + 5];
        end = (end << 8) | inbuf[in + 4];
        end = (end << 8) | inbuf[in + 3];
        in = end;
      }
      assert(SIZE >= intot);
    } while (0 < intot);
  }
}

int main(int argc, char *argv[])
{
  long val, ioc;

  assert(4 <= sizeof(long));
  assert(8 == sizeof(long long));
  assert(0 < SIZE);
  assert(0 == (SIZE & 0xf));
  val = 1;
  assert(1 == *((char *)&val));

  if (argc > 1) {
    val = -1;
    val = atol(argv[1]);
    assert(0 <= val);
    Compress(val);
    ioc = fread(&val, 1, 1, stdin);
    assert(0 == ioc);
  } else {
    Decompress();
  }

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: main.cu
// RELATIVE PATH: mpc-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
MPC code [double] (LnVs BIT LVs ZE): A GPU-based compressor for arrays of 
double-precision floating-point values.  See the following publication for
more information: http://cs.txstate.edu/~mb92/papers/cluster15.pdf.

Copyright (c) 2015-2020, Texas State University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

   * Redistributions of source code must retain the above copyright
     notice, this list of conditions and the following disclaimer.
   * Redistributions in binary form must reproduce the above copyright
     notice, this list of conditions and the following disclaimer in the
     documentation and/or other materials provided with the distribution.
   * Neither the name of Texas State University nor the names of its
     contributors may be used to endorse or promote products derived from
     this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL TEXAS STATE UNIVERSITY BE LIABLE FOR ANY
DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

Authors: Annie Yang and Martin Burtscher

URL: The latest version of this code is available at
https://userweb.cs.txstate.edu/~burtscher/research/MPC/.

Publication: This work is described in detail in the following paper.
Annie Yang, Hari Mukka, Farbod Hesaaraki, and Martin Burtscher. MPC: A
Massively Parallel Compression Algorithm for Scientific Data. Proceedings
of the IEEE International Conference on Cluster Computing, pp. 381-389.
September 2015.
*/

#include <cstdio>
#include <cassert>
#include <string>
#include <sys/time.h>
#include "utils.h"

#define TPB 1024  /* do not change */

#if (CUDART_VERSION >= 9000)
#define __shfl_up(v, d) __shfl_up_sync(0xffffffff, v, d)
#endif

static inline __device__
void prefixsum(int &val, int sbuf[TPB])
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int d = 1; d < 32; d *= 2) {
    int tmp = __shfl_up(val, d);
    if (lane >= d) val += tmp;
  }
  if (lane == 31) sbuf[warp] = val;

  __syncthreads();
  if (warp == 0) {
    int v = sbuf[lane];
    for (int d = 1; d < 32; d *= 2) {
      int tmp = __shfl_up(v, d);
      if (lane >= d) v += tmp;
    }
    sbuf[lane] = v;
  }

  __syncthreads();
  if (warp > 0) {
    val += sbuf[warp - 1];
  }
}

static inline __device__
void prefixsumlong(long &val, long sbuf[TPB])
{
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;

  for (int d = 1; d < 32; d *= 2) {
    unsigned int tmpl = __shfl_up((int)val, d);
    long tmph = __shfl_up((int)(val >> 32), d);
    if (lane >= d) val += (tmph << 32) + tmpl;
  }
  if (lane == 31) sbuf[warp] = val;

  __syncthreads();
  if (warp == 0) {
    long v = sbuf[lane];
    for (int d = 1; d < 32; d *= 2) {
      unsigned int tmpl = __shfl_up((int)v, d);
      long tmph = __shfl_up((int)(v >> 32), d);
      if (lane >= d) v += (tmph << 32) + tmpl;
    }
    sbuf[lane] = v;
  }

  __syncthreads();
  if (warp > 0) {
    val += sbuf[warp - 1];
  }
}

static inline __device__
void prefixsumdimlong(long &val, long sbuf[TPB], const unsigned char dim)
{
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int tix = (warp * dim) + (tid % dim);

  for (int d = dim; d < 32; d *= 2) {
    unsigned int tmpl = __shfl_up((int)val, d);
    long tmph = __shfl_up((int)(val >> 32), d);
    if (lane >= d) val += (tmph << 32) + tmpl;
  }
  if ((lane + dim) > 31) sbuf[tix] = val;

  __syncthreads();
  if (warp < dim) {
    const int idx = (lane * dim) + warp;
    long v = sbuf[idx];
    for (int d = 1; d < 32; d *= 2) {
      unsigned int tmpl = __shfl_up((int)v, d);
      long tmph = __shfl_up((int)(v >> 32), d);
      if (lane >= d) v += (tmph << 32) + tmpl;
    }
    sbuf[idx] = v;
  }

  __syncthreads();
  if (warp > 0) {
    val += sbuf[tix - dim];
  }
}

/*****************************************************************************
This is the GPU compression kernel, which requires 1024 threads per block and
should be launched with as many blocks as the GPU can run simultaneously.

Inputs
------
n: the number of double values to be compressed
original: the input array holding the n doubles (has to be cast to a long array)
goffset: a temporary array with m elements where m = number of thread blocks
dim: the dimensionality of the input data (dim must be between 1 and 32)

Output
------
compressed: the output array that holds the compressed data in integer format

The output array needs to provide space for up to 2 + n + (n + 31) / 32 elements.
The upper half of the first element specifies how many elements are actually
used.  It should be replaced by the value n before the data is further processed.
*****************************************************************************/

static __global__ __launch_bounds__(1024, 2)
void MPCcompress(
  const int n, 
  long* __restrict__ const original,
  long* __restrict__ const compressed,
  volatile int* __restrict__ const goffset,
  unsigned char dim)
{
  const int tid = threadIdx.x;
  const int tidm1 = tid - 1;
  const int tidmdim = tid - dim;
  const int lanex = tid & 63;
  const int warpx = tid & 0x3c0;
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int bid1 = ((bid + 1) == gdim) ? 0 : (bid + 1);
  const int init = 1 + (n + 63) / 64;
  const int chunksm1 = ((n + (TPB - 1)) / TPB) - 1;

  __shared__ int start, top;
  __shared__ long sbuf1[TPB], sbuf2[TPB];

  for (int chunk = bid; chunk <= chunksm1; chunk += gdim) {
    const int idx = tid + chunk * TPB;

    long v1 = 0;
    if (idx < n) {
      v1 = original[idx];
      sbuf1[tid] = v1;
    }

    __syncthreads();
    if (tid >= dim) {
      if (idx < n) {
        v1 -= sbuf1[tidmdim];
      }
    }
    sbuf2[tid] = v1;

    __syncthreads();
    long v2 = 0;

    for (int i = 63; i >= 0; i--) {
      v2 = (v2 << 1) + ((sbuf2[warpx + i] >> lanex) & 1);
    }
    sbuf1[tid] = v2;

    __syncthreads();
    if (tid > 0) {
      v2 -= sbuf1[tidm1];
    }

    int loc = 0;
    if (v2 != 0) loc = 1;

#if (CUDART_VERSION < 9000)
    unsigned int bitmap = __ballot(loc);
#else
    unsigned int bitmap = __ballot_sync(0xffffffff, loc);
#endif

    if (lanex == 32) {
      sbuf2[tid] = bitmap;
    }

    __syncthreads();
    if (lanex == 0) {
      if (idx < n) compressed[1 + idx / 64] = (sbuf2[tid + 32] << 32) + bitmap;
    }

    prefixsum(loc, (int*)sbuf1);

    if (v2 != 0) {
      sbuf2[loc - 1] = v2;
    }

    if (tid == (TPB - 1)) {
      int st = init;
      if (chunk > 0) {
        do {
          st = goffset[bid];
        } while (st < 0);  // busy waiting
      }
      goffset[bid1] = st + loc;
      goffset[bid] = -1;
      if (chunk == chunksm1) {
        compressed[0] = (((long)(st + loc)) << 32) + (0x43504d00 - 1) + dim;
      }
      top = loc;
      start = st;
    }

    __syncthreads();
    if (tid < top) {
      compressed[start + tid] = sbuf2[tid];
    }
  }
}

/*****************************************************************************
This is the GPU decompression kernel, which requires 1024 threads per block
and should be launched with as many blocks as the GPU can run simultaneously.

Inputs
------
compressed: the input array holding the compressed data in integer format
goffset: a temporary array with m elements where m = number of thread blocks

The upper half of the first element must hold the value n, i.e., the number
of doubles that the data will generate upon decompression.

Output
------
decompressed: the output array holding the decompressed data in integer format

The output array needs to provide space for n elements has to be cast to an
array of doubles before it can be used.
*****************************************************************************/

static __global__ __launch_bounds__(1024, 2)
void MPCdecompress(
  long* __restrict__ const compressed, 
  long* __restrict__ const decompressed,
  volatile int* __restrict__ const goffset)
{
  const int dim = (compressed[0] & 31) + 1;
  const int n = compressed[0] >> 32;
  const int tid = threadIdx.x;
  const int lanex = tid & 63;
  const int warpx = tid & 0x3c0;
  const int bid = blockIdx.x;
  const int gdim = gridDim.x;
  const int bid1 = ((bid + 1) == gdim) ? 0 : (bid + 1);
  const int init = 1 + (n + 63) / 64;
  const int nru = (n - 1) | 63;
  const int chunksm1 = ((n + (TPB - 1)) / TPB) - 1;

  __shared__ int start, top;
  __shared__ long sbuf1[TPB], sbuf2[TPB];

  for (int chunk = bid; chunk <= chunksm1; chunk += gdim) {
    const int idx = tid + chunk * TPB;

    int flag = 0;
    if (idx <= nru) {
      flag = (compressed[1 + idx / 64] >> lanex) & 1;
    }
    int loc = flag;

    __syncthreads();
    prefixsum(loc, (int*)sbuf1);

    if (tid == (TPB - 1)) {
      int st = init;
      if (chunk > 0) {
        do {
          st = goffset[bid];
        } while (st < 0);  // busy waiting
      }
      goffset[bid1] = st + loc;
      goffset[bid] = -1;
      top = loc;
      start = st;
    }

    __syncthreads();
    if (tid < top) {
      sbuf2[tid] = compressed[start + tid];
    }

    __syncthreads();
    long v2 = 0;
    if (flag != 0) {
      v2 = sbuf2[loc - 1];
    }

    prefixsumlong(v2, sbuf1);

    sbuf2[tid] = v2;

    __syncthreads();
    long v1 = 0;
    for (int i = 63; i >= 0; i--) {
      v1 = (v1 << 1) + ((sbuf2[warpx + i] >> lanex) & 1);
    }

    prefixsumdimlong(v1, sbuf1, dim);

    if (idx < n) {
      decompressed[idx] = v1;
    }
  }
}


int main(int argc, char *argv[])
{
  printf("MPC - Massively Parallel Compression [double] (%s)\n", __FILE__);
  printf("Copyright 2015-2020 Texas State University\n\n");

  assert(sizeof(long) == sizeof(double));

  if ((argc != 2) && (argc != 3)) {
    printf("usage: %s file [dimension]\n", argv[0]);
    exit(-1);
  }

  cudaDeviceProp deviceProp;
  cudaGetDeviceProperties(&deviceProp, 0);
  const int blocks = deviceProp.multiProcessorCount * 2;
  // deprecated API
  //cudaDeviceSetSharedMemConfig(cudaSharedMemBankSizeEightByte);

  int dim, insize, outsize;

  std::string name = argv[1];
  long* const input = readFile(name.c_str(), insize);

  if (argc == 3) {
    dim = atoi(argv[2]);
    outsize = insize + 1 + (insize + 63) / 64;
  } else {
    assert(((input[0] >> 8) & 0xffffff) == 0x43504d);
    dim = (input[0] & 31) + 1;
    outsize = input[0] >> 32;
  }
  assert(0 < dim);  assert(dim <= 32);
  long* const output = new long[outsize];

  long *d_in, *d_out;
  int *d_offs;
  cudaMalloc(&d_in, insize * sizeof(long));
  cudaMalloc(&d_out, outsize * sizeof(long));
  cudaMalloc(&d_offs, blocks * sizeof(int));
  cudaMemcpy(d_in, input, insize * sizeof(long), cudaMemcpyHostToDevice);

  struct timeval start, end;
  if (argc == 3) {
    gettimeofday(&start, NULL);
    cudaMemset(d_offs, -1, blocks * sizeof(int));
    MPCcompress<<<blocks, TPB>>>(insize, d_in, d_out, d_offs, dim);
    cudaDeviceSynchronize();
    gettimeofday(&end, NULL);

    cudaMemcpy(output, d_out, sizeof(long), cudaMemcpyDeviceToHost);
    outsize = output[0] >> 32;

    double ctime = end.tv_sec + end.tv_usec / 1000000.0 - start.tv_sec - start.tv_usec / 1000000.0;
    printf("compression time: %.2f ms\n", 1000.0 * ctime);
    printf("compression throughput: %.3f GB/s\n", 0.000000001 * sizeof(long) * insize / ctime);
    printf("compression ratio: %.3f\n\n", 1.0 * insize / outsize);

    cudaMemcpy(output, d_out, outsize * sizeof(long), cudaMemcpyDeviceToHost);
    output[0] = (((long)insize) << 32) + (0x43504d00 - 1) + dim;

    name = "compression.txt";

  } else {

    gettimeofday(&start, NULL);
    cudaMemset(d_offs, -1, blocks * sizeof(int));
    MPCdecompress<<<blocks, TPB>>>(d_in, d_out, d_offs);
    cudaDeviceSynchronize();
    gettimeofday(&end, NULL);

    cudaMemcpy(output, d_out, outsize * sizeof(long), cudaMemcpyDeviceToHost);

    double dtime = end.tv_sec + end.tv_usec / 1000000.0 - start.tv_sec - start.tv_usec / 1000000.0;
    printf("decompression time: %.2f ms\n", 1000.0 * dtime);
    printf("decompression throughput: %.3f GB/s\n\n", 0.000000001 * sizeof(long) * outsize / dtime);

    name = "decompression.txt";
  }

  writeFile(name.c_str(), output, outsize);

  delete [] output;
  delete [] input;

  cudaFree(d_offs);
  cudaFree(d_out);
  cudaFree(d_in);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: utils.h
// RELATIVE PATH: mpc-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

static long* readFile(const char name[], int &length)
{
  FILE *f = fopen(name, "rb");  assert(f != NULL);
  fseek(f, 0, SEEK_END);
  long long size = ftell(f);  assert(size > 0);
  assert(size <= 2082408380);
  assert((size % sizeof(long)) == 0);
  size /= sizeof(long);
  long* input = new long[size];
  fseek(f, 0, SEEK_SET);
  length = fread(input, sizeof(long), size, f);  assert(length == size);
  fclose(f);
  return input;
}

void writeFile (const char* filename, const long* output, const int outsize) {
  FILE *f = fopen(filename, "wb");
  if (f != NULL) {
    int length = fwrite(output, sizeof(long), outsize, f);
    if (length != outsize) {
      printf("Please check output file %s for errors\n", filename);
    }
    fclose(f);
  }
}



