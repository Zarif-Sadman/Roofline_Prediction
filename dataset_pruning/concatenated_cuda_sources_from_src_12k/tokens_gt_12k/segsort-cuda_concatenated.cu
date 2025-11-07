================================================================================
PROGRAM: segsort-cuda
SOURCE FILES: 12
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/12: main.cu
// RELATIVE PATH: segsort-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
 *          2020 Robin Kobus (kobus@uni-mainz.de)
 *
 *   This program is free software: you can redistribute it and/or modify
 *   it under the terms of the GNU General Public License as published by
 *   the Free Software Foundation, version 2.1
 *
 *   This program is distributed in the hope that it will be useful,
 *   but WITHOUT ANY WARRANTY; without even the implied warranty of
 *   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *   GNU General Public License, version 2.1, for more details.
 *
 *   You should have received a copy of the GNU General Public License
 *
 */

#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <algorithm>
#include <random>

#include <cuda.h>
#include "src/bb_segsort.cuh"
#include "src/bb_segsort_keys.cuh"

using std::vector;
using std::pair;

using index_t = int;
using offset_t = int;
using key_t = int;
using val_t = uint64_t;


#define CUDA_CHECK(_e, _s) if(_e != cudaSuccess) { \
  std::cout << "CUDA error (" << _s << "): " << cudaGetErrorString(_e) << std::endl; \
  return 0; }


template<class K, class T>
void gold_segsort(vector<K> &key, vector<T> &val, const vector<offset_t> &seg, index_t num_segs)
{
  vector<pair<K,T>> pairs;
  for(index_t i = 0; i < num_segs; i++)
  {
    offset_t st = seg[i];
    offset_t ed = seg[i+1];
    offset_t size = ed - st;
    pairs.reserve(size);
    for(index_t j = st; j < ed; j++)
    {
      pairs.emplace_back(key[j], val[j]);
    }
    stable_sort(pairs.begin(), pairs.end(), [&](pair<K,T> a, pair<K,T> b){ return a.first < b.first;});
    // sort(pairs.begin(), pairs.begin(), [&](pair<K,T> a, pair<K,T> b){ return a.first < b.first;});

    for(index_t j = st; j < ed; j++)
    {
      key[j] = pairs[j-st].first;
      val[j] = pairs[j-st].second;
    }
    pairs.clear();
  }
}


template<class K>
void gold_segsort(vector<K> &key, const vector<offset_t> &seg, index_t num_segs)
{
  for(index_t i = 0; i < num_segs; i++)
  {
    offset_t st = seg[i];
    offset_t ed = seg[i+1];
    stable_sort(key.begin()+st, key.begin()+ed, [&](K a, K b){ return a < b;});
    // sort(key.begin()+st, key.begin()+ed, [&](K a, K b){ return a < b;});
  }
}


template<class K, class T>
void sort_vals_of_same_key(const vector<K> &key, vector<T> &val, const vector<offset_t> &seg, index_t num_segs)
{
  for(index_t i = 0; i < num_segs; i++)
  {
    offset_t st = seg[i];
    offset_t ed = seg[i+1];
    for(offset_t i = st; i < ed;)
    {
      auto range = std::equal_range(key.begin()+st, key.begin()+ed, key[i]);
      offset_t i_st = std::distance(key.begin(), range.first);
      offset_t i_ed = std::distance(key.begin(), range.second);
      sort(val.begin()+i_st, val.begin()+i_ed, [&](T a, T b){ return a < b;});
      i += i_ed - i_st;
    }
  }
}


int show_mem_usage()
{
  size_t free_byte ;
  size_t total_byte ;
  cudaError_t err = cudaMemGetInfo(&free_byte, &total_byte);
  CUDA_CHECK(err, "check memory info.");

  size_t used_byte  = total_byte - free_byte;
  printf("GPU memory usage: used = %4.2lf MB, free = %4.2lf MB, total = %4.2lf MB\n",
      used_byte/1024.0/1024.0, free_byte/1024.0/1024.0, total_byte/1024.0/1024.0);
  return cudaSuccess;
}


int segsort(index_t num_elements, bool keys_only = true)
{
  int seed = -278642091;
  std::cout << "seed: " << seed << '\n';
  std::mt19937 gen(seed); //Standard mersenne_twister_engine seeded with rd()
  std::uniform_int_distribution<int> dis(0, num_elements);

  cudaError_t err;

  vector<key_t> key(num_elements, 0);
  for(auto &k: key)
    k = dis(gen);

  offset_t max_seg_sz = 5000;
  offset_t min_seg_sz = 0;
  std::uniform_int_distribution<> seg_dis(min_seg_sz, max_seg_sz);
  vector<offset_t> seg;
  offset_t off = 0;
  while(off < num_elements)
  {
    seg.push_back(off);
    offset_t sz = seg_dis(gen);
    off = seg.back()+sz;
  }
  seg.push_back(num_elements);

  index_t num_segs = seg.size()-1;
  printf("synthesized segments # %d (max_size: %d, min_size: %d)\n", num_segs, max_seg_sz, min_seg_sz);

  vector<val_t> val;
  if(!keys_only)
  {
    val.resize(num_elements, 0);
    for(auto &v: val)
      v = (val_t)(dis(gen));
  }

  // cout << "key:\n"; for(auto k: key) cout << k << ", "; cout << endl;
  // cout << "val:\n"; for(auto v: val) cout << v << ", "; cout << endl;
  // cout << "seg:\n"; for(auto s: seg) cout << s << ", "; cout << endl;

  key_t *key_d;
  err = cudaMalloc((void**)&key_d, sizeof(key_t)*num_elements);
  CUDA_CHECK(err, "alloc key_d");
  err = cudaMemcpy(key_d, &key[0], sizeof(key_t)*num_elements, cudaMemcpyHostToDevice);
  CUDA_CHECK(err, "copy to key_d");

  val_t *val_d;
  if(!keys_only)
  {
    err = cudaMalloc((void**)&val_d, sizeof(val_t)*num_elements);
    CUDA_CHECK(err, "alloc val_d");
    err = cudaMemcpy(val_d, &val[0], sizeof(val_t)*num_elements, cudaMemcpyHostToDevice);
    CUDA_CHECK(err, "copy to val_d");
  }

  offset_t *seg_d;
  err = cudaMalloc((void**)&seg_d, sizeof(offset_t)*(num_segs+1));
  CUDA_CHECK(err, "alloc seg_d");
  err = cudaMemcpy(seg_d, &seg[0], sizeof(offset_t)*(num_segs+1), cudaMemcpyHostToDevice);
  CUDA_CHECK(err, "copy to seg_d");

  show_mem_usage();

  if(keys_only)
    gold_segsort(key, seg, num_segs);
  else
    gold_segsort(key, val, seg, num_segs);

  // cout << "key:\n"; for(auto k: key) cout << k << ", "; cout << endl;
  // cout << "val:\n"; for(auto v: val) cout << v << ", "; cout << endl;

  if(keys_only)
    bb_segsort(key_d, num_elements, seg_d, seg_d+1, num_segs);
  else
    bb_segsort(key_d, val_d, num_elements, seg_d, seg_d+1, num_segs);

  vector<key_t> key_h(num_elements, 0);
  err = cudaMemcpy(&key_h[0], key_d, sizeof(key_t)*num_elements, cudaMemcpyDeviceToHost);
  CUDA_CHECK(err, "copy from key_d");

  vector<val_t> val_h;
  if(!keys_only)
  {
    val_h.resize(num_elements, 0);
    err = cudaMemcpy(&val_h[0], val_d, sizeof(val_t)*num_elements, cudaMemcpyDeviceToHost);
    CUDA_CHECK(err, "copy from val_d");
  }

  // cout << "key_h:\n"; for(auto k: key_h) cout << k << ", "; cout << endl;
  // cout << "val_h:\n"; for(auto v: val_h) cout << v << ", "; cout << endl;

  index_t cnt = 0;
  for(index_t i = 0; i < num_elements; i++)
    if(key[i] != key_h[i]) cnt++;
  if(cnt != 0) printf("[NOT PASSED] checking keys: #err = %i (%4.2f%% #nnz)\n", cnt, 100.0*(double)cnt/num_elements);
  else printf("[PASSED] checking keys\n");

  if(!keys_only)
  {
    sort_vals_of_same_key(key, val, seg, num_segs);
    sort_vals_of_same_key(key, val_h, seg, num_segs);
    cnt = 0;
    for(index_t i = 0; i < num_elements; i++)
      if(val[i] != val_h[i]) cnt++;
    if(cnt != 0) printf("[NOT PASSED] checking vals: #err = %i (%4.2f%% #nnz)\n", cnt, 100.0*(double)cnt/num_elements);
    else printf("[PASSED] checking vals\n");
  }

  err = cudaFree(key_d);
  CUDA_CHECK(err, "free key_d");
  if(!keys_only) {
    err = cudaFree(val_d);
    CUDA_CHECK(err, "free val_d");
  }
  err = cudaFree(seg_d);
  CUDA_CHECK(err, "free seg_d");

  return 0;
}

int segsort_keys(index_t num_elements)
{
  return segsort(num_elements, true);
}

int segsort_pairs(index_t num_elements)
{
  return segsort(num_elements, false);
}


int main()
{
  index_t num_elements = 1UL << 25;
  printf("The number of elements is %d\n", num_elements);

  printf("Running key only test\n");
  segsort_keys(num_elements);

  printf("\nRunning key-value test\n");
  segsort_pairs(num_elements);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/12: bb_bin.cuh
// RELATIVE PATH: src/bb_bin.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_BIN
#define _H_BB_BIN

#include "bb_segsort_common.cuh"

#define SEGBIN_NUM 13

template<class T>
__device__
void warp_exclusive_sum(const T * in, T * out, const int n)
{
    const int lane = threadIdx.x & 31;

    T data = (lane > 0 && lane < n) ? in[lane-1] : 0;

    for(int i = 1; i < 32; i *= 2) {
        T other = __shfl_up_sync(0xFFFFFFFF, data, i);
        if(lane > i)
            data += other;
    }

    if(lane < n) {
        out[lane] = data;
    }
}


template<class Offset>
__global__
void bb_bin_histo(
    int *d_bin_counter,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs)
{
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    __shared__ int local_histo[SEGBIN_NUM + 1];
    if (tid < SEGBIN_NUM + 1)
        local_histo[tid] = 0;
    __syncthreads();

    if (gid < num_segs)
    {
        const int size = d_seg_ends[gid] - d_seg_begins[gid];

        if (size <= 1)
            atomicAdd(&local_histo[0 ], 1);
        if (1  < size && size <= 2 )
            atomicAdd(&local_histo[1 ], 1);
        if (2  < size && size <= 4 )
            atomicAdd(&local_histo[2 ], 1);
        if (4  < size && size <= 8 )
            atomicAdd(&local_histo[3 ], 1);
        if (8  < size && size <= 16)
            atomicAdd(&local_histo[4 ], 1);
        if (16 < size && size <= 32)
            atomicAdd(&local_histo[5 ], 1);
        if (32 < size && size <= 64)
            atomicAdd(&local_histo[6 ], 1);
        if (64 < size && size <= 128)
            atomicAdd(&local_histo[7 ], 1);
        if (128 < size && size <= 256)
            atomicAdd(&local_histo[8 ], 1);
        if (256 < size && size <= 512)
            atomicAdd(&local_histo[9 ], 1);
        if (512 < size && size <= 1024)
            atomicAdd(&local_histo[10], 1);
        if (1024 < size && size <= 2048)
            atomicAdd(&local_histo[11], 1);
        if (2048 < size) {
            // atomicAdd(&local_histo[12], 1);
            atomicMax(&local_histo[13], size);
        }
    }
    __syncthreads();

    if(tid < 32) {
        warp_exclusive_sum(local_histo, local_histo, SEGBIN_NUM);

        if (tid < SEGBIN_NUM)
            atomicAdd(&d_bin_counter[tid], local_histo[tid]);
        if (tid == SEGBIN_NUM)
            atomicMax(&d_bin_counter[tid], local_histo[tid]);
    }
}



template<class Offset>
__global__
void bb_bin_group(
    int *d_bin_segs_id, int *d_bin_counter,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs)
{
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;

    if (gid < num_segs)
    {
        const int size = d_seg_ends[gid] - d_seg_begins[gid];
        int position;
        if (size <= 1)
            position = atomicAdd(&d_bin_counter[0 ], 1);
        else if (size <= 2)
            position = atomicAdd(&d_bin_counter[1 ], 1);
        else if (size <= 4)
            position = atomicAdd(&d_bin_counter[2 ], 1);
        else if (size <= 8)
            position = atomicAdd(&d_bin_counter[3 ], 1);
        else if (size <= 16)
            position = atomicAdd(&d_bin_counter[4 ], 1);
        else if (size <= 32)
            position = atomicAdd(&d_bin_counter[5 ], 1);
        else if (size <= 64)
            position = atomicAdd(&d_bin_counter[6 ], 1);
        else if (size <= 128)
            position = atomicAdd(&d_bin_counter[7 ], 1);
        else if (size <= 256)
            position = atomicAdd(&d_bin_counter[8 ], 1);
        else if (size <= 512)
            position = atomicAdd(&d_bin_counter[9 ], 1);
        else if (size <= 1024)
            position = atomicAdd(&d_bin_counter[10], 1);
        else if (size <= 2048)
            position = atomicAdd(&d_bin_counter[11], 1);
        else
            position = atomicAdd(&d_bin_counter[12], 1);
        d_bin_segs_id[position] = gid;
    }
}

template<class Offset>
void bb_bin(
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs,
    int *d_bin_segs_id, int *d_bin_counter, int *h_bin_counter,
    cudaStream_t stream, cudaEvent_t event)
{
    cudaMemsetAsync(d_bin_counter, 0, (SEGBIN_NUM+1) * sizeof(int), stream);

    const int num_threads = 256;
    const int num_blocks = ceil((double)num_segs/(double)num_threads);

    bb_bin_histo<<< num_blocks, num_threads, 0, stream >>>(
        d_bin_counter, d_seg_begins, d_seg_ends, num_segs);

    // show_d(d_bin_counter, SEGBIN_NUM, "d_bin_counter:\n");

    cudaMemcpyAsync(h_bin_counter, d_bin_counter, (SEGBIN_NUM+1)*sizeof(int), cudaMemcpyDeviceToHost, stream);

    cudaEventRecord(event, stream);

    // group segment IDs (that belong to the same bin) together
    bb_bin_group<<< num_blocks, num_threads, 0, stream >>>(
        d_bin_segs_id, d_bin_counter, d_seg_begins, d_seg_ends, num_segs);

    // show_d(d_bin_segs_id, num_segs, "d_bin_segs_id:\n");

    // wait for h_bin_counter copy to host
    cudaEventSynchronize(event);

    // show_h(h_bin_counter, SEGBIN_NUM+1, "h_bin_counter:\n");
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/12: bb_comput_common.cuh
// RELATIVE PATH: src/bb_comput_common.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_COMPUT_COMMON
#define _H_BB_COMPUT_COMMON

__device__ inline
int upper_power_of_two(int v)
{
    v--;
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v++;
    return v;

}

__device__ inline
int log2(int u)
{
    int s, t;
    t = (u > 0xffff) << 4; u >>= t;
    s = (u > 0xff  ) << 3; u >>= s, t |= s;
    s = (u > 0xf   ) << 2; u >>= s, t |= s;
    s = (u > 0x3   ) << 1; u >>= s, t |= s;
    return (t | (u >> 1));
}


template<class K>
__device__
int find_kth3(K* a, int aCount, K* b, int bCount, int diag)
{
    int begin = max(0, diag - bCount);
    int end = min(diag, aCount);

    while(begin < end) {
        int mid = (begin + end)>> 1;
        K aKey = a[mid];
        K bKey = b[diag - 1 - mid];
        bool pred = aKey <= bKey;
        if(pred) begin = mid + 1;
        else end = mid;
    }
    return begin;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/12: bb_comput_l.cuh
// RELATIVE PATH: src/bb_comput_l.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_COMPUT_L
#define _H_BB_COMPUT_L

#include <limits>

#include "bb_exch.cuh"
#include "bb_comput_common.cuh"

template<class K, class T, class Offset>
__global__
void kern_block_sort(
    const K *key, const T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,
    const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat)
    {
        const int tid = threadIdx.x;
        __shared__ K smem[2048];
        __shared__ int tmem[2048];
        const int bit1 = (tid>>0)&0x1;
        const int bit2 = (tid>>1)&0x1;
        const int bit3 = (tid>>2)&0x1;
        const int bit4 = (tid>>3)&0x1;
        const int bit5 = (tid>>4)&0x1;
        const int warp_lane = threadIdx.x & 31;
        const int warp_id = threadIdx.x / 32;
        K rg_k0 ;
        K rg_k1 ;
        K rg_k2 ;
        K rg_k3 ;
        int rg_v0 ;
        int rg_v1 ;
        int rg_v2 ;
        int rg_v3 ;
        // int k;
        // int ext_seg_size;
        /*** codegen ***/
        int k = seg_begins[bin[bin_it]];
        k = k + (innerbid<<11);
        int inner_seg_size = min(seg_size-(innerbid<<11), 2048);
        /*** codegen ***/
        rg_k0  = (warp_lane+(warp_id<<7)+0   <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (warp_lane+(warp_id<<7)+32  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+32  ]:std::numeric_limits<K>::max();
        rg_k2  = (warp_lane+(warp_id<<7)+64  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+64  ]:std::numeric_limits<K>::max();
        rg_k3  = (warp_lane+(warp_id<<7)+96  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+96  ]:std::numeric_limits<K>::max();
        if(warp_lane+(warp_id<<7)+0   <inner_seg_size) rg_v0  = warp_lane+(warp_id<<7)+0   ;
        if(warp_lane+(warp_id<<7)+32  <inner_seg_size) rg_v1  = warp_lane+(warp_id<<7)+32  ;
        if(warp_lane+(warp_id<<7)+64  <inner_seg_size) rg_v2  = warp_lane+(warp_id<<7)+64  ;
        if(warp_lane+(warp_id<<7)+96  <inner_seg_size) rg_v3  = warp_lane+(warp_id<<7)+96  ;
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x7,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0xf,bit4);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x4,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1f,bit5);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x8,bit4);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x4,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );

        smem[(warp_id<<7)+(warp_lane<<2)+0 ] = rg_k0 ;
        smem[(warp_id<<7)+(warp_lane<<2)+1 ] = rg_k1 ;
        smem[(warp_id<<7)+(warp_lane<<2)+2 ] = rg_k2 ;
        smem[(warp_id<<7)+(warp_lane<<2)+3 ] = rg_k3 ;
        tmem[(warp_id<<7)+(warp_lane<<2)+0 ] = rg_v0 ;
        tmem[(warp_id<<7)+(warp_lane<<2)+1 ] = rg_v1 ;
        tmem[(warp_id<<7)+(warp_lane<<2)+2 ] = rg_v2 ;
        tmem[(warp_id<<7)+(warp_lane<<2)+3 ] = rg_v3 ;
        __syncthreads();
        // Merge in 4 steps
        int grp_start_wp_id;
        int grp_start_off;
        // int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        int tmp_v0;
        int tmp_v1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (128 );
        rhs_len = (128 );
        gran = (warp_lane<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += (128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
        if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        rg_v0 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        rg_v1 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        rg_v2 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        rg_v3 = p ? tmp_v0 : tmp_v1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        tmem[grp_start_off+gran+0 ] = rg_v0 ;
        tmem[grp_start_off+gran+1 ] = rg_v1 ;
        tmem[grp_start_off+gran+2 ] = rg_v2 ;
        tmem[grp_start_off+gran+3 ] = rg_v3 ;
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (256 );
        rhs_len = (256 );
        gran = (warp_lane<<2);
        gran += (warp_id&3)*128;
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
        if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        rg_v0 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        rg_v1 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        rg_v2 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        rg_v3 = p ? tmp_v0 : tmp_v1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        tmem[grp_start_off+gran+0 ] = rg_v0 ;
        tmem[grp_start_off+gran+1 ] = rg_v1 ;
        tmem[grp_start_off+gran+2 ] = rg_v2 ;
        tmem[grp_start_off+gran+3 ] = rg_v3 ;
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (512 );
        rhs_len = (512 );
        gran = (warp_lane<<2);
        gran += (warp_id&7)*128;

        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
        if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        rg_v0 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        rg_v1 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        rg_v2 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        rg_v3 = p ? tmp_v0 : tmp_v1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        tmem[grp_start_off+gran+0 ] = rg_v0 ;
        tmem[grp_start_off+gran+1 ] = rg_v1 ;
        tmem[grp_start_off+gran+2 ] = rg_v2 ;
        tmem[grp_start_off+gran+3 ] = rg_v3 ;
        __syncthreads();
        // Step 3
        grp_start_wp_id = ((warp_id>>4)<<4);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (1024);
        rhs_len = (1024);
        gran = (warp_lane<<2);
        gran += (warp_id&15)*128;

        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
        if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        rg_v0 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        rg_v1 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        rg_v2 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        rg_v3 = p ? tmp_v0 : tmp_v1;

        if((tid<<2)+0 <inner_seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <inner_seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <inner_seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <inner_seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
        T t_v0 ;
        T t_v1 ;
        T t_v2 ;
        T t_v3 ;
        if((tid<<2)+0 <inner_seg_size) t_v0  = val[k+rg_v0 ];
        if((tid<<2)+1 <inner_seg_size) t_v1  = val[k+rg_v1 ];
        if((tid<<2)+2 <inner_seg_size) t_v2  = val[k+rg_v2 ];
        if((tid<<2)+3 <inner_seg_size) t_v3  = val[k+rg_v3 ];
        if((tid<<2)+0 <inner_seg_size) valB[k+(tid<<2)+0 ] = t_v0 ;
        if((tid<<2)+1 <inner_seg_size) valB[k+(tid<<2)+1 ] = t_v1 ;
        if((tid<<2)+2 <inner_seg_size) valB[k+(tid<<2)+2 ] = t_v2 ;
        if((tid<<2)+3 <inner_seg_size) valB[k+(tid<<2)+3 ] = t_v3 ;
    }
}

template<class K, class T, class Offset>
__global__
void kern_block_merge(
    const K *keys, const T *vals, K *keysB, T *valsB,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,  const int stride,
    const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat && stride < seg_size)
    {
        const int tid = threadIdx.x;
        __shared__ K smem[128*16];
        const int k = seg_begins[bin[bin_it]];

        int loc_a, loc_b;
        int cnt_a, cnt_b;
        int coop = (stride<<1)>>11; // how many blocks coop
        int coop_bid = innerbid%coop;
        int l_gran, r_gran;
        loc_a = (innerbid/coop)*(stride<<1);
        cnt_a = min(stride, seg_size-loc_a);
        loc_b = min(loc_a + stride, seg_size);
        cnt_b = min(stride, seg_size-loc_b);
        l_gran = coop_bid<<11;
        r_gran = min((coop_bid+1)<<11, seg_size-loc_a);
        int l_s_a, l_s_b;
        int r_s_a, r_s_b;
        l_s_a = find_kth3(keys+k+loc_a, cnt_a, keys+k+loc_b, cnt_b, l_gran);
        l_s_b = l_gran - l_s_a;
        r_s_a = find_kth3(keys+k+loc_a, cnt_a, keys+k+loc_b, cnt_b, r_gran);
        r_s_b = r_gran - r_s_a;
        int l_st = 0;
        int l_cnt = r_s_a - l_s_a;
        if(l_s_a+tid     <r_s_a) smem[l_st+tid     ] = keys[k+loc_a+l_s_a+tid     ];
        if(l_s_a+tid+128 <r_s_a) smem[l_st+tid+128 ] = keys[k+loc_a+l_s_a+tid+128 ];
        if(l_s_a+tid+256 <r_s_a) smem[l_st+tid+256 ] = keys[k+loc_a+l_s_a+tid+256 ];
        if(l_s_a+tid+384 <r_s_a) smem[l_st+tid+384 ] = keys[k+loc_a+l_s_a+tid+384 ];
        if(l_s_a+tid+512 <r_s_a) smem[l_st+tid+512 ] = keys[k+loc_a+l_s_a+tid+512 ];
        if(l_s_a+tid+640 <r_s_a) smem[l_st+tid+640 ] = keys[k+loc_a+l_s_a+tid+640 ];
        if(l_s_a+tid+768 <r_s_a) smem[l_st+tid+768 ] = keys[k+loc_a+l_s_a+tid+768 ];
        if(l_s_a+tid+896 <r_s_a) smem[l_st+tid+896 ] = keys[k+loc_a+l_s_a+tid+896 ];
        if(l_s_a+tid+1024<r_s_a) smem[l_st+tid+1024] = keys[k+loc_a+l_s_a+tid+1024];
        if(l_s_a+tid+1152<r_s_a) smem[l_st+tid+1152] = keys[k+loc_a+l_s_a+tid+1152];
        if(l_s_a+tid+1280<r_s_a) smem[l_st+tid+1280] = keys[k+loc_a+l_s_a+tid+1280];
        if(l_s_a+tid+1408<r_s_a) smem[l_st+tid+1408] = keys[k+loc_a+l_s_a+tid+1408];
        if(l_s_a+tid+1536<r_s_a) smem[l_st+tid+1536] = keys[k+loc_a+l_s_a+tid+1536];
        if(l_s_a+tid+1664<r_s_a) smem[l_st+tid+1664] = keys[k+loc_a+l_s_a+tid+1664];
        if(l_s_a+tid+1792<r_s_a) smem[l_st+tid+1792] = keys[k+loc_a+l_s_a+tid+1792];
        if(l_s_a+tid+1920<r_s_a) smem[l_st+tid+1920] = keys[k+loc_a+l_s_a+tid+1920];
        int r_st = r_s_a - l_s_a;
        int r_cnt = r_s_b - l_s_b;
        if(l_s_b+tid     <r_s_b) smem[r_st+tid     ] = keys[k+loc_b+l_s_b+tid     ];
        if(l_s_b+tid+128 <r_s_b) smem[r_st+tid+128 ] = keys[k+loc_b+l_s_b+tid+128 ];
        if(l_s_b+tid+256 <r_s_b) smem[r_st+tid+256 ] = keys[k+loc_b+l_s_b+tid+256 ];
        if(l_s_b+tid+384 <r_s_b) smem[r_st+tid+384 ] = keys[k+loc_b+l_s_b+tid+384 ];
        if(l_s_b+tid+512 <r_s_b) smem[r_st+tid+512 ] = keys[k+loc_b+l_s_b+tid+512 ];
        if(l_s_b+tid+640 <r_s_b) smem[r_st+tid+640 ] = keys[k+loc_b+l_s_b+tid+640 ];
        if(l_s_b+tid+768 <r_s_b) smem[r_st+tid+768 ] = keys[k+loc_b+l_s_b+tid+768 ];
        if(l_s_b+tid+896 <r_s_b) smem[r_st+tid+896 ] = keys[k+loc_b+l_s_b+tid+896 ];
        if(l_s_b+tid+1024<r_s_b) smem[r_st+tid+1024] = keys[k+loc_b+l_s_b+tid+1024];
        if(l_s_b+tid+1152<r_s_b) smem[r_st+tid+1152] = keys[k+loc_b+l_s_b+tid+1152];
        if(l_s_b+tid+1280<r_s_b) smem[r_st+tid+1280] = keys[k+loc_b+l_s_b+tid+1280];
        if(l_s_b+tid+1408<r_s_b) smem[r_st+tid+1408] = keys[k+loc_b+l_s_b+tid+1408];
        if(l_s_b+tid+1536<r_s_b) smem[r_st+tid+1536] = keys[k+loc_b+l_s_b+tid+1536];
        if(l_s_b+tid+1664<r_s_b) smem[r_st+tid+1664] = keys[k+loc_b+l_s_b+tid+1664];
        if(l_s_b+tid+1792<r_s_b) smem[r_st+tid+1792] = keys[k+loc_b+l_s_b+tid+1792];
        if(l_s_b+tid+1920<r_s_b) smem[r_st+tid+1920] = keys[k+loc_b+l_s_b+tid+1920];
        __syncthreads();

        int gran = tid<<4;
        int s_a, s_b;
        bool p;
        K rg_k0 ;
        K rg_k1 ;
        K rg_k2 ;
        K rg_k3 ;
        K rg_k4 ;
        K rg_k5 ;
        K rg_k6 ;
        K rg_k7 ;
        K rg_k8 ;
        K rg_k9 ;
        K rg_k10;
        K rg_k11;
        K rg_k12;
        K rg_k13;
        K rg_k14;
        K rg_k15;
        int rg_v0 ;
        int rg_v1 ;
        int rg_v2 ;
        int rg_v3 ;
        int rg_v4 ;
        int rg_v5 ;
        int rg_v6 ;
        int rg_v7 ;
        int rg_v8 ;
        int rg_v9 ;
        int rg_v10;
        int rg_v11;
        int rg_v12;
        int rg_v13;
        int rg_v14;
        int rg_v15;
        K tmp_k0,tmp_k1;
        int tmp_v0,tmp_v1;

        s_a = find_kth3(smem+l_st, l_cnt, smem+r_st, r_cnt, gran);
        s_b = gran - s_a;
        tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        rg_v0 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        rg_v1 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        rg_v2 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        rg_v3 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k4 = p ? tmp_k0 : tmp_k1;
        rg_v4 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k5 = p ? tmp_k0 : tmp_k1;
        rg_v5 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k6 = p ? tmp_k0 : tmp_k1;
        rg_v6 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k7 = p ? tmp_k0 : tmp_k1;
        rg_v7 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k8 = p ? tmp_k0 : tmp_k1;
        rg_v8 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k9 = p ? tmp_k0 : tmp_k1;
        rg_v9 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k10 = p ? tmp_k0 : tmp_k1;
        rg_v10 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k11 = p ? tmp_k0 : tmp_k1;
        rg_v11 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k12 = p ? tmp_k0 : tmp_k1;
        rg_v12 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k13 = p ? tmp_k0 : tmp_k1;
        rg_v13 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k14 = p ? tmp_k0 : tmp_k1;
        rg_v14 = p ? tmp_v0 : tmp_v1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
            if(s_a < l_cnt) tmp_v0 = (loc_a+l_s_a+s_a);
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
            if(s_b < r_cnt) tmp_v1 = (loc_b+l_s_b+s_b);
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k15 = p ? tmp_k0 : tmp_k1;
        rg_v15 = p ? tmp_v0 : tmp_v1;

        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x1 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x1 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x1 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x1 );
        if(lane_id&0x1) SWP(K, rg_k0 ,rg_k1 , int, rg_v0 ,rg_v1 );
        if(lane_id&0x1) SWP(K, rg_k2 ,rg_k3 , int, rg_v2 ,rg_v3 );
        if(lane_id&0x1) SWP(K, rg_k4 ,rg_k5 , int, rg_v4 ,rg_v5 );
        if(lane_id&0x1) SWP(K, rg_k6 ,rg_k7 , int, rg_v6 ,rg_v7 );
        if(lane_id&0x1) SWP(K, rg_k8 ,rg_k9 , int, rg_v8 ,rg_v9 );
        if(lane_id&0x1) SWP(K, rg_k10,rg_k11, int, rg_v10,rg_v11);
        if(lane_id&0x1) SWP(K, rg_k12,rg_k13, int, rg_v12,rg_v13);
        if(lane_id&0x1) SWP(K, rg_k14,rg_k15, int, rg_v14,rg_v15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x1 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x1 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x1 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x2 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x2 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x2 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        if(lane_id&0x2 ) SWP(K, rg_k4 , rg_k6 , int, rg_v4 , rg_v6 );
        if(lane_id&0x2 ) SWP(K, rg_k5 , rg_k7 , int, rg_v5 , rg_v7 );
        if(lane_id&0x2 ) SWP(K, rg_k8 , rg_k10, int, rg_v8 , rg_v10);
        if(lane_id&0x2 ) SWP(K, rg_k9 , rg_k11, int, rg_v9 , rg_v11);
        if(lane_id&0x2 ) SWP(K, rg_k12, rg_k14, int, rg_v12, rg_v14);
        if(lane_id&0x2 ) SWP(K, rg_k13, rg_k15, int, rg_v13, rg_v15);
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x2 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x2 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x2 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x4 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x4 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x4 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k4 , int, rg_v0 , rg_v4 );
        if(lane_id&0x4 ) SWP(K, rg_k1 , rg_k5 , int, rg_v1 , rg_v5 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k6 , int, rg_v2 , rg_v6 );
        if(lane_id&0x4 ) SWP(K, rg_k3 , rg_k7 , int, rg_v3 , rg_v7 );
        if(lane_id&0x4 ) SWP(K, rg_k8 , rg_k12, int, rg_v8 , rg_v12);
        if(lane_id&0x4 ) SWP(K, rg_k9 , rg_k13, int, rg_v9 , rg_v13);
        if(lane_id&0x4 ) SWP(K, rg_k10, rg_k14, int, rg_v10, rg_v14);
        if(lane_id&0x4 ) SWP(K, rg_k11, rg_k15, int, rg_v11, rg_v15);
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x4 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x4 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x4 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x4 );
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_v8  = __shfl_xor_sync(0xffffffff,rg_v8 , 0x8 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x8 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x8 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x8 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x8 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x8 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x8 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k8 , int, rg_v0 , rg_v8 );
        if(lane_id&0x8 ) SWP(K, rg_k1 , rg_k9 , int, rg_v1 , rg_v9 );
        if(lane_id&0x8 ) SWP(K, rg_k2 , rg_k10, int, rg_v2 , rg_v10);
        if(lane_id&0x8 ) SWP(K, rg_k3 , rg_k11, int, rg_v3 , rg_v11);
        if(lane_id&0x8 ) SWP(K, rg_k4 , rg_k12, int, rg_v4 , rg_v12);
        if(lane_id&0x8 ) SWP(K, rg_k5 , rg_k13, int, rg_v5 , rg_v13);
        if(lane_id&0x8 ) SWP(K, rg_k6 , rg_k14, int, rg_v6 , rg_v14);
        if(lane_id&0x8 ) SWP(K, rg_k7 , rg_k15, int, rg_v7 , rg_v15);
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_v8  = __shfl_xor_sync(0xffffffff,rg_v8 , 0x8 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x8 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x8 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x8 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x8 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x8 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x8 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x10);
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x10);
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x10);
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x10) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        if(lane_id&0x10) SWP(K, rg_k4 , rg_k5 , int, rg_v4 , rg_v5 );
        if(lane_id&0x10) SWP(K, rg_k6 , rg_k7 , int, rg_v6 , rg_v7 );
        if(lane_id&0x10) SWP(K, rg_k8 , rg_k9 , int, rg_v8 , rg_v9 );
        if(lane_id&0x10) SWP(K, rg_k10, rg_k11, int, rg_v10, rg_v11);
        if(lane_id&0x10) SWP(K, rg_k12, rg_k13, int, rg_v12, rg_v13);
        if(lane_id&0x10) SWP(K, rg_k14, rg_k15, int, rg_v14, rg_v15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x10);
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x10);
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x10);
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x10);

        if((innerbid<<11)+(warp_id<<9)+0  +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+0  +lane_id] = rg_k0 ;
        if((innerbid<<11)+(warp_id<<9)+32 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+32 +lane_id] = rg_k2 ;
        if((innerbid<<11)+(warp_id<<9)+64 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+64 +lane_id] = rg_k4 ;
        if((innerbid<<11)+(warp_id<<9)+96 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+96 +lane_id] = rg_k6 ;
        if((innerbid<<11)+(warp_id<<9)+128+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+128+lane_id] = rg_k8 ;
        if((innerbid<<11)+(warp_id<<9)+160+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+160+lane_id] = rg_k10;
        if((innerbid<<11)+(warp_id<<9)+192+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+192+lane_id] = rg_k12;
        if((innerbid<<11)+(warp_id<<9)+224+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+224+lane_id] = rg_k14;
        if((innerbid<<11)+(warp_id<<9)+256+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+256+lane_id] = rg_k1 ;
        if((innerbid<<11)+(warp_id<<9)+288+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+288+lane_id] = rg_k3 ;
        if((innerbid<<11)+(warp_id<<9)+320+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+320+lane_id] = rg_k5 ;
        if((innerbid<<11)+(warp_id<<9)+352+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+352+lane_id] = rg_k7 ;
        if((innerbid<<11)+(warp_id<<9)+384+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+384+lane_id] = rg_k9 ;
        if((innerbid<<11)+(warp_id<<9)+416+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+416+lane_id] = rg_k11;
        if((innerbid<<11)+(warp_id<<9)+448+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+448+lane_id] = rg_k13;
        if((innerbid<<11)+(warp_id<<9)+480+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+480+lane_id] = rg_k15;

        if((innerbid<<11)+(warp_id<<9)+0  +lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+0  +lane_id]=vals[k+rg_v0 ];
        if((innerbid<<11)+(warp_id<<9)+32 +lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+32 +lane_id]=vals[k+rg_v2 ];
        if((innerbid<<11)+(warp_id<<9)+64 +lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+64 +lane_id]=vals[k+rg_v4 ];
        if((innerbid<<11)+(warp_id<<9)+96 +lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+96 +lane_id]=vals[k+rg_v6 ];
        if((innerbid<<11)+(warp_id<<9)+128+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+128+lane_id]=vals[k+rg_v8 ];
        if((innerbid<<11)+(warp_id<<9)+160+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+160+lane_id]=vals[k+rg_v10];
        if((innerbid<<11)+(warp_id<<9)+192+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+192+lane_id]=vals[k+rg_v12];
        if((innerbid<<11)+(warp_id<<9)+224+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+224+lane_id]=vals[k+rg_v14];
        if((innerbid<<11)+(warp_id<<9)+256+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+256+lane_id]=vals[k+rg_v1 ];
        if((innerbid<<11)+(warp_id<<9)+288+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+288+lane_id]=vals[k+rg_v3 ];
        if((innerbid<<11)+(warp_id<<9)+320+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+320+lane_id]=vals[k+rg_v5 ];
        if((innerbid<<11)+(warp_id<<9)+352+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+352+lane_id]=vals[k+rg_v7 ];
        if((innerbid<<11)+(warp_id<<9)+384+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+384+lane_id]=vals[k+rg_v9 ];
        if((innerbid<<11)+(warp_id<<9)+416+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+416+lane_id]=vals[k+rg_v11];
        if((innerbid<<11)+(warp_id<<9)+448+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+448+lane_id]=vals[k+rg_v13];
        if((innerbid<<11)+(warp_id<<9)+480+lane_id<seg_size)valsB[k+(innerbid<<11)+(warp_id<<9)+480+lane_id]=vals[k+rg_v15];
    }
}

template<class K, class T, class Offset>
__global__
void kern_copy(
    const K *srck, const T *srcv, K *dstk, T *dstv,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,
    const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat)
    {
        const int tid = threadIdx.x;
        int k = seg_begins[bin[bin_it]];
        int stride = upper_power_of_two(seg_size);
        int steps = log2(stride/2048);

        if((steps&1))
        {
            if((innerbid<<11)+tid     <seg_size) dstk[k+(innerbid<<11)+tid     ] = srck[k+(innerbid<<11)+tid     ];
            if((innerbid<<11)+tid+128 <seg_size) dstk[k+(innerbid<<11)+tid+128 ] = srck[k+(innerbid<<11)+tid+128 ];
            if((innerbid<<11)+tid+256 <seg_size) dstk[k+(innerbid<<11)+tid+256 ] = srck[k+(innerbid<<11)+tid+256 ];
            if((innerbid<<11)+tid+384 <seg_size) dstk[k+(innerbid<<11)+tid+384 ] = srck[k+(innerbid<<11)+tid+384 ];
            if((innerbid<<11)+tid+512 <seg_size) dstk[k+(innerbid<<11)+tid+512 ] = srck[k+(innerbid<<11)+tid+512 ];
            if((innerbid<<11)+tid+640 <seg_size) dstk[k+(innerbid<<11)+tid+640 ] = srck[k+(innerbid<<11)+tid+640 ];
            if((innerbid<<11)+tid+768 <seg_size) dstk[k+(innerbid<<11)+tid+768 ] = srck[k+(innerbid<<11)+tid+768 ];
            if((innerbid<<11)+tid+896 <seg_size) dstk[k+(innerbid<<11)+tid+896 ] = srck[k+(innerbid<<11)+tid+896 ];
            if((innerbid<<11)+tid+1024<seg_size) dstk[k+(innerbid<<11)+tid+1024] = srck[k+(innerbid<<11)+tid+1024];
            if((innerbid<<11)+tid+1152<seg_size) dstk[k+(innerbid<<11)+tid+1152] = srck[k+(innerbid<<11)+tid+1152];
            if((innerbid<<11)+tid+1280<seg_size) dstk[k+(innerbid<<11)+tid+1280] = srck[k+(innerbid<<11)+tid+1280];
            if((innerbid<<11)+tid+1408<seg_size) dstk[k+(innerbid<<11)+tid+1408] = srck[k+(innerbid<<11)+tid+1408];
            if((innerbid<<11)+tid+1536<seg_size) dstk[k+(innerbid<<11)+tid+1536] = srck[k+(innerbid<<11)+tid+1536];
            if((innerbid<<11)+tid+1664<seg_size) dstk[k+(innerbid<<11)+tid+1664] = srck[k+(innerbid<<11)+tid+1664];
            if((innerbid<<11)+tid+1792<seg_size) dstk[k+(innerbid<<11)+tid+1792] = srck[k+(innerbid<<11)+tid+1792];
            if((innerbid<<11)+tid+1920<seg_size) dstk[k+(innerbid<<11)+tid+1920] = srck[k+(innerbid<<11)+tid+1920];

            if((innerbid<<11)+tid     <seg_size) dstv[k+(innerbid<<11)+tid     ] = srcv[k+(innerbid<<11)+tid     ];
            if((innerbid<<11)+tid+128 <seg_size) dstv[k+(innerbid<<11)+tid+128 ] = srcv[k+(innerbid<<11)+tid+128 ];
            if((innerbid<<11)+tid+256 <seg_size) dstv[k+(innerbid<<11)+tid+256 ] = srcv[k+(innerbid<<11)+tid+256 ];
            if((innerbid<<11)+tid+384 <seg_size) dstv[k+(innerbid<<11)+tid+384 ] = srcv[k+(innerbid<<11)+tid+384 ];
            if((innerbid<<11)+tid+512 <seg_size) dstv[k+(innerbid<<11)+tid+512 ] = srcv[k+(innerbid<<11)+tid+512 ];
            if((innerbid<<11)+tid+640 <seg_size) dstv[k+(innerbid<<11)+tid+640 ] = srcv[k+(innerbid<<11)+tid+640 ];
            if((innerbid<<11)+tid+768 <seg_size) dstv[k+(innerbid<<11)+tid+768 ] = srcv[k+(innerbid<<11)+tid+768 ];
            if((innerbid<<11)+tid+896 <seg_size) dstv[k+(innerbid<<11)+tid+896 ] = srcv[k+(innerbid<<11)+tid+896 ];
            if((innerbid<<11)+tid+1024<seg_size) dstv[k+(innerbid<<11)+tid+1024] = srcv[k+(innerbid<<11)+tid+1024];
            if((innerbid<<11)+tid+1152<seg_size) dstv[k+(innerbid<<11)+tid+1152] = srcv[k+(innerbid<<11)+tid+1152];
            if((innerbid<<11)+tid+1280<seg_size) dstv[k+(innerbid<<11)+tid+1280] = srcv[k+(innerbid<<11)+tid+1280];
            if((innerbid<<11)+tid+1408<seg_size) dstv[k+(innerbid<<11)+tid+1408] = srcv[k+(innerbid<<11)+tid+1408];
            if((innerbid<<11)+tid+1536<seg_size) dstv[k+(innerbid<<11)+tid+1536] = srcv[k+(innerbid<<11)+tid+1536];
            if((innerbid<<11)+tid+1664<seg_size) dstv[k+(innerbid<<11)+tid+1664] = srcv[k+(innerbid<<11)+tid+1664];
            if((innerbid<<11)+tid+1792<seg_size) dstv[k+(innerbid<<11)+tid+1792] = srcv[k+(innerbid<<11)+tid+1792];
            if((innerbid<<11)+tid+1920<seg_size) dstv[k+(innerbid<<11)+tid+1920] = srcv[k+(innerbid<<11)+tid+1920];
        }
    }
}

template<class K, class T, class Offset>
void gen_grid_kern_r2049(
    K *keys_d, T *vals_d, K *keysB_d, T *valsB_d,
    const Offset *seg_begins_d, const Offset *seg_ends_d,
    const int *bin_d, const int bin_size, const int max_segsize,
    cudaStream_t stream)
{
    const int workloads_per_block = 2048;

    dim3 block_per_grid(1, 1, 1);
    block_per_grid.x = bin_size;
    block_per_grid.y = (max_segsize+workloads_per_block-1)/workloads_per_block;

    int threads_per_block = 512;
    kern_block_sort<<<block_per_grid, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        seg_begins_d, seg_ends_d, bin_d,
        workloads_per_block);

    std::swap(keys_d, keysB_d);
    std::swap(vals_d, valsB_d);
    int cnt_swaps = 1;

    threads_per_block = 128;
    for(int stride = 2048; // unit for already sorted
        stride < max_segsize;
        stride <<= 1)
    {
        kern_block_merge<<<block_per_grid, threads_per_block, 0, stream>>>(
            keys_d, vals_d, keysB_d, valsB_d,
            seg_begins_d, seg_ends_d, bin_d,
            stride, workloads_per_block);
        std::swap(keys_d, keysB_d);
        std::swap(vals_d, valsB_d);
        cnt_swaps++;
    }
    // std::cout << "cnt_swaps " << cnt_swaps << std::endl;

    if((cnt_swaps&1)) {
        std::swap(keys_d, keysB_d);
        std::swap(vals_d, valsB_d);
    }

    threads_per_block = 128;
    kern_copy<<<block_per_grid, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        seg_begins_d, seg_ends_d, bin_d,
        workloads_per_block);
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/12: bb_comput_l_keys.cuh
// RELATIVE PATH: src/bb_comput_l_keys.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_COMPUT_L_KEYS
#define _H_BB_COMPUT_L_KEYS

#include <limits>

#include "bb_exch_keys.cuh"
#include "bb_comput_common.cuh"

template<class K, class Offset>
__global__
void kern_block_sort(
    const K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,
    const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat)
    {
        const int tid = threadIdx.x;
        __shared__ K smem[2048];
        const int bit1 = (tid>>0)&0x1;
        const int bit2 = (tid>>1)&0x1;
        const int bit3 = (tid>>2)&0x1;
        const int bit4 = (tid>>3)&0x1;
        const int bit5 = (tid>>4)&0x1;
        const int warp_lane = threadIdx.x & 31;
        const int warp_id = threadIdx.x / 32;
        K rg_k0 ;
        K rg_k1 ;
        K rg_k2 ;
        K rg_k3 ;
        // int k;
        // int ext_seg_size;
        /*** codegen ***/
        int k = seg_begins[bin[bin_it]];
        k = k + (innerbid<<11);
        int inner_seg_size = min(seg_size-(innerbid<<11), 2048);
        /*** codegen ***/
        rg_k0  = (warp_lane+(warp_id<<7)+0   <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (warp_lane+(warp_id<<7)+32  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+32  ]:std::numeric_limits<K>::max();
        rg_k2  = (warp_lane+(warp_id<<7)+64  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+64  ]:std::numeric_limits<K>::max();
        rg_k3  = (warp_lane+(warp_id<<7)+96  <inner_seg_size)?key[k+warp_lane+(warp_id<<7)+96  ]:std::numeric_limits<K>::max();
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x7,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0xf,bit4);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x4,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1f,bit5);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x8,bit4);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x4,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );

        smem[(warp_id<<7)+(warp_lane<<2)+0 ] = rg_k0 ;
        smem[(warp_id<<7)+(warp_lane<<2)+1 ] = rg_k1 ;
        smem[(warp_id<<7)+(warp_lane<<2)+2 ] = rg_k2 ;
        smem[(warp_id<<7)+(warp_lane<<2)+3 ] = rg_k3 ;
        __syncthreads();
        // Merge in 4 steps
        int grp_start_wp_id;
        int grp_start_off;
        // int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (128 );
        rhs_len = (128 );
        gran = (warp_lane<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += (128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (256 );
        rhs_len = (256 );
        gran = (warp_lane<<2);
        gran += (warp_id&3)*128;
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (512 );
        rhs_len = (512 );
        gran = (warp_lane<<2);
        gran += (warp_id&7)*128;

        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        __syncthreads();
        // Store merged results back to shared memory

        smem[grp_start_off+gran+0 ] = rg_k0 ;
        smem[grp_start_off+gran+1 ] = rg_k1 ;
        smem[grp_start_off+gran+2 ] = rg_k2 ;
        smem[grp_start_off+gran+3 ] = rg_k3 ;
        __syncthreads();
        // Step 3
        grp_start_wp_id = ((warp_id>>4)<<4);
        grp_start_off = (grp_start_wp_id)*128;
        // tmp_wp_id = grp_start_wp_id;
        lhs_len = (1024);
        rhs_len = (1024);
        gran = (warp_lane<<2);
        gran += (warp_id&15)*128;

        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;

        tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;

        if((tid<<2)+0 <inner_seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <inner_seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <inner_seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <inner_seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
    }
}

template<class K, class Offset>
__global__
void kern_block_merge(
    const K *keys, K *keysB,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,
    const int stride, const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat && stride < seg_size)
    {
        const int tid = threadIdx.x;
        __shared__ K smem[128*16];
        const int k = seg_begins[bin[bin_it]];

        int loc_a, loc_b;
        int cnt_a, cnt_b;
        int coop = (stride<<1)>>11; // how many blocks coop
        int coop_bid = innerbid%coop;
        int l_gran, r_gran;
        loc_a = (innerbid/coop)*(stride<<1);
        cnt_a = min(stride, seg_size-loc_a);
        loc_b = min(loc_a + stride, seg_size);
        cnt_b = min(stride, seg_size-loc_b);
        l_gran = coop_bid<<11;
        r_gran = min((coop_bid+1)<<11, seg_size-loc_a);
        int l_s_a, l_s_b;
        int r_s_a, r_s_b;
        l_s_a = find_kth3(keys+k+loc_a, cnt_a, keys+k+loc_b, cnt_b, l_gran);
        l_s_b = l_gran - l_s_a;
        r_s_a = find_kth3(keys+k+loc_a, cnt_a, keys+k+loc_b, cnt_b, r_gran);
        r_s_b = r_gran - r_s_a;
        int l_st = 0;
        int l_cnt = r_s_a - l_s_a;
        if(l_s_a+tid     <r_s_a) smem[l_st+tid     ] = keys[k+loc_a+l_s_a+tid     ];
        if(l_s_a+tid+128 <r_s_a) smem[l_st+tid+128 ] = keys[k+loc_a+l_s_a+tid+128 ];
        if(l_s_a+tid+256 <r_s_a) smem[l_st+tid+256 ] = keys[k+loc_a+l_s_a+tid+256 ];
        if(l_s_a+tid+384 <r_s_a) smem[l_st+tid+384 ] = keys[k+loc_a+l_s_a+tid+384 ];
        if(l_s_a+tid+512 <r_s_a) smem[l_st+tid+512 ] = keys[k+loc_a+l_s_a+tid+512 ];
        if(l_s_a+tid+640 <r_s_a) smem[l_st+tid+640 ] = keys[k+loc_a+l_s_a+tid+640 ];
        if(l_s_a+tid+768 <r_s_a) smem[l_st+tid+768 ] = keys[k+loc_a+l_s_a+tid+768 ];
        if(l_s_a+tid+896 <r_s_a) smem[l_st+tid+896 ] = keys[k+loc_a+l_s_a+tid+896 ];
        if(l_s_a+tid+1024<r_s_a) smem[l_st+tid+1024] = keys[k+loc_a+l_s_a+tid+1024];
        if(l_s_a+tid+1152<r_s_a) smem[l_st+tid+1152] = keys[k+loc_a+l_s_a+tid+1152];
        if(l_s_a+tid+1280<r_s_a) smem[l_st+tid+1280] = keys[k+loc_a+l_s_a+tid+1280];
        if(l_s_a+tid+1408<r_s_a) smem[l_st+tid+1408] = keys[k+loc_a+l_s_a+tid+1408];
        if(l_s_a+tid+1536<r_s_a) smem[l_st+tid+1536] = keys[k+loc_a+l_s_a+tid+1536];
        if(l_s_a+tid+1664<r_s_a) smem[l_st+tid+1664] = keys[k+loc_a+l_s_a+tid+1664];
        if(l_s_a+tid+1792<r_s_a) smem[l_st+tid+1792] = keys[k+loc_a+l_s_a+tid+1792];
        if(l_s_a+tid+1920<r_s_a) smem[l_st+tid+1920] = keys[k+loc_a+l_s_a+tid+1920];
        int r_st = r_s_a - l_s_a;
        int r_cnt = r_s_b - l_s_b;
        if(l_s_b+tid     <r_s_b) smem[r_st+tid     ] = keys[k+loc_b+l_s_b+tid     ];
        if(l_s_b+tid+128 <r_s_b) smem[r_st+tid+128 ] = keys[k+loc_b+l_s_b+tid+128 ];
        if(l_s_b+tid+256 <r_s_b) smem[r_st+tid+256 ] = keys[k+loc_b+l_s_b+tid+256 ];
        if(l_s_b+tid+384 <r_s_b) smem[r_st+tid+384 ] = keys[k+loc_b+l_s_b+tid+384 ];
        if(l_s_b+tid+512 <r_s_b) smem[r_st+tid+512 ] = keys[k+loc_b+l_s_b+tid+512 ];
        if(l_s_b+tid+640 <r_s_b) smem[r_st+tid+640 ] = keys[k+loc_b+l_s_b+tid+640 ];
        if(l_s_b+tid+768 <r_s_b) smem[r_st+tid+768 ] = keys[k+loc_b+l_s_b+tid+768 ];
        if(l_s_b+tid+896 <r_s_b) smem[r_st+tid+896 ] = keys[k+loc_b+l_s_b+tid+896 ];
        if(l_s_b+tid+1024<r_s_b) smem[r_st+tid+1024] = keys[k+loc_b+l_s_b+tid+1024];
        if(l_s_b+tid+1152<r_s_b) smem[r_st+tid+1152] = keys[k+loc_b+l_s_b+tid+1152];
        if(l_s_b+tid+1280<r_s_b) smem[r_st+tid+1280] = keys[k+loc_b+l_s_b+tid+1280];
        if(l_s_b+tid+1408<r_s_b) smem[r_st+tid+1408] = keys[k+loc_b+l_s_b+tid+1408];
        if(l_s_b+tid+1536<r_s_b) smem[r_st+tid+1536] = keys[k+loc_b+l_s_b+tid+1536];
        if(l_s_b+tid+1664<r_s_b) smem[r_st+tid+1664] = keys[k+loc_b+l_s_b+tid+1664];
        if(l_s_b+tid+1792<r_s_b) smem[r_st+tid+1792] = keys[k+loc_b+l_s_b+tid+1792];
        if(l_s_b+tid+1920<r_s_b) smem[r_st+tid+1920] = keys[k+loc_b+l_s_b+tid+1920];
        __syncthreads();

        int gran = tid<<4;
        int s_a, s_b;
        bool p;
        K rg_k0 ;
        K rg_k1 ;
        K rg_k2 ;
        K rg_k3 ;
        K rg_k4 ;
        K rg_k5 ;
        K rg_k6 ;
        K rg_k7 ;
        K rg_k8 ;
        K rg_k9 ;
        K rg_k10;
        K rg_k11;
        K rg_k12;
        K rg_k13;
        K rg_k14;
        K rg_k15;
        K tmp_k0,tmp_k1;

        s_a = find_kth3(smem+l_st, l_cnt, smem+r_st, r_cnt, gran);
        s_b = gran - s_a;
        tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k0 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k1 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k2 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k3 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k4 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k5 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k6 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k7 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k8 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k9 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k10 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k11 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k12 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k13 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k14 = p ? tmp_k0 : tmp_k1;
        if(p) {
            ++s_a;
            tmp_k0 = (s_a < l_cnt)? smem[l_st+s_a]:std::numeric_limits<K>::max();
        } else {
            ++s_b;
            tmp_k1 = (s_b < r_cnt)? smem[r_st+s_b]:std::numeric_limits<K>::max();
        }
        p = (s_b >= r_cnt) || ((s_a < l_cnt) && (tmp_k0 <= tmp_k1));
        rg_k15 = p ? tmp_k0 : tmp_k1;

        int warp_id = threadIdx.x / 32;
        int lane_id = threadIdx.x % 32;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        if(lane_id&0x1) SWP_KEY(K, rg_k0 ,rg_k1 );
        if(lane_id&0x1) SWP_KEY(K, rg_k2 ,rg_k3 );
        if(lane_id&0x1) SWP_KEY(K, rg_k4 ,rg_k5 );
        if(lane_id&0x1) SWP_KEY(K, rg_k6 ,rg_k7 );
        if(lane_id&0x1) SWP_KEY(K, rg_k8 ,rg_k9 );
        if(lane_id&0x1) SWP_KEY(K, rg_k10,rg_k11);
        if(lane_id&0x1) SWP_KEY(K, rg_k12,rg_k13);
        if(lane_id&0x1) SWP_KEY(K, rg_k14,rg_k15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k4 , rg_k6 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k5 , rg_k7 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k8 , rg_k10);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k9 , rg_k11);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k12, rg_k14);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k13, rg_k15);
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k1 , rg_k5 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k6 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k3 , rg_k7 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k8 , rg_k12);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k9 , rg_k13);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k10, rg_k14);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k11, rg_k15);
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k1 , rg_k9 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k2 , rg_k10);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k3 , rg_k11);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k4 , rg_k12);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k5 , rg_k13);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k6 , rg_k14);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k7 , rg_k15);
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x10) SWP_KEY(K, rg_k2 , rg_k3 );
        if(lane_id&0x10) SWP_KEY(K, rg_k4 , rg_k5 );
        if(lane_id&0x10) SWP_KEY(K, rg_k6 , rg_k7 );
        if(lane_id&0x10) SWP_KEY(K, rg_k8 , rg_k9 );
        if(lane_id&0x10) SWP_KEY(K, rg_k10, rg_k11);
        if(lane_id&0x10) SWP_KEY(K, rg_k12, rg_k13);
        if(lane_id&0x10) SWP_KEY(K, rg_k14, rg_k15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);

        if((innerbid<<11)+(warp_id<<9)+0  +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+0  +lane_id] = rg_k0 ;
        if((innerbid<<11)+(warp_id<<9)+32 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+32 +lane_id] = rg_k2 ;
        if((innerbid<<11)+(warp_id<<9)+64 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+64 +lane_id] = rg_k4 ;
        if((innerbid<<11)+(warp_id<<9)+96 +lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+96 +lane_id] = rg_k6 ;
        if((innerbid<<11)+(warp_id<<9)+128+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+128+lane_id] = rg_k8 ;
        if((innerbid<<11)+(warp_id<<9)+160+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+160+lane_id] = rg_k10;
        if((innerbid<<11)+(warp_id<<9)+192+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+192+lane_id] = rg_k12;
        if((innerbid<<11)+(warp_id<<9)+224+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+224+lane_id] = rg_k14;
        if((innerbid<<11)+(warp_id<<9)+256+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+256+lane_id] = rg_k1 ;
        if((innerbid<<11)+(warp_id<<9)+288+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+288+lane_id] = rg_k3 ;
        if((innerbid<<11)+(warp_id<<9)+320+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+320+lane_id] = rg_k5 ;
        if((innerbid<<11)+(warp_id<<9)+352+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+352+lane_id] = rg_k7 ;
        if((innerbid<<11)+(warp_id<<9)+384+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+384+lane_id] = rg_k9 ;
        if((innerbid<<11)+(warp_id<<9)+416+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+416+lane_id] = rg_k11;
        if((innerbid<<11)+(warp_id<<9)+448+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+448+lane_id] = rg_k13;
        if((innerbid<<11)+(warp_id<<9)+480+lane_id<seg_size) keysB[k+(innerbid<<11)+(warp_id<<9)+480+lane_id] = rg_k15;
    }
}

template<class K, class Offset>
__global__
void kern_copy(
    const K *srck, K *dstk,
    const Offset *seg_begins, const Offset *seg_ends, const int *bin,
    const int workloads_per_block)
{
    const int bin_it = blockIdx.x;
    const int innerbid = blockIdx.y;

    const int seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
    const int blk_stat = (seg_size+workloads_per_block-1)/workloads_per_block;

    if(innerbid < blk_stat)
    {
        const int tid = threadIdx.x;
        int k = seg_begins[bin[bin_it]];
        int stride = upper_power_of_two(seg_size);
        int steps = log2(stride/2048);

        if((steps&1))
        {
            if((innerbid<<11)+tid     <seg_size) dstk[k+(innerbid<<11)+tid     ] = srck[k+(innerbid<<11)+tid     ];
            if((innerbid<<11)+tid+128 <seg_size) dstk[k+(innerbid<<11)+tid+128 ] = srck[k+(innerbid<<11)+tid+128 ];
            if((innerbid<<11)+tid+256 <seg_size) dstk[k+(innerbid<<11)+tid+256 ] = srck[k+(innerbid<<11)+tid+256 ];
            if((innerbid<<11)+tid+384 <seg_size) dstk[k+(innerbid<<11)+tid+384 ] = srck[k+(innerbid<<11)+tid+384 ];
            if((innerbid<<11)+tid+512 <seg_size) dstk[k+(innerbid<<11)+tid+512 ] = srck[k+(innerbid<<11)+tid+512 ];
            if((innerbid<<11)+tid+640 <seg_size) dstk[k+(innerbid<<11)+tid+640 ] = srck[k+(innerbid<<11)+tid+640 ];
            if((innerbid<<11)+tid+768 <seg_size) dstk[k+(innerbid<<11)+tid+768 ] = srck[k+(innerbid<<11)+tid+768 ];
            if((innerbid<<11)+tid+896 <seg_size) dstk[k+(innerbid<<11)+tid+896 ] = srck[k+(innerbid<<11)+tid+896 ];
            if((innerbid<<11)+tid+1024<seg_size) dstk[k+(innerbid<<11)+tid+1024] = srck[k+(innerbid<<11)+tid+1024];
            if((innerbid<<11)+tid+1152<seg_size) dstk[k+(innerbid<<11)+tid+1152] = srck[k+(innerbid<<11)+tid+1152];
            if((innerbid<<11)+tid+1280<seg_size) dstk[k+(innerbid<<11)+tid+1280] = srck[k+(innerbid<<11)+tid+1280];
            if((innerbid<<11)+tid+1408<seg_size) dstk[k+(innerbid<<11)+tid+1408] = srck[k+(innerbid<<11)+tid+1408];
            if((innerbid<<11)+tid+1536<seg_size) dstk[k+(innerbid<<11)+tid+1536] = srck[k+(innerbid<<11)+tid+1536];
            if((innerbid<<11)+tid+1664<seg_size) dstk[k+(innerbid<<11)+tid+1664] = srck[k+(innerbid<<11)+tid+1664];
            if((innerbid<<11)+tid+1792<seg_size) dstk[k+(innerbid<<11)+tid+1792] = srck[k+(innerbid<<11)+tid+1792];
            if((innerbid<<11)+tid+1920<seg_size) dstk[k+(innerbid<<11)+tid+1920] = srck[k+(innerbid<<11)+tid+1920];
        }
    }
}

template<class K, class Offset>
void gen_grid_kern_r2049(
    K * keys_d, K * keysB_d,
    const Offset *seg_begins_d, const Offset *seg_ends_d,
    const int *bin_d, const int bin_size, const int max_segsize,
    cudaStream_t stream)
{
    const int workloads_per_block = 2048;

    dim3 block_per_grid(1, 1, 1);
    block_per_grid.x = bin_size;
    block_per_grid.y = (max_segsize+workloads_per_block-1)/workloads_per_block;

    int threads_per_block = 512;
    kern_block_sort<<<block_per_grid, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        seg_begins_d, seg_ends_d, bin_d,
        workloads_per_block);

    std::swap(keys_d, keysB_d);
    int cnt_swaps = 1;

    threads_per_block = 128;
    for(int stride = 2048; // unit for already sorted
        stride < max_segsize;
        stride <<= 1)
    {
        kern_block_merge<<<block_per_grid, threads_per_block, 0, stream>>>(
            keys_d, keysB_d,
            seg_begins_d, seg_ends_d, bin_d,
            stride, workloads_per_block);
        std::swap(keys_d, keysB_d);
        cnt_swaps++;
    }
    // std::cout << "cnt_swaps " << cnt_swaps << std::endl;

    if((cnt_swaps&1))
        std::swap(keys_d, keysB_d);

    threads_per_block = 128;
    kern_copy<<<block_per_grid, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        seg_begins_d, seg_ends_d, bin_d,
        workloads_per_block);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/12: bb_comput_s.cuh
// RELATIVE PATH: src/bb_comput_s.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_COMPUT_S
#define _H_BB_COMPUT_S

#include <limits>

#include "bb_exch.cuh"
#include "bb_comput_common.cuh"

template<class K, class T, class Offset>
__global__
void gen_copy(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = gid;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        if(seg_size == 1)
        {
            keyB[k] = key[k];
            valB[k] = val[k];
        }
    }
}

/* block tcf subwarp coalesced quiet real_kern */
/*   256   1       2     false  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk256_wp2_tc1_r2_r2_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    int rg_v0 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        // sort 2 elements
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,
                   rg_v0 ,
                   0x1,bit1);
        if((tid<<0)+0 <seg_size) keyB[k+(tid<<0)+0 ] = rg_k0 ;
        if((tid<<0)+0 <seg_size) valB[k+(tid<<0)+0 ] = val[k+rg_v0 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   2       2     false  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_wp2_tc2_r3_r4_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    int rg_v0 ;
    int rg_v1 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+2   <seg_size)?key[k+tid+2   ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+2   <seg_size) rg_v1  = tid+2   ;
        // sort 4 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,
                   rg_v0 ,rg_v1 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
        if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
        if((tid<<1)+0 <seg_size) valB[k+(tid<<1)+0 ] = val[k+rg_v0 ];
        if((tid<<1)+1 <seg_size) valB[k+(tid<<1)+1 ] = val[k+rg_v1 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       2     false  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_wp2_tc4_r5_r8_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+2   <seg_size)?key[k+tid+2   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+4   <seg_size)?key[k+tid+4   ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+6   <seg_size)?key[k+tid+6   ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+2   <seg_size) rg_v1  = tid+2   ;
        if(tid+4   <seg_size) rg_v2  = tid+4   ;
        if(tid+6   <seg_size) rg_v3  = tid+6   ;
        // sort 8 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
        if((tid<<2)+0 <seg_size) valB[k+(tid<<2)+0 ] = val[k+rg_v0 ];
        if((tid<<2)+1 <seg_size) valB[k+(tid<<2)+1 ] = val[k+rg_v1 ];
        if((tid<<2)+2 <seg_size) valB[k+(tid<<2)+2 ] = val[k+rg_v2 ];
        if((tid<<2)+3 <seg_size) valB[k+(tid<<2)+3 ] = val[k+rg_v3 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       4      true  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_wp4_tc4_r9_r16_strd(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>2);
    const int tid = (threadIdx.x & 3);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int normalized_bin_size = (bin_size/8)*8;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+4   <seg_size)?key[k+tid+4   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+12  <seg_size)?key[k+tid+12  ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+4   <seg_size) rg_v1  = tid+4   ;
        if(tid+8   <seg_size) rg_v2  = tid+8   ;
        if(tid+12  <seg_size) rg_v3  = tid+12  ;
        // sort 16 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        if(lane_id&0x1 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x1 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x8 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x10) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        int kk;
        int ss;
        int base = (lane_id/16)*16;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 4 );
        ss = __shfl_sync(0xffffffff,seg_size, 4 );
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 12);
        ss = __shfl_sync(0xffffffff,seg_size, 12);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 20);
        ss = __shfl_sync(0xffffffff,seg_size, 20);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k3 ;
        kk = __shfl_sync(0xffffffff,k, 28);
        ss = __shfl_sync(0xffffffff,seg_size, 28);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k3 ;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if((lane_id>>4)==0&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v0 ];
        kk = __shfl_sync(0xffffffff,k, 4 );
        ss = __shfl_sync(0xffffffff,seg_size, 4 );
        if((lane_id>>4)==1&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v0 ];
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if((lane_id>>4)==0&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v2 ];
        kk = __shfl_sync(0xffffffff,k, 12);
        ss = __shfl_sync(0xffffffff,seg_size, 12);
        if((lane_id>>4)==1&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v2 ];
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if((lane_id>>4)==0&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v1 ];
        kk = __shfl_sync(0xffffffff,k, 20);
        ss = __shfl_sync(0xffffffff,seg_size, 20);
        if((lane_id>>4)==1&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v1 ];
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if((lane_id>>4)==0&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v3 ];
        kk = __shfl_sync(0xffffffff,k, 28);
        ss = __shfl_sync(0xffffffff,seg_size, 28);
        if((lane_id>>4)==1&lane_id-base<ss) valB[kk+lane_id-base] = val[kk+rg_v3 ];
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
        if((tid<<2)+0 <seg_size) valB[k+(tid<<2)+0 ] = val[k+rg_v0 ];
        if((tid<<2)+1 <seg_size) valB[k+(tid<<2)+1 ] = val[k+rg_v1 ];
        if((tid<<2)+2 <seg_size) valB[k+(tid<<2)+2 ] = val[k+rg_v2 ];
        if((tid<<2)+3 <seg_size) valB[k+(tid<<2)+3 ] = val[k+rg_v3 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       8      true  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_wp8_tc4_r17_r32_strd(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>3);
    const int tid = (threadIdx.x & 7);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int normalized_bin_size = (bin_size/4)*4;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+24  <seg_size)?key[k+tid+24  ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+8   <seg_size) rg_v1  = tid+8   ;
        if(tid+16  <seg_size) rg_v2  = tid+16  ;
        if(tid+24  <seg_size) rg_v3  = tid+24  ;
        // sort 32 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x7,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        if(lane_id&0x1 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x1 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x8 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x10) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k3 ;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v0 ];
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v2 ];
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v1 ];
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v3 ];
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
        if((tid<<2)+0 <seg_size) valB[k+(tid<<2)+0 ] = val[k+rg_v0 ];
        if((tid<<2)+1 <seg_size) valB[k+(tid<<2)+1 ] = val[k+rg_v1 ];
        if((tid<<2)+2 <seg_size) valB[k+(tid<<2)+2 ] = val[k+rg_v2 ];
        if((tid<<2)+3 <seg_size) valB[k+(tid<<2)+3 ] = val[k+rg_v3 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4      16      true  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_wp16_tc4_r33_r64_strd(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>4);
    const int tid = (threadIdx.x & 15);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int normalized_bin_size = (bin_size/2)*2;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+48  <seg_size)?key[k+tid+48  ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+16  <seg_size) rg_v1  = tid+16  ;
        if(tid+32  <seg_size) rg_v2  = tid+32  ;
        if(tid+48  <seg_size) rg_v3  = tid+48  ;
        // sort 64 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x7,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0xf,bit4);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x4,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        if(lane_id&0x1 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x1 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x4 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x8 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x10) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k3 ;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v0 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v2 ];
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v1 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v3 ];
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
        if((tid<<2)+0 <seg_size) valB[k+(tid<<2)+0 ] = val[k+rg_v0 ];
        if((tid<<2)+1 <seg_size) valB[k+(tid<<2)+1 ] = val[k+rg_v1 ];
        if((tid<<2)+2 <seg_size) valB[k+(tid<<2)+2 ] = val[k+rg_v2 ];
        if((tid<<2)+3 <seg_size) valB[k+(tid<<2)+3 ] = val[k+rg_v3 ];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   256  16       8      true  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk256_wp8_tc16_r65_r128_strd(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>3);
    const int tid = (threadIdx.x & 7);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    K rg_k4 ;
    K rg_k5 ;
    K rg_k6 ;
    K rg_k7 ;
    K rg_k8 ;
    K rg_k9 ;
    K rg_k10;
    K rg_k11;
    K rg_k12;
    K rg_k13;
    K rg_k14;
    K rg_k15;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int rg_v4 ;
    int rg_v5 ;
    int rg_v6 ;
    int rg_v7 ;
    int rg_v8 ;
    int rg_v9 ;
    int rg_v10;
    int rg_v11;
    int rg_v12;
    int rg_v13;
    int rg_v14;
    int rg_v15;
    int normalized_bin_size = (bin_size/4)*4;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+24  <seg_size)?key[k+tid+24  ]:std::numeric_limits<K>::max();
        rg_k4  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k5  = (tid+40  <seg_size)?key[k+tid+40  ]:std::numeric_limits<K>::max();
        rg_k6  = (tid+48  <seg_size)?key[k+tid+48  ]:std::numeric_limits<K>::max();
        rg_k7  = (tid+56  <seg_size)?key[k+tid+56  ]:std::numeric_limits<K>::max();
        rg_k8  = (tid+64  <seg_size)?key[k+tid+64  ]:std::numeric_limits<K>::max();
        rg_k9  = (tid+72  <seg_size)?key[k+tid+72  ]:std::numeric_limits<K>::max();
        rg_k10 = (tid+80  <seg_size)?key[k+tid+80  ]:std::numeric_limits<K>::max();
        rg_k11 = (tid+88  <seg_size)?key[k+tid+88  ]:std::numeric_limits<K>::max();
        rg_k12 = (tid+96  <seg_size)?key[k+tid+96  ]:std::numeric_limits<K>::max();
        rg_k13 = (tid+104 <seg_size)?key[k+tid+104 ]:std::numeric_limits<K>::max();
        rg_k14 = (tid+112 <seg_size)?key[k+tid+112 ]:std::numeric_limits<K>::max();
        rg_k15 = (tid+120 <seg_size)?key[k+tid+120 ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+8   <seg_size) rg_v1  = tid+8   ;
        if(tid+16  <seg_size) rg_v2  = tid+16  ;
        if(tid+24  <seg_size) rg_v3  = tid+24  ;
        if(tid+32  <seg_size) rg_v4  = tid+32  ;
        if(tid+40  <seg_size) rg_v5  = tid+40  ;
        if(tid+48  <seg_size) rg_v6  = tid+48  ;
        if(tid+56  <seg_size) rg_v7  = tid+56  ;
        if(tid+64  <seg_size) rg_v8  = tid+64  ;
        if(tid+72  <seg_size) rg_v9  = tid+72  ;
        if(tid+80  <seg_size) rg_v10 = tid+80  ;
        if(tid+88  <seg_size) rg_v11 = tid+88  ;
        if(tid+96  <seg_size) rg_v12 = tid+96  ;
        if(tid+104 <seg_size) rg_v13 = tid+104 ;
        if(tid+112 <seg_size) rg_v14 = tid+112 ;
        if(tid+120 <seg_size) rg_v15 = tid+120 ;
        // sort 128 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        CMP_SWP(K,rg_k4 ,rg_k7 ,int,rg_v4 ,rg_v7 );
        CMP_SWP(K,rg_k5 ,rg_k6 ,int,rg_v5 ,rg_v6 );
        CMP_SWP(K,rg_k8 ,rg_k11,int,rg_v8 ,rg_v11);
        CMP_SWP(K,rg_k9 ,rg_k10,int,rg_v9 ,rg_v10);
        CMP_SWP(K,rg_k12,rg_k15,int,rg_v12,rg_v15);
        CMP_SWP(K,rg_k13,rg_k14,int,rg_v13,rg_v14);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k7 ,int,rg_v0 ,rg_v7 );
        CMP_SWP(K,rg_k1 ,rg_k6 ,int,rg_v1 ,rg_v6 );
        CMP_SWP(K,rg_k2 ,rg_k5 ,int,rg_v2 ,rg_v5 );
        CMP_SWP(K,rg_k3 ,rg_k4 ,int,rg_v3 ,rg_v4 );
        CMP_SWP(K,rg_k8 ,rg_k15,int,rg_v8 ,rg_v15);
        CMP_SWP(K,rg_k9 ,rg_k14,int,rg_v9 ,rg_v14);
        CMP_SWP(K,rg_k10,rg_k13,int,rg_v10,rg_v13);
        CMP_SWP(K,rg_k11,rg_k12,int,rg_v11,rg_v12);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k10,int,rg_v8 ,rg_v10);
        CMP_SWP(K,rg_k9 ,rg_k11,int,rg_v9 ,rg_v11);
        CMP_SWP(K,rg_k12,rg_k14,int,rg_v12,rg_v14);
        CMP_SWP(K,rg_k13,rg_k15,int,rg_v13,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k15,int,rg_v0 ,rg_v15);
        CMP_SWP(K,rg_k1 ,rg_k14,int,rg_v1 ,rg_v14);
        CMP_SWP(K,rg_k2 ,rg_k13,int,rg_v2 ,rg_v13);
        CMP_SWP(K,rg_k3 ,rg_k12,int,rg_v3 ,rg_v12);
        CMP_SWP(K,rg_k4 ,rg_k11,int,rg_v4 ,rg_v11);
        CMP_SWP(K,rg_k5 ,rg_k10,int,rg_v5 ,rg_v10);
        CMP_SWP(K,rg_k6 ,rg_k9 ,int,rg_v6 ,rg_v9 );
        CMP_SWP(K,rg_k7 ,rg_k8 ,int,rg_v7 ,rg_v8 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k12,int,rg_v8 ,rg_v12);
        CMP_SWP(K,rg_k9 ,rg_k13,int,rg_v9 ,rg_v13);
        CMP_SWP(K,rg_k10,rg_k14,int,rg_v10,rg_v14);
        CMP_SWP(K,rg_k11,rg_k15,int,rg_v11,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k10,int,rg_v8 ,rg_v10);
        CMP_SWP(K,rg_k9 ,rg_k11,int,rg_v9 ,rg_v11);
        CMP_SWP(K,rg_k12,rg_k14,int,rg_v12,rg_v14);
        CMP_SWP(K,rg_k13,rg_k15,int,rg_v13,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k8 ,int,rg_v0 ,rg_v8 );
        CMP_SWP(K,rg_k1 ,rg_k9 ,int,rg_v1 ,rg_v9 );
        CMP_SWP(K,rg_k2 ,rg_k10,int,rg_v2 ,rg_v10);
        CMP_SWP(K,rg_k3 ,rg_k11,int,rg_v3 ,rg_v11);
        CMP_SWP(K,rg_k4 ,rg_k12,int,rg_v4 ,rg_v12);
        CMP_SWP(K,rg_k5 ,rg_k13,int,rg_v5 ,rg_v13);
        CMP_SWP(K,rg_k6 ,rg_k14,int,rg_v6 ,rg_v14);
        CMP_SWP(K,rg_k7 ,rg_k15,int,rg_v7 ,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k12,int,rg_v8 ,rg_v12);
        CMP_SWP(K,rg_k9 ,rg_k13,int,rg_v9 ,rg_v13);
        CMP_SWP(K,rg_k10,rg_k14,int,rg_v10,rg_v14);
        CMP_SWP(K,rg_k11,rg_k15,int,rg_v11,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k10,int,rg_v8 ,rg_v10);
        CMP_SWP(K,rg_k9 ,rg_k11,int,rg_v9 ,rg_v11);
        CMP_SWP(K,rg_k12,rg_k14,int,rg_v12,rg_v14);
        CMP_SWP(K,rg_k13,rg_k15,int,rg_v13,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k8 ,int,rg_v0 ,rg_v8 );
        CMP_SWP(K,rg_k1 ,rg_k9 ,int,rg_v1 ,rg_v9 );
        CMP_SWP(K,rg_k2 ,rg_k10,int,rg_v2 ,rg_v10);
        CMP_SWP(K,rg_k3 ,rg_k11,int,rg_v3 ,rg_v11);
        CMP_SWP(K,rg_k4 ,rg_k12,int,rg_v4 ,rg_v12);
        CMP_SWP(K,rg_k5 ,rg_k13,int,rg_v5 ,rg_v13);
        CMP_SWP(K,rg_k6 ,rg_k14,int,rg_v6 ,rg_v14);
        CMP_SWP(K,rg_k7 ,rg_k15,int,rg_v7 ,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k12,int,rg_v8 ,rg_v12);
        CMP_SWP(K,rg_k9 ,rg_k13,int,rg_v9 ,rg_v13);
        CMP_SWP(K,rg_k10,rg_k14,int,rg_v10,rg_v14);
        CMP_SWP(K,rg_k11,rg_k15,int,rg_v11,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k10,int,rg_v8 ,rg_v10);
        CMP_SWP(K,rg_k9 ,rg_k11,int,rg_v9 ,rg_v11);
        CMP_SWP(K,rg_k12,rg_k14,int,rg_v12,rg_v14);
        CMP_SWP(K,rg_k13,rg_k15,int,rg_v13,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x7,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   rg_v8 ,rg_v9 ,rg_v10,rg_v11,rg_v12,rg_v13,rg_v14,rg_v15,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k8 ,int,rg_v0 ,rg_v8 );
        CMP_SWP(K,rg_k1 ,rg_k9 ,int,rg_v1 ,rg_v9 );
        CMP_SWP(K,rg_k2 ,rg_k10,int,rg_v2 ,rg_v10);
        CMP_SWP(K,rg_k3 ,rg_k11,int,rg_v3 ,rg_v11);
        CMP_SWP(K,rg_k4 ,rg_k12,int,rg_v4 ,rg_v12);
        CMP_SWP(K,rg_k5 ,rg_k13,int,rg_v5 ,rg_v13);
        CMP_SWP(K,rg_k6 ,rg_k14,int,rg_v6 ,rg_v14);
        CMP_SWP(K,rg_k7 ,rg_k15,int,rg_v7 ,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k12,int,rg_v8 ,rg_v12);
        CMP_SWP(K,rg_k9 ,rg_k13,int,rg_v9 ,rg_v13);
        CMP_SWP(K,rg_k10,rg_k14,int,rg_v10,rg_v14);
        CMP_SWP(K,rg_k11,rg_k15,int,rg_v11,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k10,int,rg_v8 ,rg_v10);
        CMP_SWP(K,rg_k9 ,rg_k11,int,rg_v9 ,rg_v11);
        CMP_SWP(K,rg_k12,rg_k14,int,rg_v12,rg_v14);
        CMP_SWP(K,rg_k13,rg_k15,int,rg_v13,rg_v15);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        CMP_SWP(K,rg_k8 ,rg_k9 ,int,rg_v8 ,rg_v9 );
        CMP_SWP(K,rg_k10,rg_k11,int,rg_v10,rg_v11);
        CMP_SWP(K,rg_k12,rg_k13,int,rg_v12,rg_v13);
        CMP_SWP(K,rg_k14,rg_k15,int,rg_v14,rg_v15);
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x1 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x1 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x1 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x1 );
        if(lane_id&0x1 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x1 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        if(lane_id&0x1 ) SWP(K, rg_k4 , rg_k5 , int, rg_v4 , rg_v5 );
        if(lane_id&0x1 ) SWP(K, rg_k6 , rg_k7 , int, rg_v6 , rg_v7 );
        if(lane_id&0x1 ) SWP(K, rg_k8 , rg_k9 , int, rg_v8 , rg_v9 );
        if(lane_id&0x1 ) SWP(K, rg_k10, rg_k11, int, rg_v10, rg_v11);
        if(lane_id&0x1 ) SWP(K, rg_k12, rg_k13, int, rg_v12, rg_v13);
        if(lane_id&0x1 ) SWP(K, rg_k14, rg_k15, int, rg_v14, rg_v15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x1 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x1 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x1 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x2 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x2 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x2 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        if(lane_id&0x2 ) SWP(K, rg_k4 , rg_k6 , int, rg_v4 , rg_v6 );
        if(lane_id&0x2 ) SWP(K, rg_k5 , rg_k7 , int, rg_v5 , rg_v7 );
        if(lane_id&0x2 ) SWP(K, rg_k8 , rg_k10, int, rg_v8 , rg_v10);
        if(lane_id&0x2 ) SWP(K, rg_k9 , rg_k11, int, rg_v9 , rg_v11);
        if(lane_id&0x2 ) SWP(K, rg_k12, rg_k14, int, rg_v12, rg_v14);
        if(lane_id&0x2 ) SWP(K, rg_k13, rg_k15, int, rg_v13, rg_v15);
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x2 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x2 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x2 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x4 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x4 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x4 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k4 , int, rg_v0 , rg_v4 );
        if(lane_id&0x4 ) SWP(K, rg_k1 , rg_k5 , int, rg_v1 , rg_v5 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k6 , int, rg_v2 , rg_v6 );
        if(lane_id&0x4 ) SWP(K, rg_k3 , rg_k7 , int, rg_v3 , rg_v7 );
        if(lane_id&0x4 ) SWP(K, rg_k8 , rg_k12, int, rg_v8 , rg_v12);
        if(lane_id&0x4 ) SWP(K, rg_k9 , rg_k13, int, rg_v9 , rg_v13);
        if(lane_id&0x4 ) SWP(K, rg_k10, rg_k14, int, rg_v10, rg_v14);
        if(lane_id&0x4 ) SWP(K, rg_k11, rg_k15, int, rg_v11, rg_v15);
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x4 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x4 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x4 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x4 );
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_v8  = __shfl_xor_sync(0xffffffff,rg_v8 , 0x8 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x8 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x8 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x8 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x8 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x8 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x8 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k8 , int, rg_v0 , rg_v8 );
        if(lane_id&0x8 ) SWP(K, rg_k1 , rg_k9 , int, rg_v1 , rg_v9 );
        if(lane_id&0x8 ) SWP(K, rg_k2 , rg_k10, int, rg_v2 , rg_v10);
        if(lane_id&0x8 ) SWP(K, rg_k3 , rg_k11, int, rg_v3 , rg_v11);
        if(lane_id&0x8 ) SWP(K, rg_k4 , rg_k12, int, rg_v4 , rg_v12);
        if(lane_id&0x8 ) SWP(K, rg_k5 , rg_k13, int, rg_v5 , rg_v13);
        if(lane_id&0x8 ) SWP(K, rg_k6 , rg_k14, int, rg_v6 , rg_v14);
        if(lane_id&0x8 ) SWP(K, rg_k7 , rg_k15, int, rg_v7 , rg_v15);
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_v8  = __shfl_xor_sync(0xffffffff,rg_v8 , 0x8 );
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x8 );
        rg_v10 = __shfl_xor_sync(0xffffffff,rg_v10, 0x8 );
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x8 );
        rg_v12 = __shfl_xor_sync(0xffffffff,rg_v12, 0x8 );
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x8 );
        rg_v14 = __shfl_xor_sync(0xffffffff,rg_v14, 0x8 );
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x10);
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x10);
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x10);
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x10) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        if(lane_id&0x10) SWP(K, rg_k4 , rg_k5 , int, rg_v4 , rg_v5 );
        if(lane_id&0x10) SWP(K, rg_k6 , rg_k7 , int, rg_v6 , rg_v7 );
        if(lane_id&0x10) SWP(K, rg_k8 , rg_k9 , int, rg_v8 , rg_v9 );
        if(lane_id&0x10) SWP(K, rg_k10, rg_k11, int, rg_v10, rg_v11);
        if(lane_id&0x10) SWP(K, rg_k12, rg_k13, int, rg_v12, rg_v13);
        if(lane_id&0x10) SWP(K, rg_k14, rg_k15, int, rg_v14, rg_v15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        rg_v9  = __shfl_xor_sync(0xffffffff,rg_v9 , 0x10);
        rg_v11 = __shfl_xor_sync(0xffffffff,rg_v11, 0x10);
        rg_v13 = __shfl_xor_sync(0xffffffff,rg_v13, 0x10);
        rg_v15 = __shfl_xor_sync(0xffffffff,rg_v15, 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k2 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k4 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k6 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k8 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k10;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k12;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k14;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k3 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k5 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k7 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k9 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k11;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k13;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k15;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v0 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v2 ];
        if(lane_id+64 <ss) valB[kk+lane_id+64 ] = val[kk+rg_v4 ];
        if(lane_id+96 <ss) valB[kk+lane_id+96 ] = val[kk+rg_v6 ];
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v8 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v10];
        if(lane_id+64 <ss) valB[kk+lane_id+64 ] = val[kk+rg_v12];
        if(lane_id+96 <ss) valB[kk+lane_id+96 ] = val[kk+rg_v14];
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v1 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v3 ];
        if(lane_id+64 <ss) valB[kk+lane_id+64 ] = val[kk+rg_v5 ];
        if(lane_id+96 <ss) valB[kk+lane_id+96 ] = val[kk+rg_v7 ];
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v9 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v11];
        if(lane_id+64 <ss) valB[kk+lane_id+64 ] = val[kk+rg_v13];
        if(lane_id+96 <ss) valB[kk+lane_id+96 ] = val[kk+rg_v15];
    } else if(bin_it < bin_size) {
        if((tid<<4)+0 <seg_size) keyB[k+(tid<<4)+0 ] = rg_k0 ;
        if((tid<<4)+1 <seg_size) keyB[k+(tid<<4)+1 ] = rg_k1 ;
        if((tid<<4)+2 <seg_size) keyB[k+(tid<<4)+2 ] = rg_k2 ;
        if((tid<<4)+3 <seg_size) keyB[k+(tid<<4)+3 ] = rg_k3 ;
        if((tid<<4)+4 <seg_size) keyB[k+(tid<<4)+4 ] = rg_k4 ;
        if((tid<<4)+5 <seg_size) keyB[k+(tid<<4)+5 ] = rg_k5 ;
        if((tid<<4)+6 <seg_size) keyB[k+(tid<<4)+6 ] = rg_k6 ;
        if((tid<<4)+7 <seg_size) keyB[k+(tid<<4)+7 ] = rg_k7 ;
        if((tid<<4)+8 <seg_size) keyB[k+(tid<<4)+8 ] = rg_k8 ;
        if((tid<<4)+9 <seg_size) keyB[k+(tid<<4)+9 ] = rg_k9 ;
        if((tid<<4)+10<seg_size) keyB[k+(tid<<4)+10] = rg_k10;
        if((tid<<4)+11<seg_size) keyB[k+(tid<<4)+11] = rg_k11;
        if((tid<<4)+12<seg_size) keyB[k+(tid<<4)+12] = rg_k12;
        if((tid<<4)+13<seg_size) keyB[k+(tid<<4)+13] = rg_k13;
        if((tid<<4)+14<seg_size) keyB[k+(tid<<4)+14] = rg_k14;
        if((tid<<4)+15<seg_size) keyB[k+(tid<<4)+15] = rg_k15;
        if((tid<<4)+0 <seg_size) valB[k+(tid<<4)+0 ] = val[k+rg_v0 ];
        if((tid<<4)+1 <seg_size) valB[k+(tid<<4)+1 ] = val[k+rg_v1 ];
        if((tid<<4)+2 <seg_size) valB[k+(tid<<4)+2 ] = val[k+rg_v2 ];
        if((tid<<4)+3 <seg_size) valB[k+(tid<<4)+3 ] = val[k+rg_v3 ];
        if((tid<<4)+4 <seg_size) valB[k+(tid<<4)+4 ] = val[k+rg_v4 ];
        if((tid<<4)+5 <seg_size) valB[k+(tid<<4)+5 ] = val[k+rg_v5 ];
        if((tid<<4)+6 <seg_size) valB[k+(tid<<4)+6 ] = val[k+rg_v6 ];
        if((tid<<4)+7 <seg_size) valB[k+(tid<<4)+7 ] = val[k+rg_v7 ];
        if((tid<<4)+8 <seg_size) valB[k+(tid<<4)+8 ] = val[k+rg_v8 ];
        if((tid<<4)+9 <seg_size) valB[k+(tid<<4)+9 ] = val[k+rg_v9 ];
        if((tid<<4)+10<seg_size) valB[k+(tid<<4)+10] = val[k+rg_v10];
        if((tid<<4)+11<seg_size) valB[k+(tid<<4)+11] = val[k+rg_v11];
        if((tid<<4)+12<seg_size) valB[k+(tid<<4)+12] = val[k+rg_v12];
        if((tid<<4)+13<seg_size) valB[k+(tid<<4)+13] = val[k+rg_v13];
        if((tid<<4)+14<seg_size) valB[k+(tid<<4)+14] = val[k+rg_v14];
        if((tid<<4)+15<seg_size) valB[k+(tid<<4)+15] = val[k+rg_v15];
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   256   8      32      true  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk256_wp32_tc8_r129_r256_strd(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>5);
    const int tid = (threadIdx.x & 31);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    K rg_k4 ;
    K rg_k5 ;
    K rg_k6 ;
    K rg_k7 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int rg_v4 ;
    int rg_v5 ;
    int rg_v6 ;
    int rg_v7 ;
    int normalized_bin_size = (bin_size/1)*1;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+64  <seg_size)?key[k+tid+64  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+96  <seg_size)?key[k+tid+96  ]:std::numeric_limits<K>::max();
        rg_k4  = (tid+128 <seg_size)?key[k+tid+128 ]:std::numeric_limits<K>::max();
        rg_k5  = (tid+160 <seg_size)?key[k+tid+160 ]:std::numeric_limits<K>::max();
        rg_k6  = (tid+192 <seg_size)?key[k+tid+192 ]:std::numeric_limits<K>::max();
        rg_k7  = (tid+224 <seg_size)?key[k+tid+224 ]:std::numeric_limits<K>::max();
        if(tid+0   <seg_size) rg_v0  = tid+0   ;
        if(tid+32  <seg_size) rg_v1  = tid+32  ;
        if(tid+64  <seg_size) rg_v2  = tid+64  ;
        if(tid+96  <seg_size) rg_v3  = tid+96  ;
        if(tid+128 <seg_size) rg_v4  = tid+128 ;
        if(tid+160 <seg_size) rg_v5  = tid+160 ;
        if(tid+192 <seg_size) rg_v6  = tid+192 ;
        if(tid+224 <seg_size) rg_v7  = tid+224 ;
        // sort 256 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
        CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
        CMP_SWP(K,rg_k4 ,rg_k7 ,int,rg_v4 ,rg_v7 );
        CMP_SWP(K,rg_k5 ,rg_k6 ,int,rg_v5 ,rg_v6 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k7 ,int,rg_v0 ,rg_v7 );
        CMP_SWP(K,rg_k1 ,rg_k6 ,int,rg_v1 ,rg_v6 );
        CMP_SWP(K,rg_k2 ,rg_k5 ,int,rg_v2 ,rg_v5 );
        CMP_SWP(K,rg_k3 ,rg_k4 ,int,rg_v3 ,rg_v4 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x3,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x7,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0xf,bit4);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x4,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
        // exch_intxn: generate exch_intxn()
        exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1f,bit5);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x8,bit4);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x4,bit3);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x2,bit2);
        // exch_paral: generate exch_paral()
        exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                   rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,rg_v4 ,rg_v5 ,rg_v6 ,rg_v7 ,
                   0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k4 ,int,rg_v0 ,rg_v4 );
        CMP_SWP(K,rg_k1 ,rg_k5 ,int,rg_v1 ,rg_v5 );
        CMP_SWP(K,rg_k2 ,rg_k6 ,int,rg_v2 ,rg_v6 );
        CMP_SWP(K,rg_k3 ,rg_k7 ,int,rg_v3 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
        CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k6 ,int,rg_v4 ,rg_v6 );
        CMP_SWP(K,rg_k5 ,rg_k7 ,int,rg_v5 ,rg_v7 );
        // exch_paral: switch to exch_local()
        CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        CMP_SWP(K,rg_k4 ,rg_k5 ,int,rg_v4 ,rg_v5 );
        CMP_SWP(K,rg_k6 ,rg_k7 ,int,rg_v6 ,rg_v7 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        if(lane_id&0x1 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x1 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        if(lane_id&0x1 ) SWP(K, rg_k4 , rg_k5 , int, rg_v4 , rg_v5 );
        if(lane_id&0x1 ) SWP(K, rg_k6 , rg_k7 , int, rg_v6 , rg_v7 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x1 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x1 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x1 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        if(lane_id&0x2 ) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x2 ) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        if(lane_id&0x2 ) SWP(K, rg_k4 , rg_k6 , int, rg_v4 , rg_v6 );
        if(lane_id&0x2 ) SWP(K, rg_k5 , rg_k7 , int, rg_v5 , rg_v7 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x2 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x2 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x2 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        if(lane_id&0x4 ) SWP(K, rg_k0 , rg_k4 , int, rg_v0 , rg_v4 );
        if(lane_id&0x4 ) SWP(K, rg_k1 , rg_k5 , int, rg_v1 , rg_v5 );
        if(lane_id&0x4 ) SWP(K, rg_k2 , rg_k6 , int, rg_v2 , rg_v6 );
        if(lane_id&0x4 ) SWP(K, rg_k3 , rg_k7 , int, rg_v3 , rg_v7 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_v4  = __shfl_xor_sync(0xffffffff,rg_v4 , 0x4 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x4 );
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x4 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x4 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x8 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x8 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x8 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x8 );
        if(lane_id&0x8 ) SWP(K, rg_k0 , rg_k1 , int, rg_v0 , rg_v1 );
        if(lane_id&0x8 ) SWP(K, rg_k2 , rg_k3 , int, rg_v2 , rg_v3 );
        if(lane_id&0x8 ) SWP(K, rg_k4 , rg_k5 , int, rg_v4 , rg_v5 );
        if(lane_id&0x8 ) SWP(K, rg_k6 , rg_k7 , int, rg_v6 , rg_v7 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x8 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x8 );
        rg_v1  = __shfl_xor_sync(0xffffffff,rg_v1 , 0x8 );
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x8 );
        rg_v5  = __shfl_xor_sync(0xffffffff,rg_v5 , 0x8 );
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x8 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        if(lane_id&0x10) SWP(K, rg_k0 , rg_k2 , int, rg_v0 , rg_v2 );
        if(lane_id&0x10) SWP(K, rg_k1 , rg_k3 , int, rg_v1 , rg_v3 );
        if(lane_id&0x10) SWP(K, rg_k4 , rg_k6 , int, rg_v4 , rg_v6 );
        if(lane_id&0x10) SWP(K, rg_k5 , rg_k7 , int, rg_v5 , rg_v7 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_v2  = __shfl_xor_sync(0xffffffff,rg_v2 , 0x10);
        rg_v3  = __shfl_xor_sync(0xffffffff,rg_v3 , 0x10);
        rg_v6  = __shfl_xor_sync(0xffffffff,rg_v6 , 0x10);
        rg_v7  = __shfl_xor_sync(0xffffffff,rg_v7 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k4 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k1 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k5 ;
        if(lane_id+128<ss) keyB[kk+lane_id+128] = rg_k2 ;
        if(lane_id+160<ss) keyB[kk+lane_id+160] = rg_k6 ;
        if(lane_id+192<ss) keyB[kk+lane_id+192] = rg_k3 ;
        if(lane_id+224<ss) keyB[kk+lane_id+224] = rg_k7 ;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) valB[kk+lane_id+0  ] = val[kk+rg_v0 ];
        if(lane_id+32 <ss) valB[kk+lane_id+32 ] = val[kk+rg_v4 ];
        if(lane_id+64 <ss) valB[kk+lane_id+64 ] = val[kk+rg_v1 ];
        if(lane_id+96 <ss) valB[kk+lane_id+96 ] = val[kk+rg_v5 ];
        if(lane_id+128<ss) valB[kk+lane_id+128] = val[kk+rg_v2 ];
        if(lane_id+160<ss) valB[kk+lane_id+160] = val[kk+rg_v6 ];
        if(lane_id+192<ss) valB[kk+lane_id+192] = val[kk+rg_v3 ];
        if(lane_id+224<ss) valB[kk+lane_id+224] = val[kk+rg_v7 ];
    } else if(bin_it < bin_size) {
        if((tid<<3)+0 <seg_size) keyB[k+(tid<<3)+0 ] = rg_k0 ;
        if((tid<<3)+1 <seg_size) keyB[k+(tid<<3)+1 ] = rg_k1 ;
        if((tid<<3)+2 <seg_size) keyB[k+(tid<<3)+2 ] = rg_k2 ;
        if((tid<<3)+3 <seg_size) keyB[k+(tid<<3)+3 ] = rg_k3 ;
        if((tid<<3)+4 <seg_size) keyB[k+(tid<<3)+4 ] = rg_k4 ;
        if((tid<<3)+5 <seg_size) keyB[k+(tid<<3)+5 ] = rg_k5 ;
        if((tid<<3)+6 <seg_size) keyB[k+(tid<<3)+6 ] = rg_k6 ;
        if((tid<<3)+7 <seg_size) keyB[k+(tid<<3)+7 ] = rg_k7 ;
        if((tid<<3)+0 <seg_size) valB[k+(tid<<3)+0 ] = val[k+rg_v0 ];
        if((tid<<3)+1 <seg_size) valB[k+(tid<<3)+1 ] = val[k+rg_v1 ];
        if((tid<<3)+2 <seg_size) valB[k+(tid<<3)+2 ] = val[k+rg_v2 ];
        if((tid<<3)+3 <seg_size) valB[k+(tid<<3)+3 ] = val[k+rg_v3 ];
        if((tid<<3)+4 <seg_size) valB[k+(tid<<3)+4 ] = val[k+rg_v4 ];
        if((tid<<3)+5 <seg_size) valB[k+(tid<<3)+5 ] = val[k+rg_v5 ];
        if((tid<<3)+6 <seg_size) valB[k+(tid<<3)+6 ] = val[k+rg_v6 ];
        if((tid<<3)+7 <seg_size) valB[k+(tid<<3)+7 ] = val[k+rg_v7 ];
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   128    2    4  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk128_tc4_r257_r512_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[512];
    __shared__ int tmem[512];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            rg_v0 = (warp_id<<6)+tid1+0   ;
            rg_v1 = (warp_id<<6)+tid1+32  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            if(sml_len+tid1+(big_warp_id<<7)+0   <seg_size) rg_v0  = sml_len+tid1+(big_warp_id<<7)+0   ;
            if(sml_len+tid1+(big_warp_id<<7)+32  <seg_size) rg_v1  = sml_len+tid1+(big_warp_id<<7)+32  ;
            if(sml_len+tid1+(big_warp_id<<7)+64  <seg_size) rg_v2  = sml_len+tid1+(big_warp_id<<7)+64  ;
            if(sml_len+tid1+(big_warp_id<<7)+96  <seg_size) rg_v3  = sml_len+tid1+(big_warp_id<<7)+96  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
            CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
            tmem[(warp_id<<6)+(tid1<<1)+0 ] = rg_v0 ;
            tmem[(warp_id<<6)+(tid1<<1)+1 ] = rg_v1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_v0 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_v1 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_v2 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Merge in 2 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        int tmp_v0;
        int tmp_v1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
            if((tid<<1)+0 <seg_size) valB[k+(tid<<1)+0 ] = val[k+rg_v0 ];
            if((tid<<1)+1 <seg_size) valB[k+(tid<<1)+1 ] = val[k+rg_v1 ];
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
            if((tid<<2)+0 -sml_len<seg_size) valB[k+(tid<<2)+0 -sml_len] = val[k+rg_v0 ];
            if((tid<<2)+1 -sml_len<seg_size) valB[k+(tid<<2)+1 -sml_len] = val[k+rg_v1 ];
            if((tid<<2)+2 -sml_len<seg_size) valB[k+(tid<<2)+2 -sml_len] = val[k+rg_v2 ];
            if((tid<<2)+3 -sml_len<seg_size) valB[k+(tid<<2)+3 -sml_len] = val[k+rg_v3 ];
        }
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   256    2    4  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk256_tc4_r513_r1024_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[1024];
    __shared__ int tmem[1024];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            rg_v0 = (warp_id<<6)+tid1+0   ;
            rg_v1 = (warp_id<<6)+tid1+32  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            if(sml_len+tid1+(big_warp_id<<7)+0   <seg_size) rg_v0  = sml_len+tid1+(big_warp_id<<7)+0   ;
            if(sml_len+tid1+(big_warp_id<<7)+32  <seg_size) rg_v1  = sml_len+tid1+(big_warp_id<<7)+32  ;
            if(sml_len+tid1+(big_warp_id<<7)+64  <seg_size) rg_v2  = sml_len+tid1+(big_warp_id<<7)+64  ;
            if(sml_len+tid1+(big_warp_id<<7)+96  <seg_size) rg_v3  = sml_len+tid1+(big_warp_id<<7)+96  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
            CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
            tmem[(warp_id<<6)+(tid1<<1)+0 ] = rg_v0 ;
            tmem[(warp_id<<6)+(tid1<<1)+1 ] = rg_v1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_v0 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_v1 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_v2 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Merge in 3 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        int tmp_v0;
        int tmp_v1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&7)==0){
            gran += 0;
        }
        if((warp_id&7)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&7)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&7)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&7)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&7)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&7)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&7)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
            if((tid<<1)+0 <seg_size) valB[k+(tid<<1)+0 ] = val[k+rg_v0 ];
            if((tid<<1)+1 <seg_size) valB[k+(tid<<1)+1 ] = val[k+rg_v1 ];
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
            if((tid<<2)+0 -sml_len<seg_size) valB[k+(tid<<2)+0 -sml_len] = val[k+rg_v0 ];
            if((tid<<2)+1 -sml_len<seg_size) valB[k+(tid<<2)+1 -sml_len] = val[k+rg_v1 ];
            if((tid<<2)+2 -sml_len<seg_size) valB[k+(tid<<2)+2 -sml_len] = val[k+rg_v2 ];
            if((tid<<2)+3 -sml_len<seg_size) valB[k+(tid<<2)+3 -sml_len] = val[k+rg_v3 ];
        }
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   512    2    4  true      true */
template<class K, class T, class Offset>
__global__
void gen_bk512_tc4_r1025_r2048_orig(
    K *key, T *val, K *keyB, T *valB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[2048];
    __shared__ int tmem[2048];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int rg_v0 ;
    int rg_v1 ;
    int rg_v2 ;
    int rg_v3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            rg_v0 = (warp_id<<6)+tid1+0   ;
            rg_v1 = (warp_id<<6)+tid1+32  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,
                       rg_v0 ,rg_v1 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            if(sml_len+tid1+(big_warp_id<<7)+0   <seg_size) rg_v0  = sml_len+tid1+(big_warp_id<<7)+0   ;
            if(sml_len+tid1+(big_warp_id<<7)+32  <seg_size) rg_v1  = sml_len+tid1+(big_warp_id<<7)+32  ;
            if(sml_len+tid1+(big_warp_id<<7)+64  <seg_size) rg_v2  = sml_len+tid1+(big_warp_id<<7)+64  ;
            if(sml_len+tid1+(big_warp_id<<7)+96  <seg_size) rg_v3  = sml_len+tid1+(big_warp_id<<7)+96  ;
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k3 ,int,rg_v0 ,rg_v3 );
            CMP_SWP(K,rg_k1 ,rg_k2 ,int,rg_v1 ,rg_v2 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x3,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x7,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0xf,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
            // exch_intxn: generate exch_intxn()
            exch_intxn(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1f,bit5);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x8,bit4);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x4,bit3);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x2,bit2);
            // exch_paral: generate exch_paral()
            exch_paral(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                       rg_v0 ,rg_v1 ,rg_v2 ,rg_v3 ,
                       0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k2 ,int,rg_v0 ,rg_v2 );
            CMP_SWP(K,rg_k1 ,rg_k3 ,int,rg_v1 ,rg_v3 );
            // exch_paral: switch to exch_local()
            CMP_SWP(K,rg_k0 ,rg_k1 ,int,rg_v0 ,rg_v1 );
            CMP_SWP(K,rg_k2 ,rg_k3 ,int,rg_v2 ,rg_v3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
            tmem[(warp_id<<6)+(tid1<<1)+0 ] = rg_v0 ;
            tmem[(warp_id<<6)+(tid1<<1)+1 ] = rg_v1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_v0 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_v1 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_v2 ;
            tmem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Merge in 4 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        int tmp_v0;
        int tmp_v1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&7)==0){
            gran += 0;
        }
        if((warp_id&7)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&7)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&7)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&7)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&7)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&7)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&7)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
            tmem[grp_start_off+gran+0 ] = rg_v0 ;
            tmem[grp_start_off+gran+1 ] = rg_v1 ;
            tmem[grp_start_off+gran+2 ] = rg_v2 ;
            tmem[grp_start_off+gran+3 ] = rg_v3 ;
        }
        __syncthreads();
        // Step 3
        grp_start_wp_id = ((warp_id>>4)<<4);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 )+
                  ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+8<sml_wp)?64  :128 )+
                  ((tmp_wp_id+9<sml_wp)?64  :128 )+
                  ((tmp_wp_id+10<sml_wp)?64  :128 )+
                  ((tmp_wp_id+11<sml_wp)?64  :128 )+
                  ((tmp_wp_id+12<sml_wp)?64  :128 )+
                  ((tmp_wp_id+13<sml_wp)?64  :128 )+
                  ((tmp_wp_id+14<sml_wp)?64  :128 )+
                  ((tmp_wp_id+15<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&15)==0){
            gran += 0;
        }
        if((warp_id&15)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&15)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&15)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&15)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&15)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&15)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&15)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        if((warp_id&15)==8){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 );
        }
        if((warp_id&15)==9){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 );
        }
        if((warp_id&15)==10){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 );
        }
        if((warp_id&15)==11){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 );
        }
        if((warp_id&15)==12){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 );
        }
        if((warp_id&15)==13){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 );
        }
        if((warp_id&15)==14){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 )+
                    ((tmp_wp_id+13<sml_wp)?64  :128 );
        }
        if((warp_id&15)==15){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 )+
                    ((tmp_wp_id+13<sml_wp)?64  :128 )+
                    ((tmp_wp_id+14<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            if(s_a<lhs_len        ) tmp_v0 = tmem[grp_start_off+s_a];
            if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            rg_v0 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            rg_v1 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            rg_v2 = p ? tmp_v0 : tmp_v1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
                if(s_a<lhs_len) tmp_v0 = tmem[grp_start_off+s_a];
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
                if(s_b<lhs_len+rhs_len) tmp_v1 = tmem[grp_start_off+s_b];
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
            rg_v3 = p ? tmp_v0 : tmp_v1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
            if((tid<<1)+0 <seg_size) valB[k+(tid<<1)+0 ] = val[k+rg_v0 ];
            if((tid<<1)+1 <seg_size) valB[k+(tid<<1)+1 ] = val[k+rg_v1 ];
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
            if((tid<<2)+0 -sml_len<seg_size) valB[k+(tid<<2)+0 -sml_len] = val[k+rg_v0 ];
            if((tid<<2)+1 -sml_len<seg_size) valB[k+(tid<<2)+1 -sml_len] = val[k+rg_v1 ];
            if((tid<<2)+2 -sml_len<seg_size) valB[k+(tid<<2)+2 -sml_len] = val[k+rg_v2 ];
            if((tid<<2)+3 -sml_len<seg_size) valB[k+(tid<<2)+3 -sml_len] = val[k+rg_v3 ];
        }
    }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/12: bb_comput_s_keys.cuh
// RELATIVE PATH: src/bb_comput_s_keys.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_COMPUT_S_KEYS
#define _H_BB_COMPUT_S_KEYS

#include <limits>

#include "bb_exch_keys.cuh"
#include "bb_comput_common.cuh"

template<class K, class Offset>
__global__
void gen_copy(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = gid;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        if(seg_size == 1)
        {
            keyB[k] = key[k];
        }
    }
}

/* block tcf subwarp coalesced quiet real_kern */
/*   256   1       2     false  true      true */
template<class K, class Offset>
__global__
void gen_bk256_wp2_tc1_r2_r2_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        // sort 2 elements
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,
                        0x1,bit1);
        if((tid<<0)+0 <seg_size) keyB[k+(tid<<0)+0 ] = rg_k0 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   2       2     false  true      true */
template<class K, class Offset>
__global__
void gen_bk128_wp2_tc2_r3_r4_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+2   <seg_size)?key[k+tid+2   ]:std::numeric_limits<K>::max();
        // sort 4 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
        if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       2     false  true      true */
template<class K, class Offset>
__global__
void gen_bk128_wp2_tc4_r5_r8_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>1);
    const int tid = (threadIdx.x & 1);
    const int bit1 = (tid>>0)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+2   <seg_size)?key[k+tid+2   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+4   <seg_size)?key[k+tid+4   ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+6   <seg_size)?key[k+tid+6   ]:std::numeric_limits<K>::max();
        // sort 8 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       4      true  true      true */
template<class K, class Offset>
__global__
void gen_bk128_wp4_tc4_r9_r16_strd(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>2);
    const int tid = (threadIdx.x & 3);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int normalized_bin_size = (bin_size/8)*8;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+4   <seg_size)?key[k+tid+4   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+12  <seg_size)?key[k+tid+12  ]:std::numeric_limits<K>::max();
        // sort 16 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x10) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        int kk;
        int ss;
        int base = (lane_id/16)*16;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 4 );
        ss = __shfl_sync(0xffffffff,seg_size, 4 );
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 12);
        ss = __shfl_sync(0xffffffff,seg_size, 12);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 20);
        ss = __shfl_sync(0xffffffff,seg_size, 20);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if((lane_id>>4)==0&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k3 ;
        kk = __shfl_sync(0xffffffff,k, 28);
        ss = __shfl_sync(0xffffffff,seg_size, 28);
        if((lane_id>>4)==1&&lane_id-base<ss) keyB[kk+lane_id-base] = rg_k3 ;
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4       8      true  true      true */
template<class K, class Offset>
__global__
void gen_bk128_wp8_tc4_r17_r32_strd(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>3);
    const int tid = (threadIdx.x & 7);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int normalized_bin_size = (bin_size/4)*4;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+24  <seg_size)?key[k+tid+24  ]:std::numeric_limits<K>::max();
        // sort 32 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x7,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x10) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k3 ;
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   128   4      16      true  true      true */
template<class K, class Offset>
__global__
void gen_bk128_wp16_tc4_r33_r64_strd(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>4);
    const int tid = (threadIdx.x & 15);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int normalized_bin_size = (bin_size/2)*2;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+48  <seg_size)?key[k+tid+48  ]:std::numeric_limits<K>::max();
        // sort 64 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x7,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0xf,bit4);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x4,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x4 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x4 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k1 , rg_k3 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x10) SWP_KEY(K, rg_k2 , rg_k3 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k2 ;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k3 ;
    } else if(bin_it < bin_size) {
        if((tid<<2)+0 <seg_size) keyB[k+(tid<<2)+0 ] = rg_k0 ;
        if((tid<<2)+1 <seg_size) keyB[k+(tid<<2)+1 ] = rg_k1 ;
        if((tid<<2)+2 <seg_size) keyB[k+(tid<<2)+2 ] = rg_k2 ;
        if((tid<<2)+3 <seg_size) keyB[k+(tid<<2)+3 ] = rg_k3 ;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   256  16       8      true  true      true */
template<class K, class Offset>
__global__
void gen_bk256_wp8_tc16_r65_r128_strd(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>3);
    const int tid = (threadIdx.x & 7);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    K rg_k4 ;
    K rg_k5 ;
    K rg_k6 ;
    K rg_k7 ;
    K rg_k8 ;
    K rg_k9 ;
    K rg_k10;
    K rg_k11;
    K rg_k12;
    K rg_k13;
    K rg_k14;
    K rg_k15;
    int normalized_bin_size = (bin_size/4)*4;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+8   <seg_size)?key[k+tid+8   ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+16  <seg_size)?key[k+tid+16  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+24  <seg_size)?key[k+tid+24  ]:std::numeric_limits<K>::max();
        rg_k4  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k5  = (tid+40  <seg_size)?key[k+tid+40  ]:std::numeric_limits<K>::max();
        rg_k6  = (tid+48  <seg_size)?key[k+tid+48  ]:std::numeric_limits<K>::max();
        rg_k7  = (tid+56  <seg_size)?key[k+tid+56  ]:std::numeric_limits<K>::max();
        rg_k8  = (tid+64  <seg_size)?key[k+tid+64  ]:std::numeric_limits<K>::max();
        rg_k9  = (tid+72  <seg_size)?key[k+tid+72  ]:std::numeric_limits<K>::max();
        rg_k10 = (tid+80  <seg_size)?key[k+tid+80  ]:std::numeric_limits<K>::max();
        rg_k11 = (tid+88  <seg_size)?key[k+tid+88  ]:std::numeric_limits<K>::max();
        rg_k12 = (tid+96  <seg_size)?key[k+tid+96  ]:std::numeric_limits<K>::max();
        rg_k13 = (tid+104 <seg_size)?key[k+tid+104 ]:std::numeric_limits<K>::max();
        rg_k14 = (tid+112 <seg_size)?key[k+tid+112 ]:std::numeric_limits<K>::max();
        rg_k15 = (tid+120 <seg_size)?key[k+tid+120 ]:std::numeric_limits<K>::max();
        // sort 128 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k11);
        CMP_SWP_KEY(K,rg_k9 ,rg_k10);
        CMP_SWP_KEY(K,rg_k12,rg_k15);
        CMP_SWP_KEY(K,rg_k13,rg_k14);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k15);
        CMP_SWP_KEY(K,rg_k9 ,rg_k14);
        CMP_SWP_KEY(K,rg_k10,rg_k13);
        CMP_SWP_KEY(K,rg_k11,rg_k12);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k10);
        CMP_SWP_KEY(K,rg_k9 ,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k14);
        CMP_SWP_KEY(K,rg_k13,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k15);
        CMP_SWP_KEY(K,rg_k1 ,rg_k14);
        CMP_SWP_KEY(K,rg_k2 ,rg_k13);
        CMP_SWP_KEY(K,rg_k3 ,rg_k12);
        CMP_SWP_KEY(K,rg_k4 ,rg_k11);
        CMP_SWP_KEY(K,rg_k5 ,rg_k10);
        CMP_SWP_KEY(K,rg_k6 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k7 ,rg_k8 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k12);
        CMP_SWP_KEY(K,rg_k9 ,rg_k13);
        CMP_SWP_KEY(K,rg_k10,rg_k14);
        CMP_SWP_KEY(K,rg_k11,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k10);
        CMP_SWP_KEY(K,rg_k9 ,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k14);
        CMP_SWP_KEY(K,rg_k13,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k8 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k10);
        CMP_SWP_KEY(K,rg_k3 ,rg_k11);
        CMP_SWP_KEY(K,rg_k4 ,rg_k12);
        CMP_SWP_KEY(K,rg_k5 ,rg_k13);
        CMP_SWP_KEY(K,rg_k6 ,rg_k14);
        CMP_SWP_KEY(K,rg_k7 ,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k12);
        CMP_SWP_KEY(K,rg_k9 ,rg_k13);
        CMP_SWP_KEY(K,rg_k10,rg_k14);
        CMP_SWP_KEY(K,rg_k11,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k10);
        CMP_SWP_KEY(K,rg_k9 ,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k14);
        CMP_SWP_KEY(K,rg_k13,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k8 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k10);
        CMP_SWP_KEY(K,rg_k3 ,rg_k11);
        CMP_SWP_KEY(K,rg_k4 ,rg_k12);
        CMP_SWP_KEY(K,rg_k5 ,rg_k13);
        CMP_SWP_KEY(K,rg_k6 ,rg_k14);
        CMP_SWP_KEY(K,rg_k7 ,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k12);
        CMP_SWP_KEY(K,rg_k9 ,rg_k13);
        CMP_SWP_KEY(K,rg_k10,rg_k14);
        CMP_SWP_KEY(K,rg_k11,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k10);
        CMP_SWP_KEY(K,rg_k9 ,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k14);
        CMP_SWP_KEY(K,rg_k13,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x7,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        rg_k8 ,rg_k9 ,rg_k10,rg_k11,rg_k12,rg_k13,rg_k14,rg_k15,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k8 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k10);
        CMP_SWP_KEY(K,rg_k3 ,rg_k11);
        CMP_SWP_KEY(K,rg_k4 ,rg_k12);
        CMP_SWP_KEY(K,rg_k5 ,rg_k13);
        CMP_SWP_KEY(K,rg_k6 ,rg_k14);
        CMP_SWP_KEY(K,rg_k7 ,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k12);
        CMP_SWP_KEY(K,rg_k9 ,rg_k13);
        CMP_SWP_KEY(K,rg_k10,rg_k14);
        CMP_SWP_KEY(K,rg_k11,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k10);
        CMP_SWP_KEY(K,rg_k9 ,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k14);
        CMP_SWP_KEY(K,rg_k13,rg_k15);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k8 ,rg_k9 );
        CMP_SWP_KEY(K,rg_k10,rg_k11);
        CMP_SWP_KEY(K,rg_k12,rg_k13);
        CMP_SWP_KEY(K,rg_k14,rg_k15);
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k2 , rg_k3 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k4 , rg_k5 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k6 , rg_k7 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k8 , rg_k9 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k10, rg_k11);
        if(lane_id&0x1 ) SWP_KEY(K, rg_k12, rg_k13);
        if(lane_id&0x1 ) SWP_KEY(K, rg_k14, rg_k15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x1 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x1 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x1 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k4 , rg_k6 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k5 , rg_k7 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k8 , rg_k10);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k9 , rg_k11);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k12, rg_k14);
        if(lane_id&0x2 ) SWP_KEY(K, rg_k13, rg_k15);
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x2 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x2 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x2 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k1 , rg_k5 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k6 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k3 , rg_k7 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k8 , rg_k12);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k9 , rg_k13);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k10, rg_k14);
        if(lane_id&0x4 ) SWP_KEY(K, rg_k11, rg_k15);
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x4 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x4 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x4 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x4 );
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k1 , rg_k9 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k2 , rg_k10);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k3 , rg_k11);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k4 , rg_k12);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k5 , rg_k13);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k6 , rg_k14);
        if(lane_id&0x8 ) SWP_KEY(K, rg_k7 , rg_k15);
        rg_k8  = __shfl_xor_sync(0xffffffff,rg_k8 , 0x8 );
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x8 );
        rg_k10 = __shfl_xor_sync(0xffffffff,rg_k10, 0x8 );
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x8 );
        rg_k12 = __shfl_xor_sync(0xffffffff,rg_k12, 0x8 );
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x8 );
        rg_k14 = __shfl_xor_sync(0xffffffff,rg_k14, 0x8 );
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x8 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x10) SWP_KEY(K, rg_k2 , rg_k3 );
        if(lane_id&0x10) SWP_KEY(K, rg_k4 , rg_k5 );
        if(lane_id&0x10) SWP_KEY(K, rg_k6 , rg_k7 );
        if(lane_id&0x10) SWP_KEY(K, rg_k8 , rg_k9 );
        if(lane_id&0x10) SWP_KEY(K, rg_k10, rg_k11);
        if(lane_id&0x10) SWP_KEY(K, rg_k12, rg_k13);
        if(lane_id&0x10) SWP_KEY(K, rg_k14, rg_k15);
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        rg_k9  = __shfl_xor_sync(0xffffffff,rg_k9 , 0x10);
        rg_k11 = __shfl_xor_sync(0xffffffff,rg_k11, 0x10);
        rg_k13 = __shfl_xor_sync(0xffffffff,rg_k13, 0x10);
        rg_k15 = __shfl_xor_sync(0xffffffff,rg_k15, 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k2 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k4 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k6 ;
        kk = __shfl_sync(0xffffffff,k, 8 );
        ss = __shfl_sync(0xffffffff,seg_size, 8 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k8 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k10;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k12;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k14;
        kk = __shfl_sync(0xffffffff,k, 16);
        ss = __shfl_sync(0xffffffff,seg_size, 16);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k1 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k3 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k5 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k7 ;
        kk = __shfl_sync(0xffffffff,k, 24);
        ss = __shfl_sync(0xffffffff,seg_size, 24);
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k9 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k11;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k13;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k15;
    } else if(bin_it < bin_size) {
        if((tid<<4)+0 <seg_size) keyB[k+(tid<<4)+0 ] = rg_k0 ;
        if((tid<<4)+1 <seg_size) keyB[k+(tid<<4)+1 ] = rg_k1 ;
        if((tid<<4)+2 <seg_size) keyB[k+(tid<<4)+2 ] = rg_k2 ;
        if((tid<<4)+3 <seg_size) keyB[k+(tid<<4)+3 ] = rg_k3 ;
        if((tid<<4)+4 <seg_size) keyB[k+(tid<<4)+4 ] = rg_k4 ;
        if((tid<<4)+5 <seg_size) keyB[k+(tid<<4)+5 ] = rg_k5 ;
        if((tid<<4)+6 <seg_size) keyB[k+(tid<<4)+6 ] = rg_k6 ;
        if((tid<<4)+7 <seg_size) keyB[k+(tid<<4)+7 ] = rg_k7 ;
        if((tid<<4)+8 <seg_size) keyB[k+(tid<<4)+8 ] = rg_k8 ;
        if((tid<<4)+9 <seg_size) keyB[k+(tid<<4)+9 ] = rg_k9 ;
        if((tid<<4)+10<seg_size) keyB[k+(tid<<4)+10] = rg_k10;
        if((tid<<4)+11<seg_size) keyB[k+(tid<<4)+11] = rg_k11;
        if((tid<<4)+12<seg_size) keyB[k+(tid<<4)+12] = rg_k12;
        if((tid<<4)+13<seg_size) keyB[k+(tid<<4)+13] = rg_k13;
        if((tid<<4)+14<seg_size) keyB[k+(tid<<4)+14] = rg_k14;
        if((tid<<4)+15<seg_size) keyB[k+(tid<<4)+15] = rg_k15;
    }
}
/* block tcf subwarp coalesced quiet real_kern */
/*   256   8      32      true  true      true */
template<class K, class Offset>
__global__
void gen_bk256_wp32_tc8_r129_r256_strd(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int gid = threadIdx.x + blockIdx.x * blockDim.x;
    const int bin_it = (gid>>5);
    const int tid = (threadIdx.x & 31);
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    K rg_k4 ;
    K rg_k5 ;
    K rg_k6 ;
    K rg_k7 ;
    int normalized_bin_size = (bin_size/1)*1;
    int k;
    int seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        rg_k0  = (tid+0   <seg_size)?key[k+tid+0   ]:std::numeric_limits<K>::max();
        rg_k1  = (tid+32  <seg_size)?key[k+tid+32  ]:std::numeric_limits<K>::max();
        rg_k2  = (tid+64  <seg_size)?key[k+tid+64  ]:std::numeric_limits<K>::max();
        rg_k3  = (tid+96  <seg_size)?key[k+tid+96  ]:std::numeric_limits<K>::max();
        rg_k4  = (tid+128 <seg_size)?key[k+tid+128 ]:std::numeric_limits<K>::max();
        rg_k5  = (tid+160 <seg_size)?key[k+tid+160 ]:std::numeric_limits<K>::max();
        rg_k6  = (tid+192 <seg_size)?key[k+tid+192 ]:std::numeric_limits<K>::max();
        rg_k7  = (tid+224 <seg_size)?key[k+tid+224 ]:std::numeric_limits<K>::max();
        // sort 256 elements
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k6 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k7 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k4 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x3,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x7,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0xf,bit4);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x4,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
        // exch_intxn: generate exch_intxn_keys()
        exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1f,bit5);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x8,bit4);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x4,bit3);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x2,bit2);
        // exch_paral: generate exch_paral_keys()
        exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,rg_k4 ,rg_k5 ,rg_k6 ,rg_k7 ,
                        0x1,bit1);
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k4 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k3 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
        CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k6 );
        CMP_SWP_KEY(K,rg_k5 ,rg_k7 );
        // exch_paral: switch to exch_local()
        CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        CMP_SWP_KEY(K,rg_k4 ,rg_k5 );
        CMP_SWP_KEY(K,rg_k6 ,rg_k7 );
    }

    if(bin_it < normalized_bin_size) {
        // store back the results
        int lane_id = threadIdx.x & 31;
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k2 , rg_k3 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k4 , rg_k5 );
        if(lane_id&0x1 ) SWP_KEY(K, rg_k6 , rg_k7 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x1 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x1 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x1 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x1 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k1 , rg_k3 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k4 , rg_k6 );
        if(lane_id&0x2 ) SWP_KEY(K, rg_k5 , rg_k7 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x2 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x2 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x2 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x2 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k0 , rg_k4 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k1 , rg_k5 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k2 , rg_k6 );
        if(lane_id&0x4 ) SWP_KEY(K, rg_k3 , rg_k7 );
        rg_k4  = __shfl_xor_sync(0xffffffff,rg_k4 , 0x4 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x4 );
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x4 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x4 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x8 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x8 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k0 , rg_k1 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k2 , rg_k3 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k4 , rg_k5 );
        if(lane_id&0x8 ) SWP_KEY(K, rg_k6 , rg_k7 );
        rg_k1  = __shfl_xor_sync(0xffffffff,rg_k1 , 0x8 );
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x8 );
        rg_k5  = __shfl_xor_sync(0xffffffff,rg_k5 , 0x8 );
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x8 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        if(lane_id&0x10) SWP_KEY(K, rg_k0 , rg_k2 );
        if(lane_id&0x10) SWP_KEY(K, rg_k1 , rg_k3 );
        if(lane_id&0x10) SWP_KEY(K, rg_k4 , rg_k6 );
        if(lane_id&0x10) SWP_KEY(K, rg_k5 , rg_k7 );
        rg_k2  = __shfl_xor_sync(0xffffffff,rg_k2 , 0x10);
        rg_k3  = __shfl_xor_sync(0xffffffff,rg_k3 , 0x10);
        rg_k6  = __shfl_xor_sync(0xffffffff,rg_k6 , 0x10);
        rg_k7  = __shfl_xor_sync(0xffffffff,rg_k7 , 0x10);
        int kk;
        int ss;
        kk = __shfl_sync(0xffffffff,k, 0 );
        ss = __shfl_sync(0xffffffff,seg_size, 0 );
        if(lane_id+0  <ss) keyB[kk+lane_id+0  ] = rg_k0 ;
        if(lane_id+32 <ss) keyB[kk+lane_id+32 ] = rg_k4 ;
        if(lane_id+64 <ss) keyB[kk+lane_id+64 ] = rg_k1 ;
        if(lane_id+96 <ss) keyB[kk+lane_id+96 ] = rg_k5 ;
        if(lane_id+128<ss) keyB[kk+lane_id+128] = rg_k2 ;
        if(lane_id+160<ss) keyB[kk+lane_id+160] = rg_k6 ;
        if(lane_id+192<ss) keyB[kk+lane_id+192] = rg_k3 ;
        if(lane_id+224<ss) keyB[kk+lane_id+224] = rg_k7 ;
    } else if(bin_it < bin_size) {
        if((tid<<3)+0 <seg_size) keyB[k+(tid<<3)+0 ] = rg_k0 ;
        if((tid<<3)+1 <seg_size) keyB[k+(tid<<3)+1 ] = rg_k1 ;
        if((tid<<3)+2 <seg_size) keyB[k+(tid<<3)+2 ] = rg_k2 ;
        if((tid<<3)+3 <seg_size) keyB[k+(tid<<3)+3 ] = rg_k3 ;
        if((tid<<3)+4 <seg_size) keyB[k+(tid<<3)+4 ] = rg_k4 ;
        if((tid<<3)+5 <seg_size) keyB[k+(tid<<3)+5 ] = rg_k5 ;
        if((tid<<3)+6 <seg_size) keyB[k+(tid<<3)+6 ] = rg_k6 ;
        if((tid<<3)+7 <seg_size) keyB[k+(tid<<3)+7 ] = rg_k7 ;
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   128    2    4  true      true */
template<class K, class Offset>
__global__
void gen_bk128_tc4_r257_r512_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[512];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Merge in 2 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
        }
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   256    2    4  true      true */
template<class K, class Offset>
__global__
void gen_bk256_tc4_r513_r1024_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[1024];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Merge in 3 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&7)==0){
            gran += 0;
        }
        if((warp_id&7)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&7)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&7)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&7)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&7)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&7)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&7)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
        }
    }
}
/* block tcf1 tcf2 quiet real_kern */
/*   512    2    4  true      true */
template<class K, class Offset>
__global__
void gen_bk512_tc4_r1025_r2048_orig(
    K *key, K *keyB,
    const Offset *seg_begins, const Offset *seg_ends,
    const int *bin, const int bin_size)
{
    const int tid = threadIdx.x;
    const int bin_it = blockIdx.x;
    __shared__ K smem[2048];
    const int bit1 = (tid>>0)&0x1;
    const int bit2 = (tid>>1)&0x1;
    const int bit3 = (tid>>2)&0x1;
    const int bit4 = (tid>>3)&0x1;
    const int bit5 = (tid>>4)&0x1;
    const int tid1 = threadIdx.x & 31;
    const int warp_id = threadIdx.x / 32;
    K rg_k0 ;
    K rg_k1 ;
    K rg_k2 ;
    K rg_k3 ;
    int k;
    int seg_size;
    int ext_seg_size;
    if(bin_it < bin_size) {
        k = seg_begins[bin[bin_it]];
        seg_size = seg_ends[bin[bin_it]]-seg_begins[bin[bin_it]];
        ext_seg_size = ((seg_size + 63) / 64) * 64;
        int big_wp = (ext_seg_size - blockDim.x * 2) / 64;
        int sml_wp = blockDim.x / 32 - big_wp;
        int sml_len = sml_wp * 64;
        const int big_warp_id = (warp_id - sml_wp < 0)? 0: warp_id - sml_wp;
        bool sml_warp = warp_id < sml_wp;
        if(sml_warp) {
            rg_k0 = key[k+(warp_id<<6)+tid1+0   ];
            rg_k1 = key[k+(warp_id<<6)+tid1+32  ];
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
        } else {
            rg_k0  = (sml_len+tid1+(big_warp_id<<7)+0   <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+0   ]:std::numeric_limits<K>::max();
            rg_k1  = (sml_len+tid1+(big_warp_id<<7)+32  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+32  ]:std::numeric_limits<K>::max();
            rg_k2  = (sml_len+tid1+(big_warp_id<<7)+64  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+64  ]:std::numeric_limits<K>::max();
            rg_k3  = (sml_len+tid1+(big_warp_id<<7)+96  <seg_size)?key[k+sml_len+tid1+(big_warp_id<<7)+96  ]:std::numeric_limits<K>::max();
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k3 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k2 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x3,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x7,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0xf,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
            // exch_intxn: generate exch_intxn_keys()
            exch_intxn_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1f,bit5);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x8,bit4);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x4,bit3);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x2,bit2);
            // exch_paral: generate exch_paral_keys()
            exch_paral_keys(rg_k0 ,rg_k1 ,rg_k2 ,rg_k3 ,
                            0x1,bit1);
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k2 );
            CMP_SWP_KEY(K,rg_k1 ,rg_k3 );
            // exch_paral: switch to exch_local()
            CMP_SWP_KEY(K,rg_k0 ,rg_k1 );
            CMP_SWP_KEY(K,rg_k2 ,rg_k3 );
        }
        // Store register results to shared memory
        if(sml_warp) {
            smem[(warp_id<<6)+(tid1<<1)+0 ] = rg_k0 ;
            smem[(warp_id<<6)+(tid1<<1)+1 ] = rg_k1 ;
        } else {
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+0 ] = rg_k0 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+1 ] = rg_k1 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+2 ] = rg_k2 ;
            smem[sml_len+(big_warp_id<<7)+(tid1<<2)+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Merge in 4 steps
        int grp_start_wp_id;
        int grp_start_off;
        int tmp_wp_id;
        int lhs_len;
        int rhs_len;
        int gran;
        int s_a;
        int s_b;
        bool p;
        K tmp_k0;
        K tmp_k1;
        K *start;
        // Step 0
        grp_start_wp_id = ((warp_id>>1)<<1);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+1<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&1)==0){
            gran += 0;
        }
        if((warp_id&1)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 1
        grp_start_wp_id = ((warp_id>>2)<<2);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&3)==0){
            gran += 0;
        }
        if((warp_id&3)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&3)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&3)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 2
        grp_start_wp_id = ((warp_id>>3)<<3);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&7)==0){
            gran += 0;
        }
        if((warp_id&7)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&7)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&7)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&7)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&7)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&7)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&7)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        __syncthreads();
        // Store merged results back to shared memory
        if(sml_warp){
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
        } else {
            smem[grp_start_off+gran+0 ] = rg_k0 ;
            smem[grp_start_off+gran+1 ] = rg_k1 ;
            smem[grp_start_off+gran+2 ] = rg_k2 ;
            smem[grp_start_off+gran+3 ] = rg_k3 ;
        }
        __syncthreads();
        // Step 3
        grp_start_wp_id = ((warp_id>>4)<<4);
        grp_start_off = (grp_start_wp_id<sml_wp)?grp_start_wp_id*64:sml_len+(grp_start_wp_id-sml_wp)*128;
        tmp_wp_id = grp_start_wp_id;
        lhs_len = ((tmp_wp_id+0<sml_wp)?64  :128 )+
                  ((tmp_wp_id+1<sml_wp)?64  :128 )+
                  ((tmp_wp_id+2<sml_wp)?64  :128 )+
                  ((tmp_wp_id+3<sml_wp)?64  :128 )+
                  ((tmp_wp_id+4<sml_wp)?64  :128 )+
                  ((tmp_wp_id+5<sml_wp)?64  :128 )+
                  ((tmp_wp_id+6<sml_wp)?64  :128 )+
                  ((tmp_wp_id+7<sml_wp)?64  :128 );
        rhs_len = ((tmp_wp_id+8<sml_wp)?64  :128 )+
                  ((tmp_wp_id+9<sml_wp)?64  :128 )+
                  ((tmp_wp_id+10<sml_wp)?64  :128 )+
                  ((tmp_wp_id+11<sml_wp)?64  :128 )+
                  ((tmp_wp_id+12<sml_wp)?64  :128 )+
                  ((tmp_wp_id+13<sml_wp)?64  :128 )+
                  ((tmp_wp_id+14<sml_wp)?64  :128 )+
                  ((tmp_wp_id+15<sml_wp)?64  :128 );
        gran = (warp_id<sml_wp)?(tid1<<1): (tid1<<2);
        if((warp_id&15)==0){
            gran += 0;
        }
        if((warp_id&15)==1){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 );
        }
        if((warp_id&15)==2){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 );
        }
        if((warp_id&15)==3){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 );
        }
        if((warp_id&15)==4){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 );
        }
        if((warp_id&15)==5){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 );
        }
        if((warp_id&15)==6){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 );
        }
        if((warp_id&15)==7){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 );
        }
        if((warp_id&15)==8){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 );
        }
        if((warp_id&15)==9){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 );
        }
        if((warp_id&15)==10){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 );
        }
        if((warp_id&15)==11){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 );
        }
        if((warp_id&15)==12){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 );
        }
        if((warp_id&15)==13){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 );
        }
        if((warp_id&15)==14){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 )+
                    ((tmp_wp_id+13<sml_wp)?64  :128 );
        }
        if((warp_id&15)==15){
            gran += ((tmp_wp_id+0<sml_wp)?64  :128 )+
                    ((tmp_wp_id+1<sml_wp)?64  :128 )+
                    ((tmp_wp_id+2<sml_wp)?64  :128 )+
                    ((tmp_wp_id+3<sml_wp)?64  :128 )+
                    ((tmp_wp_id+4<sml_wp)?64  :128 )+
                    ((tmp_wp_id+5<sml_wp)?64  :128 )+
                    ((tmp_wp_id+6<sml_wp)?64  :128 )+
                    ((tmp_wp_id+7<sml_wp)?64  :128 )+
                    ((tmp_wp_id+8<sml_wp)?64  :128 )+
                    ((tmp_wp_id+9<sml_wp)?64  :128 )+
                    ((tmp_wp_id+10<sml_wp)?64  :128 )+
                    ((tmp_wp_id+11<sml_wp)?64  :128 )+
                    ((tmp_wp_id+12<sml_wp)?64  :128 )+
                    ((tmp_wp_id+13<sml_wp)?64  :128 )+
                    ((tmp_wp_id+14<sml_wp)?64  :128 );
        }
        start = smem + grp_start_off;
        s_a = find_kth3(start, lhs_len, start+lhs_len, rhs_len, gran);
        s_b = lhs_len + gran - s_a;
        if(sml_warp){
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
        } else {
            tmp_k0 = (s_a<lhs_len        )?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k0 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k1 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k2 = p ? tmp_k0 : tmp_k1;
            if(p) {
                ++s_a;
                tmp_k0 = (s_a<lhs_len)?smem[grp_start_off+s_a]:std::numeric_limits<K>::max();
            } else {
                ++s_b;
                tmp_k1 = (s_b<lhs_len+rhs_len)?smem[grp_start_off+s_b]:std::numeric_limits<K>::max();
            }
            p = (s_b>=lhs_len+rhs_len)||((s_a<lhs_len)&&(tmp_k0<=tmp_k1));
            rg_k3 = p ? tmp_k0 : tmp_k1;
        }
        if(sml_warp){
        } else {
        }
        if(sml_warp){
            if((tid<<1)+0 <seg_size) keyB[k+(tid<<1)+0 ] = rg_k0 ;
            if((tid<<1)+1 <seg_size) keyB[k+(tid<<1)+1 ] = rg_k1 ;
        } else {
            if((tid<<2)+0 -sml_len<seg_size) keyB[k+(tid<<2)+0 -sml_len] = rg_k0 ;
            if((tid<<2)+1 -sml_len<seg_size) keyB[k+(tid<<2)+1 -sml_len] = rg_k1 ;
            if((tid<<2)+2 -sml_len<seg_size) keyB[k+(tid<<2)+2 -sml_len] = rg_k2 ;
            if((tid<<2)+3 -sml_len<seg_size) keyB[k+(tid<<2)+3 -sml_len] = rg_k3 ;
        }
    }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/12: bb_exch.cuh
// RELATIVE PATH: src/bb_exch.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_EXCH
#define _H_BB_EXCH

#define CMP_SWP(t1,_a,_b,t2,_c,_d) if(_a>_b)  {t1 _t=_a;_a=_b;_b=_t; t2 _s=_c;_c=_d;_d=_s;}
#define EQL_SWP(t1,_a,_b,t2,_c,_d) if(_a!=_b) {t1 _t=_a;_a=_b;_b=_t; t2 _s=_c;_c=_d;_d=_s;}
#define     SWP(t1,_a,_b,t2,_c,_d)            {t1 _t=_a;_a=_b;_b=_t; t2 _s=_c;_c=_d;_d=_s;}
// Exchange intersection for 1 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, int &v0, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k0, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v0, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    v0 = ex_v0;
}
// Exchange intersection for 2 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, K &k1, int &v0, int &v1, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
}
// Exchange intersection for 4 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, K &k1, K &k2, K &k3, int &v0, int &v1, int &v2, int &v3, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k2, int, v0, v2);
    if(bit) SWP(K, k1, k3, int, v1, v3);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k2, int, v0, v2);
    if(bit) SWP(K, k1, k3, int, v1, v3);
}
// Exchange intersection for 8 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k6, int, v0, v6);
    if(bit) SWP(K, k1, k7, int, v1, v7);
    if(bit) SWP(K, k2, k4, int, v2, v4);
    if(bit) SWP(K, k3, k5, int, v3, v5);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k6, int, v0, v6);
    if(bit) SWP(K, k1, k7, int, v1, v7);
    if(bit) SWP(K, k2, k4, int, v2, v4);
    if(bit) SWP(K, k3, k5, int, v3, v5);
}
// Exchange intersection for 16 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int &v8, int &v9, int &v10, int &v11, int &v12, int &v13, int &v14, int &v15, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k14, int, v0, v14);
    if(bit) SWP(K, k1, k15, int, v1, v15);
    if(bit) SWP(K, k2, k12, int, v2, v12);
    if(bit) SWP(K, k3, k13, int, v3, v13);
    if(bit) SWP(K, k4, k10, int, v4, v10);
    if(bit) SWP(K, k5, k11, int, v5, v11);
    if(bit) SWP(K, k6, k8, int, v6, v8);
    if(bit) SWP(K, k7, k9, int, v7, v9);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    ex_v0 = v8;
    ex_v1 = __shfl_xor_sync(0xffffffff,v9, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v8 = ex_v0;
    v9 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    ex_v0 = v10;
    ex_v1 = __shfl_xor_sync(0xffffffff,v11, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v10 = ex_v0;
    v11 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    ex_v0 = v12;
    ex_v1 = __shfl_xor_sync(0xffffffff,v13, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v12 = ex_v0;
    v13 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    ex_v0 = v14;
    ex_v1 = __shfl_xor_sync(0xffffffff,v15, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v14 = ex_v0;
    v15 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k14, int, v0, v14);
    if(bit) SWP(K, k1, k15, int, v1, v15);
    if(bit) SWP(K, k2, k12, int, v2, v12);
    if(bit) SWP(K, k3, k13, int, v3, v13);
    if(bit) SWP(K, k4, k10, int, v4, v10);
    if(bit) SWP(K, k5, k11, int, v5, v11);
    if(bit) SWP(K, k6, k8, int, v6, v8);
    if(bit) SWP(K, k7, k9, int, v7, v9);
}
// Exchange intersection for 32 keys.
template<class K>
__device__ inline void exch_intxn(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, K &k16, K &k17, K &k18, K &k19, K &k20, K &k21, K &k22, K &k23, K &k24, K &k25, K &k26, K &k27, K &k28, K &k29, K &k30, K &k31, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int &v8, int &v9, int &v10, int &v11, int &v12, int &v13, int &v14, int &v15, int &v16, int &v17, int &v18, int &v19, int &v20, int &v21, int &v22, int &v23, int &v24, int &v25, int &v26, int &v27, int &v28, int &v29, int &v30, int &v31, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k30, int, v0, v30);
    if(bit) SWP(K, k1, k31, int, v1, v31);
    if(bit) SWP(K, k2, k28, int, v2, v28);
    if(bit) SWP(K, k3, k29, int, v3, v29);
    if(bit) SWP(K, k4, k26, int, v4, v26);
    if(bit) SWP(K, k5, k27, int, v5, v27);
    if(bit) SWP(K, k6, k24, int, v6, v24);
    if(bit) SWP(K, k7, k25, int, v7, v25);
    if(bit) SWP(K, k8, k22, int, v8, v22);
    if(bit) SWP(K, k9, k23, int, v9, v23);
    if(bit) SWP(K, k10, k20, int, v10, v20);
    if(bit) SWP(K, k11, k21, int, v11, v21);
    if(bit) SWP(K, k12, k18, int, v12, v18);
    if(bit) SWP(K, k13, k19, int, v13, v19);
    if(bit) SWP(K, k14, k16, int, v14, v16);
    if(bit) SWP(K, k15, k17, int, v15, v17);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    ex_v0 = v8;
    ex_v1 = __shfl_xor_sync(0xffffffff,v9, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v8 = ex_v0;
    v9 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    ex_v0 = v10;
    ex_v1 = __shfl_xor_sync(0xffffffff,v11, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v10 = ex_v0;
    v11 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    ex_v0 = v12;
    ex_v1 = __shfl_xor_sync(0xffffffff,v13, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v12 = ex_v0;
    v13 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    ex_v0 = v14;
    ex_v1 = __shfl_xor_sync(0xffffffff,v15, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v14 = ex_v0;
    v15 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k16;
    ex_k1 = __shfl_xor_sync(0xffffffff,k17, mask);
    ex_v0 = v16;
    ex_v1 = __shfl_xor_sync(0xffffffff,v17, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k16 = ex_k0;
    k17 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v16 = ex_v0;
    v17 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k18;
    ex_k1 = __shfl_xor_sync(0xffffffff,k19, mask);
    ex_v0 = v18;
    ex_v1 = __shfl_xor_sync(0xffffffff,v19, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k18 = ex_k0;
    k19 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v18 = ex_v0;
    v19 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k20;
    ex_k1 = __shfl_xor_sync(0xffffffff,k21, mask);
    ex_v0 = v20;
    ex_v1 = __shfl_xor_sync(0xffffffff,v21, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k20 = ex_k0;
    k21 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v20 = ex_v0;
    v21 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k22;
    ex_k1 = __shfl_xor_sync(0xffffffff,k23, mask);
    ex_v0 = v22;
    ex_v1 = __shfl_xor_sync(0xffffffff,v23, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k22 = ex_k0;
    k23 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v22 = ex_v0;
    v23 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k24;
    ex_k1 = __shfl_xor_sync(0xffffffff,k25, mask);
    ex_v0 = v24;
    ex_v1 = __shfl_xor_sync(0xffffffff,v25, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k24 = ex_k0;
    k25 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v24 = ex_v0;
    v25 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k26;
    ex_k1 = __shfl_xor_sync(0xffffffff,k27, mask);
    ex_v0 = v26;
    ex_v1 = __shfl_xor_sync(0xffffffff,v27, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k26 = ex_k0;
    k27 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v26 = ex_v0;
    v27 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k28;
    ex_k1 = __shfl_xor_sync(0xffffffff,k29, mask);
    ex_v0 = v28;
    ex_v1 = __shfl_xor_sync(0xffffffff,v29, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k28 = ex_k0;
    k29 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v28 = ex_v0;
    v29 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k30;
    ex_k1 = __shfl_xor_sync(0xffffffff,k31, mask);
    ex_v0 = v30;
    ex_v1 = __shfl_xor_sync(0xffffffff,v31, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k30 = ex_k0;
    k31 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v30 = ex_v0;
    v31 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k30, int, v0, v30);
    if(bit) SWP(K, k1, k31, int, v1, v31);
    if(bit) SWP(K, k2, k28, int, v2, v28);
    if(bit) SWP(K, k3, k29, int, v3, v29);
    if(bit) SWP(K, k4, k26, int, v4, v26);
    if(bit) SWP(K, k5, k27, int, v5, v27);
    if(bit) SWP(K, k6, k24, int, v6, v24);
    if(bit) SWP(K, k7, k25, int, v7, v25);
    if(bit) SWP(K, k8, k22, int, v8, v22);
    if(bit) SWP(K, k9, k23, int, v9, v23);
    if(bit) SWP(K, k10, k20, int, v10, v20);
    if(bit) SWP(K, k11, k21, int, v11, v21);
    if(bit) SWP(K, k12, k18, int, v12, v18);
    if(bit) SWP(K, k13, k19, int, v13, v19);
    if(bit) SWP(K, k14, k16, int, v14, v16);
    if(bit) SWP(K, k15, k17, int, v15, v17);
}
// Exchange parallel for 1 keys.
template<class K>
__device__ inline void exch_paral(K &k0, int &v0, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k0, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v0, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    v0 = ex_v0;
}
// Exchange parallel for 2 keys.
template<class K>
__device__ inline void exch_paral(K &k0, K &k1, int &v0, int &v1, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k1, int, v0, v1);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k1, int, v0, v1);
}
// Exchange parallel for 4 keys.
template<class K>
__device__ inline void exch_paral(K &k0, K &k1, K &k2, K &k3, int &v0, int &v1, int &v2, int &v3, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
}
// Exchange parallel for 8 keys.
template<class K>
__device__ inline void exch_paral(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
}
// Exchange parallel for 16 keys.
template<class K>
__device__ inline void exch_paral(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int &v8, int &v9, int &v10, int &v11, int &v12, int &v13, int &v14, int &v15, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
    if(bit) SWP(K, k8, k9, int, v8, v9);
    if(bit) SWP(K, k10, k11, int, v10, v11);
    if(bit) SWP(K, k12, k13, int, v12, v13);
    if(bit) SWP(K, k14, k15, int, v14, v15);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    ex_v0 = v8;
    ex_v1 = __shfl_xor_sync(0xffffffff,v9, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v8 = ex_v0;
    v9 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    ex_v0 = v10;
    ex_v1 = __shfl_xor_sync(0xffffffff,v11, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v10 = ex_v0;
    v11 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    ex_v0 = v12;
    ex_v1 = __shfl_xor_sync(0xffffffff,v13, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v12 = ex_v0;
    v13 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    ex_v0 = v14;
    ex_v1 = __shfl_xor_sync(0xffffffff,v15, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v14 = ex_v0;
    v15 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
    if(bit) SWP(K, k8, k9, int, v8, v9);
    if(bit) SWP(K, k10, k11, int, v10, v11);
    if(bit) SWP(K, k12, k13, int, v12, v13);
    if(bit) SWP(K, k14, k15, int, v14, v15);
}
// Exchange parallel for 32 keys.
template<class K>
__device__ inline void exch_paral(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, K &k16, K &k17, K &k18, K &k19, K &k20, K &k21, K &k22, K &k23, K &k24, K &k25, K &k26, K &k27, K &k28, K &k29, K &k30, K &k31, int &v0, int &v1, int &v2, int &v3, int &v4, int &v5, int &v6, int &v7, int &v8, int &v9, int &v10, int &v11, int &v12, int &v13, int &v14, int &v15, int &v16, int &v17, int &v18, int &v19, int &v20, int &v21, int &v22, int &v23, int &v24, int &v25, int &v26, int &v27, int &v28, int &v29, int &v30, int &v31, int mask, const int bit) {
    K ex_k0, ex_k1;
    int ex_v0, ex_v1;
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
    if(bit) SWP(K, k8, k9, int, v8, v9);
    if(bit) SWP(K, k10, k11, int, v10, v11);
    if(bit) SWP(K, k12, k13, int, v12, v13);
    if(bit) SWP(K, k14, k15, int, v14, v15);
    if(bit) SWP(K, k16, k17, int, v16, v17);
    if(bit) SWP(K, k18, k19, int, v18, v19);
    if(bit) SWP(K, k20, k21, int, v20, v21);
    if(bit) SWP(K, k22, k23, int, v22, v23);
    if(bit) SWP(K, k24, k25, int, v24, v25);
    if(bit) SWP(K, k26, k27, int, v26, v27);
    if(bit) SWP(K, k28, k29, int, v28, v29);
    if(bit) SWP(K, k30, k31, int, v30, v31);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    ex_v0 = v0;
    ex_v1 = __shfl_xor_sync(0xffffffff,v1, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v0 = ex_v0;
    v1 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    ex_v0 = v2;
    ex_v1 = __shfl_xor_sync(0xffffffff,v3, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v2 = ex_v0;
    v3 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    ex_v0 = v4;
    ex_v1 = __shfl_xor_sync(0xffffffff,v5, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v4 = ex_v0;
    v5 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    ex_v0 = v6;
    ex_v1 = __shfl_xor_sync(0xffffffff,v7, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v6 = ex_v0;
    v7 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    ex_v0 = v8;
    ex_v1 = __shfl_xor_sync(0xffffffff,v9, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v8 = ex_v0;
    v9 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    ex_v0 = v10;
    ex_v1 = __shfl_xor_sync(0xffffffff,v11, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v10 = ex_v0;
    v11 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    ex_v0 = v12;
    ex_v1 = __shfl_xor_sync(0xffffffff,v13, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v12 = ex_v0;
    v13 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    ex_v0 = v14;
    ex_v1 = __shfl_xor_sync(0xffffffff,v15, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v14 = ex_v0;
    v15 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k16;
    ex_k1 = __shfl_xor_sync(0xffffffff,k17, mask);
    ex_v0 = v16;
    ex_v1 = __shfl_xor_sync(0xffffffff,v17, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k16 = ex_k0;
    k17 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v16 = ex_v0;
    v17 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k18;
    ex_k1 = __shfl_xor_sync(0xffffffff,k19, mask);
    ex_v0 = v18;
    ex_v1 = __shfl_xor_sync(0xffffffff,v19, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k18 = ex_k0;
    k19 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v18 = ex_v0;
    v19 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k20;
    ex_k1 = __shfl_xor_sync(0xffffffff,k21, mask);
    ex_v0 = v20;
    ex_v1 = __shfl_xor_sync(0xffffffff,v21, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k20 = ex_k0;
    k21 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v20 = ex_v0;
    v21 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k22;
    ex_k1 = __shfl_xor_sync(0xffffffff,k23, mask);
    ex_v0 = v22;
    ex_v1 = __shfl_xor_sync(0xffffffff,v23, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k22 = ex_k0;
    k23 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v22 = ex_v0;
    v23 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k24;
    ex_k1 = __shfl_xor_sync(0xffffffff,k25, mask);
    ex_v0 = v24;
    ex_v1 = __shfl_xor_sync(0xffffffff,v25, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k24 = ex_k0;
    k25 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v24 = ex_v0;
    v25 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k26;
    ex_k1 = __shfl_xor_sync(0xffffffff,k27, mask);
    ex_v0 = v26;
    ex_v1 = __shfl_xor_sync(0xffffffff,v27, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k26 = ex_k0;
    k27 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v26 = ex_v0;
    v27 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k28;
    ex_k1 = __shfl_xor_sync(0xffffffff,k29, mask);
    ex_v0 = v28;
    ex_v1 = __shfl_xor_sync(0xffffffff,v29, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k28 = ex_k0;
    k29 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v28 = ex_v0;
    v29 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    ex_k0 = k30;
    ex_k1 = __shfl_xor_sync(0xffffffff,k31, mask);
    ex_v0 = v30;
    ex_v1 = __shfl_xor_sync(0xffffffff,v31, mask);
    CMP_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    if(bit) EQL_SWP(K, ex_k0, ex_k1, int, ex_v0, ex_v1);
    k30 = ex_k0;
    k31 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    v30 = ex_v0;
    v31 = __shfl_xor_sync(0xffffffff,ex_v1, mask);
    if(bit) SWP(K, k0, k1, int, v0, v1);
    if(bit) SWP(K, k2, k3, int, v2, v3);
    if(bit) SWP(K, k4, k5, int, v4, v5);
    if(bit) SWP(K, k6, k7, int, v6, v7);
    if(bit) SWP(K, k8, k9, int, v8, v9);
    if(bit) SWP(K, k10, k11, int, v10, v11);
    if(bit) SWP(K, k12, k13, int, v12, v13);
    if(bit) SWP(K, k14, k15, int, v14, v15);
    if(bit) SWP(K, k16, k17, int, v16, v17);
    if(bit) SWP(K, k18, k19, int, v18, v19);
    if(bit) SWP(K, k20, k21, int, v20, v21);
    if(bit) SWP(K, k22, k23, int, v22, v23);
    if(bit) SWP(K, k24, k25, int, v24, v25);
    if(bit) SWP(K, k26, k27, int, v26, v27);
    if(bit) SWP(K, k28, k29, int, v28, v29);
    if(bit) SWP(K, k30, k31, int, v30, v31);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 9/12: bb_exch_keys.cuh
// RELATIVE PATH: src/bb_exch_keys.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_EXCH_KEYS
#define _H_BB_EXCH_KEYS

#define CMP_SWP_KEY(t1,_a,_b) if(_a>_b)  {t1 _t=_a;_a=_b;_b=_t;}
#define EQL_SWP_KEY(t1,_a,_b) if(_a!=_b) {t1 _t=_a;_a=_b;_b=_t;}
#define     SWP_KEY(t1,_a,_b)            {t1 _t=_a;_a=_b;_b=_t;}
// Exchange intersection for 1 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, int mask, const int bit) {
    K ex_k0, ex_k1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k0, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
}
// Exchange intersection for 2 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, K &k1, int mask, const int bit) {
    K ex_k0, ex_k1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
}
// Exchange intersection for 4 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, K &k1, K &k2, K &k3, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k2);
    if(bit) SWP_KEY(K, k1, k3);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k2);
    if(bit) SWP_KEY(K, k1, k3);
}
// Exchange intersection for 8 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k6);
    if(bit) SWP_KEY(K, k1, k7);
    if(bit) SWP_KEY(K, k2, k4);
    if(bit) SWP_KEY(K, k3, k5);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k6);
    if(bit) SWP_KEY(K, k1, k7);
    if(bit) SWP_KEY(K, k2, k4);
    if(bit) SWP_KEY(K, k3, k5);
}
// Exchange intersection for 16 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k14);
    if(bit) SWP_KEY(K, k1, k15);
    if(bit) SWP_KEY(K, k2, k12);
    if(bit) SWP_KEY(K, k3, k13);
    if(bit) SWP_KEY(K, k4, k10);
    if(bit) SWP_KEY(K, k5, k11);
    if(bit) SWP_KEY(K, k6, k8);
    if(bit) SWP_KEY(K, k7, k9);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k14);
    if(bit) SWP_KEY(K, k1, k15);
    if(bit) SWP_KEY(K, k2, k12);
    if(bit) SWP_KEY(K, k3, k13);
    if(bit) SWP_KEY(K, k4, k10);
    if(bit) SWP_KEY(K, k5, k11);
    if(bit) SWP_KEY(K, k6, k8);
    if(bit) SWP_KEY(K, k7, k9);
}
// Exchange intersection for 32 keys.
template<class K>
__device__ inline void exch_intxn_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, K &k16, K &k17, K &k18, K &k19, K &k20, K &k21, K &k22, K &k23, K &k24, K &k25, K &k26, K &k27, K &k28, K &k29, K &k30, K &k31, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k30);
    if(bit) SWP_KEY(K, k1, k31);
    if(bit) SWP_KEY(K, k2, k28);
    if(bit) SWP_KEY(K, k3, k29);
    if(bit) SWP_KEY(K, k4, k26);
    if(bit) SWP_KEY(K, k5, k27);
    if(bit) SWP_KEY(K, k6, k24);
    if(bit) SWP_KEY(K, k7, k25);
    if(bit) SWP_KEY(K, k8, k22);
    if(bit) SWP_KEY(K, k9, k23);
    if(bit) SWP_KEY(K, k10, k20);
    if(bit) SWP_KEY(K, k11, k21);
    if(bit) SWP_KEY(K, k12, k18);
    if(bit) SWP_KEY(K, k13, k19);
    if(bit) SWP_KEY(K, k14, k16);
    if(bit) SWP_KEY(K, k15, k17);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k16;
    ex_k1 = __shfl_xor_sync(0xffffffff,k17, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k16 = ex_k0;
    k17 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k18;
    ex_k1 = __shfl_xor_sync(0xffffffff,k19, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k18 = ex_k0;
    k19 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k20;
    ex_k1 = __shfl_xor_sync(0xffffffff,k21, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k20 = ex_k0;
    k21 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k22;
    ex_k1 = __shfl_xor_sync(0xffffffff,k23, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k22 = ex_k0;
    k23 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k24;
    ex_k1 = __shfl_xor_sync(0xffffffff,k25, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k24 = ex_k0;
    k25 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k26;
    ex_k1 = __shfl_xor_sync(0xffffffff,k27, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k26 = ex_k0;
    k27 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k28;
    ex_k1 = __shfl_xor_sync(0xffffffff,k29, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k28 = ex_k0;
    k29 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k30;
    ex_k1 = __shfl_xor_sync(0xffffffff,k31, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k30 = ex_k0;
    k31 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k30);
    if(bit) SWP_KEY(K, k1, k31);
    if(bit) SWP_KEY(K, k2, k28);
    if(bit) SWP_KEY(K, k3, k29);
    if(bit) SWP_KEY(K, k4, k26);
    if(bit) SWP_KEY(K, k5, k27);
    if(bit) SWP_KEY(K, k6, k24);
    if(bit) SWP_KEY(K, k7, k25);
    if(bit) SWP_KEY(K, k8, k22);
    if(bit) SWP_KEY(K, k9, k23);
    if(bit) SWP_KEY(K, k10, k20);
    if(bit) SWP_KEY(K, k11, k21);
    if(bit) SWP_KEY(K, k12, k18);
    if(bit) SWP_KEY(K, k13, k19);
    if(bit) SWP_KEY(K, k14, k16);
    if(bit) SWP_KEY(K, k15, k17);
}
// Exchange parallel for 1 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, int mask, const int bit) {
    K ex_k0, ex_k1;
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k0, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
}
// Exchange parallel for 2 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, K &k1, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k1);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k1);
}
// Exchange parallel for 4 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, K &k1, K &k2, K &k3, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
}
// Exchange parallel for 8 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
}
// Exchange parallel for 16 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
    if(bit) SWP_KEY(K, k8, k9);
    if(bit) SWP_KEY(K, k10, k11);
    if(bit) SWP_KEY(K, k12, k13);
    if(bit) SWP_KEY(K, k14, k15);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
    if(bit) SWP_KEY(K, k8, k9);
    if(bit) SWP_KEY(K, k10, k11);
    if(bit) SWP_KEY(K, k12, k13);
    if(bit) SWP_KEY(K, k14, k15);
}
// Exchange parallel for 32 keys.
template<class K>
__device__ inline void exch_paral_keys(K &k0, K &k1, K &k2, K &k3, K &k4, K &k5, K &k6, K &k7, K &k8, K &k9, K &k10, K &k11, K &k12, K &k13, K &k14, K &k15, K &k16, K &k17, K &k18, K &k19, K &k20, K &k21, K &k22, K &k23, K &k24, K &k25, K &k26, K &k27, K &k28, K &k29, K &k30, K &k31, int mask, const int bit) {
    K ex_k0, ex_k1;
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
    if(bit) SWP_KEY(K, k8, k9);
    if(bit) SWP_KEY(K, k10, k11);
    if(bit) SWP_KEY(K, k12, k13);
    if(bit) SWP_KEY(K, k14, k15);
    if(bit) SWP_KEY(K, k16, k17);
    if(bit) SWP_KEY(K, k18, k19);
    if(bit) SWP_KEY(K, k20, k21);
    if(bit) SWP_KEY(K, k22, k23);
    if(bit) SWP_KEY(K, k24, k25);
    if(bit) SWP_KEY(K, k26, k27);
    if(bit) SWP_KEY(K, k28, k29);
    if(bit) SWP_KEY(K, k30, k31);
    ex_k0 = k0;
    ex_k1 = __shfl_xor_sync(0xffffffff,k1, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k0 = ex_k0;
    k1 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k2;
    ex_k1 = __shfl_xor_sync(0xffffffff,k3, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k2 = ex_k0;
    k3 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k4;
    ex_k1 = __shfl_xor_sync(0xffffffff,k5, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k4 = ex_k0;
    k5 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k6;
    ex_k1 = __shfl_xor_sync(0xffffffff,k7, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k6 = ex_k0;
    k7 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k8;
    ex_k1 = __shfl_xor_sync(0xffffffff,k9, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k8 = ex_k0;
    k9 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k10;
    ex_k1 = __shfl_xor_sync(0xffffffff,k11, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k10 = ex_k0;
    k11 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k12;
    ex_k1 = __shfl_xor_sync(0xffffffff,k13, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k12 = ex_k0;
    k13 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k14;
    ex_k1 = __shfl_xor_sync(0xffffffff,k15, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k14 = ex_k0;
    k15 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k16;
    ex_k1 = __shfl_xor_sync(0xffffffff,k17, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k16 = ex_k0;
    k17 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k18;
    ex_k1 = __shfl_xor_sync(0xffffffff,k19, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k18 = ex_k0;
    k19 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k20;
    ex_k1 = __shfl_xor_sync(0xffffffff,k21, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k20 = ex_k0;
    k21 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k22;
    ex_k1 = __shfl_xor_sync(0xffffffff,k23, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k22 = ex_k0;
    k23 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k24;
    ex_k1 = __shfl_xor_sync(0xffffffff,k25, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k24 = ex_k0;
    k25 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k26;
    ex_k1 = __shfl_xor_sync(0xffffffff,k27, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k26 = ex_k0;
    k27 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k28;
    ex_k1 = __shfl_xor_sync(0xffffffff,k29, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k28 = ex_k0;
    k29 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    ex_k0 = k30;
    ex_k1 = __shfl_xor_sync(0xffffffff,k31, mask);
    CMP_SWP_KEY(K, ex_k0, ex_k1);
    if(bit) EQL_SWP_KEY(K, ex_k0, ex_k1);
    k30 = ex_k0;
    k31 = __shfl_xor_sync(0xffffffff,ex_k1, mask);
    if(bit) SWP_KEY(K, k0, k1);
    if(bit) SWP_KEY(K, k2, k3);
    if(bit) SWP_KEY(K, k4, k5);
    if(bit) SWP_KEY(K, k6, k7);
    if(bit) SWP_KEY(K, k8, k9);
    if(bit) SWP_KEY(K, k10, k11);
    if(bit) SWP_KEY(K, k12, k13);
    if(bit) SWP_KEY(K, k14, k15);
    if(bit) SWP_KEY(K, k16, k17);
    if(bit) SWP_KEY(K, k18, k19);
    if(bit) SWP_KEY(K, k20, k21);
    if(bit) SWP_KEY(K, k22, k23);
    if(bit) SWP_KEY(K, k24, k25);
    if(bit) SWP_KEY(K, k26, k27);
    if(bit) SWP_KEY(K, k28, k29);
    if(bit) SWP_KEY(K, k30, k31);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 10/12: bb_segsort.cuh
// RELATIVE PATH: src/bb_segsort.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_SEGSORT
#define _H_BB_SEGSORT

#include <iostream>
#include <vector>
#include <algorithm>
#include <chrono>

#include "bb_bin.cuh"
#include "bb_comput_s.cuh"
#include "bb_comput_l.cuh"

#include "bb_segsort_common.cuh"

#define CUDA_CHECK(_e, _s) if(_e != cudaSuccess) { \
        std::cout << "CUDA error (" << _s << "): " << cudaGetErrorString(_e) << std::endl; \
        return 0; }


template<class K, class T, class Offset>
void dispatch_kernels(
    K *keys_d, T *vals_d, K *keysB_d, T *valsB_d,
    const Offset *d_seg_begins, const Offset *d_seg_ends,
    const int *d_bin_segs_id, const int *h_bin_counter, const int max_segsize,
    cudaStream_t stream)
{
    int subwarp_size, subwarp_num, factor;
    int threads_per_block;
    int num_blocks;

    threads_per_block = 256;
    subwarp_num = h_bin_counter[1]-h_bin_counter[0];
    num_blocks = (subwarp_num+threads_per_block-1)/threads_per_block;
    if(subwarp_num > 0)
    gen_copy<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[0], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[2]-h_bin_counter[1];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp2_tc1_r2_r2_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[1], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[3]-h_bin_counter[2];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp2_tc2_r3_r4_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[2], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[4]-h_bin_counter[3];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp2_tc4_r5_r8_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[3], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 4;
    subwarp_num = h_bin_counter[5]-h_bin_counter[4];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp4_tc4_r9_r16_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[4], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 8;
    subwarp_num = h_bin_counter[6]-h_bin_counter[5];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp8_tc4_r17_r32_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[5], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 16;
    subwarp_num = h_bin_counter[7]-h_bin_counter[6];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp16_tc4_r33_r64_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[6], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 8;
    subwarp_num = h_bin_counter[8]-h_bin_counter[7];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp8_tc16_r65_r128_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[7], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 32;
    subwarp_num = h_bin_counter[9]-h_bin_counter[8];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp32_tc8_r129_r256_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[8], subwarp_num);

    threads_per_block = 128;
    subwarp_num = h_bin_counter[10]-h_bin_counter[9];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk128_tc4_r257_r512_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[9], subwarp_num);

    threads_per_block = 256;
    subwarp_num = h_bin_counter[11]-h_bin_counter[10];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk256_tc4_r513_r1024_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[10], subwarp_num);

    threads_per_block = 512;
    subwarp_num = h_bin_counter[12]-h_bin_counter[11];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk512_tc4_r1025_r2048_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[11], subwarp_num);

    // sort long segments
    subwarp_num = h_bin_counter[13]-h_bin_counter[12];
    if(subwarp_num > 0)
    gen_grid_kern_r2049(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[12], subwarp_num, max_segsize,
        stream);
}


template<class K, class T, class Offset>
void bb_segsort_run(
    K *keys_d, T *vals_d, K *keysB_d, T *valsB_d,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs,
    int *d_bin_segs_id, int *h_bin_counter, int *d_bin_counter,
    cudaStream_t stream, cudaEvent_t event)
{
    bb_bin(d_seg_begins, d_seg_ends, num_segs,
        d_bin_segs_id, d_bin_counter, h_bin_counter,
        stream, event);

    int max_segsize = h_bin_counter[13];
    // std::cout << "max segsize: " << max_segsize << '\n';
    h_bin_counter[13] = num_segs;

    dispatch_kernels(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id, h_bin_counter, max_segsize,
        stream);
}


template<class K, class T, class Offset>
int bb_segsort(
    K * & keys_d, T * & vals_d, const int num_elements,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs)
{
    cudaError_t cuda_err;

    int *h_bin_counter;
    int *d_bin_counter;
    int *d_bin_segs_id;
    cuda_err = cudaMallocHost((void **)&h_bin_counter, (SEGBIN_NUM+1) * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc h_bin_counter");
    cuda_err = cudaMalloc((void **)&d_bin_counter, (SEGBIN_NUM+1) * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc d_bin_counter");
    cuda_err = cudaMalloc((void **)&d_bin_segs_id, num_segs * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc d_bin_segs_id");

    K *keysB_d;
    T *valsB_d;
    cuda_err = cudaMalloc((void **)&keysB_d, num_elements * sizeof(K));
    CUDA_CHECK(cuda_err, "alloc keysB_d");
    cuda_err = cudaMalloc((void **)&valsB_d, num_elements * sizeof(T));
    CUDA_CHECK(cuda_err, "alloc valsB_d");

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t event;
    cudaEventCreate(&event);

    auto start = std::chrono::steady_clock::now();

    bb_segsort_run(
        keys_d, vals_d, keysB_d, valsB_d,
        d_seg_begins, d_seg_ends, num_segs,
        d_bin_segs_id, h_bin_counter, d_bin_counter,
        stream, event);

    cudaStreamSynchronize(stream);
    auto end = std::chrono::steady_clock::now();
    float time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
    printf("Kernel execution time: %f (s)\n", time * 1e-9f);

    std::swap(keys_d, keysB_d);
    std::swap(vals_d, valsB_d);

    cuda_err = cudaFreeHost(h_bin_counter);
    CUDA_CHECK(cuda_err, "free h_bin_counter");
    cuda_err = cudaFree(d_bin_counter);
    CUDA_CHECK(cuda_err, "free d_bin_counter");
    cuda_err = cudaFree(d_bin_segs_id);
    CUDA_CHECK(cuda_err, "free d_bin_segs_id");
    cuda_err = cudaFree(keysB_d);
    CUDA_CHECK(cuda_err, "free keysB");
    cuda_err = cudaFree(valsB_d);
    CUDA_CHECK(cuda_err, "free valsB");

    cudaEventDestroy(event);
    cudaStreamDestroy(stream);
    return 1;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/12: bb_segsort_common.cuh
// RELATIVE PATH: src/bb_segsort_common.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_SEGSORT_COMMON
#define _H_BB_SEGSORT_COMMON

template<class T>
void show_d(T *arr_d, int n, std::string prompt)
{
    std::vector<T> arr_h(n);
    cudaMemcpy(&arr_h[0], arr_d, sizeof(T)*n, cudaMemcpyDeviceToHost);
    std::cout << prompt;
    for(auto v: arr_h) std::cout << v << ", ";
    std::cout << std::endl;
}

template<class T>
void show_h(T *arr_h, int n, std::string prompt)
{
    std::cout << prompt;
    for(int i = 0; i < n; ++i) std::cout << arr_h[i] << ", ";
    std::cout << std::endl;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 12/12: bb_segsort_keys.cuh
// RELATIVE PATH: src/bb_segsort_keys.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* (c) 2015-2019 Virginia Polytechnic Institute & State University (Virginia Tech)
*          2020 Robin Kobus (kobus@uni-mainz.de)
*
*   This program is free software: you can redistribute it and/or modify
*   it under the terms of the GNU General Public License as published by
*   the Free Software Foundation, version 2.1
*
*   This program is distributed in the hope that it will be useful,
*   but WITHOUT ANY WARRANTY; without even the implied warranty of
*   MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
*   GNU General Public License, version 2.1, for more details.
*
*   You should have received a copy of the GNU General Public License
*
*/

#ifndef _H_BB_SEGSORT_KEYS
#define _H_BB_SEGSORT_KEYS

#include <iostream>
#include <vector>
#include <algorithm>

#include "bb_bin.cuh"
#include "bb_comput_s_keys.cuh"
#include "bb_comput_l_keys.cuh"

#include "bb_segsort_common.cuh"

#define CUDA_CHECK(_e, _s) if(_e != cudaSuccess) { \
        std::cout << "CUDA error (" << _s << "): " << cudaGetErrorString(_e) << std::endl; \
        return 0; }


template<class K, class Offset>
void dispatch_kernels(
    K *keys_d, K *keysB_d,
    const Offset *d_seg_begins, const Offset *d_seg_ends,
    const int *d_bin_segs_id, const int *h_bin_counter, const int max_segsize,
    cudaStream_t stream)
{
    int subwarp_size, subwarp_num, factor;
    int threads_per_block;
    int num_blocks;

    threads_per_block = 256;
    subwarp_num = h_bin_counter[1]-h_bin_counter[0];
    num_blocks = (subwarp_num+threads_per_block-1)/threads_per_block;
    if(subwarp_num > 0)
    gen_copy<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[0], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[2]-h_bin_counter[1];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp2_tc1_r2_r2_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[1], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[3]-h_bin_counter[2];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp2_tc2_r3_r4_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[2], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 2;
    subwarp_num = h_bin_counter[4]-h_bin_counter[3];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp2_tc4_r5_r8_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[3], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 4;
    subwarp_num = h_bin_counter[5]-h_bin_counter[4];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp4_tc4_r9_r16_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[4], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 8;
    subwarp_num = h_bin_counter[6]-h_bin_counter[5];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp8_tc4_r17_r32_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[5], subwarp_num);

    threads_per_block = 128;
    subwarp_size = 16;
    subwarp_num = h_bin_counter[7]-h_bin_counter[6];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk128_wp16_tc4_r33_r64_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[6], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 8;
    subwarp_num = h_bin_counter[8]-h_bin_counter[7];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp8_tc16_r65_r128_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[7], subwarp_num);

    threads_per_block = 256;
    subwarp_size = 32;
    subwarp_num = h_bin_counter[9]-h_bin_counter[8];
    factor = threads_per_block/subwarp_size;
    num_blocks = (subwarp_num+factor-1)/factor;
    if(subwarp_num > 0)
    gen_bk256_wp32_tc8_r129_r256_strd<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[8], subwarp_num);

    threads_per_block = 128;
    subwarp_num = h_bin_counter[10]-h_bin_counter[9];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk128_tc4_r257_r512_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[9], subwarp_num);

    threads_per_block = 256;
    subwarp_num = h_bin_counter[11]-h_bin_counter[10];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk256_tc4_r513_r1024_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[10], subwarp_num);

    threads_per_block = 512;
    subwarp_num = h_bin_counter[12]-h_bin_counter[11];
    num_blocks = subwarp_num;
    if(subwarp_num > 0)
    gen_bk512_tc4_r1025_r2048_orig<<<num_blocks, threads_per_block, 0, stream>>>(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[11], subwarp_num);

    // sort long segments
    subwarp_num = h_bin_counter[13]-h_bin_counter[12];
    if(subwarp_num > 0)
    gen_grid_kern_r2049(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id+h_bin_counter[12], subwarp_num, max_segsize,
        stream);
}


template<class K, class Offset>
void bb_segsort_run(
    K *keys_d, K *keysB_d,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs,
    int *d_bin_segs_id, int *h_bin_counter, int *d_bin_counter,
    cudaStream_t stream, cudaEvent_t event)
{
    bb_bin(d_seg_begins, d_seg_ends, num_segs,
        d_bin_segs_id, d_bin_counter, h_bin_counter,
        stream, event);

    int max_segsize = h_bin_counter[13];
    // std::cout << "max segsize: " << max_segsize << '\n';
    h_bin_counter[13] = num_segs;

    dispatch_kernels(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, d_bin_segs_id, h_bin_counter, max_segsize,
        stream);
}


template<class K, class Offset>
int bb_segsort(
    K * & keys_d, const int num_elements,
    const Offset *d_seg_begins, const Offset *d_seg_ends, const int num_segs)
{
    cudaError_t cuda_err;

    int *h_bin_counter;
    int *d_bin_counter;
    int *d_bin_segs_id;
    cuda_err = cudaMallocHost((void **)&h_bin_counter, (SEGBIN_NUM+1) * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc h_bin_counter");
    cuda_err = cudaMalloc((void **)&d_bin_counter, (SEGBIN_NUM+1) * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc d_bin_counter");
    cuda_err = cudaMalloc((void **)&d_bin_segs_id, num_segs * sizeof(int));
    CUDA_CHECK(cuda_err, "alloc d_bin_segs_id");

    K *keysB_d;
    cuda_err = cudaMalloc((void **)&keysB_d, num_elements * sizeof(K));
    CUDA_CHECK(cuda_err, "alloc keysB_d");

    cudaStream_t stream;
    cudaStreamCreate(&stream);

    cudaEvent_t event;
    cudaEventCreate(&event);

    bb_segsort_run(
        keys_d, keysB_d,
        d_seg_begins, d_seg_ends, num_segs,
        d_bin_segs_id, h_bin_counter, d_bin_counter,
        stream, event);

    cudaStreamSynchronize(stream);

    std::swap(keys_d, keysB_d);

    cuda_err = cudaFreeHost(h_bin_counter);
    CUDA_CHECK(cuda_err, "free h_bin_counter");
    cuda_err = cudaFree(d_bin_counter);
    CUDA_CHECK(cuda_err, "free d_bin_counter");
    cuda_err = cudaFree(d_bin_segs_id);
    CUDA_CHECK(cuda_err, "free d_bin_segs_id");
    cuda_err = cudaFree(keysB_d);
    CUDA_CHECK(cuda_err, "free keysB");

    cudaEventDestroy(event);
    cudaStreamDestroy(stream);
    return 1;
}

#endif


