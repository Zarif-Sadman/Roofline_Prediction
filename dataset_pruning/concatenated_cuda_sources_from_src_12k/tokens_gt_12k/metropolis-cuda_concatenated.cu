================================================================================
PROGRAM: metropolis-cuda
SOURCE FILES: 9
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/9: findex.h
// RELATIVE PATH: metropolis-cuda/findex.h
////////////////////////////////////////////////////////////////////////////////

#ifndef FINDEX_H
#define FINDEX_H

/* fragmented index structure */
struct findex{ int f; int i; };
typedef findex findex_t;

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/9: heap.cu
// RELATIVE PATH: metropolis-cuda/heap.cu
////////////////////////////////////////////////////////////////////////////////

/*
    File:   minHeap.c
    Desc:   Program showing various operations on a binary min heap
    Author: Robin Thomas <robinthomas2591@gmail.com>
*/

#include <stdio.h>
#include <stdlib.h>
#include "heap.h"
/*
    Function to initialize the min heap with size = 0
*/
minHeap initMinHeap(int size) {
    minHeap hp ;
    hp.size = 0 ;
    return hp ;
}



/*
    Function to swap data within two nodes of the min heap using pointers
*/
void swap(node *n1, node *n2) {
    node temp = *n1 ;
    *n1 = *n2 ;
    *n2 = temp ;
}


void printNode(node n){
    printf("[%f, {%i, %i}]\n", n.data, n.coord.f, n.coord.i);
}


/*
    Heapify function is used to make sure that the heap property is never violated
    In case of deletion of a node, or creating a min heap from an array, heap property
    may be violated. In such cases, heapify function can be called to make sure that
    heap property is never violated
*/
void heapify(minHeap *hp, int i) {
    int smallest = (LCHILD(i) < hp->size && hp->elem[LCHILD(i)].data < hp->elem[i].data) ? LCHILD(i) : i ;
    if(RCHILD(i) < hp->size && hp->elem[RCHILD(i)].data < hp->elem[smallest].data) {
        smallest = RCHILD(i) ;
    }
    if(smallest != i) {
        swap(&(hp->elem[i]), &(hp->elem[smallest])) ;
        heapify(hp, smallest) ;
    }
}


/* 
    Build a Min Heap given an array of numbers
    Instead of using insertNode() function n times for total complexity of O(nlogn),
    we can use the buildMinHeap() function to build the heap in O(n) time
*/
void buildMinHeap(minHeap *hp, int *arr, int size) {
    int i ;

    // Insertion into the heap without violating the shape property
    for(i = 0; i < size; i++) {
        if(hp->size) {
            hp->elem = (node*)realloc(hp->elem, (hp->size + 1) * sizeof(node)) ;
        } else {
            hp->elem = (node*)malloc(sizeof(node)) ;
        }
        node nd ;
        nd.data = arr[i] ;
        hp->elem[(hp->size)++] = nd ;
    }

    // Making sure that heap property is also satisfied
    for(i = (hp->size - 1) / 2; i >= 0; i--) {
        heapify(hp, i) ;
    }
}


/*
    Function to insert a node into the min heap, by allocating space for that node in the
    heap and also making sure that the heap property and shape propety are never violated.
*/
void insertNode(minHeap *hp, float data, findex_t frag) {
    if(hp->size) {
        hp->elem = (node*)realloc(hp->elem, (hp->size + 1) * sizeof(node)) ;
    } else {
        hp->elem = (node*)malloc(sizeof(node)) ;
    }

    node nd ;
    nd.data = data;
    nd.coord = frag;

    int i = (hp->size)++ ;
    while(i && nd.data < hp->elem[PARENT(i)].data) {
        hp->elem[i] = hp->elem[PARENT(i)] ;
        i = PARENT(i) ;
    }
    hp->elem[i] = nd ;
}


/*
    Function to delete a node from the min heap
    It shall remove the root node, and place the last node in its place
    and then call heapify function to make sure that the heap property
    is never violated
*/
void deleteNode(minHeap *hp) {
    if(hp->size) {
        printf("Deleting node [%f, {%i ,%i}] \n\n", hp->elem[0].data, hp->elem[0].coord.f, hp->elem[0].coord.i);
        hp->elem[0] = hp->elem[--(hp->size)] ;
        hp->elem = (node*)realloc(hp->elem, hp->size * sizeof(node)) ;
        heapify(hp, 0) ;
    } else {
        printf("\nMin Heap is empty!\n") ;
        free(hp->elem) ;
    }
}

/*
    Function to pop the min value form the root and heapify accordingly
*/
node popRoot(minHeap *hp) {
    node mynode;
    if(hp->size) {
        //printf("Popping node:"); printNode(hp->elem[0]);
        mynode = hp->elem[0];
        hp->elem[0] = hp->elem[--(hp->size)] ;
        hp->elem = (node*)realloc(hp->elem, hp->size * sizeof(node)) ;
        heapify(hp, 0) ;
    } else {
        //printf("\nMin Heap is empty!\n") ;
        free(hp->elem) ;
    }
    return mynode;
}

/*
    Function to get maximum node from a min heap
    The maximum node shall always be one of the leaf nodes. So we shall recursively
    move through both left and right child, until we find their maximum nodes, and
    compare which is larger. It shall be done recursively until we get the maximum
    node
*/
int getMaxNode(minHeap *hp, int i) {
    if(LCHILD(i) >= hp->size) {
        return hp->elem[i].data ;
    }

    int l = getMaxNode(hp, LCHILD(i)) ;
    int r = getMaxNode(hp, RCHILD(i)) ;

    if(l >= r) {
        return l ;
    } else {
        return r ;
    }
}


/*
    Function to clear the memory allocated for the min heap
*/
void deleteMinHeap(minHeap *hp) {
    free(hp->elem) ;
}


/*
    Function to display all the nodes in the min heap by doing a inorder traversal
*/
void inorderTraversal(minHeap *hp, int i) {
    if(LCHILD(i) < hp->size) {
        inorderTraversal(hp, LCHILD(i)) ;
    }
    printNode(hp->elem[i]);
    if(RCHILD(i) < hp->size) {
        inorderTraversal(hp, RCHILD(i)) ;
    }
}

/*
    Function to display all the nodes in the min heap by doing a preorder traversal
*/
void preorderTraversal(minHeap *hp, int i) {
    if(LCHILD(i) < hp->size) {
        preorderTraversal(hp, LCHILD(i)) ;
    }
    if(RCHILD(i) < hp->size) {
        preorderTraversal(hp, RCHILD(i)) ;
    }
    printNode(hp->elem[i]);
}


/*
    Function to display all the nodes in the min heap by doing a post order traversal
*/
void postorderTraversal(minHeap *hp, int i) {
    printNode(hp->elem[i]);
    if(LCHILD(i) < hp->size) {
        postorderTraversal(hp, LCHILD(i)) ;
    }
    if(RCHILD(i) < hp->size) {
        postorderTraversal(hp, RCHILD(i)) ;
    }
}


/*
    Function to display all the nodes in the min heap by doing a level order traversal
*/
void levelorderTraversal(minHeap *hp) {
    int i ;
    for(i = 0; i < hp->size; i++) {
        printNode(hp->elem[i]);
    }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/9: heap.h
// RELATIVE PATH: metropolis-cuda/heap.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HEAP_H
#define HEAP_H


#define LCHILD(x) 2 * x + 1
#define RCHILD(x) 2 * x + 2
#define PARENT(x) x / 2

#include "findex.h"

/* node struct */
typedef struct node {
    float data ;
    findex_t coord;
} node ;


/* min heap */
typedef struct minHeap {
    int size ;
    node *elem ;
} minHeap ;


minHeap initMinHeap(int size);
void swap(node *n1, node *n2);
void printNode(node n);
void heapify(minHeap *hp, int i);
void buildMinHeap(minHeap *hp, int *arr, int size);
void insertNode(minHeap *hp, float data, findex_t frag);
void deleteNode(minHeap *hp);
node popRoot(minHeap *hp);
int getMaxNode(minHeap *hp, int i);
void deleteMinHeap(minHeap *hp);
void inorderTraversal(minHeap *hp, int i);
void preorderTraversal(minHeap *hp, int i);
void postorderTraversal(minHeap *hp, int i);
void levelorderTraversal(minHeap *hp);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/9: kernel_metropolis.h
// RELATIVE PATH: metropolis-cuda/kernel_metropolis.h
////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  trueke                                                                      //
//  A multi-GPU implementation of the exchange Monte Carlo method.              //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  Copyright © 2015 Cristobal A. Navarro, Wei Huang.                           //
//                                                                              //
//  This file is part of trueke.                                                //
//  trueke is free software: you can redistribute it and/or modify              //
//  it under the terms of the GNU General Public License as published by        //
//  the Free Software Foundation, either version 3 of the License, or           //
//  (at your option) any later version.                                         //
//                                                                              //
//  trueke is distributed in the hope that it will be useful,                   //
//  but WITHOUT ANY WARRANTY; without even the implied warranty of              //
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the               //
//  GNU General Public License for more details.                                //
//                                                                              //
//  You should have received a copy of the GNU General Public License           //
//  along with trueke.  If not, see <http://www.gnu.org/licenses/>.             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#ifndef _KERNEL_MONTECARLO_CUH_
#define _KERNEL_MONTECARLO_CUH_

// GPU-related definitions

#define sLx (BX+2)
#define sLy (BY+2)
#define sLz (BZ+2)

#define SVOLUME ((sLx)*(sLy)*(sLz))
#define BVOLUME ((BX)*((BY)/2)*(BZ))

#define BLOCKSIZE 8
#define BLOCK_STEPS 1
#define EPSILON 0.00000000001f

#define C(x,y,z,L)     ((z)*(L)*(L)+(y)*(L)+(x))
#define sC(x,y,z,Lx,Ly)  ((z+1)*(Ly)*(Lx)+(y+1)*(Lx)+(x+1))

typedef int site_t;
// kernel_metropolis
__global__ void
kernel_metropolis(const int N, const int L, site_t *s, const int *H, 
                  const float h, const float B, uint64_t *state, uint64_t *inc, int alt)
{

  // offsets
  int offx = blockIdx.x * BX;
  int offy = (2*blockIdx.y + ((blockIdx.x + blockIdx.z + alt) & 1)) * BY;
  int offz = blockIdx.z * BZ;

  // halo shared memory coords
  int sx = threadIdx.x;
  int sy1 = 2*threadIdx.y;
  int sy2 = 2*threadIdx.y + 1;
  int sz = threadIdx.z;

  // global coords
  int x = offx + sx;
  int y1 = offy + sy1;
  int y2 = offy + sy2;
  int z = offz + sz;

  //if(x >= N || y1 >= N || y2 >= N || z >= N)
  //return;

  // global and local and block id in soc
  int tid = z*L*L/4 + (blockIdx.y * BY/2 + threadIdx.y)*L + x;
  // shared memory
  __shared__ site_t ss[SVOLUME];

  // load the spins into shared memory
  ss[sC(sx, sy1, sz, sLx, sLy)] = s[C(x, y1, z, L)];
  ss[sC(sx, sy2, sz, sLx, sLy)] = s[C(x, y2, z, L)];
  // get the h1,h2 values for y1 y2.
  int h1 = H[C(x, y1, z, L)];
  int h2 = H[C(x, y2, z, L)];
  //printf("thread %i   h1=%i   h2=%i\n", tid, h1, h2);

  // ------------------------------------------------
  // halo
  // ------------------------------------------------
  // Y boundary
  if(threadIdx.y == 0){
    // we also check if we are on the limit of the lattice
    ss[sC(sx, -1, sz, sLx, sLy)] = (offy == 0) ? s[C(x, L-1, z, L)] : s[C(x, offy-1, z, L)];
  }
  if(threadIdx.y == BY/2-1){
    ss[sC(sx, BY, sz, sLx, sLy)] = (offy == L-BY) ? s[C(x, 0, z, L)] : s[C(x, offy+BY, z, L)];
  }

  // X boundary
  if(threadIdx.x == 0){
    if(blockIdx.x == 0){
      ss[sC(-1, sy1, sz, sLx, sLy)] = s[C(L-1, y1, z, L)];
      ss[sC(-1, sy2, sz, sLx, sLy)] = s[C(L-1, y2, z, L)];
    }
    else{
      ss[sC(-1, sy1, sz, sLx, sLy)] = s[C(offx-1, y1, z, L)];
      ss[sC(-1, sy2, sz, sLx, sLy)] = s[C(offx-1, y2, z, L)];
    }
  }
  if(threadIdx.x == BX-1){
    if(blockIdx.x == gridDim.x-1){
      ss[sC(BX, sy1, sz, sLx, sLy)] = s[C(0, y1, z, L)];
      ss[sC(BX, sy2, sz, sLx, sLy)] = s[C(0, y2, z, L)];
    }
    else{
      ss[sC(BX, sy1, sz, sLx, sLy)] = s[C(offx+BX, y1, z, L)];
      ss[sC(BX, sy2, sz, sLx, sLy)] = s[C(offx+BX, y2, z, L)];
    }
  }

  // Z boundary
  if(threadIdx.z == 0){
    if(blockIdx.z == 0){
      ss[sC(sx, sy1, -1, sLx, sLy)] = s[C(x, y1, L-1, L)];
      ss[sC(sx, sy2, -1, sLx, sLy)] = s[C(x, y2, L-1, L)];
    }
    else{
      ss[sC(sx, sy1, -1, sLx, sLy)] = s[C(x, y1, offz-1, L)];
      ss[sC(sx, sy2, -1, sLx, sLy)] = s[C(x, y2, offz-1, L)];
    }
  }
  if(threadIdx.z == BZ-1){
    if(blockIdx.z == gridDim.z-1){
      ss[sC(sx, sy1, BZ, sLx, sLy)] = s[C(x, y1, 0, L)];
      ss[sC(sx, sy2, BZ, sLx, sLy)] = s[C(x, y2, 0, L)];
    }
    else{
      ss[sC(sx, sy1, BZ, sLx, sLy)] = s[C(x, y1, offz+BZ, L)];
      ss[sC(sx, sy2, BZ, sLx, sLy)] = s[C(x, y2, offz+BZ, L)];
    }
  }

  // get random number state
  uint64_t lstate = state[tid];
  uint64_t linc = inc[tid];
  // the white and black y
  int wy = ((sx + sz) & 1)     + 2*threadIdx.y;
  int by = ((sx + sz + 1) & 1)  + 2*threadIdx.y;
  float dh;
  int c;

  __syncthreads();
  //#pragma unroll
  for(int i = 0; i < BLOCK_STEPS; ++i){

    /* -------- white update -------- */
    dh = (float)(ss[sC(sx, wy, sz, sLx, sLy)] * (
         (float)(ss[sC(sx-1,wy,sz, sLx, sLy)] + ss[sC(sx+1, wy, sz, sLx, sLy)] + 
                 ss[sC(sx,wy-1,sz, sLx, sLy)] + ss[sC(sx, wy+1, sz, sLx, sLy)] +
                 ss[sC(sx,wy,sz-1, sLx, sLy)] + ss[sC(sx, wy, sz+1, sLx, sLy)]) + h*h1));
    c = signbit(dh-EPSILON) | signbit(gpu_rand01(&lstate, &linc) - expf(dh * B));
    ss[sC(sx, wy, sz, sLx, sLy)] *= (1 - 2*c);
    __syncthreads();

    /* -------- black update -------- */
    dh = (float)(ss[sC(sx, by, sz, sLx, sLy)] * (
         (float)(ss[sC(sx-1,by,sz, sLx, sLy)] + ss[sC(sx+1, by, sz, sLx, sLy)] + 
                 ss[sC(sx,by-1,sz, sLx, sLy)] + ss[sC(sx, by+1, sz, sLx, sLy)] +
                 ss[sC(sx,by,sz-1, sLx, sLy)] + ss[sC(sx, by, sz+1, sLx, sLy)]) + h*h2));

    c = signbit(dh-EPSILON) | signbit(gpu_rand01(&lstate, &linc) - expf(dh * B));
    ss[sC(sx, by, sz, sLx, sLy)] *= (1 - 2*c);
    __syncthreads();
  }

  /* copy data back to gmem */
  s[C(x, y1, z, L)] = ss[sC(sx, sy1, sz, sLx, sLy)];
  s[C(x, y2, z, L)] = ss[sC(sx, sy2, sz, sLx, sLy)]; 
  /* update random number state */
  state[tid] = lstate;
  inc[tid] = linc;
}


// NOTE: the space of computation is 1/4 of N, so that is why each thread does quadruple work.
__global__ void 
kernel_reset_random_gpupcg(int *s, int N, uint64_t *state, uint64_t *inc)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  float v;
  /* Each thread gets same seed, a different sequence number, no offset */
  if( x >= N/4 ) return;

  /* get the prng state in register memory */
  uint64_t lstate = state[x];
  uint64_t linc = inc[x];

  // first random
  v = (int) (gpu_rand01(&lstate, &linc) + 0.5f);
  s[x] = 1-2*v;
  // second random
  v = (int) (gpu_rand01(&lstate, &linc) + 0.5f);
  s[x + N/4] = 1-2*v;
  // third random
  v = (int) (gpu_rand01(&lstate, &linc) + 0.5f);
  s[x + N/2 ]  = 1-2*v;
  // fourth random
  v = (int) (gpu_rand01(&lstate, &linc) + 0.5f);
  s[x + 3*N/4] = 1-2*v;

  /* save the state back to global memory */
  state[x] = lstate;
  inc[x] = linc;
}

template<typename T>
__global__ void kernel_reset(T *a, int N, T val){
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if(idx < N) a[idx] = val;
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/9: kernel_prng.h
// RELATIVE PATH: metropolis-cuda/kernel_prng.h
////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  trueke                                                                      //
//  A multi-GPU implementation of the exchange Monte Carlo method.              //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  Copyright © 2015 Cristobal A. Navarro, Wei Huang.                           //
//                                                                              //
//  This file is part of trueke.                                                //
//  trueke is free software: you can redistribute it and/or modify              //
//  it under the terms of the GNU General Public License as published by        //
//  the Free Software Foundation, either version 3 of the License, or           //
//  (at your option) any later version.                                         //
//                                                                              //
//  trueke is distributed in the hope that it will be useful,                   //
//  but WITHOUT ANY WARRANTY; without even the implied warranty of              //
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the               //
//  GNU General Public License for more details.                                //
//                                                                              //
//  You should have received a copy of the GNU General Public License           //
//  along with trueke.  If not, see <http://www.gnu.org/licenses/>.             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
#ifndef _KERNEL_PRNG_SETUP_
#define _KERNEL_PRNG_SETUP_


/*
 * PCG Random Number Generation for C.
 *
 * Copyright 2014 Melissa O'Neill <oneill@pcg-random.org>
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 *
 * For additional information about the PCG random number generation scheme,
 * including its license and other licensing options, visit
 *
 *       http://www.pcg-random.org
 */

/*
 * This code is derived from the full C implementation, which is in turn
 * derived from the canonical C++ PCG implementation. The C++ version
 * has many additional features and is preferable if you can use C++ in
 * your project.
 */

#include <limits.h>
#include <inttypes.h>

#define INV_UINT_MAX 2.3283064e-10f

__host__ __device__ 
inline uint32_t gpu_pcg32_random_r(uint64_t *state, uint64_t *inc);

__host__ __device__
inline void gpu_pcg32_srandom_r(uint64_t *state, uint64_t *inc, uint64_t initstate, uint64_t initseq)
{
  *state = 0U;
  *inc = (initseq << 1u) | 1u;
  gpu_pcg32_random_r(state, inc);
  *state += initstate;
  gpu_pcg32_random_r(state, inc);
}


__host__ __device__
inline uint32_t gpu_pcg32_random_r(uint64_t *state, uint64_t *inc)
{
  uint64_t oldstate = *state;
  *state = oldstate * 6364136223846793005ULL + *inc;
  uint32_t xorshifted = ((oldstate >> 18u) ^ oldstate) >> 27u;
  uint32_t rot = oldstate >> 59u;
  return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
}

__host__ __device__
inline float gpu_rand01(uint64_t *state, uint64_t *inc)
{
  return (float) gpu_pcg32_random_r(state, inc) * INV_UINT_MAX;
}




// Murmur hash 64-bit
__device__
uint64_t mmhash64( const void * key, int len, unsigned int seed )
{
  const uint64_t m = 0xc6a4a7935bd1e995;
  const int r = 47;

  uint64_t h = seed ^ (len * m);

  const uint64_t * data = (const uint64_t *)key;
  const uint64_t * end = data + (len/8);

  while(data != end){
    uint64_t k = *data++;

    k *= m; 
    k ^= k >> r; 
    k *= m; 

    h ^= k;
    h *= m; 
  }
  const unsigned char * data2 = (const unsigned char*)data;
  switch(len & 7)
  {
    case 7: h ^= uint64_t(data2[6]) << 48;
    case 6: h ^= uint64_t(data2[5]) << 40;
    case 5: h ^= uint64_t(data2[4]) << 32;
    case 4: h ^= uint64_t(data2[3]) << 24;
    case 3: h ^= uint64_t(data2[2]) << 16;
    case 2: h ^= uint64_t(data2[1]) << 8;
    case 1: h ^= uint64_t(data2[0]);
      h *= m;
  };

  h ^= h >> r;
  h *= m;
  h ^= h >> r;
  return h;
} 

__global__
void kernel_gpupcg_setup(uint64_t *state, uint64_t *inc, int N, 
                         uint64_t seed, uint64_t seq)
{
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  if( x < N ){
    // exclusive seeds, per replica sequences 
    uint64_t tseed = x + seed;
    uint64_t hseed = mmhash64(&tseed, sizeof(uint64_t), 17);
    uint64_t hseq = mmhash64(&seq, sizeof(uint64_t), 47);
    gpu_pcg32_srandom_r(&state[x], &inc[x], hseed, hseq);
  }
}
#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 6/9: kernel_reduction.h
// RELATIVE PATH: metropolis-cuda/kernel_reduction.h
////////////////////////////////////////////////////////////////////////////////

//  trueke                                                                      //
//  A multi-GPU implementation of the exchange Monte Carlo method.              //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  Copyright © 2015 Cristobal A. Navarro, Wei Huang.                           //
//                                                                              //
//  This file is part of trueke.                                                //
//  trueke is free software: you can redistribute it and/or modify              //
//  it under the terms of the GNU General Public License as published by        //
//  the Free Software Foundation, either version 3 of the License, or           //
//  (at your option) any later version.                                         //
//                                                                              //
//  trueke is distributed in the hope that it will be useful,                   //
//  but WITHOUT ANY WARRANTY; without even the implied warranty of              //
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the               //
//  GNU General Public License for more details.                                //
//                                                                              //
//  You should have received a copy of the GNU General Public License           //
//  along with trueke.  If not, see <http://www.gnu.org/licenses/>.             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
#ifndef _REDUCTION_H_
#define _REDUCTION_H_

/* warp reduction with shfl function */
template < typename T >
__inline__ __device__ float warp_reduce(T val)
{
  for (int offset = WARPSIZE >> 1; offset > 0; offset >>= 1)
    val += __shfl_down_sync(0xFFFFFFFF, val, offset);
  return val;
}

/* block reduction with warp reduction */
template < typename T >
__inline__ __device__ float block_reduce(T val)
{
  static __shared__ T shared[WARPSIZE];
  int tid = threadIdx.z * BY * BX + threadIdx.y * BX + threadIdx.x;
  int lane = tid & (WARPSIZE-1);
  int wid = tid/WARPSIZE;
  val = warp_reduce<T>(val);

  if(lane == 0)
    shared[wid] = val;

  __syncthreads();

  val = (tid < (blockDim.x * blockDim.y * blockDim.z)/WARPSIZE) ? shared[lane] : 0;
  if(wid == 0){
    val = warp_reduce<T>(val);
  }
  return val;
}


/* energy reduction using block reduction */
template <typename T>
__global__ void kernel_redenergy(const int *s, int L, T *out, const int *H, float h)
{
  // offsets
  int x = blockIdx.x *blockDim.x + threadIdx.x;
  int y = blockIdx.y *blockDim.y + threadIdx.y;
  int z = blockIdx.z *blockDim.z + threadIdx.z;
  int tid = threadIdx.z * BY * BX + threadIdx.y * BX + threadIdx.x;
  int id = C(x,y,z,L);
  // this optimization only works for L being a power of 2
  //float sum = -(float)(s[id] * ((float)(s[C((x+1) & (L-1), y, z, L)] + 
  // s[C(x, (y+1) & (L-1), z, L)] + s[C(x, y, (z+1) & (L-1), L)]) + h*H[id]));

  // this line works always
  float sum = -(float)(s[id] * ((float)(s[C((x+1) >=  L? 0: x+1, y, z, L)] + 
              s[C(x, (y+1) >= L? 0 : y+1, z, L)] + s[C(x, y, (z+1) >= L? 0 : z+1, L)]) + h*H[id]));
  sum = block_reduce<T>(sum); 

  if(tid == 0) atomicAdd(out, sum);
}


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/9: main.cu
// RELATIVE PATH: metropolis-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  trueke                                                                      //
//  A multi-GPU implementation of the exchange Monte Carlo method.              //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////
//                                                                              //
//  Copyright © 2015 Cristobal A. Navarro, Wei Huang.                           //
//                                                                              //
//  This file is part of trueke.                                                //
//  trueke is free software: you can redistribute it and/or modify              //
//  it under the terms of the GNU General Public License as published by        //
//  the Free Software Foundation, either version 3 of the License, or           //
//  (at your option) any later version.                                         //
//                                                                              //
//  trueke is distributed in the hope that it will be useful,                   //
//  but WITHOUT ANY WARRANTY; without even the implied warranty of              //
//  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the               //
//  GNU General Public License for more details.                                //
//                                                                              //
//  You should have received a copy of the GNU General Public License           //
//  along with trueke.  If not, see <http://www.gnu.org/licenses/>.             //
//                                                                              //
//////////////////////////////////////////////////////////////////////////////////

#include "utils.h"
#include "kernel_prng.h"
#include "kernel_metropolis.h"
#include "kernel_reduction.h"

int main(int argc, char **argv){

  int L         = 32;
  int R         = 1;
  int atrials   = 1;
  int ains      = 1;
  int apts      = 1;
  int ams       = 1;
  uint64_t seed = 2;  
  float TR      = 0.1f; 
  float dT      = 0.1f; 
  float h       = 0.1f;

  for (int i=0; i<argc; i++) {
    /* lattice size and number of replicas */
    if(strcmp(argv[i],"-l") == 0){
      L = atoi(argv[i+1]);  
      if ( (L % 32) != 0 ) {
        fprintf(stderr, "lattice dimensional size must be multiples of 32");
        exit(1);
      }
      R = atoi(argv[i+2]);
    }
    /* get TR and dT */
    else if(strcmp(argv[i],"-t") == 0){
      TR = atof(argv[i+1]);
      dT = atof(argv[i+2]);
    }
    /* the magnetic field constant */
    else if(strcmp(argv[i],"-h") == 0){
      h = atof(argv[i+1]);
    }
    /* adaptative dt parameters (number of trials, insertions, tempering, simulation  */
    else if(strcmp(argv[i], "-a") == 0){
      atrials = atoi(argv[i+1]);
      ains = atoi(argv[i+2]);
      apts = atoi(argv[i+3]);
      ams = atoi(argv[i+4]);
    }
    /* seed for random number generation */
    else if(strcmp(argv[i],"-z") == 0){
      seed = atol(argv[i+1]);
    }
  }

  /* total number of spins per replica */
  int N = (L)*(L)*(L);

  /* compute Ra to be the final size Ra = R + TL */
  int Ra = R + (atrials * ains);

  /* active replicas per gpu */
  int ar = R;

  /* replica pool per gpu */
  int rpool = Ra;


  /* parameter seed */
  uint64_t hpcgs, hpcgi;

  gpu_pcg32_srandom_r(&hpcgs, &hpcgi, seed, 1);
  seed = gpu_pcg32_random_r(&hpcgs, &hpcgi);

  /* build the space of computation for the lattices */
  dim3 mcblock (BX, BY / 2, BZ);
  dim3 mcgrid ((L + BX - 1) / BX, (L + BY - 1) / (2 * BY), (L + BZ - 1) / BZ);
  dim3 lblock (BLOCKSIZE1D, 1, 1);
  dim3 lgrid  ((N + BLOCKSIZE1D - 1) / BLOCKSIZE1D, 1, 1);

  /* build the space of computation for random numbers and lattice simulation */
  dim3 prng_block (BLOCKSIZE1D, 1, 1);
  dim3 prng_grid (((N / 4) + BLOCKSIZE1D - 1) / BLOCKSIZE1D, 1, 1);

  /* T is a sorted temp array */
  float* T = (float*)malloc(sizeof(float) * Ra);

  /* allocate the replica pool */
  int** mdlat = (int**) malloc(sizeof(int *) * rpool);
  /* per temperature counter array */
  float* aex = (float*) malloc(sizeof(float) * rpool);
  /* per temperature counter array */
  float* aavex = (float*)malloc(sizeof(float) * rpool);
  /* exchange energies */
  float* aexE = (float*)malloc(sizeof(float) * rpool);

  /* PRNG states volume, one state per thread */
  uint64_t** apcga = (uint64_t**)malloc(sizeof(uint64_t*) * rpool);
  uint64_t** apcgb = (uint64_t**)malloc(sizeof(uint64_t*) * rpool);

  /* fragmented indices for replicas temperature sorted */
  findex_t* arts = (findex_t*)malloc(sizeof(findex_t) * rpool);
  /* fragmented indices for temperatures replica sorted */
  findex_t* atrs = (findex_t*)malloc(sizeof(findex_t) * rpool);
  /* fragmented temperatures sorted */
  float* aT = (float*)malloc(sizeof(float) * rpool);

  /* malloc device magnetic field */
  int* dH;
  cudaMalloc((void**)&dH, sizeof(int)*N);

  /* malloc device energy reductions */
  float* dE;
  cudaMalloc((void**)&dE, sizeof(float)*rpool);

  /* malloc the data for 'r' replicas on each GPU */
  for (int k = 0; k < rpool; ++k) {
    cudaMalloc(&mdlat[k], sizeof(int) * N);
    cudaMalloc(&apcga[k], (N/4) * sizeof(uint64_t));
    cudaMalloc(&apcgb[k], (N/4) * sizeof(uint64_t));
    // offset and sequence approach
    kernel_gpupcg_setup<<<prng_grid, prng_block>>>(apcga[k], apcgb[k], N/4, 
        seed + N/4 * k, k);
  }

  /* host memory setup for each replica */
  for(int i = 0; i < R; i++){
    /* array of temperatures increasing order */
    T[i] = TR - (R-1 - i)*dT;
  }

  int count = 0;
  for(int j = 0; j < ar; ++j){
    arts[j] = atrs[j] = (findex_t){0, j};
    aT[j] = TR - (float)(R - 1 - count) * dT;
    aex[j] = 0;
    ++count;
  }

  /* print parameters */
  printf("\tparameters:{\n");
  printf("\t\tL:                            %i\n", L);
  printf("\t\tvolume:                       %i\n", N);
  printf("\t\t[TR,dT]:                      [%f, %f]\n", TR, dT);
  printf("\t\t[atrials, ains, apts, ams]:   [%i, %i, %i, %i]\n", atrials, ains, apts, ams);
  printf("\t\tmag_field h:                  %f\n", h);
  printf("\t\treplicas:                     %i\n", R);
  printf("\t\tseed:                         %lu\n", seed);

  /* find good temperature distribution */
  FILE *fw = fopen("trials.dat", "w");
  fprintf(fw, "trial  av  min max\n");

  double total_ktime = 0.0;

  double start = rtclock();

  /* each adaptation iteration improves the temperature distribution */
  for (int trial = 0; trial < atrials; ++trial) {

    /* progress printing */
    printf("[trial %i of %i]\n", trial+1, atrials); fflush(stdout);

    /* distribution for H */
    kernel_reset_random_gpupcg<<<lgrid, lblock>>>(dH, N, apcga[0], apcgb[0]);  
    
    /* reset ex counters */
    reset_array(aex, rpool, 0.0f);

    /* reset average ex counters */
    reset_array(aavex, rpool, 0.0f);

    /* reset gpu data with a new seed from the sequential PRNG */
    seed = gpu_pcg32_random_r(&hpcgs, &hpcgi);

    for (int k = 0; k < ar; ++k) {
      kernel_reset<int><<< lgrid, lblock >>>(mdlat[k], N, 1);
      cudaCheckErrors("kernel: reset spins up");

      kernel_gpupcg_setup<<<prng_grid, prng_block>>>(apcga[k], apcgb[k], N/4, 
          seed + (uint64_t)(N/4 * k), k);
      cudaCheckErrors("kernel: prng reset");
    }

    /* parallel tempering */
    for(int p = 0; p < apts; ++p) {

      double k_start = rtclock();

      /* metropolis simulation */
      for(int i = 0; i < ams; ++i) {
        for(int k = 0; k < ar; ++k) {

          kernel_metropolis<<< mcgrid, mcblock >>>(N, L, mdlat[k], dH, h, 
              -2.0f/aT[atrs[k].i], apcga[k], apcgb[k], 0);
        }

        cudaDeviceSynchronize();
        cudaCheckErrors("mcmc: kernel metropolis white launch");

        for(int k = 0; k < ar; ++k) {
          kernel_metropolis<<< mcgrid, mcblock >>>(N, L, mdlat[k], dH, h, 
              -2.0f/aT[atrs[k].i], apcga[k], apcgb[k], 1);
        }

        cudaDeviceSynchronize();
        cudaCheckErrors("mcmc: kernel metropolis black launch");
      }

      double k_end = rtclock();
      total_ktime += k_end - k_start; 

      /* compute energies for exchange */
      // adapt_ptenergies(s, tid);
      kernel_reset<float><<< (ar + BLOCKSIZE1D - 1)/BLOCKSIZE1D, BLOCKSIZE1D >>> (dE, ar, 0.0f);
      cudaDeviceSynchronize();

      /* compute one energy reduction for each replica */
      dim3 block(BX, BY, BZ);
      dim3 grid((L + BX - 1)/BX, (L + BY - 1)/BY,  (L + BZ - 1)/BZ);

      for(int k = 0; k < ar; ++k){
        /* launch reduction kernel for k-th replica */
        kernel_redenergy<float><<<grid, block>>>(mdlat[k], L, dE + k, dH, h);
        cudaDeviceSynchronize();
        cudaCheckErrors("kernel_redenergy");
      }
      cudaMemcpy(aexE, dE, ar*sizeof(float), cudaMemcpyDeviceToHost);

      /* exchange phase */
      double delta = 0.0;
      findex_t fnow, fleft;
      fnow.f = 0;  // the f field is always 0 for a single GPU
      fnow.i = ar-1;
      /* traverse in reverse temperature order */
      for (int k = R-1; k > 0; --k) {
        if((k % 2) == (p % 2)){
          fgoleft(&fnow, ar);
          continue;
        }
        fleft = fgetleft(fnow, ar);

        delta = (1.0f/aT[fnow.i] - 1.0f/aT[fleft.i]) *
          (aexE[arts[fleft.i].i] - aexE[arts[fnow.i].i]);

        double randme = gpu_rand01(&hpcgs, &hpcgi);

        if( delta < 0.0 || randme < exp(-delta) ){
          //adapt_swap(s, fnow, fleft);
          findex_t t1 = arts[fnow.i];
          findex_t t2 = arts[fleft.i];
          findex_t taux = atrs[t1.i];
          findex_t raux = arts[fnow.i];

          /* swap rts */
          arts[fnow.i] = arts[fleft.i];
          arts[fleft.i] = raux;

          /* swap trs */
          atrs[t1.i] = atrs[t2.i];
          atrs[t2.i] = taux;

          /* this array is temp sorted */
          aex[fnow.i] += 1.0f;
        }
        fgoleft(&fnow, ar);
      }
      printf("\rpt........%i%%", 100 * (p + 1)/apts); fflush(stdout);
    }

    double avex = 0;
    for(int k = 1; k < ar; ++k){
      avex += aavex[k] = 2.0 * aex[k] / (double)apts;
    }
    avex /= (double)(R-1);

    double minex = 1;
    for(int k = 1; k < ar; ++k){
      if (aavex[k] < minex)  minex = aavex[k];
    }

    double maxex = 0;
    for(int k = 1; k < ar; ++k){
      if (aavex[k] > maxex)  maxex = aavex[k];
    }

    fprintf(fw, "%d %f  %f  %f\n", trial, avex, minex, maxex); 
    fflush(fw);

    printf(" [<avg> = %.3f <min> = %.3f <max> = %.3f]\n\n", avex, minex, maxex);
    printarrayfrag(aex, ar, "aex");
    printarrayfrag(aavex, ar, "aavex");
    printindexarrayfrag(aexE, arts, ar, "aexE");

    // update aT, R, ar after insertion
    insert_temps(aavex, aT, &R, &ar, ains);

    // update aT
    rebuild_temps(aT, R, ar);

    // update arts and atrs
    rebuild_indices(arts, atrs, ar);

  } // atrials

  double end = rtclock();
  printf("Total trial time %.2f secs\n", end-start);
  printf("Total kernel time (metropolis simulation) %.2f secs\n", total_ktime);

  fclose(fw);
  for(int i = 0; i < rpool; ++i) {
    cudaFree(mdlat[i]);
    cudaFree(apcga[i]);
    cudaFree(apcgb[i]);
  }

  cudaFree(dH);
  cudaFree(dE);
  
  free(T);
  free(aex);
  free(aavex);
  free(aexE);
  free(mdlat);
  free(apcga);
  free(apcgb);
  free(arts);
  free(atrs);
  free(aT);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/9: utils.cu
// RELATIVE PATH: metropolis-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

/* compare two floats */
int floatcomp(const void* elem1, const void* elem2){
  if(*(const float*)elem1 < *(const float*)elem2)
    return -1;
  return *(const float*)elem1 > *(const float*)elem2;
}

void fgoleft(findex_t *frag, int ar){
  frag->i -= 1;
  if(frag->i < 0){
    frag->f -= 1;
    frag->i = ar - 1;
  }
  if(frag->f < 0){
    *frag = (findex_t){-1,-1};
  }
}

/* get the left frag position */
findex_t fgetleft(findex_t frag, int ar){
  findex_t out = frag;
  out.i -= 1;
  if(out.i < 0){
    out.f -= 1;
    out.i = ar - 1;
  }
  if(out.f < 0){
    out = (findex_t){-1,-1};
  }
  return out;
}

/* put the new value well distributed in a GPU */
void newtemp(float *aT, int *ar, int *R, findex_t l){
  findex_t left = fgetleft(l, *ar);
  float ntemp = (aT[l.i] + aT[left.i])/2.0f;
  //printf("new Temp = (%f + %f)/2 = %f\n", s->aT[l.f][l.i], s->aT[left.f][left.i], ntemp);
  aT[*ar] = ntemp;
  (*ar)++;
  /* update the number of active replicas */
  (*R)++;
  //printf("new R = %i\n", s->R);
}

/* rebuild the temperatures, sorted */
void rebuild_temps(float *aT, int R, int ar){
  int count  = 0;
  float *flat = (float*)malloc(sizeof(float)*R);
  /* flatten the temperatures */
  for(int j=0; j<ar; ++j){
    flat[count++] = aT[j];
  }

  /* sort them */
  qsort(flat, R, sizeof(float), floatcomp);

  /* fragment the sorted temperatures */
  count = 0;
  for(int j=0; j<ar; ++j){
    aT[j] = flat[count++];
  }
  free(flat);
}

/* insert temperatures at the "ins" lowest exchange places */
void insert_temps(float *aavex, float *aT, int *R, int *ar, int ains){
  /* minheap */
  minHeap hp = initMinHeap(0);
  /* put average exchange rates in a min heap */
  for(int j = *ar-1; j > 0; --j){
    //printf("inserting [%f, {%i ,%i}] \n", s->aavex[i][j], i, j);
    insertNode(&hp, aavex[j], (findex_t){0, j});
  }
  //printf("heap has size = %i      s->ains = %i\n", hp.size, s->ains);
  /* get the lowest "ins" exchange rates */
  for(int i = 0; i < ains && hp.size > 0; ++i){
    node nod = popRoot(&hp);
    //printf("heap now is size  = %i:\n", hp.size);
    //levelorderTraversal(&hp);
    newtemp(aT, ar, R, nod.coord);
    //printarrayfrag<float>(s->aT, s->ngpus, s->gpur, "aT");
  }
}

/* rebuild atrs and arts indices */
void rebuild_indices(findex_t* arts, findex_t *atrs, int ar) {
  for(int j = 0; j < ar; ++j){
    arts[j] = atrs[j] = (findex_t){0, j};
  }
}


void printarray(float *a, int n, const char *name){
  std::cout << name << "\t = [";
  for(int i = 0; i < n; ++i){
    std::cout << a[i] << ", ";
  }
  printf("]\n");
}

/* print indexed fragmented array */
void printindexarray(float *a, int *ind, int n, const char *name){
  std::cout << name << "\t = [";
  for(int i = 0; i < n; ++i){
    std::cout << a[ind[i]] << ", ";
  }
  std::cout << "]\n";
}

/* print indexed fragmented array */
void printindexarrayfrag(float *a, findex* ind, int m, const char *name){
  std::cout << name << "\t = [";
  for(int j = 0; j < m; ++j){
    std::cout << a[ind[j].i] << ", ";
  }
  std::cout << "    ";
  std::cout << "]\n";
}

void printarrayfrag(float *a, int m, const char *name){
  std::cout << name << "\t = [";
  for(int j = 0; j < m; ++j) {
    std::cout << a[j] << ", ";
  }
  printf("]\n");
}

void reset_array(float *a, int n, float val){
  for(int i=0; i<n; ++i){
    a[i] = val;
  }
}

double rtclock()
{
  struct timezone Tzp;
  struct timeval Tp;
  int stat;
  stat = gettimeofday (&Tp, &Tzp);
  if (stat != 0) printf("Error return from gettimeofday: %d",stat);
  return(Tp.tv_sec + Tp.tv_usec*1.0e-6);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 9/9: utils.h
// RELATIVE PATH: metropolis-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILS_H
#define UTILS_H

#include <cuda.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/time.h>
#include <iostream>

#include "heap.h"

#define cudaCheckErrors(msg) \
  do { \
    cudaError_t __err = cudaGetLastError(); \
    if (__err != cudaSuccess) { \
      fprintf(stderr, "Fatal error: %s (%s at %s:%d)\n", \
          msg, cudaGetErrorString(__err), __FILE__, __LINE__); \
      fprintf(stderr, "*** FAILED - ABORTING\n"); \
      exit(1); \
    } \
  } while(0)


#define WARPSIZE 32

#ifndef BX
#define BX  16
#endif

#ifndef BY
#define BY  8
#endif

#ifndef BZ
#define BZ  4
#endif

#ifndef BLOCKSIZE1D 
#define BLOCKSIZE1D 256
#endif


void printarray(float *a, int n, const char *name);

void printarrayfrag(float *a, int m, const char *name);

void printindexarrayfrag(float *a, findex* ind, int m, const char *name);

void reset_array(float *a, int n, float val);

void fgoleft(findex_t *frag, int ar);

findex_t fgetleft(findex_t frag, int ar);

void newtemp(float *aT, int *ar, int *R, findex_t l);

void rebuild_temps(float *aT, int R, int ar);

void insert_temps(float *aavex, float *aT, int *R, int *ar, int ains);

void rebuild_indices(findex_t* arts, findex_t *atrs, int ar) ;

double rtclock();

#endif


