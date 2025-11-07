================================================================================
PROGRAM: hybridsort-cuda
SOURCE FILES: 20
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/20: bucketsort.cu
// RELATIVE PATH: hybridsort-cuda/bucketsort.cu
////////////////////////////////////////////////////////////////////////////////

#include <fcntl.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#include "bucketsort.h"

// CUDA kernels
#include "kernel_bucketcount.h"
#include "kernel_bucketprefix.h"
#include "kernel_bucketsort.h"
#include "kernel_histogram.h"

////////////////////////////////////////////////////////////////////////////////
// Forward declarations
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints,
    float histo_width);

////////////////////////////////////////////////////////////////////////////////
// Given the input array of floats and the min and max of the distribution,
// sort the elements into float4 aligned buckets of roughly equal size
////////////////////////////////////////////////////////////////////////////////
void bucketSort(float *d_input, float *d_output, int listsize,
    int *sizes, int *nullElements, float minimum, float maximum,
    unsigned int *origOffsets)
{

  const int histosize = 1024;
  //  ////////////////////////////////////////////////////////////////////////////
  //  // First pass - Create 1024 bin histogram
  //  ////////////////////////////////////////////////////////////////////////////
  unsigned int* h_offsets = (unsigned int *) malloc(DIVISIONS * sizeof(unsigned int));
  for(int i = 0; i < DIVISIONS; i++){
    h_offsets[i] = 0;
  }
  float* pivotPoints = (float *)malloc(DIVISIONS * sizeof(float));
  float* historesult = (float *)malloc(histosize * sizeof(float));

  int blocks = ((listsize - 1) / (BUCKET_THREAD_N * BUCKET_BAND)) + 1;

  float *d_input_buff;
  unsigned int* d_offsets_buff;
  cudaMalloc((void**)&d_input_buff, sizeof(float)*(listsize + DIVISIONS*4));
  cudaMemcpyAsync(d_input_buff, d_input, sizeof(float)*(listsize + DIVISIONS*4), cudaMemcpyHostToDevice, 0);
  cudaMalloc((void**)&d_offsets_buff, sizeof(unsigned int)*DIVISIONS);

  size_t global_histogram = 6144;

#ifdef HISTO_WG_SIZE_0
  size_t local_histogram = HISTO_WG_SIZE_0;
#else
  size_t local_histogram = 96;
#endif

  cudaMemcpyAsync(d_offsets_buff, h_offsets, sizeof(unsigned int)*DIVISIONS, cudaMemcpyHostToDevice, 0);
  histogram1024<<<global_histogram/local_histogram, local_histogram>>>(
      d_offsets_buff, d_input_buff, listsize, minimum, maximum);
  cudaMemcpy(h_offsets, d_offsets_buff, sizeof(unsigned int)*histosize, cudaMemcpyDeviceToHost);

  for(int i=0; i<histosize; i++) {
    historesult[i] = (float)h_offsets[i];
  }


  //  ///////////////////////////////////////////////////////////////////////////
  //  // Calculate pivot points (CPU algorithm)
  //  ///////////////////////////////////////////////////////////////////////////
  calcPivotPoints(historesult, histosize, listsize, DIVISIONS,
      minimum, maximum, pivotPoints,
      (maximum - minimum)/(float)histosize);
  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Count the bucket sizes in new divisions
  //  ///////////////////////////////////////////////////////////////////////////


  float* d_pivotPoints_buff;
  int* d_indice_buff;
  unsigned int* d_prefixoffsets_buff;

  cudaMalloc((void**)&d_pivotPoints_buff, sizeof(float)*DIVISIONS);
  cudaMemcpyAsync(d_pivotPoints_buff, pivotPoints, sizeof(float)*DIVISIONS, cudaMemcpyHostToDevice, 0);

  cudaMalloc((void**)&d_indice_buff, sizeof(int)*listsize);
  cudaMalloc((void**)&d_prefixoffsets_buff, sizeof(unsigned int)* blocks * BUCKET_BLOCK_MEMORY);

  bucketcount<<<blocks, BUCKET_THREAD_N>>>(d_input_buff, d_indice_buff, d_prefixoffsets_buff,
      d_pivotPoints_buff, listsize); 

  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Prefix scan offsets and align each division to float4 (required by
  //  // mergesort)
  //  ///////////////////////////////////////////////////////////////////////////
#ifdef BUCKET_WG_SIZE_0
  size_t localpre = BUCKET_WG_SIZE_0;
#else
  size_t localpre = 128;
#endif
  size_t globalpre = DIVISIONS;

  bucketprefix<<<globalpre/localpre, localpre>>>(d_prefixoffsets_buff, d_offsets_buff, blocks);

  // copy the sizes from device to host
  cudaMemcpy(h_offsets, d_offsets_buff, sizeof(unsigned int)*DIVISIONS, cudaMemcpyDeviceToHost);

  origOffsets[0] = 0;
  for(int i=0; i<DIVISIONS; i++){
    origOffsets[i+1] = h_offsets[i] + origOffsets[i];
    if((h_offsets[i] % 4) != 0){
      nullElements[i] = (h_offsets[i] & ~3) + 4 - h_offsets[i];
    }
    else nullElements[i] = 0;
  }
  for(int i=0; i<DIVISIONS; i++) sizes[i] = (h_offsets[i] + nullElements[i])/4;
  for(int i=0; i<DIVISIONS; i++) {
    if((h_offsets[i] % 4) != 0)  h_offsets[i] = (h_offsets[i] & ~3) + 4;
  }
  for(int i=1; i<DIVISIONS; i++) h_offsets[i] = h_offsets[i-1] + h_offsets[i];
  for(int i=DIVISIONS - 1; i>0; i--) h_offsets[i] = h_offsets[i-1];
  h_offsets[0] = 0;

  //  ///////////////////////////////////////////////////////////////////////////
  //  // Finally, sort the lot
  //  ///////////////////////////////////////////////////////////////////////////

  // update the h_offsets on the device
  cudaMemcpyAsync(d_offsets_buff, h_offsets, sizeof(unsigned int)*DIVISIONS, cudaMemcpyHostToDevice, 0);

  float* d_bucketOutput;
  cudaMalloc((void**)&d_bucketOutput, sizeof(float)*(listsize + DIVISIONS*4)); 
  cudaMemcpyAsync(d_bucketOutput, d_output, sizeof(float)*(listsize + DIVISIONS*4), cudaMemcpyHostToDevice,0); 

  bucketsort<<<blocks, BUCKET_THREAD_N>>>(d_input_buff, d_indice_buff, d_bucketOutput,
      d_prefixoffsets_buff, d_offsets_buff, listsize);

  cudaMemcpy(d_output, d_bucketOutput, sizeof(float)*(listsize + DIVISIONS*4), cudaMemcpyDeviceToHost);

  cudaFree(d_bucketOutput);
  cudaFree(d_input_buff);
  cudaFree(d_offsets_buff);
  cudaFree(d_pivotPoints_buff);
  cudaFree(d_indice_buff);
  cudaFree(d_prefixoffsets_buff);
  free(pivotPoints);
  free(historesult);
}
////////////////////////////////////////////////////////////////////////////////
// Given a histogram of the list, figure out suitable pivotpoints that divide
// the list into approximately listsize/divisions elements each
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints, float histo_width)
{
  float elemsPerSlice = listsize/(float)divisions;
  float startsAt = min;
  float endsAt = min + histo_width;
  float we_need = elemsPerSlice;
  int p_idx = 0;
  for(int i=0; i<histosize; i++)
  {
    if(i == histosize - 1){
      if(!(p_idx < divisions)){
        pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      }
      break;
    }
    while(histogram[i] > we_need){
      if(!(p_idx < divisions)){
        printf("i=%d, p_idx = %d, divisions = %d\n", i, p_idx, divisions);
        exit(0);
      }
      pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      startsAt += (we_need/histogram[i]) * histo_width;
      histogram[i] -= we_need;
      we_need = elemsPerSlice;
    }
    // grab what we can from what remains of it
    we_need -= histogram[i];

    startsAt = endsAt;
    endsAt += histo_width;
  }
  while(p_idx < divisions){
    pivotPoints[p_idx] = pivotPoints[p_idx-1];
    p_idx++;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/20: bucketsort.h
// RELATIVE PATH: hybridsort-cuda/bucketsort.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __BUCKETSORT
#define __BUCKETSORT

#include <cuda.h>

#define LOG_DIVISIONS	10
#define DIVISIONS		(1 << LOG_DIVISIONS)

#define BUCKET_WARP_LOG_SIZE	5
#define BUCKET_WARP_N			1

#ifdef BUCKET_WG_SIZE_1
#define BUCKET_THREAD_N BUCKET_WG_SIZE_1
#else
#define BUCKET_THREAD_N			(BUCKET_WARP_N << BUCKET_WARP_LOG_SIZE)
#endif
#define BUCKET_BLOCK_MEMORY		(DIVISIONS * BUCKET_WARP_N)
#define BUCKET_BAND				128

#define HISTOGRAM_BIN_COUNT  1024
#define HISTOGRAM_BLOCK_MEMORY  (3 * HISTOGRAM_BIN_COUNT)
#define IMUL(a, b) __mul24(a, b)


void bucketSort(float *d_input, float *d_output, int listsize,
				int *sizes, int *nullElements, float minimum, float maximum,
				unsigned int *origOffsets);
double getBucketTime();

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/20: hybridsort.cu
// RELATIVE PATH: hybridsort-cuda/hybridsort.cu
////////////////////////////////////////////////////////////////////////////////


#ifdef _WIN32
#  define WINDOWS_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#endif
#include <fcntl.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include "bucketsort.h"
#include "mergesort.h"
#include <time.h>
#define TIMER 

////////////////////////////////////////////////////////////////////////////////

// Use a static data size for simplicity
//
#define SIZE (50000000)

////////////////////////////////////////////////////////////////////////////////
int compare(const void *a, const void *b) {
  if(*((float *)a) < *((float *)b)) return -1;
  else if(*((float *)a) > *((float *)b)) return 1;
  else return 0;
}

////////////////////////////////////////////////////////////////////////////////
float4* runMergeSort(int listsize, int divisions,
    float4 *d_origList, float4 *d_resultList,
    int *sizes, int *nullElements,
    unsigned int *origOffsets);

int main(int argc, char** argv)
{
  // Fill our data set with random float values
  int numElements = 0 ;

  if(strcmp(argv[1],"r") ==0) {
    numElements = SIZE;
  }
  else {
    FILE *fp;
    fp = fopen(argv[1],"r");
    if(fp == NULL) {
      printf("Error reading file \n");
      exit(EXIT_FAILURE);
    }
    int count = 0;
    float c;

    while(fscanf(fp,"%f",&c) != EOF) {
      count++;
    }
    fclose(fp);

    numElements = count;
  }
  printf("Sorting list of %d floats.\n", numElements);
  int mem_size = (numElements + (DIVISIONS*4))*sizeof(float);
  // Allocate enough for the input list
  float *cpu_idata = (float *)malloc(mem_size);
  float *cpu_odata = (float *)malloc(mem_size);
  // Allocate enough for the output list on the cpu side
  float *d_output = (float *)malloc(mem_size);
  // Allocate enough memory for the output list on the gpu side
  float *gpu_odata; // = (float *)malloc(mem_size);
  float datamin = FLT_MAX;
  float datamax = -FLT_MAX;

  if(strcmp(argv[1],"r")==0) {
    for (int i = 0; i < numElements; i++) {
      // Generate random floats between 0 and 1 for the input data
      cpu_idata[i] = (float) rand() / RAND_MAX;

      //Compare data at index to data minimum, if less than current minimum, set that element as new minimum
      datamin = fminf(cpu_idata[i], datamin);
      //Same as above but for maximum
      datamax = fmaxf(cpu_idata[i], datamax);
    }
  }
  else {
    FILE *fp;
    fp = fopen(argv[1],"r");
    for(int i = 0; i < numElements; i++) {
      fscanf(fp,"%f",&cpu_idata[i]);
      datamin = fminf(cpu_idata[i], datamin);
      datamax = fmaxf(cpu_idata[i],datamax);
    }
  }
  FILE *tp;
  const char filename2[]="./hybridinput.txt";
  tp = fopen(filename2,"w");
  for(int i = 0; i < SIZE; i++) {
    fprintf(tp,"%f ",cpu_idata[i]); 
  }

  fclose(tp);
  memcpy(cpu_odata, cpu_idata, mem_size);

  int *sizes = (int*) malloc(DIVISIONS * sizeof(int));
  int *nullElements = (int*) malloc(DIVISIONS * sizeof(int));
  unsigned int *origOffsets = (unsigned int *) malloc((DIVISIONS + 1) * sizeof(int));

  // time bucketsort
  clock_t bucketsort_start = clock();
  bucketSort(cpu_idata,d_output,numElements,sizes,nullElements,datamin,datamax, origOffsets);
  clock_t bucketsort_diff = clock() - bucketsort_start;

  float4 *d_origList = (float4*) d_output;
  float4 *d_resultList = (float4*) cpu_idata;

  int newlistsize = 0;
  for(int i = 0; i < DIVISIONS; i++){
    newlistsize += sizes[i] * 4;
  }

  // time mergesort
  clock_t mergesort_start = clock();
  float4* mergeresult = runMergeSort(newlistsize,DIVISIONS,d_origList,d_resultList,sizes,nullElements,origOffsets);
  clock_t mergesort_diff = clock() - mergesort_start;
  gpu_odata = (float*)mergeresult;

#ifdef TIMER
  float bucketsort_msec = bucketsort_diff * 1000 / CLOCKS_PER_SEC;
  float mergesort_msec = mergesort_diff * 1000 / CLOCKS_PER_SEC;


  printf("GPU execution time: %0.3f ms  \n", bucketsort_msec+mergesort_msec);
  printf("  --Bucketsort execution time: %0.3f ms \n", bucketsort_msec);
  printf("  --Mergesort execution time: %0.3f ms \n", mergesort_msec);
#endif


  // always verifiy
  clock_t cpu_start = clock(), cpu_diff;

  qsort(cpu_odata, numElements, sizeof(float), compare);
  cpu_diff = clock() - cpu_start;
  float cpu_msec = cpu_diff * 1000.0f / CLOCKS_PER_SEC;
  printf("CPU execution time: %0.3f ms  \n", cpu_msec);
  printf("Checking result...");

  // Result checking
  int count = 0;
  for(int i = 0; i < numElements; i++){
    if(cpu_odata[i] != gpu_odata[i])
    {
      printf("Sort missmatch on element %d: \n", i);
      printf("CPU = %f : GPU = %f\n", cpu_odata[i], gpu_odata[i]);
      count++;
      break;
    }
  }
  if(count == 0) printf("PASSED.\n");
  else printf("FAILED.\n");

#ifdef OUTPUT
  FILE *tp1;
  const char filename3[]="./hybridoutput.txt";
  tp1 = fopen(filename3,"w");
  for(int i = 0; i < SIZE; i++) {
    fprintf(tp1,"%f ",cpu_idata[i]);
  }

  fclose(tp1);
#endif

  free(cpu_idata);
  free(cpu_odata);
  free(d_output);
  free(sizes);
  free(nullElements);
  free(origOffsets);

  return 0;
}






////////////////////////////////////////////////////////////////////////////////
// FILE 4/20: kernel_bucketcount.h
// RELATIVE PATH: hybridsort-cuda/kernel_bucketcount.h
////////////////////////////////////////////////////////////////////////////////


  __global__ void
bucketcount (const float* input , 
    int* indice,
    unsigned int* prefixoffsets,
    const float* pivotpoints,
    const int listsize)
{
  __shared__ unsigned int s_offset[BUCKET_BLOCK_MEMORY]; 

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lid = threadIdx.x;
  const int gsize = gridDim.x * blockDim.x;
  const int lsize = blockDim.x;
  const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
  const int numThreads = gsize;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    s_offset[i] = 0;

  __syncthreads();

  for (int tid = gid; tid < listsize; tid += numThreads) {
    float elem = input[tid];

    int idx  = DIVISIONS/2 - 1;
    int jump = DIVISIONS/4;
    float piv = pivotpoints[idx]; //s_pivotpoints[idx];

    while(jump >= 1){
      idx = (elem < piv) ? (idx - jump) : (idx + jump);
      piv = pivotpoints[idx]; //s_pivotpoints[idx];
      jump /= 2;
    }
    idx = (elem < piv) ? idx : (idx + 1);

    indice[tid] = 
      (atomicAdd(&s_offset[warpBase+idx], 1U) << LOG_DIVISIONS)  + idx;
  }

  __syncthreads();

  int prefixBase = blockIdx.x * BUCKET_BLOCK_MEMORY;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    prefixoffsets[prefixBase + i] = s_offset[i] & 0x07FFFFFFU;

}




////////////////////////////////////////////////////////////////////////////////
// FILE 5/20: kernel_bucketprefix.h
// RELATIVE PATH: hybridsort-cuda/kernel_bucketprefix.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
bucketprefix (
    unsigned int* prefixoffsets,
    unsigned int* offsets,
    int blocks )
{

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int size = blocks * BUCKET_BLOCK_MEMORY;
  int sum = 0;

  for (int i = tid; i < size; i += DIVISIONS) {
    int x = prefixoffsets[i];
    prefixoffsets[i] = sum;
    sum += x;
  }
  offsets[tid] = sum;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 6/20: kernel_bucketsort.h
// RELATIVE PATH: hybridsort-cuda/kernel_bucketsort.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
bucketsort (const float* input , 
    const int* indice,
    float* output,
    const unsigned int* prefixoffsets,
    const unsigned int* offsets,
    const int listsize)
{
  const int grp_id = blockIdx.x;
  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lid = threadIdx.x;
  const int gsize = gridDim.x * blockDim.x;
  const int lsize = blockDim.x;

  __shared__ unsigned int s_offset[BUCKET_BLOCK_MEMORY]; 

  int prefixBase = grp_id * BUCKET_BLOCK_MEMORY;
  const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
  const int numThreads = gsize;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize){
    s_offset[i] = offsets[i & (DIVISIONS - 1)] + prefixoffsets[prefixBase + i];
  }

  __syncthreads();

  for (int tid = gid; tid < listsize; tid += numThreads){
    float elem = input[tid];
    int id = indice[tid];
    output[s_offset[warpBase + (id & (DIVISIONS - 1))] + (id >>  LOG_DIVISIONS)] = elem;
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 7/20: kernel_histogram.h
// RELATIVE PATH: hybridsort-cuda/kernel_histogram.h
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// Main computation pass: compute per-workgroup partial histograms
////////////////////////////////////////////////////////////////////////////////
  __global__ void
histogram1024 ( unsigned int* histoOutput, 
    const float* histoInput,
    const int listsize,
    const float minimum,
    const float maximum)
{
  __shared__ unsigned int s_Hist[HISTOGRAM_BLOCK_MEMORY]; 

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  const int lid = threadIdx.x;
  const int gsize = gridDim.x * blockDim.x;
  const int lsize = blockDim.x;

  //Per-warp substorage storage
  int mulBase = (lid >> BUCKET_WARP_LOG_SIZE);
  const int warpBase = IMUL(mulBase, HISTOGRAM_BIN_COUNT);

  //Clear shared memory storage for current threadblock before processing
  for(uint i = lid; i < HISTOGRAM_BLOCK_MEMORY; i+=lsize) {
    s_Hist[i] = 0;
  }


  //Read through the entire input buffer, build per-warp histograms
  __syncthreads();
  for(int pos = gid; pos < listsize; pos += gsize) {
    uint data4 = ((histoInput[pos] - minimum)/(maximum - minimum)) * HISTOGRAM_BIN_COUNT;

    atomicAdd(&s_Hist[warpBase+(data4 & 0x3FFU)], 1U);
  }

  //Per-block histogram reduction
  __syncthreads();

  for(int pos = lid; pos < HISTOGRAM_BIN_COUNT; pos += lsize){
    uint sum = 0;
    for(int i = 0; i < HISTOGRAM_BLOCK_MEMORY; i+= HISTOGRAM_BIN_COUNT){ 
      sum += s_Hist[pos + i] & 0x07FFFFFFU;
    }
    atomicAdd(&histoOutput[pos], sum);
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 8/20: kernel_mergeSortPass.h
// RELATIVE PATH: hybridsort-cuda/kernel_mergeSortPass.h
////////////////////////////////////////////////////////////////////////////////

__global__ void
mergeSortPass (const float4* input, 
    float4* result,
    const int* constStartAddr,
    const int threadsPerDiv,
    const int nrElems,
    const int size)
{

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  // The division to work on
  int division = gid / threadsPerDiv;
  if(division >= DIVISIONS) return;
  // The block within the division
  int int_gid = gid - division * threadsPerDiv;
  int Astart = constStartAddr[division] + int_gid * nrElems;

  int Bstart = Astart + nrElems/2;
  float4* resStart= &(result[Astart]);

  if(Astart >= constStartAddr[division + 1])
    return;
  if(Bstart >= constStartAddr[division + 1]){
    for(int i=0; i<(constStartAddr[division + 1] - Astart); i++)
    {
      resStart[i] = input[Astart + i];
    }
    return;
  }

  int aidx = 0;
  int bidx = 0;
  int outidx = 0;
  float4 a, b;
  a = input[Astart + aidx];
  b = input[Bstart + bidx];

  while(true)
  {
    /**
     * For some reason, it's faster to do the texture fetches here than
     * after the merge
     */ 
    float4 nextA = input[Astart + aidx + 1];
    float4 nextB = (Bstart + bidx + 1 >= size) ? 
                   make_float4(0.f, 0.f, 0.f, 0.f) : input[Bstart + bidx + 1];

    float4 na = getLowest(a,b);
    float4 nb = getHighest(a,b);
    a = sortElem(na);
    b = sortElem(nb);
    // Now, a contains the lowest four elements, sorted
    resStart[outidx++] = a;

    bool elemsLeftInA;
    bool elemsLeftInB;

    elemsLeftInA = (aidx + 1 < nrElems/2); // Astart + aidx + 1 is allways less than division border
    elemsLeftInB = (bidx + 1 < nrElems/2) && (Bstart + bidx + 1 < constStartAddr[division + 1]);

    if(elemsLeftInA){
      if(elemsLeftInB){
        float nextA_t = nextA.x;
        float nextB_t = nextB.x;
        if(nextA_t < nextB_t) { aidx += 1; a = nextA; }
        else { bidx += 1;  a = nextB; }
      }
      else {
        aidx += 1; a = nextA;
      }
    }
    else {
      if(elemsLeftInB){
        bidx += 1;  a = nextB;
      }
      else {
        break;
      }
    }

  }
  resStart[outidx++] = b;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 9/20: mergesort.cu
// RELATIVE PATH: hybridsort-cuda/mergesort.cu
////////////////////////////////////////////////////////////////////////////////

#include <fcntl.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#include "mergesort.h"

////////////////////////////////////////////////////////////////////////////////
// Defines
////////////////////////////////////////////////////////////////////////////////
#define BLOCKSIZE  256
#define ROW_LENGTH  BLOCKSIZE * 4
#define ROWS    4096

////////////////////////////////////////////////////////////////////////////////
// The mergesort algorithm
////////////////////////////////////////////////////////////////////////////////


__device__
float4 sortElem(float4 r) {
  float4 nr;

  float xt = r.x;
  float yt = r.y;
  float zt = r.z;
  float wt = r.w;

  float nr_xt = xt > yt ? yt : xt;
  float nr_yt = yt > xt ? yt : xt;
  float nr_zt = zt > wt ? wt : zt;
  float nr_wt = wt > zt ? wt : zt;

  xt = nr_xt > nr_zt ? nr_zt : nr_xt;
  yt = nr_yt > nr_wt ? nr_wt : nr_yt;
  zt = nr_zt > nr_xt ? nr_zt : nr_xt;
  wt = nr_wt > nr_yt ? nr_wt : nr_yt;

  nr.x = xt;
  nr.y = yt > zt ? zt : yt;
  nr.z = zt > yt ? zt : yt;
  nr.w = wt;
  return nr;
}

  __global__ void
sortElement(float4* result, float4* input, const int size) 
{
  int gid = blockIdx.x*blockDim.x+threadIdx.x;
  if (gid < size) result[gid] = sortElem(input[gid]);
}

  __device__
float4 getLowest(float4 a, float4 b)
{
  float ax = a.x;
  float ay = a.y;
  float az = a.z;
  float aw = a.w;
  float bx = b.x;
  float by = b.y;
  float bz = b.z;
  float bw = b.w;
  a.x = ax < bw ? ax : bw;
  a.y = ay < bz ? ay : bz;
  a.z = az < by ? az : by;
  a.w = aw < bx ? aw : bx;
  return a;
}

  __device__
float4 getHighest(float4 a, float4 b)
{
  float ax = a.x;
  float ay = a.y;
  float az = a.z;
  float aw = a.w;
  float bx = b.x;
  float by = b.y;
  float bz = b.z;
  float bw = b.w;
  b.x = aw >= bx ? aw : bx;
  b.y = az >= by ? az : by;
  b.z = ay >= bz ? ay : bz;
  b.w = ax >= bw ? ax : bw;
  return b;
}

// the kernel calls the functions defined above
#include "kernel_mergeSortPass.h"

  __global__ void
mergepack ( float* result , 
    const float* orig , 
    const int *constStartAddr,
    const unsigned int *finalStartAddr,
    const unsigned int *nullElems )
{

  const int gid = blockIdx.x * blockDim.x + threadIdx.x;
  int division = blockIdx.y;
  if((finalStartAddr[division] + gid) < finalStartAddr[division + 1])
    result[finalStartAddr[division] + gid] = 
      orig[constStartAddr[division]*4 + nullElems[division] + gid];
}


float4* runMergeSort(int listsize, int divisions,
    float4 *d_origList, float4 *d_resultList,
    int *sizes, int *nullElements,
    unsigned int *origOffsets){

  int *startaddr = (int *)malloc((divisions + 1)*sizeof(int));
  int largestSize = -1;
  startaddr[0] = 0;
  for(int i=1; i<=divisions; i++)
  {
    startaddr[i] = startaddr[i-1] + sizes[i-1];
    if(sizes[i-1] > largestSize) largestSize = sizes[i-1];
  }
  largestSize *= 4;

#ifdef MERGE_WG_SIZE_0
  const int THREADS = MERGE_WG_SIZE_0;
#else
  const int THREADS = 256;
#endif
  size_t local[] = {THREADS,1,1};
  size_t blocks = ((listsize/4)%THREADS == 0) ? (listsize/4)/THREADS : (listsize/4)/THREADS + 1;
  size_t grid[3];

  // divided by four 
  float4 *d_resultList_buff;
  cudaMalloc((void**)&d_resultList_buff, sizeof(float4)*listsize/4);

  float4 *d_origList_buff;
  cudaMalloc((void**)&d_origList_buff, sizeof(float4)*listsize/4);
  cudaMemcpyAsync(d_origList_buff, d_origList, sizeof(float4)*listsize/4, cudaMemcpyHostToDevice, 0);

  int* d_constStartAddr;
  cudaMalloc((void**)&d_constStartAddr, sizeof(int)*(divisions+1));
  cudaMemcpyAsync(d_constStartAddr, startaddr, sizeof(int)*(divisions+1), cudaMemcpyHostToDevice, 0);

  sortElement<<<blocks, THREADS>>>(d_resultList_buff, d_origList_buff, listsize/4);

  int nrElems = 2;

  while(true){
    int floatsperthread = (nrElems*4);
    int threadsPerDiv = (int)ceil(largestSize/(float)floatsperthread);
    int threadsNeeded = threadsPerDiv * divisions;

#ifdef MERGE_WG_SIZE_1
    local[0] = MERGE_WG_SIZE_1;
#else
    local[0] = 208;
#endif

    grid[0] = ((threadsNeeded%local[0]) == 0) ?
      threadsNeeded/local[0] :
      (threadsNeeded/local[0]) + 1;
    if(grid[0] < 8){
      grid[0] = 8;
      local[0] = ((threadsNeeded%grid[0]) == 0) ?
        threadsNeeded / grid[0] :
        (threadsNeeded / grid[0]) + 1;
    }
    // Swap orig/result list
    float4* tempList = d_origList_buff;
    d_origList_buff = d_resultList_buff;
    d_resultList_buff = tempList;

    mergeSortPass<<<grid[0], local[0]>>>(d_origList_buff, d_resultList_buff, 
        d_constStartAddr, threadsPerDiv, nrElems, listsize/4);

    nrElems *= 2;
    floatsperthread = (nrElems*4);

    if(threadsPerDiv == 1) break;
  }


#ifdef MERGE_WG_SIZE_0
  local[0] = MERGE_WG_SIZE_0;
#else
  local[0] = 256;
#endif
  grid[0] = ((largestSize%local[0]) == 0) ?  largestSize/local[0] : (largestSize/local[0]) + 1;
  grid[1] = divisions;

  unsigned int *d_finalStartAddr;
  cudaMalloc((void**)&d_finalStartAddr, sizeof(unsigned int)*(divisions+1));
  cudaMemcpyAsync(d_finalStartAddr, origOffsets,  sizeof(unsigned int)*(divisions+1), cudaMemcpyHostToDevice,0);

  unsigned int *d_nullElements;
  cudaMalloc((void**)&d_nullElements, sizeof(unsigned int)*divisions);
  cudaMemcpyAsync(d_nullElements, nullElements, sizeof(unsigned int)*divisions, cudaMemcpyHostToDevice,0);

  dim3 grids(grid[0], grid[1]); 
  dim3 threads(local[0], local[1]); 

  mergepack<<<grids, threads>>>(
      (float*)d_origList_buff, 
      (float*)d_resultList_buff, 
      d_constStartAddr,
      d_finalStartAddr, 
      d_nullElements);

  cudaMemcpy(d_origList, d_origList_buff, sizeof(float4)*listsize/4, cudaMemcpyDeviceToHost);

  cudaFree(d_resultList_buff);
  cudaFree(d_origList_buff);
  cudaFree(d_finalStartAddr);
  cudaFree(d_constStartAddr);
  cudaFree(d_nullElements);
  free(startaddr);
  return d_origList;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/20: mergesort.h
// RELATIVE PATH: hybridsort-cuda/mergesort.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __MERGESORT
#define __MERGESORT

#include "bucketsort.h"

float4* runMergeSort(int listsize, int divisions,
					 float4 *d_origList, float4 *d_resultList,
					 int *sizes, int *nullElements,
					 unsigned int *origOffsets);
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/20: bucketsort.dp.cpp
// RELATIVE PATH: tmp/bucketsort.dp.cpp
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <float.h>
#include "bucketsort.h"

#include "kernel_bucketcount.h"
#include "kernel_bucketprefix.h"
#include "kernel_bucketsort.h"
#include "kernel_histogram.h"

////////////////////////////////////////////////////////////////////////////////
// Forward declarations
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints,
    float histo_width);

////////////////////////////////////////////////////////////////////////////////
// Given the input array of floats and the min and max of the distribution,
// sort the elements into float4 aligned buckets of roughly equal size
////////////////////////////////////////////////////////////////////////////////
void bucketSort(float *d_input, float *d_output, int listsize,
    int *sizes, int *nullElements, float minimum, float maximum,
    unsigned int *origOffsets)
{
  dpct::device_ext &dev_ct1 = dpct::get_current_device();
  sycl::queue &q_ct1 = dev_ct1.default_queue();

  const int histosize = 1024;
  //  ////////////////////////////////////////////////////////////////////////////
  //  // First pass - Create 1024 bin histogram
  //  ////////////////////////////////////////////////////////////////////////////
  unsigned int* h_offsets = (unsigned int *) malloc(DIVISIONS * sizeof(unsigned int));
  for(int i = 0; i < DIVISIONS; i++){
    h_offsets[i] = 0;
  }
  float* pivotPoints = (float *)malloc(DIVISIONS * sizeof(float));
#ifdef DEBUG
  int* d_indice = (int *)malloc(listsize * sizeof(int));
  float* l_pivotpoints = (float *)malloc(DIVISIONS*sizeof(float));
#endif
  float* historesult = (float *)malloc(histosize * sizeof(float));

  int blocks = ((listsize - 1) / (BUCKET_THREAD_N * BUCKET_BAND)) + 1;
  //unsigned int* d_prefixoffsets = (unsigned int *)malloc(blocks*BUCKET_BLOCK_MEMORY*sizeof(int));


  float *d_input_buff;
  unsigned int* d_offsets_buff;
  d_input_buff = sycl::malloc_device<float>((listsize + DIVISIONS * 4), q_ct1);
  q_ct1.memcpy(d_input_buff, d_input,
               sizeof(float) * (listsize + DIVISIONS * 4));
  d_offsets_buff = sycl::malloc_device<unsigned int>(DIVISIONS, q_ct1);

  size_t global_histogram = 6144;

#ifdef HISTO_WG_SIZE_0
  size_t local_histogram = HISTO_WG_SIZE_0;
#else
  size_t local_histogram = 96;
#endif

  q_ct1.memcpy(d_offsets_buff, h_offsets, sizeof(unsigned int) * DIVISIONS);
               
  q_ct1.submit([&](sycl::handler &cgh) {
    sycl::accessor<unsigned int, 1, sycl::access::mode::read_write,
                   sycl::access::target::local>
        s_Hist_acc_ct1(sycl::range<1>(3072 /*HISTOGRAM_BLOCK_MEMORY*/), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(1, 1, global_histogram / local_histogram) *
                sycl::range<3>(1, 1, local_histogram),
            sycl::range<3>(1, 1, local_histogram)),
        [=](sycl::nd_item<3> item_ct1) {
          histogram1024(d_offsets_buff, d_input_buff, listsize, minimum,
                        maximum, item_ct1, s_Hist_acc_ct1.get_pointer());
        });
  });
  q_ct1.memcpy(h_offsets, d_offsets_buff, sizeof(unsigned int) * histosize)
      .wait();

#ifdef DEBUG
  printf("h_offsets after histogram\n");
  for(int i=0; i<histosize; i++) {
    printf("%d %d\n", i, h_offsets[i]);
  }
#endif
  for(int i=0; i<histosize; i++) {
    historesult[i] = (float)h_offsets[i];
  }


  //  ///////////////////////////////////////////////////////////////////////////
  //  // Calculate pivot points (CPU algorithm)
  //  ///////////////////////////////////////////////////////////////////////////
  calcPivotPoints(historesult, histosize, listsize, DIVISIONS,
      minimum, maximum, pivotPoints,
      (maximum - minimum)/(float)histosize);
  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Count the bucket sizes in new divisions
  //  ///////////////////////////////////////////////////////////////////////////


  //buffer<float,1> l_pivotpoints_buff(pivotPoints, DIVISIONS, props);
  //buffer<int,1> d_indice_buff(listsize);
  //buffer<unsigned int,1> d_prefixoffsets_buff(blocks * BUCKET_BLOCK_MEMORY);

  float* d_pivotPoints_buff;
  int* d_indice_buff;
  unsigned int* d_prefixoffsets_buff;

  d_pivotPoints_buff = sycl::malloc_device<float>(DIVISIONS, q_ct1);
  q_ct1.memcpy(d_pivotPoints_buff, pivotPoints, sizeof(float) * DIVISIONS);

  d_indice_buff = sycl::malloc_device<int>(listsize, q_ct1);
  d_prefixoffsets_buff = (unsigned int *)sycl::malloc_device(
      sizeof(unsigned int) * blocks * BUCKET_BLOCK_MEMORY, q_ct1);

  q_ct1.submit([&](sycl::handler &cgh) {
    sycl::accessor<unsigned int, 1, sycl::access::mode::read_write,
                   sycl::access::target::local>
        s_offset_acc_ct1(sycl::range<1>(1024 /*BUCKET_BLOCK_MEMORY*/), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks) *
                              sycl::range<3>(1, 1, BUCKET_THREAD_N),
                          sycl::range<3>(1, 1, BUCKET_THREAD_N)),
        [=](sycl::nd_item<3> item_ct1) {
          bucketcount(d_input_buff, d_indice_buff, d_prefixoffsets_buff,
                      d_pivotPoints_buff, listsize, item_ct1,
                      s_offset_acc_ct1.get_pointer());
        });
  });

#ifdef DEBUG
  printf("d_indice\n");
  for (int i = 0; i < listsize; i++) printf("%d %d\n", i, d_indice[i]);
  printf("d_prefixoffsets\n");
  for (int i = 0; i < blocks * BUCKET_BLOCK_MEMORY; i++) 
    printf("%d %d\n", i, d_prefixoffsets[i]);
#endif

  //
  //  ///////////////////////////////////////////////////////////////////////////
  //  // Prefix scan offsets and align each division to float4 (required by
  //  // mergesort)
  //  ///////////////////////////////////////////////////////////////////////////
#ifdef BUCKET_WG_SIZE_0
  size_t localpre = BUCKET_WG_SIZE_0;
#else
  size_t localpre = 128;
#endif
  size_t globalpre = DIVISIONS;

  q_ct1.submit([&](sycl::handler &cgh) {
    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, globalpre / localpre) *
                              sycl::range<3>(1, 1, localpre),
                          sycl::range<3>(1, 1, localpre)),
        [=](sycl::nd_item<3> item_ct1) {
          bucketprefix(d_prefixoffsets_buff, d_offsets_buff, blocks, item_ct1);
        });
  });

  // copy the sizes from device to host
  q_ct1
      .memcpy(h_offsets, d_offsets_buff, sizeof(unsigned int) * DIVISIONS)
      .wait();

  origOffsets[0] = 0;
  for(int i=0; i<DIVISIONS; i++){
    origOffsets[i+1] = h_offsets[i] + origOffsets[i];
    if((h_offsets[i] % 4) != 0){
      nullElements[i] = (h_offsets[i] & ~3) + 4 - h_offsets[i];
    }
    else nullElements[i] = 0;
  }
  for(int i=0; i<DIVISIONS; i++) sizes[i] = (h_offsets[i] + nullElements[i])/4;
  for(int i=0; i<DIVISIONS; i++) {
    if((h_offsets[i] % 4) != 0)  h_offsets[i] = (h_offsets[i] & ~3) + 4;
  }
  for(int i=1; i<DIVISIONS; i++) h_offsets[i] = h_offsets[i-1] + h_offsets[i];
  for(int i=DIVISIONS - 1; i>0; i--) h_offsets[i] = h_offsets[i-1];
  h_offsets[0] = 0;

#ifdef DEBUG
  printf("h_offsets\n");
  for (int i = 0; i < DIVISIONS; i++) printf("%d %d\n", i, h_offsets[0]);
  printf("nullelements\n");
  for (int i = 0; i < DIVISIONS; i++) printf("%d %d\n", i, nullElements[0]);
  printf("origOffsets\n");
  for (int i = 0; i < DIVISIONS; i++) printf("%d %d\n", i, origOffsets[0]);
#endif

  //  ///////////////////////////////////////////////////////////////////////////
  //  // Finally, sort the lot
  //  ///////////////////////////////////////////////////////////////////////////

  // update the h_offsets on the device
  q_ct1.memcpy(d_offsets_buff, h_offsets, sizeof(unsigned int) * DIVISIONS);

  float* d_bucketOutput;
  d_bucketOutput =
      sycl::malloc_device<float>((listsize + DIVISIONS * 4), q_ct1);
  q_ct1.memcpy(d_bucketOutput, d_output,
               sizeof(float) * (listsize + DIVISIONS * 4));

  //buffer<float,1> d_bucketOutput(d_output, listsize + DIVISIONS*4, props);

  size_t localfinal = BUCKET_THREAD_N;
  size_t globalfinal = blocks*BUCKET_THREAD_N;

  q_ct1.submit([&](sycl::handler &cgh) {
    sycl::accessor<unsigned int, 1, sycl::access::mode::read_write,
                   sycl::access::target::local>
        s_offset_acc_ct1(sycl::range<1>(1024 /*BUCKET_BLOCK_MEMORY*/), cgh);

    cgh.parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, blocks) *
                              sycl::range<3>(1, 1, BUCKET_THREAD_N),
                          sycl::range<3>(1, 1, BUCKET_THREAD_N)),
        [=](sycl::nd_item<3> item_ct1) {
          bucketsort(d_input_buff, d_indice_buff, d_bucketOutput,
                     d_prefixoffsets_buff, d_offsets_buff, listsize, item_ct1,
                     s_offset_acc_ct1.get_pointer());
        });
  });

  q_ct1
      .memcpy(d_output, d_bucketOutput,
              sizeof(float) * (listsize + DIVISIONS * 4))
      .wait();

  sycl::free(d_bucketOutput, q_ct1);
  sycl::free(d_input_buff, q_ct1);
  sycl::free(d_offsets_buff, q_ct1);
  sycl::free(d_pivotPoints_buff, q_ct1);
  sycl::free(d_indice_buff, q_ct1);
  sycl::free(d_prefixoffsets_buff, q_ct1);
  free(pivotPoints);
  free(historesult);
#ifdef DEBUG
  free(d_indice);
  free(d_prefixoffsets);
#endif
}
////////////////////////////////////////////////////////////////////////////////
// Given a histogram of the list, figure out suitable pivotpoints that divide
// the list into approximately listsize/divisions elements each
////////////////////////////////////////////////////////////////////////////////
void calcPivotPoints(float *histogram, int histosize, int listsize,
    int divisions, float min, float max, float *pivotPoints, float histo_width)
{
  float elemsPerSlice = listsize/(float)divisions;
  float startsAt = min;
  float endsAt = min + histo_width;
  float we_need = elemsPerSlice;
  int p_idx = 0;
  for(int i=0; i<histosize; i++)
  {
    if(i == histosize - 1){
      if(!(p_idx < divisions)){
        pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      }
      break;
    }
    while(histogram[i] > we_need){
      if(!(p_idx < divisions)){
        printf("i=%d, p_idx = %d, divisions = %d\n", i, p_idx, divisions);
        exit(0);
      }
      pivotPoints[p_idx++] = startsAt + (we_need/histogram[i]) * histo_width;
      startsAt += (we_need/histogram[i]) * histo_width;
      histogram[i] -= we_need;
      we_need = elemsPerSlice;
    }
    // grab what we can from what remains of it
    we_need -= histogram[i];

    startsAt = endsAt;
    endsAt += histo_width;
  }
  while(p_idx < divisions){
    pivotPoints[p_idx] = pivotPoints[p_idx-1];
    p_idx++;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/20: bucketsort.h
// RELATIVE PATH: tmp/bucketsort.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __BUCKETSORT
#define __BUCKETSORT

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>

#define LOG_DIVISIONS	10
#define DIVISIONS		(1 << LOG_DIVISIONS)

#define BUCKET_WARP_LOG_SIZE	5
#define BUCKET_WARP_N			1

#ifdef BUCKET_WG_SIZE_1
#define BUCKET_THREAD_N BUCKET_WG_SIZE_1
#else
#define BUCKET_THREAD_N			(BUCKET_WARP_N << BUCKET_WARP_LOG_SIZE)
#endif
#define BUCKET_BLOCK_MEMORY		(DIVISIONS * BUCKET_WARP_N)
#define BUCKET_BAND				128

#define HISTOGRAM_BIN_COUNT  1024
#define HISTOGRAM_BLOCK_MEMORY  (3 * HISTOGRAM_BIN_COUNT)
#define IMUL(a, b) sycl::mul24(a, b)

void bucketSort(float *d_input, float *d_output, int listsize,
				int *sizes, int *nullElements, float minimum, float maximum,
				unsigned int *origOffsets);
double getBucketTime();

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 13/20: hybridsort.dp.cpp
// RELATIVE PATH: tmp/hybridsort.dp.cpp
////////////////////////////////////////////////////////////////////////////////


#ifdef _WIN32
#  define WINDOWS_LEAN_AND_MEAN
#  define NOMINMAX
#  include <windows.h>
#endif
#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <float.h>
#include "bucketsort.h"
#include "mergesort.h"
#define TIMER

////////////////////////////////////////////////////////////////////////////////

// Use a static data size for simplicity
//
//#define SIZE (10000000)
#define SIZE (10000)
//#define SIZE (2048)
//#define SIZE (512)

#define DATA_SIZE (1024)
#define MAX_SOURCE_SIZE (0x100000)
#define HISTOGRAM_SIZE (1024 * sizeof(unsigned int))

////////////////////////////////////////////////////////////////////////////////
int compare(const void *a, const void *b) {
  if(*((float *)a) < *((float *)b)) return -1;
  else if(*((float *)a) > *((float *)b)) return 1;
  else return 0;
}

////////////////////////////////////////////////////////////////////////////////
sycl::float4 *runMergeSort(int listsize, int divisions,
                           sycl::float4 *d_origList, sycl::float4 *d_resultList,
                           int *sizes, int *nullElements,
                           unsigned int *origOffsets);

int main(int argc, char **argv) try {
  // Fill our data set with random float values
  int numElements = 0 ;

  if(strcmp(argv[1],"r") ==0) {
    numElements = SIZE;
  }
  else {
    FILE *fp;
    fp = fopen(argv[1],"r");
    if(fp == NULL) {
      printf("Error reading file \n");
      exit(EXIT_FAILURE);
    }
    int count = 0;
    float c;

    while(fscanf(fp,"%f",&c) != EOF) {
      count++;
    }
    fclose(fp);

    numElements = count;
  }
  printf("Sorting list of %d floats.\n", numElements);
  int mem_size = (numElements + (DIVISIONS*4))*sizeof(float);
  // Allocate enough for the input list
  float *cpu_idata = (float *)malloc(mem_size);
  float *cpu_odata = (float *)malloc(mem_size);
  // Allocate enough for the output list on the cpu side
  float *d_output = (float *)malloc(mem_size);
  // Allocate enough memory for the output list on the gpu side
  float *gpu_odata; // = (float *)malloc(mem_size);
  float datamin = FLT_MAX;
  float datamax = -FLT_MAX;

  if(strcmp(argv[1],"r")==0) {
    for (int i = 0; i < numElements; i++) {
      // Generate random floats between 0 and 1 for the input data
      cpu_idata[i] = numElements - i; //((float) rand() / RAND_MAX);

      //Compare data at index to data minimum, if less than current minimum, set that element as new minimum
      datamin = fminf(cpu_idata[i], datamin);
      //Same as above but for maximum
      datamax = fmaxf(cpu_idata[i], datamax);
    }
  }
  else {
    FILE *fp;
    fp = fopen(argv[1],"r");
    for(int i = 0; i < numElements; i++) {
      fscanf(fp,"%f",&cpu_idata[i]);
      datamin = fminf(cpu_idata[i], datamin);
      datamax = fmaxf(cpu_idata[i], datamax);
    }
  }
  FILE *tp;
  const char filename2[]="./hybridinput.txt";
  tp = fopen(filename2,"w");
  for(int i = 0; i < SIZE; i++) {
    fprintf(tp,"%f ",cpu_idata[i]); 
  }

  fclose(tp);
  memcpy(cpu_odata, cpu_idata, mem_size);

  int *sizes = (int*) malloc(DIVISIONS * sizeof(int));
  int *nullElements = (int*) malloc(DIVISIONS * sizeof(int));
  unsigned int *origOffsets = (unsigned int *) malloc((DIVISIONS + 1) * sizeof(int));

  // time bucketsort
  /*
  DPCT1008:0: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  clock_t bucketsort_start = clock();
  bucketSort(cpu_idata,d_output,numElements,sizes,nullElements,datamin,datamax, origOffsets);
  /*
  DPCT1008:1: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  clock_t bucketsort_diff = clock() - bucketsort_start;

  sycl::float4 *d_origList = (sycl::float4 *)d_output;
  sycl::float4 *d_resultList = (sycl::float4 *)cpu_idata;

  int newlistsize = 0;
  for(int i = 0; i < DIVISIONS; i++){
    newlistsize += sizes[i] * 4;
  }

  // time mergesort
  /*
  DPCT1008:2: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  clock_t mergesort_start = clock();
  sycl::float4 *mergeresult =
      runMergeSort(newlistsize, DIVISIONS, d_origList, d_resultList, sizes,
                   nullElements, origOffsets);
  /*
  DPCT1008:3: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  clock_t mergesort_diff = clock() - mergesort_start;
  gpu_odata = (float*)mergeresult;

#ifdef TIMER
  float bucketsort_msec = bucketsort_diff * 1000 / CLOCKS_PER_SEC;
  float mergesort_msec = mergesort_diff * 1000 / CLOCKS_PER_SEC;


  printf("GPU execution time: %0.3f ms  \n", bucketsort_msec+mergesort_msec);
  printf("  --Bucketsort execution time: %0.3f ms \n", bucketsort_msec);
  printf("  --Mergesort execution time: %0.3f ms \n", mergesort_msec);
#endif


  // always verifiy
  /*
  DPCT1008:4: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  clock_t cpu_start = clock(), cpu_diff;

  qsort(cpu_odata, numElements, sizeof(float), compare);
  /*
  DPCT1008:5: clock function is not defined in the DPC++. This is a
  hardware-specific feature. Consult with your hardware vendor to find a
  replacement.
  */
  cpu_diff = clock() - cpu_start;
  float cpu_msec = cpu_diff * 1000.0f / CLOCKS_PER_SEC;
  printf("CPU execution time: %0.3f ms  \n", cpu_msec);
  printf("Checking result...");

  // Result checking
  int count = 0;
  for(int i = 0; i < numElements; i++){
    if(cpu_odata[i] != gpu_odata[i])
    {
      printf("Sort missmatch on element %d: \n", i);
      printf("CPU = %f : GPU = %f\n", cpu_odata[i], gpu_odata[i]);
      count++;
      break;
    }
  }
  if(count == 0) printf("PASSED.\n");
  else printf("FAILED.\n");

#ifdef OUTPUT
  FILE *tp1;
  const char filename3[]="./hybridoutput.txt";
  tp1 = fopen(filename3,"w");
  for(int i = 0; i < SIZE; i++) {
    fprintf(tp1,"%f ",cpu_idata[i]);
  }

  fclose(tp1);
#endif

  free(cpu_idata);
  free(cpu_odata);
  free(d_output);
  free(sizes);
  free(nullElements);
  free(origOffsets);

  return 0;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/20: kernel_bucketcount.h
// RELATIVE PATH: tmp/kernel_bucketcount.h
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>

  void
bucketcount (const float* input , 
            int* indice,
            unsigned int* prefixoffsets,
            const float* pivotpoints,
            const int listsize,
            sycl::nd_item<3> item_ct1,
            unsigned int *s_offset)
{

  const int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  const int lid = item_ct1.get_local_id(2);
  const int gsize =
      item_ct1.get_group_range(2) * item_ct1.get_local_range().get(2);
  const int lsize = item_ct1.get_local_range().get(2);
  const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
  const int numThreads = gsize;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    s_offset[i] = 0;

  item_ct1.barrier();

  for (int tid = gid; tid < listsize; tid += numThreads) {
    float elem = input[tid];

    int idx  = DIVISIONS/2 - 1;
    int jump = DIVISIONS/4;
    float piv = pivotpoints[idx]; //s_pivotpoints[idx];

    while(jump >= 1){
      idx = (elem < piv) ? (idx - jump) : (idx + jump);
      piv = pivotpoints[idx]; //s_pivotpoints[idx];
      jump /= 2;
    }
    idx = (elem < piv) ? idx : (idx + 1);

    indice[tid] =
        (sycl::atomic<unsigned int, sycl::access::address_space::local_space>(
             sycl::local_ptr<unsigned int>(&s_offset[warpBase + idx]))
             .fetch_add(1U)
         << LOG_DIVISIONS) +
        idx;
  }

  item_ct1.barrier();

  int prefixBase = item_ct1.get_group(2) * BUCKET_BLOCK_MEMORY;

  for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize)
    prefixoffsets[prefixBase + i] = s_offset[i] & 0x07FFFFFFU;

}




////////////////////////////////////////////////////////////////////////////////
// FILE 15/20: kernel_bucketprefix.h
// RELATIVE PATH: tmp/kernel_bucketprefix.h
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
void bucketprefix(unsigned int *prefixoffsets, unsigned int *offsets,
                  int blocks, sycl::nd_item<3> item_ct1)
{

  const int tid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  const int size = blocks * BUCKET_BLOCK_MEMORY;
  int sum = 0;

  for (int i = tid; i < size; i += DIVISIONS) {
    int x = prefixoffsets[i];
    prefixoffsets[i] = sum;
    sum += x;
  }
  offsets[tid] = sum;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 16/20: kernel_bucketsort.h
// RELATIVE PATH: tmp/kernel_bucketsort.h
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
void bucketsort(const float *input, const int *indice, float *output,
                const unsigned int *prefixoffsets, const unsigned int *offsets,
                const int listsize, sycl::nd_item<3> item_ct1,
                unsigned int *s_offset)
{
  const int grp_id = item_ct1.get_group(2);
  const int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  const int lid = item_ct1.get_local_id(2);
  const int gsize =
      item_ct1.get_group_range(2) * item_ct1.get_local_range().get(2);
  const int lsize = item_ct1.get_local_range().get(2);

        int prefixBase = grp_id * BUCKET_BLOCK_MEMORY;
    const int warpBase = (lid >> BUCKET_WARP_LOG_SIZE) * DIVISIONS;
    const int numThreads = gsize;
    
	for (int i = lid; i < BUCKET_BLOCK_MEMORY; i += lsize){
		s_offset[i] = offsets[i & (DIVISIONS - 1)] + prefixoffsets[prefixBase + i];
	}

  item_ct1.barrier();

        for (int tid = gid; tid < listsize; tid += numThreads){
    float elem = input[tid];
    int id = indice[tid];
    output[s_offset[warpBase + (id & (DIVISIONS - 1))] + (id >>  LOG_DIVISIONS)] = elem;
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 17/20: kernel_histogram.h
// RELATIVE PATH: tmp/kernel_histogram.h
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
////////////////////////////////////////////////////////////////////////////////
// Main computation pass: compute per-workgroup partial histograms
////////////////////////////////////////////////////////////////////////////////
  void
histogram1024 ( unsigned int* histoOutput, 
		const float* histoInput,
    const int listsize,
    const float minimum,
    const float maximum,
    sycl::nd_item<3> item_ct1,
    unsigned int *s_Hist)
{

  const int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  const int lid = item_ct1.get_local_id(2);
  const int gsize =
      item_ct1.get_group_range(2) * item_ct1.get_local_range().get(2);
  const int lsize = item_ct1.get_local_range().get(2);

  //Per-warp substorage storage
  int mulBase = (lid >> BUCKET_WARP_LOG_SIZE);
  const int warpBase = IMUL(mulBase, HISTOGRAM_BIN_COUNT);

  //Clear shared memory storage for current threadblock before processing
  for(uint i = lid; i < HISTOGRAM_BLOCK_MEMORY; i+=lsize) {
    s_Hist[i] = 0;
  }


  //Read through the entire input buffer, build per-warp histograms
  item_ct1.barrier();
  for(int pos = gid; pos < listsize; pos += gsize) {
    uint data4 = ((histoInput[pos] - minimum)/(maximum - minimum)) * HISTOGRAM_BIN_COUNT;

    sycl::atomic<unsigned int, sycl::access::address_space::local_space>(
        sycl::local_ptr<unsigned int>(&s_Hist[warpBase + (data4 & 0x3FFU)]))
        .fetch_add(1U);
  }

  //Per-block histogram reduction
  item_ct1.barrier();

  for(int pos = lid; pos < HISTOGRAM_BIN_COUNT; pos += lsize){
    uint sum = 0;
    for(int i = 0; i < HISTOGRAM_BLOCK_MEMORY; i+= HISTOGRAM_BIN_COUNT){ 
      sum += s_Hist[pos + i] & 0x07FFFFFFU;
    }
    sycl::atomic<unsigned int>(
        sycl::global_ptr<unsigned int>(&histoOutput[pos]))
        .fetch_add(sum);
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 18/20: kernel_mergeSortPass.h
// RELATIVE PATH: tmp/kernel_mergeSortPass.h
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
void mergeSortPass(const sycl::float4 *input, sycl::float4 *result,
                   const int *constStartAddr, const int threadsPerDiv,
                   const int nrElems, sycl::nd_item<3> item_ct1)
{

  const int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  // The division to work on
  int division = gid / threadsPerDiv;
  if(division >= DIVISIONS) return;
  // The block within the division
  int int_gid = gid - division * threadsPerDiv;
  int Astart = constStartAddr[division] + int_gid * nrElems;

  int Bstart = Astart + nrElems/2;
  sycl::float4 *resStart = &(result[Astart]);

  if(Astart >= constStartAddr[division + 1])
    return;
  if(Bstart >= constStartAddr[division + 1]){
    for(int i=0; i<(constStartAddr[division + 1] - Astart); i++)
    {
      resStart[i] = input[Astart + i];
    }
    return;
  }

  int aidx = 0;
  int bidx = 0;
  int outidx = 0;
  sycl::float4 a, b;
  a = input[Astart + aidx];
  b = input[Bstart + bidx];

  while(true)//aidx < nrElems/2)// || (bidx < nrElems/2  && (Bstart + bidx < constEndAddr[division])))
  {
    /**
     * For some reason, it's faster to do the texture fetches here than
     * after the merge
     */
    sycl::float4 nextA = input[Astart + aidx + 1];
    sycl::float4 nextB = input[Bstart + bidx + 1];

    sycl::float4 na = getLowest(a, b);
    sycl::float4 nb = getHighest(a, b);
    a = sortElem(na);
    b = sortElem(nb);
    // Now, a contains the lowest four elements, sorted
    resStart[outidx++] = a;

    bool elemsLeftInA;
    bool elemsLeftInB;

    elemsLeftInA = (aidx + 1 < nrElems/2); // Astart + aidx + 1 is allways less than division border
    elemsLeftInB = (bidx + 1 < nrElems/2) && (Bstart + bidx + 1 < constStartAddr[division + 1]);

    if(elemsLeftInA){
      if(elemsLeftInB){
        float nextA_t = nextA.x();
        float nextB_t = nextB.x();
        if(nextA_t < nextB_t) { aidx += 1; a = nextA; }
        else { bidx += 1;  a = nextB; }
      }
      else {
        aidx += 1; a = nextA;
      }
    }
    else {
      if(elemsLeftInB){
        bidx += 1;  a = nextB;
      }
      else {
        break;
      }
    }

  }
  resStart[outidx++] = b;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 19/20: mergesort.dp.cpp
// RELATIVE PATH: tmp/mergesort.dp.cpp
////////////////////////////////////////////////////////////////////////////////

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include <float.h>
#include "mergesort.h"

////////////////////////////////////////////////////////////////////////////////
// Defines
////////////////////////////////////////////////////////////////////////////////
#define BLOCKSIZE  256
#define ROW_LENGTH  BLOCKSIZE * 4
#define ROWS    4096

////////////////////////////////////////////////////////////////////////////////
// The mergesort algorithm
////////////////////////////////////////////////////////////////////////////////

SYCL_EXTERNAL
sycl::float4 sortElem(sycl::float4 r) {
  sycl::float4 nr;

  float xt = r.x();
  float yt = r.y();
  float zt = r.z();
  float wt = r.w();

  float nr_xt = xt > yt ? yt : xt;
  float nr_yt = yt > xt ? yt : xt;
  float nr_zt = zt > wt ? wt : zt;
  float nr_wt = wt > zt ? wt : zt;

  xt = nr_xt > nr_zt ? nr_zt : nr_xt;
  yt = nr_yt > nr_wt ? nr_wt : nr_yt;
  zt = nr_zt > nr_xt ? nr_zt : nr_xt;
  wt = nr_wt > nr_yt ? nr_wt : nr_yt;

  nr.x() = xt;
  nr.y() = yt > zt ? zt : yt;
  nr.z() = zt > yt ? zt : yt;
  nr.w() = wt;
  return nr;
}

void sortElement(sycl::float4 *result, sycl::float4 *input, const int size,
                 sycl::nd_item<3> item_ct1)
  {
  int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
            item_ct1.get_local_id(2);
    if (gid < size) result[gid] = sortElem(input[gid]);
  }

SYCL_EXTERNAL
sycl::float4 getLowest(sycl::float4 a, sycl::float4 b)
{
  float ax = a.x();
  float ay = a.y();
  float az = a.z();
  float aw = a.w();
  float bx = b.x();
  float by = b.y();
  float bz = b.z();
  float bw = b.w();
  a.x() = ax < bw ? ax : bw;
  a.y() = ay < bz ? ay : bz;
  a.z() = az < by ? az : by;
  a.w() = aw < bx ? aw : bx;
  return a;
}

SYCL_EXTERNAL
sycl::float4 getHighest(sycl::float4 a, sycl::float4 b)
{
  float ax = a.x();
  float ay = a.y();
  float az = a.z();
  float aw = a.w();
  float bx = b.x();
  float by = b.y();
  float bz = b.z();
  float bw = b.w();
  b.x() = aw >= bx ? aw : bx;
  b.y() = az >= by ? az : by;
  b.z() = ay >= bz ? ay : bz;
  b.w() = ax >= bw ? ax : bw;
  return b;
}

// the kernel calls the functions defined above
#include "kernel_mergeSortPass.h"

void
mergepack ( float* result , 
const float* orig , 
const int *constStartAddr,
const unsigned int *finalStartAddr,
const unsigned int *nullElems ,
sycl::nd_item<3> item_ct1)
{

  const int gid = item_ct1.get_group(2) * item_ct1.get_local_range().get(2) +
                  item_ct1.get_local_id(2);
  int division = item_ct1.get_group(1);
          if((finalStartAddr[division] + gid) < finalStartAddr[division + 1])
          result[finalStartAddr[division] + gid] = 
          orig[constStartAddr[division]*4 + nullElems[division] + gid];
}

sycl::float4 *runMergeSort(int listsize, int divisions,
                           sycl::float4 *d_origList, sycl::float4 *d_resultList,
                           int *sizes, int *nullElements,
                           unsigned int *origOffsets) {
  dpct::device_ext &dev_ct1 = dpct::get_current_device();
  sycl::queue &q_ct1 = dev_ct1.default_queue();

  int *startaddr = (int *)malloc((divisions + 1)*sizeof(int));
  int largestSize = -1;
  startaddr[0] = 0;
  for(int i=1; i<=divisions; i++)
  {
    startaddr[i] = startaddr[i-1] + sizes[i-1];
    if(sizes[i-1] > largestSize) largestSize = sizes[i-1];
  }
  largestSize *= 4;


#ifdef MERGE_WG_SIZE_0
  const int THREADS = MERGE_WG_SIZE_0;
#else
  const int THREADS = 256;
#endif
  size_t local[] = {THREADS,1,1};
  size_t blocks = ((listsize/4)%THREADS == 0) ? (listsize/4)/THREADS : (listsize/4)/THREADS + 1;
  size_t grid[3];

  // divided by four
  sycl::float4 *d_resultList_buff;
  d_resultList_buff = (sycl::float4 *)sycl::malloc_device(
      sizeof(sycl::float4) * listsize / 4, q_ct1);

  sycl::float4 *d_origList_buff;
  d_origList_buff = (sycl::float4 *)sycl::malloc_device(
      sizeof(sycl::float4) * listsize / 4, q_ct1);
  q_ct1.memcpy(d_origList_buff, d_origList,
               sizeof(sycl::float4) * listsize / 4);

  int* d_constStartAddr;
  d_constStartAddr = sycl::malloc_device<int>((divisions + 1), q_ct1);
  q_ct1.memcpy(d_constStartAddr, startaddr, sizeof(int) * (divisions + 1));

  q_ct1.submit([&](sycl::handler &cgh) {
    cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, blocks) *
                                           sycl::range<3>(1, 1, THREADS),
                                       sycl::range<3>(1, 1, THREADS)),
                     [=](sycl::nd_item<3> item_ct1) {
                       sortElement(d_resultList_buff, d_origList_buff,
                                   listsize / 4, item_ct1);
                     });
  });

  //double mergePassTime = 0;
  int nrElems = 2;

  while(true){
    int floatsperthread = (nrElems*4);
    int threadsPerDiv = (int)ceil(largestSize / (float)floatsperthread);
    int threadsNeeded = threadsPerDiv * divisions;

#ifdef MERGE_WG_SIZE_1
    local[0] = MERGE_WG_SIZE_1;
#else
    local[0] = 208;
#endif

    grid[0] = ((threadsNeeded%local[0]) == 0) ?
      threadsNeeded/local[0] :
      (threadsNeeded/local[0]) + 1;
    if(grid[0] < 8){
      grid[0] = 8;
      local[0] = ((threadsNeeded%grid[0]) == 0) ?
        threadsNeeded / grid[0] :
        (threadsNeeded / grid[0]) + 1;
    }
    // Swap orig/result list
    sycl::float4 *tempList = d_origList_buff;
    d_origList_buff = d_resultList_buff;
    d_resultList_buff = tempList;

    q_ct1.submit([&](sycl::handler &cgh) {
      cgh.parallel_for(sycl::nd_range<3>(sycl::range<3>(1, 1, grid[0]) *
                                             sycl::range<3>(1, 1, local[0]),
                                         sycl::range<3>(1, 1, local[0])),
                       [=](sycl::nd_item<3> item_ct1) {
                         mergeSortPass(d_origList_buff, d_resultList_buff,
                                       d_constStartAddr, threadsPerDiv, nrElems,
                                       item_ct1);
                       });
    });

    nrElems *= 2;
    floatsperthread = (nrElems*4);

    if(threadsPerDiv == 1) break;
  }


#ifdef MERGE_WG_SIZE_0
  local[0] = MERGE_WG_SIZE_0;
#else
  local[0] = 256;
#endif
  grid[0] = ((largestSize%local[0]) == 0) ?  largestSize/local[0] : (largestSize/local[0]) + 1;
  grid[1] = divisions;
  //global[0] = grid[0]*local[0];
  //global[1] = grid[1]*local[1];

  unsigned int *d_finalStartAddr;
  d_finalStartAddr = sycl::malloc_device<unsigned int>((divisions + 1), q_ct1);
  q_ct1.memcpy(d_finalStartAddr, origOffsets,
               sizeof(unsigned int) * (divisions + 1));

  unsigned int *d_nullElements;
  d_nullElements = sycl::malloc_device<unsigned int>(divisions, q_ct1);
  q_ct1.memcpy(d_nullElements, nullElements, sizeof(unsigned int) * divisions);

  sycl::range<3> grids(grid[0], grid[1], 1);
  sycl::range<3> threads(local[0], local[1], 1);

  q_ct1.submit([&](sycl::handler &cgh) {
    auto dpct_global_range = grids * threads;

    cgh.parallel_for(
        sycl::nd_range<3>(
            sycl::range<3>(dpct_global_range.get(2), dpct_global_range.get(1),
                           dpct_global_range.get(0)),
            sycl::range<3>(threads.get(2), threads.get(1), threads.get(0))),
        [=](sycl::nd_item<3> item_ct1) {
          mergepack((float *)d_origList_buff, (float *)d_resultList_buff,
                    d_constStartAddr, d_finalStartAddr, d_nullElements,
                    item_ct1);
        });
  });

  q_ct1.memcpy(d_origList, d_origList_buff, sizeof(sycl::float4) * listsize / 4)
      .wait();

  sycl::free(d_resultList_buff, q_ct1);
  sycl::free(d_origList_buff, q_ct1);
  sycl::free(d_finalStartAddr, q_ct1);
  sycl::free(d_constStartAddr, q_ct1);
  sycl::free(d_nullElements, q_ct1);
  free(startaddr);
  return d_origList;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 20/20: mergesort.h
// RELATIVE PATH: tmp/mergesort.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __MERGESORT
#define __MERGESORT

#include <CL/sycl.hpp>
#include <dpct/dpct.hpp>
#include "bucketsort.h"

sycl::float4 *runMergeSort(int listsize, int divisions,
                           sycl::float4 *d_origList, sycl::float4 *d_resultList,
                           int *sizes, int *nullElements,
                           unsigned int *origOffsets);
#endif


