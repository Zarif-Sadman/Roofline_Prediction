================================================================================
PROGRAM: logan-cuda
SOURCE FILES: 8
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/8: logan.cuh
// RELATIVE PATH: src/logan.cuh
////////////////////////////////////////////////////////////////////////////////

//==================================================================
// Title:  Cuda x-drop seed-and-extend alignment algorithm
// Author: A. Zeni, G. Guidi
//==================================================================

#ifndef __LOGAN_CUH__
#define __LOGAN_CUH__

#include <chrono>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <sys/types.h> 
#include <sys/stat.h> 
#include <math.h>
#include <limits.h>
#include <bitset>
#include <map>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <unistd.h>
#include <ctype.h> 
#include <sstream>
#include <cassert>
#include <set>
#include <memory>
#include <typeinfo>

#include "logan_functions.cuh"
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/8: logan_functions.cu
// RELATIVE PATH: src/logan_functions.cu
////////////////////////////////////////////////////////////////////////////////

//==================================================================
// Title:  x-drop seed-and-extend alignment algorithm
// Author: A. Zeni, G. Guidi
//==================================================================
#include "logan_functions.cuh"
#include "seed.cuh"
#include <cuda.h>
#include <chrono>

using namespace std;
using namespace chrono;

#define cudaErrchk(ans) { gpuAssert((ans), __FILE__, __LINE__); }
inline void gpuAssert(cudaError_t code, const char* file, int line, bool abort = true)
{
  if(code != cudaSuccess){
    fprintf(stderr, "GPUassert: %s %s %d\n", cudaGetErrorString(code), file, line);
    if(abort) exit(code);
  }
}

__inline__ __device__ void warpReduce(volatile short *input, int myTId)
{
  input[myTId] = (input[myTId] > input[myTId + 32]) ? input[myTId] : input[myTId + 32]; 
  input[myTId] = (input[myTId] > input[myTId + 16]) ? input[myTId] : input[myTId + 16];
  input[myTId] = (input[myTId] > input[myTId + 8]) ? input[myTId] : input[myTId + 8]; 
  input[myTId] = (input[myTId] > input[myTId + 4]) ? input[myTId] : input[myTId + 4];
  input[myTId] = (input[myTId] > input[myTId + 2]) ? input[myTId] : input[myTId + 2];
  input[myTId] = (input[myTId] > input[myTId + 1]) ? input[myTId] : input[myTId + 1];
}

__inline__ __device__ short reduce_max(short *input, int dim, int n_threads)
{
  unsigned int myTId = threadIdx.x;   
  if(dim>32){
    for(int i = n_threads/2; i >32; i>>=1){
      if(myTId < i){
        input[myTId] = (input[myTId] > input[myTId + i]) ? input[myTId] : input[myTId + i];
      }
      __syncthreads();
    }
  }
  if(myTId<32)
    warpReduce(input, myTId);
  __syncthreads();
  return input[0];
}

__inline__ __device__ void updateExtendedSeedL(
    SeedL &seed,
    ExtensionDirectionL direction, //as there are only 4 directions we may consider even smaller data types
    int cols,
    int rows,
    int lowerDiag,
    int upperDiag)
{
  if (direction == EXTEND_LEFTL)
  {
    int beginDiag = seed.beginDiagonal;
    // Set lower and upper diagonals.

    if (getLowerDiagonal(seed) > beginDiag + lowerDiag)
      setLowerDiagonal(seed, beginDiag + lowerDiag);
    if (getUpperDiagonal(seed) < beginDiag + upperDiag)
      setUpperDiagonal(seed, beginDiag + upperDiag);

    // Set new start position of seed.
    seed.beginPositionH -= rows;
    seed.beginPositionV -= cols;
  } else {  // direction == EXTEND_RIGHTL
    // Set new lower and upper diagonals.
    int endDiag = seed.endDiagonal;
    if (getUpperDiagonal(seed) < endDiag - lowerDiag)
      setUpperDiagonal(seed, (endDiag - lowerDiag));
    if (getLowerDiagonal(seed) > (endDiag - upperDiag))
      setLowerDiagonal(seed, endDiag - upperDiag);

    // Set new end position of seed.
    seed.endPositionH += rows;
    seed.endPositionV += cols;

  }
}

__inline__ __device__ void computeAntidiag(
    const short *antiDiag1,
    const short *antiDiag2,
          short *antiDiag3,
    const char* querySeg,
    const char* databaseSeg,
    const int best,
    const int scoreDropOff,
    const int cols,
    const int rows,
    const int minCol,
    const int maxCol,
    const int antiDiagNo,
    const int offset1,
    const int offset2,
    const ExtensionDirectionL direction,
    int n_threads)
{
  int tid = threadIdx.x;

  for(int i = 0; i < maxCol; i+=n_threads){

    int col = tid + minCol + i;
    int queryPos, dbPos;

    queryPos = col - 1;
    dbPos = col + rows - antiDiagNo - 1;

    if(col < maxCol){

      int tmp = max_logan(antiDiag2[col-offset2],antiDiag2[col-offset2-1]) + GAP_EXT;

      int score = (querySeg[queryPos] == databaseSeg[dbPos]) ? MATCH : MISMATCH;

      tmp = max_logan(antiDiag1[col-offset1-1]+score,tmp);

      antiDiag3[tid+1+i] = (tmp < best - scoreDropOff) ? UNDEF : tmp;

    }
  }
}

__inline__ __device__ void calcExtendedLowerDiag(int &lowerDiag,
    int const &minCol,
    int const &antiDiagNo)
{
  int minRow = antiDiagNo - minCol;
  if (minCol - minRow < lowerDiag)
    lowerDiag = minCol - minRow;
}

__inline__ __device__ void calcExtendedUpperDiag(
    int &upperDiag,
    int const &maxCol,
    int const &antiDiagNo)
{
  int maxRow = antiDiagNo + 1 - maxCol;
  if (maxCol - 1 - maxRow > upperDiag)
    upperDiag = maxCol - 1 - maxRow;
}

__inline__ __device__ void initAntiDiag3(
    short *antiDiag3,
    int &a3size,
    int const &offset,
    int const &maxCol,
    int const &antiDiagNo,
    int const &minScore,
    int const &gapCost,
    int const &undefined)
{
  a3size = maxCol + 1 - offset;

  antiDiag3[0] = undefined;
  antiDiag3[maxCol - offset] = undefined;

  if (antiDiagNo * gapCost > minScore)
  {
    if (offset == 0) // init first column
      antiDiag3[0] = antiDiagNo * gapCost;
    if (antiDiagNo - maxCol == 0) // init first row
      antiDiag3[maxCol - offset] = antiDiagNo * gapCost;
  }
}

__inline__ __device__ void initAntiDiags(
    short *antiDiag1,
    short *antiDiag2,
    short *antiDiag3,
    int &a2size,
    int &a3size,
    int const &dropOff,
    int const &gapCost,
    int const &undefined)
{
  a2size = 1;

  antiDiag2[0] = 0;

  a3size = 2;

  antiDiag3[0] = gapCost;
  antiDiag3[1] = gapCost;
}

__global__ void extendSeedLGappedXDropOneDirectionGlobal(
    SeedL *__restrict__ seed,
    const char *__restrict__ querySegArray,
    const char *__restrict__ databaseSegArray,
    const ExtensionDirectionL direction,
    const int scoreDropOff,
    int *__restrict__ res,
    const int *__restrict__ offsetQuery,
    const int *__restrict__ offsetTarget,
    const int offAntidiag,
    short *__restrict__ antidiag,
    const int n_threads)
{
  extern __shared__ short temp_alloc[];
  short *temp= &temp_alloc[0];

  int myId = blockIdx.x;
  int myTId = threadIdx.x;
  const char *querySeg;
  const char *databaseSeg;

  if(myId==0){
    querySeg = querySegArray;
    databaseSeg = databaseSegArray;
  }
  else{
    querySeg = querySegArray + offsetQuery[myId-1];
    databaseSeg = databaseSegArray + offsetTarget[myId-1];
  }

  short *antiDiag1 = &antidiag[myId*offAntidiag*3]; 
  short* antiDiag2 = &antiDiag1[offAntidiag];
  short* antiDiag3 = &antiDiag2[offAntidiag];

  SeedL mySeed(seed[myId]);  
  //dimension of the antidiagonals
  int a1size = 0, a2size = 0, a3size = 0;
  int cols, rows;

  if(myId == 0){
    cols = offsetQuery[myId]+1;
    rows = offsetTarget[myId]+1;
  }
  else{
    cols = offsetQuery[myId]-offsetQuery[myId-1]+1;
    rows = offsetTarget[myId]-offsetTarget[myId-1]+1;
  }

  if (rows == 1 || cols == 1) return;

  int minCol = 1;
  int maxCol = 2;

  int offset1 = 0; // number of leading columns that need not be calculated in antiDiag1
  int offset2 = 0; //                                                       in antiDiag2
  int offset3 = 0; //                                                       in antiDiag3

  initAntiDiags(antiDiag1,antiDiag2, antiDiag3, a2size, a3size, scoreDropOff, GAP_EXT, UNDEF);
  int antiDiagNo = 1; // the currently calculated anti-diagonal

  int best = 0; // maximal score value in the DP matrix (for drop-off calculation)

  int lowerDiag = 0;
  int upperDiag = 0;

  while (minCol < maxCol)
  {  
    ++antiDiagNo;

    //antidiagswap
    //antiDiag2 -> antiDiag1
    //antiDiag3 -> antiDiag2
    //antiDiag1 -> antiDiag3
    short *t = antiDiag1;
    antiDiag1 = antiDiag2;
    antiDiag2 = antiDiag3;
    antiDiag3 = t;
    int t_l = a1size;
    a1size = a2size;
    a2size = a3size;
    a3size = t_l;
    offset1 = offset2;
    offset2 = offset3;
    offset3 = minCol-1;

    initAntiDiag3(antiDiag3, a3size, offset3, maxCol, antiDiagNo, best - scoreDropOff, GAP_EXT, UNDEF);

    computeAntidiag(antiDiag1, antiDiag2, antiDiag3, querySeg, databaseSeg,
                    best, scoreDropOff, cols, rows, minCol, maxCol, antiDiagNo,
                    offset1, offset2, direction, n_threads);     
    //roofline analysis
    __syncthreads();  

    int tmp, antiDiagBest = UNDEF;  
    for(int i=0; i<a3size; i+=n_threads){
      int size = a3size-i;

      if(myTId<n_threads){
        temp[myTId] = (myTId<size) ? antiDiag3[myTId+i]:UNDEF;        
      }
      __syncthreads();

      tmp = reduce_max(temp,size, n_threads);
      antiDiagBest = (tmp>antiDiagBest) ? tmp:antiDiagBest;

    }
    best = (best > antiDiagBest) ? best : antiDiagBest;

    while (minCol - offset3 < a3size && antiDiag3[minCol - offset3] == UNDEF &&
        minCol - offset2 - 1 < a2size && antiDiag2[minCol - offset2 - 1] == UNDEF)
    {
      ++minCol;
    }

    // Calculate new maxCol
    while (maxCol - offset3 > 0 && (antiDiag3[maxCol - offset3 - 1] == UNDEF) &&
        (antiDiag2[maxCol - offset2 - 1] == UNDEF))
    {
      --maxCol;
    }
    ++maxCol;

    // Calculate new lowerDiag and upperDiag of extended seed
    calcExtendedLowerDiag(lowerDiag, minCol, antiDiagNo);
    calcExtendedUpperDiag(upperDiag, maxCol - 1, antiDiagNo);

    // end of databaseSeg reached?
    minCol = (minCol > (antiDiagNo + 2 - rows)) ? minCol : (antiDiagNo + 2 - rows);
    // end of querySeg reached?
    maxCol = (maxCol < cols) ? maxCol : cols;
  }

  int longestExtensionCol = a3size + offset3 - 2;
  int longestExtensionRow = antiDiagNo - longestExtensionCol;
  int longestExtensionScore = antiDiag3[longestExtensionCol - offset3];
  
  if (longestExtensionScore == UNDEF)
  {
    if (antiDiag2[a2size -2] != UNDEF)
    {
      // reached end of query segment
      longestExtensionCol = a2size + offset2 - 2;
      longestExtensionRow = antiDiagNo - 1 - longestExtensionCol;
      longestExtensionScore = antiDiag2[longestExtensionCol - offset2];
    }
    else if (a2size > 2 && antiDiag2[a2size-3] != UNDEF)
    {
      // reached end of database segment
      longestExtensionCol = a2size + offset2 - 3;
      longestExtensionRow = antiDiagNo - 1 - longestExtensionCol;
      longestExtensionScore = antiDiag2[longestExtensionCol - offset2];
    }
  }
  
  if (longestExtensionScore == UNDEF){
  
    // general case
    for (int i = 0; i < a1size; ++i){
  
      if (antiDiag1[i] > longestExtensionScore){
  
        longestExtensionScore = antiDiag1[i];
        longestExtensionCol = i + offset1;
        longestExtensionRow = antiDiagNo - 2 - longestExtensionCol;
  
      }
    }
  }
  
  if (longestExtensionScore != UNDEF)
    updateExtendedSeedL(mySeed, direction, longestExtensionCol, longestExtensionRow, lowerDiag, upperDiag);

  seed[myId] = mySeed;
  res[myId] = longestExtensionScore;
}

void extendSeedL(std::vector<SeedL> &seeds,
    ExtensionDirectionL direction,
    std::vector<std::string> &target,
    std::vector<std::string> &query,
    std::vector<ScoringSchemeL> &penalties,
    int const& XDrop,
    int const& kmer_length,
    int *res,
    int numAlignments,
    int ngpus,
    int n_threads
)
{

  if(scoreGapExtend(penalties[0]) >= 0){

    cout<<"Error: Logan does not support gap extension penalty >= 0\n";
    exit(-1);
  }
  if(scoreGapOpen(penalties[0]) >= 0){

    cout<<"Error: Logan does not support gap opening penalty >= 0\n";
    exit(-1);
  }
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);

  if (deviceCount == 0) {
    std::cout << "Error: no device found\n";
    return;
  }

  if (ngpus > deviceCount || ngpus > MAX_GPUS) {
    std::cout << "Error: the maximum number of devices allowed is "
              << std::min(deviceCount, MAX_GPUS) << std::endl;
    return;
  }

  //start measuring time
#ifdef ADAPTABLE
  n_threads = (XDrop/WARP_DIM + 1)* WARP_DIM;
  if(n_threads>1024)
    n_threads=1024;
#endif

  //declare streams
  cudaStream_t stream_r[MAX_GPUS], stream_l[MAX_GPUS];

  // NB nSequences is correlated to the number of GPUs that we have
  int nSequences = numAlignments/ngpus;
  int nSequencesLast = nSequences+numAlignments%ngpus;

  //final result of the alignment
  int *scoreLeft = (int *)malloc(numAlignments * sizeof(int));
  int *scoreRight = (int *)malloc(numAlignments * sizeof(int));

  //create two sets of seeds
  //copy seeds
  vector<SeedL> seeds_r;
  vector<SeedL> seeds_l;
  seeds_r.reserve(numAlignments);

  for (size_t i=0; i<seeds.size(); i++){
    seeds_r.push_back(seeds[i]);  
  }

  //sequences offsets       
  vector<int> offsetLeftQ[MAX_GPUS];
  vector<int> offsetLeftT[MAX_GPUS];  
  vector<int> offsetRightQ[MAX_GPUS];  
  vector<int> offsetRightT[MAX_GPUS];

  //shared_mem_size per block per GPU
  int ant_len_left[MAX_GPUS];
  int ant_len_right[MAX_GPUS];

  //antidiag in case shared memory isn't enough
  short *ant_l[MAX_GPUS], *ant_r[MAX_GPUS];

  //total lenght of the sequences
  int totalLengthQPref[MAX_GPUS];
  int totalLengthTPref[MAX_GPUS];
  int totalLengthQSuff[MAX_GPUS];
  int totalLengthTSuff[MAX_GPUS];

  //declare and allocate sequences prefixes and suffixes
  char *prefQ[MAX_GPUS], *prefT[MAX_GPUS];
  char *suffQ[MAX_GPUS], *suffT[MAX_GPUS];

  //declare GPU offsets
  int *offsetLeftQ_d[MAX_GPUS], *offsetLeftT_d[MAX_GPUS];
  int *offsetRightQ_d[MAX_GPUS], *offsetRightT_d[MAX_GPUS];

  //declare GPU results
  int *scoreLeft_d[MAX_GPUS], *scoreRight_d[MAX_GPUS];

  //declare GPU seeds
  SeedL *seed_d_l[MAX_GPUS], *seed_d_r[MAX_GPUS];

  //declare prefixes and suffixes on the GPU  
  char *prefQ_d[MAX_GPUS], *prefT_d[MAX_GPUS];
  char *suffQ_d[MAX_GPUS], *suffT_d[MAX_GPUS];

  std::vector<double> pergpustime(ngpus);

  #pragma omp parallel for
  for(int i = 0; i < ngpus; i++){
    int dim = nSequences;
    if(i==ngpus-1)
      dim = nSequencesLast;
    //compute offsets and shared memory per block
    int MYTHREAD = omp_get_thread_num();
    auto start_setup_ithread = NOW;
    ant_len_left[i]=0;
    ant_len_right[i]=0;
    for(int j = 0; j < dim; j++){

      offsetLeftQ[i].push_back(getBeginPositionV(seeds[j+i*nSequences]));
      offsetLeftT[i].push_back(getBeginPositionH(seeds[j+i*nSequences]));
      ant_len_left[i] = std::max(std::min(offsetLeftQ[i][j],offsetLeftT[i][j]), ant_len_left[i]);

      offsetRightQ[i].push_back(query[j+i*nSequences].size()-getEndPositionV(seeds[j+i*nSequences]));
      offsetRightT[i].push_back(target[j+i*nSequences].size()-getEndPositionH(seeds[j+i*nSequences]));
      ant_len_right[i] = std::max(std::min(offsetRightQ[i][j], offsetRightT[i][j]), ant_len_right[i]);
    }

    //compute antidiagonal offsets
    partial_sum(offsetLeftQ[i].begin(),offsetLeftQ[i].end(),offsetLeftQ[i].begin());  
    partial_sum(offsetLeftT[i].begin(),offsetLeftT[i].end(),offsetLeftT[i].begin());
    partial_sum(offsetRightQ[i].begin(),offsetRightQ[i].end(),offsetRightQ[i].begin());
    partial_sum(offsetRightT[i].begin(),offsetRightT[i].end(),offsetRightT[i].begin());
    //set total length of the sequences
    totalLengthQPref[i] = offsetLeftQ[i][dim-1];
    totalLengthTPref[i] = offsetLeftT[i][dim-1];
    totalLengthQSuff[i] = offsetRightQ[i][dim-1];
    totalLengthTSuff[i] = offsetRightT[i][dim-1];
    //allocate sequences prefix and suffix on the CPU
    prefQ[i] = (char*)malloc(sizeof(char)*totalLengthQPref[i]);
    prefT[i] = (char*)malloc(sizeof(char)*totalLengthTPref[i]);
    suffQ[i] = (char*)malloc(sizeof(char)*totalLengthQSuff[i]);
    suffT[i] = (char*)malloc(sizeof(char)*totalLengthTSuff[i]);
    //generate prefix and suffix on the CPU
    reverse_copy(query[0+i*nSequences].c_str(),query[0+i*nSequences].c_str()+offsetLeftQ[i][0],prefQ[i]);

    memcpy(prefT[i], target[0+i*nSequences].c_str(), offsetLeftT[i][0]);
    memcpy(suffQ[i], query[0+i*nSequences].c_str()+getEndPositionV(seeds[0+i*nSequences]), offsetRightQ[i][0]);
    reverse_copy(target[0+i*nSequences].c_str()+getEndPositionH(seeds[0+i*nSequences]),target[0+i*nSequences].c_str()+getEndPositionH(seeds[0+i*nSequences])+offsetRightT[i][0],suffT[i]);

    for(int j = 1; j<dim; j++){
      char *seqptr = prefQ[i] + offsetLeftQ[i][j-1];
      reverse_copy(query[j+i*nSequences].c_str(),query[j+i*nSequences].c_str()+(offsetLeftQ[i][j]-offsetLeftQ[i][j-1]),seqptr);

      seqptr = prefT[i] + offsetLeftT[i][j-1];
      memcpy(seqptr, target[j+i*nSequences].c_str(), offsetLeftT[i][j]-offsetLeftT[i][j-1]);
      seqptr = suffQ[i] + offsetRightQ[i][j-1];
      memcpy(seqptr, query[j+i*nSequences].c_str()+getEndPositionV(seeds[j+i*nSequences]), offsetRightQ[i][j]-offsetRightQ[i][j-1]);
      seqptr = suffT[i] + offsetRightT[i][j-1];
      reverse_copy(target[j+i*nSequences].c_str()+getEndPositionH(seeds[j+i*nSequences]),target[j+i*nSequences].c_str()+getEndPositionH(seeds[j+i*nSequences])+(offsetRightT[i][j]-offsetRightT[i][j-1]),seqptr);

    }
    auto end_setup_ithread = NOW;
    duration<double> setup_ithread = end_setup_ithread - start_setup_ithread;
    pergpustime[MYTHREAD] = setup_ithread.count();
  }

  #pragma omp parallel for
  for(int i = 0; i < ngpus; i++)
  {
    int dim = nSequences;
    if(i==ngpus-1)
      dim = nSequencesLast;
    //set gpu device
    cudaSetDevice(i);
    //create streams
    cudaStreamCreateWithFlags(&stream_r[i],cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&stream_l[i],cudaStreamNonBlocking);
    //allocate antidiagonals on the GPU
    cudaErrchk(cudaMalloc(&ant_l[i], sizeof(short)*ant_len_left[i]*3*dim));
    cudaErrchk(cudaMalloc(&ant_r[i], sizeof(short)*ant_len_right[i]*3*dim));
    //allocate offsets on the GPU
    cudaErrchk(cudaMalloc(&offsetLeftQ_d[i], dim*sizeof(int)));
    cudaErrchk(cudaMalloc(&offsetLeftT_d[i], dim*sizeof(int)));
    cudaErrchk(cudaMalloc(&offsetRightQ_d[i], dim*sizeof(int)));
    cudaErrchk(cudaMalloc(&offsetRightT_d[i], dim*sizeof(int)));
    //allocate results on the GPU
    cudaErrchk(cudaMalloc(&scoreLeft_d[i], dim*sizeof(int)));
    cudaErrchk(cudaMalloc(&scoreRight_d[i], dim*sizeof(int)));
    //allocate seeds on the GPU
    cudaErrchk(cudaMalloc(&seed_d_l[i], dim*sizeof(SeedL)));
    cudaErrchk(cudaMalloc(&seed_d_r[i], dim*sizeof(SeedL)));
    //allocate sequences on the GPU
    cudaErrchk(cudaMalloc(&prefQ_d[i], totalLengthQPref[i]*sizeof(char)));
    cudaErrchk(cudaMalloc(&prefT_d[i], totalLengthTPref[i]*sizeof(char)));
    cudaErrchk(cudaMalloc(&suffQ_d[i], totalLengthQSuff[i]*sizeof(char)));
    cudaErrchk(cudaMalloc(&suffT_d[i], totalLengthTSuff[i]*sizeof(char)));
    //copy seeds to the GPU
    cudaErrchk(cudaMemcpyAsync(seed_d_l[i], &seeds[0]+i*nSequences, dim*sizeof(SeedL), cudaMemcpyHostToDevice, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(seed_d_r[i], &seeds_r[0]+i*nSequences, dim*sizeof(SeedL), cudaMemcpyHostToDevice, stream_r[i]));
    //copy offsets to the GPU
    cudaErrchk(cudaMemcpyAsync(offsetLeftQ_d[i], &offsetLeftQ[i][0], dim*sizeof(int), cudaMemcpyHostToDevice, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(offsetLeftT_d[i], &offsetLeftT[i][0], dim*sizeof(int), cudaMemcpyHostToDevice, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(offsetRightQ_d[i], &offsetRightQ[i][0], dim*sizeof(int), cudaMemcpyHostToDevice, stream_r[i]));
    cudaErrchk(cudaMemcpyAsync(offsetRightT_d[i], &offsetRightT[i][0], dim*sizeof(int), cudaMemcpyHostToDevice, stream_r[i]));
    //copy sequences to the GPU
    cudaErrchk(cudaMemcpyAsync(prefQ_d[i], prefQ[i], totalLengthQPref[i]*sizeof(char), cudaMemcpyHostToDevice, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(prefT_d[i], prefT[i], totalLengthTPref[i]*sizeof(char), cudaMemcpyHostToDevice, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(suffQ_d[i], suffQ[i], totalLengthQSuff[i]*sizeof(char), cudaMemcpyHostToDevice, stream_r[i]));
    cudaErrchk(cudaMemcpyAsync(suffT_d[i], suffT[i], totalLengthTSuff[i]*sizeof(char), cudaMemcpyHostToDevice, stream_r[i]));
  }

  auto start_c = NOW;

  //execute kernels
  #pragma omp parallel for
  for(int i = 0; i<ngpus;i++)
  {
    cudaSetDevice(i);

    int dim = nSequences;
    if(i==ngpus-1)
      dim = nSequencesLast;

    extendSeedLGappedXDropOneDirectionGlobal 
      <<<dim, n_threads, n_threads*sizeof(short), stream_l[i]>>> (
      seed_d_l[i], prefQ_d[i], prefT_d[i], EXTEND_LEFTL, XDrop,
      scoreLeft_d[i], offsetLeftQ_d[i], offsetLeftT_d[i],
      ant_len_left[i], ant_l[i], n_threads);

    extendSeedLGappedXDropOneDirectionGlobal
      <<<dim, n_threads, n_threads*sizeof(short), stream_r[i]>>> (
      seed_d_r[i], suffQ_d[i], suffT_d[i], EXTEND_RIGHTL, XDrop,
      scoreRight_d[i], offsetRightQ_d[i], offsetRightT_d[i],
      ant_len_right[i], ant_r[i], n_threads);
  }

  #pragma omp parallel for
  for(int i = 0; i < ngpus; i++)
  {
    cudaSetDevice(i);
    int dim = nSequences;
    if(i==ngpus-1)
      dim = nSequencesLast;
    cudaErrchk(cudaMemcpyAsync(scoreLeft+i*nSequences, scoreLeft_d[i], dim*sizeof(int), cudaMemcpyDeviceToHost, stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(&seeds[0]+i*nSequences, seed_d_l[i], dim*sizeof(SeedL), cudaMemcpyDeviceToHost,stream_l[i]));
    cudaErrchk(cudaMemcpyAsync(scoreRight+i*nSequences, scoreRight_d[i], dim*sizeof(int), cudaMemcpyDeviceToHost, stream_r[i]));
    cudaErrchk(cudaMemcpyAsync(&seeds_r[0]+i*nSequences, seed_d_r[i], dim*sizeof(SeedL), cudaMemcpyDeviceToHost,stream_r[i]));
  }

  #pragma omp parallel for
  for(int i = 0; i < ngpus; i++)
  {
    cudaSetDevice(i);
    cudaDeviceSynchronize();
  }

  auto end_c = NOW;
  duration<double> compute = end_c-start_c;
  std::cout << "Device only time [seconds]:\t" << compute.count() << std::endl;

  cudaErrchk(cudaPeekAtLastError());

  #pragma omp parallel for
  for(int i = 0; i < ngpus; i++){
    cudaSetDevice(i);

    cudaStreamDestroy(stream_l[i]);
    cudaStreamDestroy(stream_r[i]);
    free(prefQ[i]);
    free(prefT[i]);
    free(suffQ[i]);
    free(suffT[i]);
    cudaErrchk(cudaFree(prefQ_d[i]));
    cudaErrchk(cudaFree(prefT_d[i]));
    cudaErrchk(cudaFree(suffQ_d[i]));
    cudaErrchk(cudaFree(suffT_d[i]));
    cudaErrchk(cudaFree(offsetLeftQ_d[i]));
    cudaErrchk(cudaFree(offsetLeftT_d[i]));
    cudaErrchk(cudaFree(offsetRightQ_d[i]));
    cudaErrchk(cudaFree(offsetRightT_d[i]));
    cudaErrchk(cudaFree(seed_d_l[i]));
    cudaErrchk(cudaFree(seed_d_r[i]));
    cudaErrchk(cudaFree(scoreLeft_d[i]));
    cudaErrchk(cudaFree(scoreRight_d[i]));
    cudaErrchk(cudaFree(ant_l[i])); 
    cudaErrchk(cudaFree(ant_r[i]));

  }

  for(int i = 0; i < numAlignments; i++){
    res[i] = scoreLeft[i]+scoreRight[i]+kmer_length;
    setEndPositionH(seeds[i], getEndPositionH(seeds_r[i]));    
    setEndPositionV(seeds[i], getEndPositionV(seeds_r[i])); 
    std::cout << res[i] << std::endl;
  }

  free(scoreLeft);
  free(scoreRight);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/8: logan_functions.cuh
// RELATIVE PATH: src/logan_functions.cuh
////////////////////////////////////////////////////////////////////////////////

//==================================================================
// Title:  x-drop seed-and-extend alignment algorithm
// Author: A. Zeni, G. Guidi
//==================================================================

#ifndef __LOGAN_FUNCTIONS_CUH__
#define __LOGAN_FUNCTIONS_CUH__

#include <string>
#include <iostream>
#include "seed.cuh"
#include "score.cuh"
#include <vector>
#include <omp.h>
#include <iterator>
#include <functional>
#include <numeric>

#define MIN -32768
#define BYTES_INT 4
#define MAX_GPUS 8
#define MATCH     1
#define MISMATCH -1
#define GAP_EXT  -1
#define GAP_OPEN -1
#define UNDEF -32767
#define WARP_DIM 32 
#define NOW std::chrono::high_resolution_clock::now()

enum ExtensionDirectionL
{
	EXTEND_NONEL  = 0,
	EXTEND_LEFTL  = 1,
	EXTEND_RIGHTL = 2,
	EXTEND_BOTHL  = 3
};

void extendSeedL(std::vector<SeedL> &seeds,
			ExtensionDirectionL direction,
			std::vector<std::string> &target,
			std::vector<std::string> &query,
			std::vector<ScoringSchemeL> &penalties,
			int const& XDrop,
			int const& kmer_length,
			int *res,
			int numAlignments,
			int ngpus,
			int n_threads
			);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/8: main.cu
// RELATIVE PATH: src/main.cu
////////////////////////////////////////////////////////////////////////////////

#include "logan.cuh"

using namespace std;

#define BATCH_SIZE 30000
#define GPU_THREADS 128

/* nucleotide complement */
char basecomplement (char n)
{  
  switch(n)
  {   
    case 'A':
      return 'T';
    case 'T':
      return 'A';
    case 'G':
      return 'C';
    case 'C':
      return 'G';
  }  
  assert(false);
  return ' ';
}

std::vector<std::string> split(const std::string &s, char delim)
{
  std::vector<std::string> result;
  std::stringstream ss(s);
  std::string item;

  while (std::getline(ss, item, delim))
    result.push_back(item);

  return result;
}

/* LOGAN's function call */
void LOGAN(std::vector<std::vector<std::string>> &alignments, int ksize, 
    int xdrop, int AlignmentsToBePerformed, int ngpus, int maxt)
{
  std::vector<int>   posV(AlignmentsToBePerformed);
  std::vector<int>   posH(AlignmentsToBePerformed);
  std::vector<SeedL>   seeds(AlignmentsToBePerformed);
  std::vector<std::string> seqsV(AlignmentsToBePerformed);
  std::vector<std::string> seqsH(AlignmentsToBePerformed);
  std::vector<ScoringSchemeL> penalties(AlignmentsToBePerformed);
  ScoringSchemeL sscheme(1, -1, -1, -1);

  /* Pre-processing */
  for(int i = 0; i < AlignmentsToBePerformed; i++)
  {
    posV[i]   =  std::stoi(alignments[i][1]);
    posH[i]   =  std::stoi(alignments[i][3]);
    seqsV[i] =  alignments[i][0];
    seqsH[i] =  alignments[i][2];
    std::string strand = alignments[i][4];

    /* Reverse complement */
    if(strand == "c")
    {
      std::transform(
          std::begin(seqsH[i]),
          std::end(seqsH[i]),
          std::begin(seqsH[i]),
          basecomplement);
      posH[i] = seqsH[i].length()-posH[i]-ksize;
    }

    /* match, mismatch, gap opening, gap extension */ 
    penalties[i] = sscheme;
    /* starting position on seqsH, starting position on seqsV, k-mer/seed size */
    SeedL sseed(posH[i], posV[i], ksize);
    seeds[i] = sseed;
  }

  int numAlignmentsLocal = BATCH_SIZE * ngpus; 

  //  Divide the alignment in batches of 30K alignments
  for(int i = 0; i < AlignmentsToBePerformed; i += BATCH_SIZE * ngpus)
  {
    if(AlignmentsToBePerformed < (i + BATCH_SIZE * ngpus))
      numAlignmentsLocal = AlignmentsToBePerformed % (BATCH_SIZE * ngpus);

    int* res = (int*)malloc(numAlignmentsLocal * sizeof(int));  

    std::vector<string>::const_iterator first_t = seqsH.begin() + i;
    std::vector<string>::const_iterator last_t  = seqsH.begin() + i + numAlignmentsLocal;
    std::vector<string> target_b(first_t, last_t);

    std::vector<string>::const_iterator first_q = seqsV.begin() + i;
    std::vector<string>::const_iterator last_q  = seqsV.begin() + i + numAlignmentsLocal;
    std::vector<string> query_b(first_q, last_q);

    std::vector<SeedL>::const_iterator first_s = seeds.begin() + i;
    std::vector<SeedL>::const_iterator last_s  = seeds.begin() + i + numAlignmentsLocal;
    std::vector<SeedL> seeds_b(first_s, last_s);

    extendSeedL(seeds_b, EXTEND_BOTHL, target_b, query_b, penalties, xdrop, ksize, res, numAlignmentsLocal, ngpus, GPU_THREADS);
    free(res);
  }
}

int main(int argc, char **argv)
{
  std::ifstream input(argv[1]);

  int ksize = atoi(argv[2]);  
  int xdrop = atoi(argv[3]);  
  int ngpus = atoi(argv[4]);

  int maxt = 1;
  #pragma omp parallel
  {
    maxt = omp_get_num_threads();
  }

  // @AlignmentsToBePerformed = alignments to be performed
  uint64_t AlignmentsToBePerformed = std::count(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>(), '\n');
  input.seekg(0, std::ios_base::beg);

  /* Read input file */
  std::vector<std::string> entries;
  if(input) {
    for (uint64_t i = 0; i < AlignmentsToBePerformed; ++i)
    {
      std::string line;
      std::getline(input, line);
      entries.push_back(line);
    }
  }
  input.close();

  std::vector<std::vector<std::vector<std::string>>> local(maxt);
  std::vector<std::vector<std::string>> alignments(AlignmentsToBePerformed);

  /* Pre-processing */
  #pragma omp parallel for
  for(uint64_t i = 0; i < AlignmentsToBePerformed; i++)
  {
    int tid = omp_get_thread_num();
    std::vector<std::string> tmp = split(entries[i], '\t');
    local[tid].push_back(tmp);
  }

  unsigned int alignmentssofar = 0;
  for(int tid = 0; tid < maxt; ++tid)
  {
    copy(local[tid].begin(), local[tid].end(), alignments.begin() + alignmentssofar);
    alignmentssofar += local[tid].size();
  }

  /* Compute pairwise alignments */
  auto start = NOW;
  LOGAN(alignments, ksize, xdrop, AlignmentsToBePerformed, ngpus, maxt);  
  auto end = NOW;  
  std::chrono::duration<double> tot_time = end - start;
  std::cout << "Total execution time [seconds]:\t" << tot_time.count() << std::endl;

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/8: score.cu
// RELATIVE PATH: src/score.cu
////////////////////////////////////////////////////////////////////////////////

#include "score.cuh"

// return match score
int
__device__ __host__  scoreMatch(ScoringSchemeL const& me) {
  return me.match_score;
}

// individually set match score
void
setScoreMatch(ScoringSchemeL & me, int const& value) {
  me.match_score = value;
}

// return mismatch score
int
__device__ __host__ scoreMismatch(ScoringSchemeL const& me) {
  return me.mismatch_score;
}

// individually set mismatch score
void
setScoreMismatch(ScoringSchemeL & me, int const& value) {
  me.mismatch_score = value;
}

// return gap extension score
int
scoreGapExtend(ScoringSchemeL const& me) {
  return me.gap_extend_score;
}

// individually set gap extension score
void
setScoreGapExtend(ScoringSchemeL & me, int const& value) {
  me.gap_extend_score = value;
}

// return gap opening score
int
scoreGapOpen(ScoringSchemeL const& me) {
  return me.gap_open_score;
}

//returns the gap_open_score NB: valid only for linear gap
int 
__device__ __host__ scoreGap(ScoringSchemeL const & me){
  return me.gap_extend_score;
}

// individually set gap opening score
void
setScoreGapOpen(ScoringSchemeL & me, int const& value) {
  me.gap_open_score = value;
}

// set gap opening and gap extend scores
void
setScoreGap(ScoringSchemeL & me, int const& value) {
  me.gap_extend_score = value;
  me.gap_open_score = value;
}

int
__device__ __host__ score(ScoringSchemeL const & me, char valH, char valV) {
  if (valH == valV)
    return scoreMatch(me);
  else
    return scoreMismatch(me);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/8: score.cuh
// RELATIVE PATH: src/score.cuh
////////////////////////////////////////////////////////////////////////////////

//==================================================================
// Title:  x-drop seed-and-extend alignment algorithm
// Author: A. Zeni, G. Guidi
//==================================================================
#ifndef __SCORE_CUH__
#define __SCORE_CUH__


struct ScoringSchemeL
{
  int match_score;      // match
  int mismatch_score;   // substitution
  int gap_extend_score; // gap extension (indels)
  int gap_open_score;   // gap opening (indels)

  ScoringSchemeL()
    : match_score(1), mismatch_score(-1), gap_extend_score(-1), gap_open_score(-1) { }

  // liner gap penalty
  ScoringSchemeL(int match, int mismatch, int gap)
    : match_score(match), mismatch_score(mismatch),
    gap_extend_score(gap), gap_open_score(gap) { }

  // affine gap penalty
  ScoringSchemeL(int match, int mismatch, int gap_extend, int gap_open) 
    : match_score(match), mismatch_score(mismatch),
    gap_extend_score(gap_extend), gap_open_score(gap_open) { }
};

// return match score
int __device__ __host__  scoreMatch(ScoringSchemeL const& me);

// individually set match score
void setScoreMatch(ScoringSchemeL & me, int const& value);

// return mismatch score
int __device__ __host__ scoreMismatch(ScoringSchemeL const& me);

// individually set mismatch score
void setScoreMismatch(ScoringSchemeL & me, int const& value);

// return gap extension score
int scoreGapExtend(ScoringSchemeL const& me);

// individually set gap extension score
void setScoreGapExtend(ScoringSchemeL & me, int const& value);

// return gap opening score
int scoreGapOpen(ScoringSchemeL const& me);

//returns the gap_open_score NB: valid only for linear gap
int __device__ __host__ scoreGap(ScoringSchemeL const & me);

// individually set gap opening score
void setScoreGapOpen(ScoringSchemeL & me, int const& value);

// set gap opening and gap extend scores
void setScoreGap(ScoringSchemeL & me, int const& value);

int __device__ __host__ score(ScoringSchemeL const & me, char valH, char valV);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/8: seed.cu
// RELATIVE PATH: src/seed.cu
////////////////////////////////////////////////////////////////////////////////

#include "seed.cuh"

int
__device__ getAlignScore(SeedL const &myseed){
  return myseed.score;
}

int
__device__ __host__ getBeginPositionH(SeedL const &myseed){
  return myseed.beginPositionH;
}

int
__device__ __host__ getBeginPositionV(SeedL const &myseed){
  return myseed.beginPositionV;
}

int
__device__ __host__ getEndPositionH(SeedL const &myseed){
  return myseed.endPositionH;
}

int
__device__ __host__ getEndPositionV(SeedL const &myseed){
  return myseed.endPositionV;
}

int
__device__ getSeedLLength(SeedL const &myseed){
  return myseed.seedLength;
}

int
__device__ getLowerDiagonal(SeedL const &myseed){
  return myseed.lowerDiagonal;
}

int
__device__ getUpperDiagonal(SeedL const &myseed){
  return myseed.upperDiagonal;
}

int
__device__ getBeginDiagonal(SeedL const &myseed){
  return myseed.beginDiagonal;
}

int
__device__ getEndDiagonal(SeedL const &myseed){
  return myseed.endDiagonal;
}

void
__device__ setAlignScore(SeedL &myseed,int const value){
  myseed.score = value;
}

void
__device__ __host__ setBeginPositionH(SeedL &myseed,int const value){
  myseed.beginPositionH = value;
}

void
__device__ __host__ setBeginPositionV(SeedL &myseed,int const value){
  myseed.beginPositionV = value;
}

void
__device__ __host__ setEndPositionH(SeedL &myseed,int const value){
  myseed.endPositionH = value;
}

void
__device__ __host__ setEndPositionV(SeedL &myseed,int const value){
  myseed.endPositionV = value;
}

void
__device__ __host__ setSeedLLength(SeedL &myseed,int const value){
  myseed.seedLength = value;
}

void
__device__ __host__ setLowerDiagonal(SeedL &myseed,int const value){
  myseed.lowerDiagonal = value;
}

void
__device__ __host__ setUpperDiagonal(SeedL &myseed,int const value){
  myseed.upperDiagonal = value;
}

void
__device__ __host__ setBeginDiagonal(SeedL &myseed,int const value){
  myseed.beginDiagonal = value;
}

void
__device__ __host__ setEndDiagonal(SeedL &myseed,int const value){
  myseed.endDiagonal = value;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/8: seed.cuh
// RELATIVE PATH: src/seed.cuh
////////////////////////////////////////////////////////////////////////////////

//==================================================================
// Title:  x-drop seed-and-extend alignment algorithm
// Author: A. Zeni, G. Guidi
//==================================================================
#ifndef __SEED_CUH__
#define __SEED_CUH__

#include <algorithm> 
#include <cassert>

template<typename Tx_>
const Tx_&  min_logan(const Tx_& _Left, const Tx_& Right_)
{   // return smaller of _Left and Right_
  if (_Left < Right_)
    return _Left;
  else
    return Right_;
}

template<typename Tx_, typename Ty_>
Tx_  min_logan(const Tx_& _Left, const Ty_& Right_)
{   // return smaller of _Left and Right_
  return (Right_ < _Left ? Right_ : _Left);
}

template<typename Ty_> 
Ty_ const &
__device__ __host__ max_logan(const Ty_& _Left, const Ty_& Right_)
{   // return larger of _Left and Right_
  if (_Left < Right_)
    return Right_;
  else
    return _Left;
}

template<typename Tx_, typename Ty_>
Tx_
__device__ __host__ max_logan(const Tx_& _Left, const Ty_& Right_)
{   // return smaller of _Left and Right_
  return (Right_ < _Left ? _Left : Right_);
}


struct SeedL
{
  int beginPositionH;
  int beginPositionV;
  int endPositionH;
  int endPositionV;
  int seedLength;
  int lowerDiagonal;  
  int upperDiagonal;  
  int beginDiagonal;
  int endDiagonal;
  int score;

  SeedL(): beginPositionH(0), beginPositionV(0), endPositionH(0), endPositionV(0), lowerDiagonal(0), upperDiagonal(0), score(0)
  {}

  SeedL(int beginPositionH, int beginPositionV, int seedLength):
    beginPositionH(beginPositionH), beginPositionV(beginPositionV), endPositionH(beginPositionH + seedLength),
    endPositionV(beginPositionV + seedLength), lowerDiagonal((beginPositionH - beginPositionV)),
    upperDiagonal((beginPositionH - beginPositionV)), beginDiagonal(beginPositionH - beginPositionV),
    endDiagonal(endPositionH - endPositionV), score(0)
  {
    assert(upperDiagonal >= lowerDiagonal);
  }

  SeedL(int beginPositionH, int beginPositionV, int endPositionH, int endPositionV):
    beginPositionH(beginPositionH),
    beginPositionV(beginPositionV),
    endPositionH(endPositionH),
    endPositionV(endPositionV),
    lowerDiagonal(min_logan((beginPositionH - beginPositionV), (endPositionH - endPositionV))),
    upperDiagonal(max_logan((beginPositionH - beginPositionV), (endPositionH - endPositionV))),
    beginDiagonal((beginPositionH - beginPositionV)),
    endDiagonal((endPositionH - endPositionV)),
    score(0)
  {
    assert(upperDiagonal >= lowerDiagonal);
  }

  __device__ __host__ SeedL(SeedL const& other):
    beginPositionH(other.beginPositionH),
    beginPositionV(other.beginPositionV),
    endPositionH(other.endPositionH),
    endPositionV(other.endPositionV),
    lowerDiagonal(other.lowerDiagonal),
    upperDiagonal(other.upperDiagonal),
    beginDiagonal(other.beginDiagonal),
    endDiagonal(other.endDiagonal),
    score(0)
  {
    assert(upperDiagonal >= lowerDiagonal);
  }

};

struct Result
{
  SeedL myseed;
  int score;       // alignment score
  int length;      // overlap length / max extension

  Result() : score(0), length(0)//check
  {
  }

  Result(int kmerLen) : score(0), length(kmerLen)
  {
  }

};

int __device__ getAlignScore(SeedL const &myseed);

int __device__ __host__ getBeginPositionH(SeedL const &myseed);

int __device__ __host__ getBeginPositionV(SeedL const &myseed);

int __device__ __host__ getEndPositionH(SeedL const &myseed);

int __device__ __host__ getEndPositionV(SeedL const &myseed);

int __device__ getSeedLLength(SeedL const &myseed);

int __device__ getLowerDiagonal(SeedL const &myseed);

int __device__ getUpperDiagonal(SeedL const &myseed);

int __device__ getBeginDiagonal(SeedL const &myseed);

int __device__ getEndDiagonal(SeedL const &myseed);

void __device__ setAlignScore(SeedL &myseed,int const value);

void __device__ __host__ setBeginPositionH(SeedL &myseed,int const value);

void __device__ __host__ setBeginPositionV(SeedL &myseed,int const value);

void __device__ __host__ setEndPositionH(SeedL &myseed,int const value);

void __device__ __host__ setEndPositionV(SeedL &myseed,int const value);

void __device__ __host__ setSeedLLength(SeedL &myseed,int const value);

void __device__ __host__ setLowerDiagonal(SeedL &myseed,int const value);

void __device__ __host__ setUpperDiagonal(SeedL &myseed,int const value);

void __device__ __host__ setBeginDiagonal(SeedL &myseed,int const value);

void __device__ __host__ setEndDiagonal(SeedL &myseed,int const value);

#endif


