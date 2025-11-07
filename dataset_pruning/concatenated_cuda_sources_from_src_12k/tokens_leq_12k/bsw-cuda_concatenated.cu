================================================================================
PROGRAM: bsw-cuda
SOURCE FILES: 7
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/7: driver.cu
// RELATIVE PATH: bsw-cuda/driver.cu
////////////////////////////////////////////////////////////////////////////////

#include <cuda.h>
#include "utils.hpp"
#include "kernel.cu"

void kernel_driver_aa(std::string filename,
    std::vector<std::string> &reads, 
    std::vector<std::string> &contigs,
    short h_scoring_matrix[], 
    short openGap, 
    short extendGap)
{

  unsigned maxContigSize = getMaxLength(contigs);
  unsigned maxReadSize = getMaxLength(reads);
  unsigned totalAlignments = contigs.size(); 

  //std::cout <<"max contig:"<<maxContigSize<<std::endl;
  //std::cout <<"max read:"<<maxReadSize<<std::endl;
  //std::cout <<"total aligns:"<<totalAlignments<<std::endl;

  short* h_ref_begin    = (short*) malloc (sizeof(short) * totalAlignments);
  short* h_ref_end      = (short*) malloc (sizeof(short) * totalAlignments);
  short* h_query_begin  = (short*) malloc (sizeof(short) * totalAlignments);
  short* h_query_end    = (short*) malloc (sizeof(short) * totalAlignments);
  short* h_top_scores   = (short*) malloc (sizeof(short) * totalAlignments);
  unsigned* h_offsetA = (unsigned*) malloc (sizeof(unsigned) * totalAlignments);
  unsigned* h_offsetB = (unsigned*) malloc (sizeof(unsigned) * totalAlignments);
  char* h_strA = (char*) malloc (maxContigSize * totalAlignments);
  char* h_strB = (char*) malloc (maxContigSize * totalAlignments);

  short h_encoding_matrix[] = {
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,0,0,0,0,
    23,0,0,0,0,0,0,0,0,0,0,0,0,0,
    0,0,0,0,0,0,0,0,0,0,20,4,3,6,
    13,7,8,9,0,11,10,12,2,0,14,5,
    1,15,16,0,19,17,22,18,21};

  // total number of iterations
  int its = (totalAlignments>20000)?(ceil((float)totalAlignments/20000)):1;
  unsigned NBLOCKS    = totalAlignments;
  unsigned leftOvers    = NBLOCKS % its;
  unsigned stringsPerIt = NBLOCKS / its;
  unsigned maxAlignments = stringsPerIt + leftOvers;

  short* d_ref_start;
  cudaMalloc((void**)&d_ref_start, maxAlignments * sizeof(short));

  short* d_ref_end;
  cudaMalloc((void**)&d_ref_end, maxAlignments * sizeof(short));

  short* d_query_start;
  cudaMalloc((void**)&d_query_start, maxAlignments * sizeof(short));

  short* d_query_end;
  cudaMalloc((void**)&d_query_end, maxAlignments * sizeof(short));

  short* d_scores;
  cudaMalloc((void**)&d_scores, maxAlignments * sizeof(short));

  unsigned* d_offset_ref;
  cudaMalloc((void**)&d_offset_ref, maxAlignments * sizeof(unsigned));

  unsigned* d_offset_query;
  cudaMalloc((void**)&d_offset_query, maxAlignments * sizeof(unsigned));

  char* d_strA;
  cudaMalloc((void**)&d_strA, maxContigSize * maxAlignments * sizeof(char));

  char* d_strB;
  cudaMalloc((void**)&d_strB, maxReadSize * maxAlignments * sizeof(char));

  short* d_encoding_matrix;
  cudaMalloc((void**)&d_encoding_matrix, ENCOD_MAT_SIZE * sizeof(short));
  cudaMemcpy(d_encoding_matrix, h_encoding_matrix, 
      ENCOD_MAT_SIZE * sizeof(short), cudaMemcpyHostToDevice);

  short* d_scoring_matrix;
  cudaMalloc((void**)&d_scoring_matrix, SCORE_MAT_SIZE * sizeof(short));
  cudaMemcpy(d_scoring_matrix, h_scoring_matrix, 
      SCORE_MAT_SIZE * sizeof(short), cudaMemcpyHostToDevice);

  short* ref_begin    = h_ref_begin;
  short* ref_end      = h_ref_end;  
  short* query_begin  = h_query_begin;
  short* query_end    = h_query_end;
  short* top_scores   = h_top_scores;   

  std::cout<<"Number of loop iterations: " << its << std::endl;

  cudaDeviceSynchronize();
  auto start = NOW;

  for (int perGPUIts = 0; perGPUIts < its; perGPUIts++)
  {
    int  blocksLaunched;
    std::vector<std::string>::const_iterator beginAVec;
    std::vector<std::string>::const_iterator endAVec;
    std::vector<std::string>::const_iterator beginBVec;
    std::vector<std::string>::const_iterator endBVec;

    beginAVec = contigs.begin() + perGPUIts * stringsPerIt;
    beginBVec = reads.begin() + (perGPUIts * stringsPerIt);

    if(perGPUIts == its - 1)
    {
      endAVec = contigs.begin() + (perGPUIts + 1) * stringsPerIt + leftOvers;
      endBVec = reads.begin() + ((perGPUIts + 1) * stringsPerIt) + leftOvers;
      blocksLaunched = stringsPerIt + leftOvers;
    }
    else
    {
      endAVec = contigs.begin() + (perGPUIts + 1) * stringsPerIt;
      endBVec = reads.begin() +  (perGPUIts + 1) * stringsPerIt;
      blocksLaunched = stringsPerIt;
    }

    std::vector<std::string> sequencesA(beginAVec, endAVec);
    std::vector<std::string> sequencesB(beginBVec, endBVec);
    unsigned running_sum = 0;
    int sequences_per_stream = blocksLaunched;

    for (unsigned int i = 0; i < sequencesA.size(); i++)
    {
      running_sum += sequencesA[i].size();
      h_offsetA[i] = running_sum;//sequencesA[i].size();
      // std::cout << "offsetA_h: " << h_offsetA[i] << std::endl;
    }
    unsigned totalLengthA = h_offsetA[sequencesA.size() - 1];
    // std::cout << "totalLengthA: " << totalLengthA << std::endl;

    running_sum = 0;
    for (unsigned int i = 0; i < sequencesB.size(); i++)
    {
      running_sum += sequencesB[i].size();
      h_offsetB[i] = running_sum; //sequencesB[i].size();
      // std::cout << "offsetB_h: " << h_offsetB[i] << std::endl;
    }
    unsigned totalLengthB = h_offsetB[sequencesB.size() - 1];
    // std::cout << "totalLengthB: " << totalLengthB << std::endl;

    unsigned offsetSumA = 0;
    unsigned offsetSumB = 0;

    for (unsigned int i = 0; i < sequencesA.size(); i++)
    {
      char* seqptrA = h_strA + offsetSumA;
      memcpy(seqptrA, sequencesA[i].c_str(), sequencesA[i].size());
      char* seqptrB = h_strB + offsetSumB;
      memcpy(seqptrB, sequencesB[i].c_str(), sequencesB[i].size());
      offsetSumA += sequencesA[i].size();
      offsetSumB += sequencesB[i].size();
    }

    cudaMemcpyAsync(d_offset_ref, h_offsetA, sizeof(unsigned) * sequences_per_stream,
        cudaMemcpyHostToDevice, 0);

    cudaMemcpyAsync(d_offset_query, h_offsetB, sizeof(unsigned) * sequences_per_stream,
        cudaMemcpyHostToDevice, 0);

    cudaMemcpyAsync(d_strA, h_strA, sizeof(char) * totalLengthA, 
        cudaMemcpyHostToDevice, 0);

    cudaMemcpyAsync(d_strB, h_strB, sizeof(char) * totalLengthB,
        cudaMemcpyHostToDevice, 0);

    unsigned minSize = (maxReadSize < maxContigSize) ? maxReadSize : maxContigSize;
    unsigned totShmem = 3 * (minSize + 1) * sizeof(short);
    unsigned alignmentPad = 4 + (4 - totShmem % 4);
    size_t   ShmemBytes = totShmem + alignmentPad;
    printf("Shared memory bytes: %lu\n", ShmemBytes);
    printf("sequences per stream (CUDA grid size): %d\n", sequences_per_stream);
    printf("minSize (CUDA block size): %d\n", minSize);

    dim3 gws_aa(sequences_per_stream);
    dim3 lws_aa(minSize);

    sequence_aa_kernel<<<gws_aa, lws_aa, ShmemBytes>>> (
        false,
        d_strA,
        d_strB,
        d_offset_ref,
        d_offset_query,
        d_ref_start,
        d_ref_end,
        d_query_start,
        d_query_end,
        d_scores,
        openGap,
        extendGap,
        d_scoring_matrix,
        d_encoding_matrix
        );

    // copyin back end index so that we can find new min
    cudaMemcpyAsync(ref_end, d_ref_end, sizeof(short) * sequences_per_stream,
        cudaMemcpyDeviceToHost, 0);

    cudaMemcpyAsync(query_end, d_query_end, sizeof(short) * sequences_per_stream,
        cudaMemcpyDeviceToHost, 0);

    cudaDeviceSynchronize();

    // find the new largest of smaller lengths
    int newMin = get_new_min_length(ref_end, query_end, blocksLaunched);

    dim3 gws_aa_r(sequences_per_stream);
    dim3 lws_aa_r(newMin);

    sequence_aa_kernel<<<gws_aa_r, lws_aa_r, ShmemBytes>>>(
        true,
        d_strA,
        d_strB,
        d_offset_ref,
        d_offset_query,
        d_ref_start,
        d_ref_end,
        d_query_start,
        d_query_end,
        d_scores,
        openGap,
        extendGap,
        d_scoring_matrix,
        d_encoding_matrix
        );

    cudaMemcpyAsync(ref_begin, d_ref_start, sizeof(short) * sequences_per_stream,
        cudaMemcpyDeviceToHost, 0);

    cudaMemcpyAsync(query_begin, d_query_start, sizeof(short) * sequences_per_stream,
        cudaMemcpyDeviceToHost, 0);

    cudaMemcpyAsync(top_scores, d_scores, sizeof(short) * sequences_per_stream,
        cudaMemcpyDeviceToHost, 0);

    ref_begin += stringsPerIt;
    query_begin += stringsPerIt;
    ref_end += stringsPerIt;
    query_end += stringsPerIt;
    top_scores += stringsPerIt;

  }  // iterations end here

  cudaDeviceSynchronize();
  auto end  = NOW;

  cudaFree(d_ref_start);
  cudaFree(d_ref_end);
  cudaFree(d_query_start);
  cudaFree(d_query_end);
  cudaFree(d_scores);
  cudaFree(d_offset_ref);
  cudaFree(d_offset_query);
  cudaFree(d_strA);
  cudaFree(d_strB);
  cudaFree(d_encoding_matrix);
  cudaFree(d_scoring_matrix);

  std::chrono::duration<double> diff = end - start;
  std::cout << "Total Alignments:" << totalAlignments << "\n" 
            << "Max Reference Size:" << maxContigSize << "\n"
            << "Max Query Size:"<< maxReadSize << "\n" 
            << "Total loop iteration time (seconds):"<< diff.count() << "\n";

  std::ofstream results_file(filename);
  if (results_file.is_open()) {

    for(unsigned int k = 0; k < reads.size(); k++){
      results_file << h_top_scores[k] <<"\t"
                   << h_ref_begin[k] <<"\t"
                   << h_ref_end[k] - 1 <<"\t"
                   << h_query_begin[k] <<"\t"
                   << h_query_end[k] - 1
                   << std::endl;
    }
    results_file.flush();
    results_file.close();
  } else {
    std::cerr << "Error opening the result file "
              << filename << std::endl;
  }

  long long int total_cells = 0;
  for (unsigned int l = 0; l < reads.size(); l++) {
    total_cells += reads.at(l).size()*contigs.at(l).size();
  }

  std::cout << "Total Cells:"<<total_cells<<std::endl;

  free(h_top_scores);
  free(h_ref_begin);
  free(h_ref_end);
  free(h_query_begin);
  free(h_query_end);
  free(h_offsetA);
  free(h_offsetB);
  free(h_strA);
  free(h_strB);
}// end of amino acids kernel



////////////////////////////////////////////////////////////////////////////////
// FILE 2/7: driver.hpp
// RELATIVE PATH: bsw-cuda/driver.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef DRIVER_HPP
#define DRIVER_HPP

#include <chrono>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <iostream>
#include <sstream>

#define NOW std::chrono::high_resolution_clock::now()


// for storing the alignment results
struct alignment_results
{
  short* ref_begin;
  short* query_begin;
  short* ref_end;
  short* query_end;
  short* top_scores;
};

void
kernel_driver_aa(std::string drvFile, std::vector<std::string> &reads, std::vector<std::string> &contigs, 
    short scoring_matrix[], short openGap, short extendGap);

void
verificationTest(std::string rstFile, short* g_alAbeg, short* g_alBbeg, short* g_alAend,
    short* g_alBend);
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/7: kernel.cu
// RELATIVE PATH: bsw-cuda/kernel.cu
////////////////////////////////////////////////////////////////////////////////

#include "kernel.hpp"

__inline__ __device__ short
warpReduceMax_with_index(short val, short& myIndex, short& myIndex2, unsigned lengthSeqB, bool inverse)
{
  int   warpSize = 32;
  short myMax    = 0;
  short newInd   = 0;
  short newInd2  = 0;
  short ind      = myIndex;
  short ind2     = myIndex2;
  myMax          = val;
  unsigned mask  = __ballot_sync(0xffffffff, threadIdx.x < lengthSeqB);  // blockDim.x
  for (int offset = warpSize / 2; offset > 0; offset /= 2)
  {

    short tempVal = __shfl_down_sync(mask, val, offset);
    val     = max(val,tempVal);
    newInd  = __shfl_down_sync(mask, ind, offset);
    newInd2 = __shfl_down_sync(mask, ind2, offset);

    if(val != myMax)
    {
      ind   = newInd;
      ind2  = newInd2;
      myMax = val;
    }
    else if(val == tempVal)  // this is kind of redundant and has been done purely to match the results
      // with SSW to get the smallest alignment with highest score. Theoreticaly
      // all the alignmnts with same score are same.
    {
      if (inverse) {
        if(newInd2 > ind2) {
          ind = newInd;
          ind2 = newInd2;
        }
      } else {
        if(newInd < ind) {
          ind = newInd;
          ind2 = newInd2;
        }
      }
    }
  }
  myIndex  = ind;
  myIndex2 = ind2;
  val      = myMax;
  return val;
}

__device__ short
blockShuffleReduce_with_index(short myVal, short& myIndex, short& myIndex2, unsigned lengthSeqB, bool inverse)
{
  int              laneId = threadIdx.x % 32;
  int              warpId = threadIdx.x / 32;
  __shared__ short locTots[32];
  __shared__ short locInds[32];
  __shared__ short locInds2[32];
  short            myInd  = myIndex;
  short            myInd2 = myIndex2;
  myVal                   = warpReduceMax_with_index(myVal, myInd, myInd2, lengthSeqB, inverse);

  if(laneId == 0)
    locTots[warpId] = myVal;
  if(laneId == 0)
    locInds[warpId] = myInd;
  if(laneId == 0)
    locInds2[warpId] = myInd2;

  __syncthreads();

  // number of warps in a thread block
  unsigned nblocks = ((32 + blockDim.x - 1) / 32);
  if(threadIdx.x < nblocks)
  {
    myVal  = locTots[threadIdx.x];
    myInd  = locInds[threadIdx.x];
    myInd2 = locInds2[threadIdx.x];
  }
  else
  {
    myVal  = 0;
    myInd  = -1;
    myInd2 = -1;
  }
  __syncthreads();

  if(warpId == 0)
  {
    myVal    = warpReduceMax_with_index(myVal, myInd, myInd2, lengthSeqB, inverse);
    myIndex  = myInd;
    myIndex2 = myInd2;
  }
  return myVal;
}

//__device__ __host__ short
__device__ short
findMaxFour(short first, short second, short third, short fourth)
{
  short maxScore = 0;

  maxScore = max(first,second);
  maxScore = max(maxScore, third);
  maxScore = max(maxScore, fourth);

  return maxScore;
}

__global__ void
sequence_aa_kernel(
          bool  inverse,
    const char*__restrict__ seqA_array,
    const char*__restrict__ seqB_array,
    const unsigned*__restrict__ prefix_lengthA,
    const unsigned*__restrict__ prefix_lengthB,
          short*__restrict__ seqA_align_begin,
          short*__restrict__ seqA_align_end,
          short*__restrict__ seqB_align_begin,
          short*__restrict__ seqB_align_end,
          short*__restrict__ top_scores,
    const short startGap,
    const short extendGap,
    const short*__restrict__ scoring_matrix,
    const short*__restrict__ encoding_matrix)
{
  int block_Id  = blockIdx.x;
  int thread_Id = threadIdx.x;
  short laneId = threadIdx.x%32;
  short warpId = threadIdx.x/32;

  unsigned lengthSeqA;
  unsigned lengthSeqB;
  // local pointers
  const char* seqA;
  const char* seqB;
  const char* longer_seq;

  extern __shared__ char is_valid_array[]; 
  char* is_valid = &is_valid_array[0];

  // setting up block local sequences and their lengths.
  if(block_Id == 0)
  {
    lengthSeqA = prefix_lengthA[0];
    lengthSeqB = prefix_lengthB[0];
    seqA       = seqA_array;
    seqB       = seqB_array;
  }
  else
  {
    lengthSeqA = prefix_lengthA[block_Id] - prefix_lengthA[block_Id - 1];
    lengthSeqB = prefix_lengthB[block_Id] - prefix_lengthB[block_Id - 1];
    seqA       = seqA_array + prefix_lengthA[block_Id - 1];
    seqB       = seqB_array + prefix_lengthB[block_Id - 1];
  }

  if(inverse) {
    lengthSeqA = seqA_align_end[block_Id];
    lengthSeqB = seqB_align_end[block_Id];
  }

  // what is the max length and what is the min length
  unsigned maxSize = lengthSeqA > lengthSeqB ? lengthSeqA : lengthSeqB;
  unsigned minSize = lengthSeqA < lengthSeqB ? lengthSeqA : lengthSeqB;

  // shared memory space for storing longer of the two strings
  for(int p = thread_Id; p < minSize; p+=32){
    is_valid[p] = 0;
  }

  is_valid += minSize;
  for(int p = thread_Id; p < minSize; p+=32){
    is_valid[p] = 1;
  }

  is_valid += minSize;
  for(int p = thread_Id; p < minSize; p+=32){
    is_valid[p] = 0;
  }

  char myColumnChar;
  // the shorter of the two strings is stored in thread registers
  if(lengthSeqA < lengthSeqB)
  {
    if(thread_Id < lengthSeqA) {
      myColumnChar = inverse ? seqA[(lengthSeqA - 1) - thread_Id] : seqA[thread_Id];  // read only once
      longer_seq = seqB;
    }
  }
  else
  {
    if(thread_Id < lengthSeqB) {
      myColumnChar = inverse ? seqB[(lengthSeqB - 1) - thread_Id] : seqB[thread_Id];
      longer_seq = seqA;
    }
  }

  __syncthreads(); // this is required here so that complete sequence has been copied to shared memory

  int   i            = 1;
  short thread_max   = 0; // to maintain the thread max score
  short thread_max_i = 0; // to maintain the DP coordinate i for the longer string
  short thread_max_j = 0;// to maintain the DP cooirdinate j for the shorter string

  //initializing registers for storing diagonal values for three recent most diagonals (separate tables for
  //H, E and F)
  short _curr_H = 0, _curr_F = 0, _curr_E = 0;
  short _prev_H = 0, _prev_F = 0, _prev_E = 0;
  short _prev_prev_H = 0, _prev_prev_F = 0, _prev_prev_E = 0;
  short _temp_Val = 0;

  __shared__ short sh_prev_E[32]; // one such element is required per warp
  __shared__ short sh_prev_H[32];
  __shared__ short sh_prev_prev_H[32];

  __shared__ short local_spill_prev_E[1024];// each threads local spill,
  __shared__ short local_spill_prev_H[1024];
  __shared__ short local_spill_prev_prev_H[1024];

  __shared__ short sh_aa_encoding[ENCOD_MAT_SIZE];// length = 91
  __shared__ short sh_aa_scoring[SCORE_MAT_SIZE];

  int max_threads = blockDim.x;
  for (int p = thread_Id; p < SCORE_MAT_SIZE; p += max_threads) {
    sh_aa_scoring[p] = scoring_matrix[p];
  }
  for (int p = thread_Id; p < ENCOD_MAT_SIZE; p += max_threads) {
    sh_aa_encoding[p] = encoding_matrix[p];
  }

  __syncthreads(); // to make sure all shmem allocations have been initialized

  for (int diag = 0; diag < lengthSeqA + lengthSeqB - 1; diag++)
  {  // iterate for the number of anti-diagonals

    is_valid = is_valid - (diag < minSize || diag >= maxSize); //move the pointer to left by 1 if cnd true

    _temp_Val = _prev_H; // value exchange happens here to setup registers for next iteration
    _prev_H = _curr_H;
    _curr_H = _prev_prev_H;
    _prev_prev_H = _temp_Val;
    _curr_H = 0;

    _temp_Val = _prev_E;
    _prev_E = _curr_E;
    _curr_E = _prev_prev_E;
    _prev_prev_E = _temp_Val;
    _curr_E = 0;

    _temp_Val = _prev_F;
    _prev_F = _curr_F;
    _curr_F = _prev_prev_F;
    _prev_prev_F = _temp_Val;
    _curr_F = 0;


    if(laneId == 31)
    { // if you are the last thread in your warp then spill your values to shmem
      sh_prev_E[warpId] = _prev_E;
      sh_prev_H[warpId] = _prev_H;
      sh_prev_prev_H[warpId] = _prev_prev_H;
    }

    if(diag >= maxSize)
    { // if you are invalid in this iteration, spill your values to shmem
      local_spill_prev_E[thread_Id] = _prev_E;
      local_spill_prev_H[thread_Id] = _prev_H;
      local_spill_prev_prev_H[thread_Id] = _prev_prev_H;
    }

    __syncthreads(); // this is needed so that all the shmem writes are completed.

    if(is_valid[thread_Id] && thread_Id < minSize)
    {
      unsigned mask  = __ballot_sync(__activemask(), (is_valid[thread_Id] &&( thread_Id < minSize)));
      short fVal = _prev_F + extendGap;
      short hfVal = _prev_H + startGap;
      short valeShfl = __shfl_sync(mask, _prev_E, laneId - 1, 32);
      short valheShfl = __shfl_sync(mask, _prev_H, laneId - 1, 32);

      short eVal=0, heVal = 0;

      if(diag >= maxSize) // when the previous thread has phased out, get value from shmem
      {
        eVal = local_spill_prev_E[thread_Id - 1] + extendGap;
        heVal = local_spill_prev_H[thread_Id - 1] + startGap;
      }
      else
      {
        eVal =((warpId !=0 && laneId == 0)?sh_prev_E[warpId-1]: valeShfl) + extendGap;
        heVal =((warpId !=0 && laneId == 0)?sh_prev_H[warpId-1]:valheShfl) + startGap;
      }

      if(warpId == 0 && laneId == 0) // make sure that values for lane 0 in warp 0 is not undefined
      {
        eVal = 0;
        heVal = 0;
      }
      _curr_F = (fVal > hfVal) ? fVal : hfVal;
      _curr_E = (eVal > heVal) ? eVal : heVal;

      short testShufll = __shfl_sync(mask, _prev_prev_H, laneId - 1, 32);
      short final_prev_prev_H = 0;
      if(diag >= maxSize)
      {
        final_prev_prev_H = local_spill_prev_prev_H[thread_Id - 1];
      }
      else
      {
        final_prev_prev_H =(warpId !=0 && laneId == 0)?sh_prev_prev_H[warpId-1]:testShufll;
      }


      if(warpId == 0 && laneId == 0) final_prev_prev_H = 0;

      char to_comp = inverse ? longer_seq[maxSize -i] : longer_seq[i - 1];
      short mat_index_q = sh_aa_encoding[(int)to_comp]; //encoding_matrix
      short mat_index_r = sh_aa_encoding[(int)myColumnChar];

      short add_score = sh_aa_scoring[mat_index_q*24 + mat_index_r]; // doesnt really matter in what order these indices are used, since the scoring table is symmetrical

      short diag_score = final_prev_prev_H + add_score;

      _curr_H = findMaxFour(diag_score, _curr_F, _curr_E, 0);

      int _i = inverse ? maxSize - i : i;
      int _j = inverse ? minSize - thread_Id - 1: thread_Id + 1;

      thread_max_i = (thread_max >= _curr_H) ? thread_max_i : _i;
      thread_max_j = (thread_max >= _curr_H) ? thread_max_j : _j;
      thread_max   = (thread_max >= _curr_H) ? thread_max : _curr_H;
      i++;
    }

    __syncthreads(); // why do I need this? commenting it out breaks it

  }

  thread_max = blockShuffleReduce_with_index(thread_max, thread_max_i, thread_max_j,
      minSize, inverse);  // thread 0 will have the correct values

  if(inverse) {
    if(thread_Id == 0){
      if(lengthSeqA < lengthSeqB){
        seqB_align_begin[block_Id] = (thread_max_i);
        seqA_align_begin[block_Id] = (thread_max_j);
      }
      else{
        seqA_align_begin[block_Id] = (thread_max_i);
        seqB_align_begin[block_Id] = (thread_max_j);
      }
    }
  } else {  
    if(thread_Id == 0) {
       if(lengthSeqA < lengthSeqB) {
         seqB_align_end[block_Id] = thread_max_i;
         seqA_align_end[block_Id] = thread_max_j;
         top_scores[block_Id] = thread_max;
       }
       else {
         seqA_align_end[block_Id] = thread_max_i;
         seqB_align_end[block_Id] = thread_max_j;
         top_scores[block_Id] = thread_max;
       }
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/7: kernel.hpp
// RELATIVE PATH: bsw-cuda/kernel.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef KERNEL_HPP
#define KERNEL_HPP
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sys/time.h>
#define NUM_OF_AA 21
#define ENCOD_MAT_SIZE 91
#define SCORE_MAT_SIZE 576

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/7: main.cu
// RELATIVE PATH: bsw-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.hpp"
#include "driver.hpp"

void proteinSampleRun(std::string refFile, std::string queFile, std::string out_file) {
  std::vector<std::string> G_sequencesA, G_sequencesB;
  std::string myInLine;
  unsigned long largestA = 0, largestB = 0, totSizeA = 0, totSizeB = 0;
  std::ifstream ref_file(refFile), quer_file(queFile);

  if (ref_file.is_open())
  {
    while (getline(ref_file, myInLine))
    {
      if (myInLine[0] == '>') {
        continue;
      } else {
        std::string seq = myInLine;
        G_sequencesA.push_back(seq);
        //std::cout<<"ref:"<<G_sequencesA.size()<<std::endl;
        totSizeA += seq.size();
        if(seq.size() > largestA)
        {
          largestA = seq.size();
        }
      }
    }
    ref_file.close();
  } else {
    std::cerr << "Error opening the reference file "
              << refFile << std::endl;
    return;
  }


  if (quer_file.is_open())
  {
    while (getline(quer_file, myInLine))
    {
      if (myInLine[0] == '>') {
        continue;
      } else {
        std::string seq = myInLine;
        G_sequencesB.push_back(seq);
        //std::cout<<"qeu:"<<G_sequencesB.size()<<std::endl;
        totSizeB += seq.size();
        if(seq.size() > largestB)
        {
          largestB = seq.size();
        }
      }
    }
    quer_file.close();
  } else {
    std::cerr << "Error opening the query file "
              << queFile << std::endl;
    return;
  }

  short scores_matrix[] = {
    4,-1,-2,-2,0,-1,-1,0,-2,-1,-1,-1,-1,-2,-1,1,0,-3,-2,0,-2,-1,0,-4,
    -1,5,0,-2,-3,1,0,-2,0,-3,-2,2,-1,-3,-2,-1,-1,-3,-2,-3,-1,0,-1,-4,
    -2,0,6,1,-3,0,0,0,1,-3,-3,0,-2,-3,-2,1,0,-4,-2,-3,3,0,-1,-4,
    -2,-2,1,6,-3,0,2,-1,-1,-3,-4,-1,-3,-3,-1,0,-1,-4,-3,-3,4,1,-1,-4,
    0,-3,-3,-3,9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1,-3,-3,-2,-4,
    -1,1,0,0,-3,5,2,-2,0,-3,-2,1,0,-3,-1,0,-1,-2,-1,-2,0,3,-1,-4,
    -1,0,0,2,-4,2,5,-2,0,-3,-3,1,-2,-3,-1,0,-1,-3,-2,-2,1,4,-1,-4,
    0,-2,0,-1,-3,-2,-2,6,-2,-4,-4,-2,-3,-3,-2,0,-2,-2,-3,-3,-1,-2,-1,-4,
    -2,0,1,-1,-3,0,0,-2,8,-3,-3,-1,-2,-1,-2,-1,-2,-2,2,-3,0,0,-1,-4,
    -1,-3,-3,-3,-1,-3,-3,-4,-3,4,2,-3,1,0,-3,-2,-1,-3,-1,3,-3,-3,-1,-4,
    -1,-2,-3,-4,-1,-2,-3,-4,-3,2,4,-2,2,0,-3,-2,-1,-2,-1,1,-4,-3,-1,-4,
    -1,2,0,-1,-3,1,1,-2,-1,-3,-2,5,-1,-3,-1,0,-1,-3,-2,-2,0,1,-1,-4,
    -1,-1,-2,-3,-1,0,-2,-3,-2,1,2,-1,5,0,-2,-1,-1,-1,-1,1,-3,-1,-1,-4,
    -2,-3,-3,-3,-2,-3,-3,-3,-1,0,0,-3,0,6,-4,-2,-2,1,3,-1,-3,-3,-1,-4,
    -1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4,7,-1,-1,-4,-3,-2,-2,-1,-2,-4,
    1,-1,1,0,-1,0,0,0,-1,-2,-2,0,-1,-2,-1,4,1,-3,-2,-2,0,0,0,-4,
    0,-1,0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1,1,5,-2,-2,0,-1,-1,0,-4,
    -3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1,1,-4,-3,-2,11,2,-3,-4,-3,-2,-4,
    -2,-2,-2,-3,-2,-1,-2,-3,2,-1,-1,-2,-1,3,-3,-2,-2,2,7,-1,-3,-2,-1,-4,
    0,-3,-3,-3,-1,-2,-2,-3,-3,3,1,-2,1,-1,-2,-2,0,-3,-1,4,-3,-2,-1,-4,
    -2,-1,3,4,-3,0,1,-1,0,-3,-4,0,-3,-3,-2,0,-1,-4,-3,-3,4,1,-1,-4,
    -1,0,0,1,-3,3,4,-2,0,-3,-3,1,-1,-3,-1,0,-1,-3,-2,-2,1,4,-1,-4,
    0,-1,-1,-1,-2,-1,-1,-1,-1,-1,-1,-1,-1,-1,-2,0,0,-2,-1,-1,-1,-1,-1,-4,
    -4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,-4,1}; // blosum 62

  kernel_driver_aa(out_file, G_sequencesB, G_sequencesA, scores_matrix, -6, -1);
}

int main(int argc, char* argv[])
{
  proteinSampleRun(argv[1], argv[2], argv[3]);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/7: utils.cu
// RELATIVE PATH: bsw-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.hpp"
unsigned getMaxLength (std::vector<std::string> v)
{
  unsigned maxLength = 0;
  for(auto str : v){
    if(maxLength < str.length()){
      maxLength = str.length();
    }
  }
  return maxLength;
}

int get_new_min_length(short* alAend, short* alBend, int blocksLaunched){
  int newMin = 1000;
  int maxA = 0;
  int maxB = 0;
  for(int i = 0; i < blocksLaunched; i++){
    if(alBend[i] > maxB ){
      maxB = alBend[i];
    }
    if(alAend[i] > maxA){
      maxA = alAend[i];
    }
  }
  newMin = (maxB > maxA)? maxA : maxB;
  return newMin;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 7/7: utils.hpp
// RELATIVE PATH: bsw-cuda/utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef UTILS_HPP
#define UTILS_HPP
#include "driver.hpp"

unsigned getMaxLength (std::vector<std::string> v);
int get_new_min_length(short* alAend, short* alBend, int blocksLaunched);
#endif


