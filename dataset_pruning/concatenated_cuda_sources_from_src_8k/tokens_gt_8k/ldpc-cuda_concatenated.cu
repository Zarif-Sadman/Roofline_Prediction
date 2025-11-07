================================================================================
PROGRAM: ldpc-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: LDPC.h
// RELATIVE PATH: ldpc-cuda/LDPC.h
////////////////////////////////////////////////////////////////////////////////

/*  Copyright (c) 2011-2016, Robert Wang, email: robertwgh (at) gmail.com
  All rights reserved. https://github.com/robertwgh/cuLDPC

  CUDA implementation of LDPC decoding algorithm.
Created:   10/1/2010
Revision:  08/01/2013
/4/20/2016 prepare for release on Github.
*/

#ifndef LDPC_H
#define LDPC_H

#define YES  1
#define NO  0

// LDPC decoder configurations
#define WIMAX  0
#define WIFI  1
#define MODE  WIMAX
#define MIN_SUM  YES    //otherwise, log-SPA

// Simulation parameters
#define NUM_SNR 1
static float snr_array[NUM_SNR] = {3.0f};
#define MIN_FER         2000000 //2000000
#define MIN_CODEWORD    2000 // 9000000
#define MAX_ITERATION 10

#define CW 2 // code words per macro codewords
#define MCW 40 // number of macro codewords
#define MAX_SIM 500

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
//  The following settings are fixed.
//  They don't need to be changed during simulations.
// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
#if MODE == WIMAX
// WIMAX
#define Z        96 //1024//96
#define NON_EMPTY_ELMENT 7
#define NON_EMPTY_ELMENT_VNP  6
#else 
// 802.11n
#define Z        81
#define NON_EMPTY_ELMENT 8 //the maximum number of non-empty element in a row of H matrix, for 1944 bit 802.11n code, NON_EMPTY_ELMENT=8
#define NON_EMPTY_ELMENT_VNP  11
#endif

#define BLOCK_SIZE_X ((Z + 32 - 1)/ 32 * 32)
#define THREADS_PER_BLOCK  (BLOCK_SIZE_X * CW)

#define BLK_ROW      12
#define BLK_COL      24
#define HALF_BLK_COL  12

#define BLK_INFO    BLK_ROW
#define BLK_CODEWORD  BLK_COL

#define ROW        (Z*BLK_ROW)
#define COL        (Z*BLK_COL)
#define INFO_LEN    (BLK_INFO * Z)
#define CODEWORD_LEN  (BLK_CODEWORD * Z)

// the slots in the H matrix
#define H_MATRIX    288
// the slots in the compact H matrix
#define H_COMPACT1_ROW  BLK_ROW
#define H_COMPACT1_COL  NON_EMPTY_ELMENT
#define H_COMPACT1 (BLK_ROW * NON_EMPTY_ELMENT) //96 // 8*12

#define H_COMPACT2_ROW  BLK_ROW
#define H_COMPACT2_COL  BLK_COL

typedef struct
{
  int bit_error;
  int frame_error;
} error_result;

typedef struct
{
  char x;
  char y;
  char value;
  char valid;
} h_element;

// Extern function and variable definition
void structure_encode (int s [], int code [], int h[BLK_ROW][BLK_COL]);
void info_gen (int info_bin [], long seed);
void modulation (int code [], float trans []);
void awgn (float trans [], float recv [], long seed);
void llr_init (float llr [], float recv []);
int parity_check (float app[]);
error_result error_check (int info[], int hard_decision[]);

// Variable declaration
extern float sigma ;
extern int *info_bin ;
extern FILE * gfp;


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: cpu.cu
// RELATIVE PATH: ldpc-cuda/cpu.cu
////////////////////////////////////////////////////////////////////////////////

/*  Copyright (c) 2011-2016, Robert Wang, email: robertwgh (at) gmail.com
  All rights reserved. https://github.com/robertwgh/cuLDPC

  CUDA implementation of LDPC decoding algorithm.
Created:   10/1/2010
Revision:  08/01/2013
/4/20/2016 prepare for release on Github.
*/

#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include <math.h>

// custom header file
#include "LDPC.h"


//===================================
// Random info data generation
//===================================
void info_gen (int info_bin [], long seed)
{
  srand(seed);
  int i ;
  // random number generation
  for (i = 0 ; i < INFO_LEN ; i++)
    info_bin [i] = (rand()) % 2 ;
}

//===================================
// BPSK modulation
//===================================
void modulation (int code [], float trans [])
{
  int i ;
  for (i = 0; i < CODEWORD_LEN; i++)
    if (code [i] == 0)
      trans [i] = 1.0 ;
    else
      trans [i] = -1.0 ;

}

//===================================
// AWGN modulation
//===================================
void awgn (float trans [], float recv [], long seed)
{
  float u1,u2,s,noise,randmum;
  int i;

  srand(seed);
  for (i=0; i< CODEWORD_LEN; i++)
  {
    do 
    {
      randmum = (float)(rand())/(float)RAND_MAX;
      u1 = randmum*2.0f - 1.0f;

      randmum = (float)(rand())/(float)RAND_MAX;
      u2 = randmum*2.0f - 1.0f;
      s = u1*u1 + u2*u2;
    } while( s >= 1) ;
    noise = u1 * sqrt( (-2.0f*log(s))/s );

#ifdef NONOISE
    recv[i] = trans[i] ;
#else
    recv[i] = trans[i] + noise * sigma;
#endif 
  }
}


//===================================
// calc LLRs
//===================================
void llr_init (float llr [], float recv [])
{
  int i;
#if PRINT_MSG == 1
  FILE * fp ;
#endif
  float llr_rev ;

#if PRINT_MSG == 1
  fp = fopen("llr_fp.dat", "w") ;
#endif

  for (i = 0; i < CODEWORD_LEN; i++)
  {
    llr_rev = (recv[i] * 2)/(sigma*sigma) ;  // 2r/sigma^2 ;
    llr[i] = llr_rev ;
#if PRINT_MSG == 1
    fprintf(fp,"recv[%d] = %f, LLR [%d] = %f\n", i, recv[i], i, llr[i]);
#endif
  }
#if PRINT_MSG == 1
  fclose(fp) ;
#endif
}


//===================================
// parity check
//===================================
int parity_check (float app[])
{
  int * hbit = (int *)malloc(COL * sizeof(int));
  int error=0;
  int i ;

  // hard decision
  for(i=0; i< INFO_LEN; i++)
  {
    if (app[i] >=0)
      hbit[i] = 0 ;
    else
      hbit[i] = 1 ;
  }

  for(i=0; i< INFO_LEN; i++)
  {
    if (hbit[i] != info_bin[i])
      error++ ;
  }
  //#if PRINT_MSG == 1
  //  fprintf(gfp, "After %d iteration, it has error %d\n", iter, error) ; 
  //#endif
  free(hbit) ;
  return error ;
}


//===================================
// parity check
//===================================
error_result error_check (int info[], int hard_decision[])
{
  error_result this_error;
  this_error.bit_error = 0;
  this_error.frame_error = 0;

  int bit_error = 0;
  int frame_error = 0;
  int * hard_decision_t = 0;
  int * info_t = 0;

  for(int i=0; i< CW * MCW; i++)
  {
    bit_error = 0;
    hard_decision_t = hard_decision + i * CODEWORD_LEN;
    info_t = info + i * INFO_LEN;
    for(int j = 0; j < INFO_LEN; j++)
    {
      if (info_t[j] != hard_decision_t[j])
        bit_error ++ ;
    }
    if(bit_error != 0)
      frame_error ++;
    this_error.bit_error += bit_error;
  }
  this_error.frame_error = frame_error;

  return this_error;
}


//===================================
// encoding
//===================================
void structure_encode (int s [], int code [], int h[BLK_ROW][BLK_COL])
{
  int i, j, k, sk, jj, id ;
  int shift ;
  int x [BLK_INFO][Z];
  int sum_x [Z];
  int p0 [Z], p1 [Z], p2 [Z], p3 [Z], p4 [Z], p5 [Z], p6 [Z], p7 [Z], p8 [Z],
      p9 [Z], p10 [Z], pp [Z] ;

  for (i = 0; i < BLK_INFO; i++)
    for (j = 0; j < Z; j++)
      x[i][j] = 0; 

  for (j = 0; j < Z; j++) sum_x[j] = 0;

  for (i = 0; i <BLK_INFO; i++)
    for (j = 0; j< BLK_INFO; j++)
    {
      shift = h [i][j] ;
      if (shift >= 0)
      {
        for (k=0; k < Z; k++)
        {
          sk = (k + shift) % Z ; //Circular shifting, find the position for 1 in each sub-matrix
          jj = j * Z + sk ; // calculate the index in the info sequence
          x [i][k] = (x [i][k] + s [jj]) % 2 ;  // block matrix multiplication
        }
      }
    }

  for (i = 0; i < Z; i++)
    for (j = 0; j < BLK_INFO; j++)
      sum_x [i] = (x[j][i] + sum_x[i]) % 2;

  id = INFO_LEN ;

  // p0  
  for (i = 0; i < Z; i++)
    code [id++] = p0 [i] = sum_x [i] ; // why p0 = sum??

  shift = h[0][BLK_INFO] ;
  // h0
  for (i = 0; i < Z; i++)
  {
    if (shift != -1)
    {
      j = (i+shift) % Z ;
      pp [i] = p0 [j] ;
    }
    else
      pp[i] = p0[j] ;
  }

  // p1
  for (i = 0; i < Z; i++)
    code [id++] = p1 [i] = (x [0][i] + pp [i]) % 2 ;

  // p2
  for (i = 0; i < Z; i++)
    code [id++] = p2 [i] = (p1 [i] + x[1][i]) % 2 ;

  // p3
  for (i = 0; i < Z; i++)
    code [id++] = p3 [i] = (p2 [i] + x[2][i]) % 2 ;


  // p4
  for (i = 0; i < Z; i++)
    code [id++] = p4 [i] = (p3 [i] + x[3][i]) % 2 ;

  // p5
  for (i = 0; i < Z; i++)
    code [id++] = p5 [i] = (p4 [i] + x[4][i]) % 2 ;

#if MODE == WIMAX
  // p6
  for (i = 0; i < Z; i++)
    code [id++] = p6 [i] = (p5 [i] + x[5][i] + p0 [i]) % 2 ;

  // p7
  for (i = 0; i < Z; i++)
    code [id++] = p7 [i] = (p6 [i] + x[6][i]) % 2 ;
#else
  // p6
  for (i = 0; i < Z; i++)
    code [id++] = p6 [i] = (p5 [i] + x[5][i]) % 2 ;

  // p7
  for (i = 0; i < Z; i++)
    code [id++] = p7 [i] = (p6 [i] + x[6][i] + p0 [i]) % 2 ;
#endif

  // p8
  for (i = 0; i < Z; i++)
    code [id++] = p8 [i] = (p7 [i] + x[7][i]) % 2 ;

  // p9
  for (i = 0; i < Z; i++)
    code [id++] = p9 [i] = (p8 [i] + x[8][i]) % 2 ;

  // p10
  for (i = 0; i < Z; i++)
    code [id++] = p10 [i] = (p9 [i] + x[9][i]) % 2 ;

  // p11
  for (i = 0; i < Z; i++)
    //code [id++] = p11 [i] = (p10 [i] + x[10][i]) % 2 ;
    code [id++] = (p10 [i] + x[10][i]) % 2 ;

  // code word
  for (i = 0; i < INFO_LEN; i++)
    code [i] = s [i] ;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: kernel.cu
// RELATIVE PATH: ldpc-cuda/kernel.cu
////////////////////////////////////////////////////////////////////////////////

/*  Copyright (c) 2011-2016, Robert Wang, email: robertwgh (at) gmail.com
    All rights reserved. https://github.com/robertwgh/cuLDPC

    CUDA implementation of LDPC decoding algorithm.

    The details of implementation can be found from the following papers:
    1. Wang, G., Wu, M., Sun, Y., & Cavallaro, J. R. (2011, June). A massively parallel implementation of QC-LDPC decoder on GPU. In Application Specific Processors (SASP), 2011 IEEE 9th Symposium on (pp. 82-85). IEEE.
    2. Wang, G., Wu, M., Yin, B., & Cavallaro, J. R. (2013, December). High throughput low latency LDPC decoding on GPU for SDR systems. In Global Conference on Signal and Information Processing (GlobalSIP), 2013 IEEE (pp. 1258-1261). IEEE.

    The current release is close to the GlobalSIP2013 paper.

Created:   10/1/2010
Revision:  08/01/2013
04/20/2016 prepare for release on Github.
11/26/2017 cleanup and comments by Albin Severinson, albin (at) severinson.org
 */

#include "LDPC.h"


// Kernel 1
__global__ void ldpc_cnp_kernel_1st_iter(
    const float * dev_llr,
    float * dev_dt,
    float * dev_R,
    const char * dev_h_element_count1,
    const h_element * dev_h_compact1)
{
#if MODE == WIFI
  if(threadIdx.x >= Z)
    return;
#endif

  int iCW = threadIdx.y; // index of CW in a MCW
  int iMCW = blockIdx.y; // index of MCW
  int iCurrentCW = iMCW * CW + iCW;


  //for step 1: update dt
  int iBlkRow; // block row in h_base
  int iBlkCol; // block col in h_base
  int iSubRow; // row index in sub_block of h_base
  int iCol; // overall col index in h_base
  int offsetR;

  iSubRow = threadIdx.x;
  iBlkRow = blockIdx.x;

  int size_llr_CW = COL; // size of one llr CW block
  int size_R_CW = ROW * BLK_COL;  // size of one R/dt CW block
  int shift_t;

  // For 2-min algorithm.
  char Q_sign = 0;
  char sq;
  float Q, Q_abs;
  float R_temp;

  float sign = 1.0f;
  float rmin1 = 1000.0f;
  float rmin2 = 1000.0f;
  char idx_min = 0;

  h_element h_element_t;
  int s = dev_h_element_count1[iBlkRow];
  offsetR = size_R_CW * iCurrentCW + iBlkRow * Z + iSubRow;

  // The 1st recursion
  for(int i = 0; i < s; i++) // loop through all the ZxZ sub-blocks in a row
  {
    h_element_t = dev_h_compact1[i * H_COMPACT1_ROW + iBlkRow];

    iBlkCol = h_element_t.y;
    shift_t = h_element_t.value;

    shift_t = (iSubRow + shift_t);
    if(shift_t >= Z) shift_t = shift_t - Z;

    iCol = iBlkCol * Z + shift_t;

    Q = dev_llr[size_llr_CW * iCurrentCW + iCol];// - R_temp;
    Q_abs = fabsf(Q);
    sq = Q < 0;

    // quick version
    sign = sign * (1 - sq * 2);
    Q_sign |= sq << i;

    if (Q_abs < rmin1)
    {
      rmin2 = rmin1;
      rmin1 = Q_abs;
      idx_min = i;
    } else if (Q_abs < rmin2)
    {
      rmin2 = Q_abs;
    }
  }

  // The 2nd recursion
  for(int i = 0; i < s; i ++)
  {
    // v0: Best performance so far. 0.75f is the value of alpha.
    sq = 1 - 2 * ((Q_sign >> i) & 0x01);
    R_temp = 0.75f * sign * sq * (i != idx_min ? rmin1 : rmin2);

    // write results to global memory
    h_element_t = dev_h_compact1[i * H_COMPACT1_ROW + iBlkRow];
    int addr_temp = offsetR + h_element_t.y * ROW;
    dev_dt[addr_temp] = R_temp;// - R1[i]; // compute the dt value for current llr.
    dev_R[addr_temp] = R_temp; // update R, R=R'.
  }
}

// Kernel_1
__global__ void ldpc_cnp_kernel(
    const float * dev_llr,
    float * dev_dt,
    float * dev_R,
    const char * dev_h_element_count1,
    const h_element * dev_h_compact1)
{
#if MODE == WIFI
  if(threadIdx.x >= Z)
    return;
#endif

  // Define cache for R: Rcache[NON_EMPTY_ELMENT][nThreadPerBlock]
  // extern means that the memory is allocated dynamically at run-time
  extern __shared__ float RCache[];
  int iRCacheLine = threadIdx.y * blockDim.x + threadIdx.x;

  int iCW = threadIdx.y; // index of CW in a MCW
  int iMCW = blockIdx.y; // index of MCW
  int iCurrentCW = iMCW * CW + iCW;


  //for step 1: update dt
  int iBlkRow; // block row in h_base
  int iBlkCol; // block col in h_base
  int iSubRow; // row index in sub_block of h_base
  int iCol; // overall col index in h_base
  int offsetR;

  iSubRow = threadIdx.x;
  iBlkRow = blockIdx.x;

  int size_llr_CW = COL; // size of one llr CW block
  int size_R_CW = ROW * BLK_COL;  // size of one R/dt CW block

  //float R1[NON_EMPTY_ELMENT];
  int shift_t;

  // For 2-min algorithm.
  char Q_sign = 0;
  char sq;
  float Q, Q_abs;
  float R_temp;

  float sign = 1.0f;
  float rmin1 = 1000.0f;
  float rmin2 = 1000.0f;
  char idx_min = 0;

  h_element h_element_t;
  int s = dev_h_element_count1[iBlkRow];
  offsetR = size_R_CW * iCurrentCW + iBlkRow * Z + iSubRow;

  // The 1st recursion
  // TODO: Is s always the same? If so we can unroll the loop with #pragma unroll
  for(int i = 0; i < s; i++) // loop through all the ZxZ sub-blocks in a row
  {
    h_element_t = dev_h_compact1[i * H_COMPACT1_ROW + iBlkRow];

    iBlkCol = h_element_t.y;
    shift_t = h_element_t.value;

    shift_t = (iSubRow + shift_t);
    if(shift_t >= Z) shift_t = shift_t - Z;

    iCol = iBlkCol * Z + shift_t;

    R_temp = dev_R[offsetR + iBlkCol * ROW];

    RCache[i * THREADS_PER_BLOCK + iRCacheLine] =  R_temp;

    Q = dev_llr[size_llr_CW * iCurrentCW + iCol] - R_temp;
    Q_abs = fabsf(Q);

    sq = Q < 0;
    sign = sign * (1 - sq * 2);
    Q_sign |= sq << i;

    if (Q_abs < rmin1)
    {
      rmin2 = rmin1;
      rmin1 = Q_abs;
      idx_min = i;
    } else if (Q_abs < rmin2)
    {
      rmin2 = Q_abs;
    }
  }

  __syncthreads();

  // The 2nd recursion
  //#pragma unroll
  for(int i = 0; i < s; i ++)
  {
    sq = 1 - 2 * ((Q_sign >> i) & 0x01);
    R_temp = 0.75f * sign * sq * (i != idx_min ? rmin1 : rmin2);

    // write results to global memory
    h_element_t = dev_h_compact1[i * H_COMPACT1_ROW + iBlkRow];
    int addr_temp = h_element_t.y * ROW + offsetR;
    dev_dt[addr_temp] = R_temp - RCache[i * THREADS_PER_BLOCK + iRCacheLine];
    dev_R[addr_temp] = R_temp; // update R, R=R'.
  }
}

// Kernel 2: VNP processing
  __global__ void
ldpc_vnp_kernel_normal(
    float * dev_llr, 
    float * dev_dt, 
    const char *dev_h_element_count2,
    const h_element *dev_h_compact2)
{

#if MODE == WIFI
  if(threadIdx.x >= Z)
    return;
#endif

  int  iCW = threadIdx.y; // index of CW in a MCW
  int iMCW = blockIdx.y; // index of MCW
  int iCurrentCW = iMCW * CW + iCW;


  int iBlkCol;
  int iBlkRow;
  int iSubCol;
  int iRow;
  int iCol;

  int shift_t, sf;
  int llr_index;
  float APP;

  h_element h_element_t;

  iBlkCol = blockIdx.x;
  iSubCol = threadIdx.x;

  int size_llr_CW = COL; // size of one llr CW block
  int size_R_CW = ROW * BLK_COL;  // size of one R/dt CW block

  // update all the llr values
  iCol = iBlkCol * Z + iSubCol;
  llr_index = size_llr_CW * iCurrentCW + iCol;

  APP = dev_llr[llr_index];
  int offsetDt = size_R_CW * iCurrentCW + iBlkCol * ROW;

  for(int i = 0; i < dev_h_element_count2[iBlkCol]; i++)
  {
    h_element_t = dev_h_compact2[i * H_COMPACT2_COL + iBlkCol];

    shift_t = h_element_t.value;
    iBlkRow = h_element_t.x;

    sf = iSubCol - shift_t;
    if(sf < 0) sf = sf + Z;

    iRow = iBlkRow * Z + sf;
    APP = APP + dev_dt[offsetDt + iRow];
  }
  // write back to device global memory
  dev_llr[llr_index] = APP;

  // No hard decision for non-last iteration.
}

// Kernel: VNP processing for the last iteration.
__global__ void ldpc_vnp_kernel_last_iter(
    const float * dev_llr,
    const float * dev_dt,
    int * dev_hd,
    const char *dev_h_element_count2,
    const h_element *dev_h_compact2)
{
#if MODE == WIFI
  if(threadIdx.x >= Z)
    return;
#endif

  int  iCW = threadIdx.y; // index of CW in a MCW
  int iMCW = blockIdx.y; // index of MCW
  int iCurrentCW = iMCW * CW + iCW;


  int iBlkCol;
  int iBlkRow;
  int iSubCol;
  int iRow;
  int iCol;

  int shift_t, sf;
  int llr_index;
  float APP;

  h_element h_element_t;

  iBlkCol = blockIdx.x;
  iSubCol = threadIdx.x;

  int size_llr_CW = COL; // size of one llr CW block
  int size_R_CW = ROW * BLK_COL;  // size of one R/dt CW block

  // update all the llr values
  iCol = iBlkCol * Z + iSubCol;
  llr_index = size_llr_CW * iCurrentCW + iCol;

  APP = dev_llr[llr_index];

  int offsetDt = size_R_CW * iCurrentCW + iBlkCol * ROW;

  for(int i = 0; i < dev_h_element_count2[iBlkCol]; i ++)
  {
    h_element_t = dev_h_compact2[i * H_COMPACT2_COL + iBlkCol];

    shift_t = h_element_t.value;
    iBlkRow = h_element_t.x;

    sf = iSubCol - shift_t;
    if(sf < 0) sf = sf + Z;

    iRow = iBlkRow * Z + sf;
    APP = APP + dev_dt[offsetDt + iRow];
  }

  // For the last iteration, we don't need to write intermediate results to
  // global memory. Instead, we directly make a hard decision.
  if(APP > 0)
    dev_hd[llr_index] = 0;
  else
    dev_hd[llr_index] = 1;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: main.cu
// RELATIVE PATH: ldpc-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*  Copyright (c) 2011-2016, Robert Wang, email: robertwgh (at) gmail.com
  All rights reserved. https://github.com/robertwgh/cuLDPC

  Implementation of LDPC decoding algorithm.

  The details of implementation can be found from the following papers:
  1. Wang, G., Wu, M., Sun, Y., & Cavallaro, J. R. (2011, June). A massively parallel implementation of QC-LDPC decoder on GPU. In Application Specific Processors (SASP), 2011 IEEE 9th Symposium on (pp. 82-85). IEEE.
  2. Wang, G., Wu, M., Yin, B., & Cavallaro, J. R. (2013, December). High throughput low latency LDPC decoding on GPU for SDR systems. In Global Conference on Signal and Information Processing (GlobalSIP), 2013 IEEE (pp. 1258-1261). IEEE.

  The current release is close to the GlobalSIP2013 paper. 
 */

#include <stdio.h>
#include <stdlib.h>
#include <memory.h>
#include <math.h>
#include <chrono>
#include <cuda.h>
#include "LDPC.h"
#include "matrix.h"
#include "kernel.cu"

float sigma ;
int *info_bin ;

int main()
{
  printf("GPU LDPC Decoder\r\nComputing...\r\n");

// For cnp kernel
#if MODE == WIMAX
  const char h_element_count1[BLK_ROW] = {6, 7, 7, 6, 6, 7, 6, 6, 7, 6, 6, 6};
  const char h_element_count2[BLK_COL] = {3, 3, 6, 3, 3, 6, 3, 6, 3, 6, 3, 6, \
                                          3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
#else
  const char h_element_count1[BLK_ROW] = {7, 7, 7, 7, 7, 7, 8, 7, 7, 7, 7, 8};
  const char h_element_count2[BLK_COL] = {11,4, 3, 3,11, 3, 3, 3,11, 3, 3, 3, \
                                          3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
#endif

  h_element h_compact1 [H_COMPACT1_COL][H_COMPACT1_ROW]; // for update dt, R
  h_element h_element_temp;

  // init the compact matrix
  for(int i = 0; i < H_COMPACT1_COL; i++)
  {
    for(int j = 0; j < H_COMPACT1_ROW; j ++)
    {
      h_element_temp.x = 0;
      h_element_temp.y = 0;
      h_element_temp.value = -1;
      h_element_temp.valid = 0;
      h_compact1[i][j] = h_element_temp; // h[i][0-11], the same column
    }
  }

  // scan the h matrix, and gengerate compact mode of h
  for(int i = 0; i < BLK_ROW; i++)
  {
    int k = 0;
    for(int j = 0; j <  BLK_COL; j ++)
    {
      if(h_base[i][j] != -1)
      {
        h_element_temp.x = i;
        h_element_temp.y = j;
        h_element_temp.value = h_base[i][j];
        h_element_temp.valid = 1;
        h_compact1[k][i] = h_element_temp;
        k++;
      }
    }
    // printf("row %d, #element=%d\n", i, k);
  }

  // h_compact2
  h_element h_compact2 [H_COMPACT2_ROW][H_COMPACT2_COL]; // for update llr

  // init the compact matrix
  for(int i = 0; i < H_COMPACT2_ROW; i++)
  {
    for(int j = 0; j < H_COMPACT2_COL; j ++)
    {
      h_element_temp.x = 0;
      h_element_temp.y = 0;
      h_element_temp.value = -1;
      h_element_temp.valid = 0;
      h_compact2[i][j] = h_element_temp;
    }
  }

  for(int j = 0; j < BLK_COL; j++)
  {
    int k = 0;
    for(int i = 0; i < BLK_ROW; i ++)
    {
      if(h_base[i][j] != -1)
      {
        // although h is transposed, the (x,y) is still (iBlkRow, iBlkCol)
        h_element_temp.x = i; 
        h_element_temp.y = j;
        h_element_temp.value = h_base[i][j];
        h_element_temp.valid = 1;
        h_compact2[k][j] = h_element_temp;
        k++;
      }
    }
  }

  //int memorySize_h_base = BLK_ROW * BLK_COL * sizeof(int);
  int memorySize_h_compact1 = H_COMPACT1_ROW * H_COMPACT1_COL * sizeof(h_element);
  int memorySize_h_compact2 = H_COMPACT2_ROW * H_COMPACT2_COL * sizeof(h_element);

  int memorySize_infobits = INFO_LEN * sizeof(int);
  int memorySize_codeword = CODEWORD_LEN * sizeof(int);
  int memorySize_llr = CODEWORD_LEN * sizeof(float);

  info_bin = (int *) malloc(memorySize_infobits) ;
  int *codeword = (int *) malloc(memorySize_codeword) ;
  float *trans = (float *) malloc(memorySize_llr) ;
  float *recv = (float *) malloc(memorySize_llr) ;
  float *llr = (float *) malloc(memorySize_llr) ;

  float rate = (float)0.5f;

  //////////////////////////////////////////////////////////////////////////////////
  // all the variables Starting with _gpu is used in host code and for gpu computation
  int memorySize_infobits_gpu = MCW * CW * memorySize_infobits ;
  int memorySize_llr_gpu = MCW *  CW * CODEWORD_LEN * sizeof(float);
  int memorySize_dt_gpu = MCW *  CW * ROW * BLK_COL * sizeof(float);
  int memorySize_R_gpu = MCW *  CW * ROW * BLK_COL * sizeof(float);
  int memorySize_hard_decision_gpu = MCW * CW * CODEWORD_LEN * sizeof(int);

  int *info_bin_gpu;
  float *llr_gpu;
  int * hard_decision_gpu;

  info_bin_gpu = (int *) malloc(memorySize_infobits_gpu);
  hard_decision_gpu = (int *) malloc(memorySize_hard_decision_gpu);
  llr_gpu = (float *) malloc(memorySize_llr_gpu);

  error_result this_error;

  int total_frame_error = 0;
  int total_bit_error = 0;
  int total_codeword = 0;

  // create device memory
  float * dev_llr;
  float * dev_dt;
  float * dev_R;
  int * dev_hard_decision;
  h_element * dev_h_compact1;
  h_element * dev_h_compact2;
  char * dev_h_element_count1;
  char * dev_h_element_count2;
  
  cudaMalloc((void **)&dev_llr, memorySize_llr_gpu);
  cudaMalloc((void **)&dev_dt, memorySize_dt_gpu);
  cudaMalloc((void **)&dev_R, memorySize_R_gpu);
  cudaMalloc((void **)&dev_hard_decision, memorySize_hard_decision_gpu);
  cudaMalloc((void **)&dev_h_compact1, memorySize_h_compact1);
  cudaMalloc((void **)&dev_h_compact2, memorySize_h_compact2);
  cudaMalloc((void **)&dev_h_element_count1, BLK_ROW);
  cudaMalloc((void **)&dev_h_element_count2, BLK_COL);

  cudaMemcpy(dev_h_element_count1, h_element_count1, BLK_ROW, cudaMemcpyHostToDevice);
  cudaMemcpy(dev_h_element_count2, h_element_count2, BLK_COL, cudaMemcpyHostToDevice);
  cudaMemcpy(dev_h_compact1, h_compact1, memorySize_h_compact1, cudaMemcpyHostToDevice);
  cudaMemcpy(dev_h_compact2, h_compact2, memorySize_h_compact2, cudaMemcpyHostToDevice);

  srand(69012);

  for(int snri = 0; snri < NUM_SNR; snri++)
  {
    float snr = snr_array[snri];
    sigma = 1.0f/sqrt(2.0f*rate*pow(10.0f,(snr/10.0f)));

    total_codeword = 0;
    total_frame_error = 0;
    total_bit_error = 0;

    // Adjust MIN_CODWORD in LDPC.h to reduce simulation time
    while ( (total_frame_error <= MIN_FER) && (total_codeword <= MIN_CODEWORD))
    {
      total_codeword += CW * MCW;

      for(int i = 0; i < CW * MCW; i++)
      {
        // generate random data
        info_gen (info_bin, rand());

        // encode the data
        structure_encode (info_bin, codeword, h_base);

        // BPSK modulation
        modulation (codeword, trans);

        // additive white Gaussian noise
        awgn (trans, recv, rand());

        // LLR init
        llr_init (llr, recv);

        // copy the info_bin and llr to the total memory
        memcpy(info_bin_gpu + i * INFO_LEN, info_bin, memorySize_infobits);
        memcpy(llr_gpu + i * CODEWORD_LEN, llr, memorySize_llr);
      }

      // Define kernel dimension
      dim3 dimGridKernel1(BLK_ROW, MCW, 1); // dim of the thread blocks
      dim3 dimBlockKernel1(BLOCK_SIZE_X, CW, 1);
      int sharedRCacheSize = THREADS_PER_BLOCK * NON_EMPTY_ELMENT * sizeof(float);

      dim3 dimGridKernel2(BLK_COL, MCW, 1);
      dim3 dimBlockKernel2(BLOCK_SIZE_X, CW, 1);
      //int sharedDtCacheSize = THREADS_PER_BLOCK * NON_EMPTY_ELMENT_VNP * sizeof(float);

      // run the kernel
      float total_time = 0.f;

      for(int j = 0; j < MAX_SIM; j++)
      {
        // Transfer LLR data into device.
        cudaMemcpy(dev_llr, llr_gpu, memorySize_llr_gpu, cudaMemcpyHostToDevice);

        // kernel launch
        cudaDeviceSynchronize();
        auto start = std::chrono::steady_clock::now();

        for(int ii = 0; ii < MAX_ITERATION; ii++)
        {
          // run check-node processing kernel
          // TODO: run a special kernel the first iteration?
          if(ii == 0) {
            ldpc_cnp_kernel_1st_iter<<<
              dimGridKernel1,
              dimBlockKernel1>>>
                (dev_llr, 
                 dev_dt, 
                 dev_R, 
                 dev_h_element_count1, 
                 dev_h_compact1);
          } else {
            ldpc_cnp_kernel<<<
              dimGridKernel1,
              dimBlockKernel1, 
              sharedRCacheSize>>>
                (dev_llr, 
                 dev_dt, 
                 dev_R, 
                 dev_h_element_count1, 
                 dev_h_compact1);
          }

          // run variable-node processing kernel
          // for the last iteration we run a special
          // kernel. this is because we can make a hard
          // decision instead of writing back the belief
          // for the value of each bit.
          if(ii < MAX_ITERATION - 1) {
            ldpc_vnp_kernel_normal<<<
              dimGridKernel2,
              dimBlockKernel2>>>
                (dev_llr, 
                 dev_dt, 
                 dev_h_element_count2, 
                 dev_h_compact2);
          } else {
            ldpc_vnp_kernel_last_iter<<<
              dimGridKernel2,
              dimBlockKernel2>>>
                (dev_llr, 
                 dev_dt, 
                 dev_hard_decision, 
                 dev_h_element_count2, 
                 dev_h_compact2);
          }
        }

        cudaDeviceSynchronize();
        auto end = std::chrono::steady_clock::now();
        auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        total_time += time;

        // copy the decoded data from device to host
        cudaMemcpy(hard_decision_gpu, 
              dev_hard_decision, 
              memorySize_hard_decision_gpu, 
              cudaMemcpyDeviceToHost);

        this_error = error_check(info_bin_gpu, hard_decision_gpu);
        total_bit_error += this_error.bit_error;
        total_frame_error += this_error.frame_error;
      } // end of MAX-SIM

      printf ("\n");
      printf ("Total kernel execution time: %f (s)\n", total_time * 1e-9f);
      printf ("# codewords = %d, CW=%d, MCW=%d\n",total_codeword, CW, MCW);
      printf ("total bit error = %d\n", total_bit_error);
      printf ("total frame error = %d\n", total_frame_error);
      printf ("BER = %1.2e, FER = %1.2e\n", 
          (float) total_bit_error/total_codeword/INFO_LEN, 
          (float) total_frame_error/total_codeword);
    } // end of the MAX frame error.
  }// end of the snr loop

  cudaFree(dev_llr);
  cudaFree(dev_dt);
  cudaFree(dev_R);
  cudaFree(dev_hard_decision);
  cudaFree(dev_h_compact1);
  cudaFree(dev_h_compact2);
  cudaFree(dev_h_element_count1);
  cudaFree(dev_h_element_count2);

  free(info_bin);
  free(codeword);
  free(trans);
  free(recv);
  free(llr);
  free(llr_gpu);
  free(hard_decision_gpu);
  free(info_bin_gpu);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: matrix.h
// RELATIVE PATH: ldpc-cuda/matrix.h
////////////////////////////////////////////////////////////////////////////////

/*	Copyright (c) 2011-2016, Robert Wang, email: robertwgh (at) gmail.com
	All rights reserved. https://github.com/robertwgh/cuLDPC
	
	CUDA implementation of LDPC decoding algorithm.
	Created: 	10/1/2010
	Revision:	08/01/2013
			/4/20/2016 prepare for release on Github.
*/


#ifndef LDPC_MATRIX
#define LDPC_MATRIX

#include "LDPC.h"

#if MODE == WIMAX
// 802.16e base matrix
int h_base [BLK_ROW][BLK_COL] = {
	{-1, 94, 73, -1, -1, -1, -1, -1, 55, 83, -1, -1,  7,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{-1, 27, -1, -1, -1, 22, 79,  9, -1, -1, -1,  12,-1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{-1, -1, -1, 24, 22, 81, -1, 33, -1, -1, -1,  0, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{61, -1, 47, -1, -1, -1, -1, -1, 65, 25, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1}, 
	{-1, -1, 39, -1, -1, -1, 84, -1, -1, 41, 72, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1}, 
	{-1, -1, -1, -1, 46, 40, -1, 82, -1, -1, -1, 79,  0, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1}, 
	{-1, -1, 95, 53, -1, -1, -1, -1, -1, 14, 18, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1}, 
	{-1, 11, 73, -1, -1, -1,  2, -1, -1, 47, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1}, 
	{12, -1, -1, -1, 83, 24, -1, 43, -1, -1, -1, 51, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1}, 
	{-1, -1, -1, -1, -1, 94, -1, 59, -1, -1, 70, 72, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1}, 
	{-1, -1,  7, 65, -1, -1, -1, -1, 39, 49, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0}, 
	{43, -1, -1, -1, -1, 66, -1, 41, -1, -1, -1, 26,  7, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0}
} ;

#else
// 802.11n base matrix	
int h_base [BLK_ROW][BLK_COL] = {
	{57, -1, -1, -1, 50, -1, 11, -1, 50, -1, 79, -1,  1,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{ 3, -1, 28, -1,  0, -1, -1, -1, 55,  7, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{30, -1, -1, -1, 24, 37, -1, -1, 56, 14, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1, -1}, 
	{62, 53, -1, -1, 53, -1, -1,  3, 35, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1, -1}, 
	{40, -1, -1, 20, 66, -1, -1, 22, 28, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1, -1}, 
	{ 0, -1, -1, -1,  8, -1, 42, -1, 50, -1, -1,  8, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1, -1}, 
	{69, 79, 79, -1, -1, -1, 56, -1, 52, -1, -1, -1,  0, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1, -1}, 
	{65, -1, -1, -1, 38, 57, -1, -1, 72, -1, 27, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1, -1}, 
	{64, -1, -1, -1, 14, 52, -1, -1, 30, -1, -1, 32, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1, -1}, 
	{-1, 45, -1, 70,  0, -1, -1, -1, 77,  9, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0, -1}, 
	{ 2, 56, -1, 57, 35, -1, -1, -1, -1, -1, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0,  0}, 
	{24, -1, 61, -1, 60, -1, -1, 27, 51, -1, -1, 16,  1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,  0}
} ;
#endif

#endif


