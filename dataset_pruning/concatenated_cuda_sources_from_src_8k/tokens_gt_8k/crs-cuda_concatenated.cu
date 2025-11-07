================================================================================
PROGRAM: crs-cuda
SOURCE FILES: 10
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/10: GCRSMatrix.cu
// RELATIVE PATH: crs-cuda/GCRSMatrix.cu
////////////////////////////////////////////////////////////////////////////////

//
//  GCRSMatrix.c
//  NoSynFree
//
//  Created by Liu Chengjian on 17/8/29.
//  Copyright (c) 2017 csliu. All rights reserved.
//

#include "GCRSMatrix.h"
#include "galois.h"
#include "jerasure.h"
#include "utils.h"


int gcrs_check_k_m_w(int k, int m, int w){
  if (k < MIN_K || k > MAX_K) {
    return -1;
  }

  if (k < m) {
    return -1;
  }

  if (w < MIN_W) {
    w = MIN_W;
  }

  while (pow(2, w) < (k+m)) {
    ++w;
  }

  return w;
}

int *gcrs_create_bitmatrix(int k, int m, int w){
  int i, j;
  int *matrix, *bitmatrix;

  if (gcrs_check_k_m_w(k, m, w) < 0) {
    return NULL;
  }

  matrix = talloc(int, k*m);

  if (matrix == NULL) {
    return NULL;
  }

  for (i = 0; i < m; i++) {
    for (j = 0; j < k; j++) {
      matrix[i*k+j] = galois_single_divide(1, i ^ (m + j), w);
    }
  }

  bitmatrix = jerasure_matrix_to_bitmatrix(k, m, w, matrix);

  free(matrix);

  return bitmatrix;
}

unsigned int *gcrs_create_column_coding_bitmatrix(int k, int m, int w, int *bitmatrix){
  int columnIdx, rowIdx;
  int freeBitmatrixMark = 0, bitmatrixIdx;
  int intbitmatrixIdx = 0;
  int bitIdx = 0;
  unsigned int bitOne = 0x01;
  unsigned int *column_encoded_bitmatrix;

  if (gcrs_check_k_m_w(k, m, w) < 0) {
    return NULL;
  }

  if (bitmatrix == NULL) {
    bitmatrix = gcrs_create_bitmatrix(k, m, w);
    freeBitmatrixMark = 1;
    if (bitmatrix == NULL) {
      return  NULL;
    }
  }

  //    int uIntSize = sizeof(unsigned int);
  //    int wUnitsPerUInt = uIntSize/w;
  //    int mwReqSize = m/wUnitsPerUInt;
  //    
  //    if (m%wUnitsPerUInt != 1) {
  //        mwReqSize = mwReqSize + 1;
  //    }

  column_encoded_bitmatrix = talloc(unsigned int, k * w * 2);

  if (column_encoded_bitmatrix == NULL) {
    free(bitmatrix);
    return NULL;
  }

  memset(column_encoded_bitmatrix, 0, k*w*2*sizeof(unsigned int));

  for (columnIdx = 0; columnIdx < (k*w); ++columnIdx) {

    //map a whole column to 4 bytes (mw <= 32) or 8 bytes (mw >= 32)
    for (rowIdx = 0; rowIdx < (m*w); ++rowIdx) {
      bitmatrixIdx = rowIdx * k * w + columnIdx;

      if (rowIdx % w == 0) {

        //if cannot put a whole w bits to the last several bits of the integer, put w bits to the start w-bits next integer
        if ((bitIdx + w) > sizeof(int) * 8) {
          bitIdx = 0;
          intbitmatrixIdx = intbitmatrixIdx + 1;
        }
      }

      if (bitIdx >= sizeof(int) * 8) {
        bitIdx = 0;
        intbitmatrixIdx = intbitmatrixIdx + 1;
      }

      if (bitmatrix[bitmatrixIdx] == 1) {
        //copy a one to the bitIdx-bit of intbitmatrix[intbitmatrixIdx]
        column_encoded_bitmatrix[intbitmatrixIdx] = column_encoded_bitmatrix[intbitmatrixIdx] +  (bitOne << bitIdx);
      }else{
        //copy a zero to the bitIdx-bit of intbitmatrix[intbitmatrixIdx]
      }

      ++bitIdx;
    }

    bitIdx = 0;
    intbitmatrixIdx = intbitmatrixIdx + 1;
  }

  if (freeBitmatrixMark == 1) {
    free(bitmatrix);
  }

  return column_encoded_bitmatrix;
}

int gcrs_invert_bitmatrix(int *mat, int *inv, int rows)
{
  int cols, i, j, k;
  int tmp;

  cols = rows;

  k = 0;
  for (i = 0; i < rows; i++) {
    for (j = 0; j < cols; j++) {
      inv[k] = (i == j) ? 1 : 0;
      k++;
    }
  }

  /* First -- convert into upper triangular */

  for (i = 0; i < cols; i++) {

    /* Swap rows if we have a zero i,i element.  If we can't swap, then the
       matrix was not invertible */

    if ((mat[i*cols+i]) == 0) {
      for (j = i+1; j < rows && (mat[j*cols+i]) == 0; j++) ;
      if (j == rows) return -1;
      for (k = 0; k < cols; k++) {
        tmp = mat[i*cols+k]; mat[i*cols+k] = mat[j*cols+k]; mat[j*cols+k] = tmp;
        tmp = inv[i*cols+k]; inv[i*cols+k] = inv[j*cols+k]; inv[j*cols+k] = tmp;
      }
    }

    /* Now for each j>i, add A_ji*Ai to Aj */
    for (j = i+1; j != rows; j++) {
      if (mat[j*cols+i] != 0) {
        for (k = 0; k < cols; k++) {
          mat[j*cols+k] ^= mat[i*cols+k];
          inv[j*cols+k] ^= inv[i*cols+k];
        }
      }
    }
  }

  /* Now the matrix is upper triangular.  Start at the top and multiply down */

  for (i = rows-1; i >= 0; i--) {
    for (j = 0; j < i; j++) {
      if (mat[j*cols+i]) {
        for (k = 0; k < cols; k++) {
          mat[j*cols+k] ^= mat[i*cols+k];
          inv[j*cols+k] ^= inv[i*cols+k];
        }
      }
    }
  }

  return 0;
}

int gcrs_create_decoding_data_bitmatrix(int k, int m, int w,
    int *matrix, int *decoding_data_matrix,
    int *erased, int *dm_ids){
  int i, j, *tmpmat;
  int index, mindex;

  if (gcrs_check_k_m_w(k, m, w) < 0) {
    return -1;
  }

  if (matrix == NULL) {
    return -1;
  }

  j = 0;
  for (i = 0; j < k; i++) {
    if (erased[i] == 0) {
      dm_ids[j] = i;
      j++;
    }
  }

  tmpmat = (int*)malloc(sizeof(int)*k*k*w*w);
  if (tmpmat == NULL) { return -1; }
  for (i = 0; i < k; i++) {
    if (dm_ids[i] < k) {
      index = i*k*w*w;
      for (j = 0; j < k*w*w; j++) tmpmat[index+j] = 0;
      index = i*k*w*w+dm_ids[i]*w;
      for (j = 0; j < w; j++) {
        tmpmat[index] = 1;
        index += (k*w+1);
      }
    } else {
      index = i*k*w*w;
      mindex = (dm_ids[i]-k)*k*w*w;
      for (j = 0; j < k*w*w; j++) {
        tmpmat[index+j] = matrix[mindex+j];
      }
    }
  }

  i = gcrs_invert_bitmatrix(tmpmat, decoding_data_matrix, k*w);
  free(tmpmat);
  return 0;
}

int *gcrs_create_decoding_bitmatrix(int k, int m, int w,
    int *matrix, int *mat_idx,
    int *erasures, int *dm_ids){
  int kIdx, mIdx, matIdx;
  int *erases;
  int *decoding_matrix, *decoding_data_matrix;
  int dFailedNum = 0;

  decoding_matrix = talloc(int, (k * w * w * m));

  if (decoding_matrix == NULL) {
    return NULL;
  }

  if ((erases = gcrs_erasures_to_erased(k, m, erasures)) == NULL) {
    return NULL;
  }

  if ((decoding_data_matrix =  talloc(int, k*k*w*w)) == NULL ) {
    return NULL;
  }

  for (kIdx = 0; kIdx < k; ++kIdx) {
    if (erases[kIdx] == 1) {
      ++dFailedNum;
    }
  }

  if (dFailedNum > 0) {
    if(gcrs_create_decoding_data_bitmatrix(k, m, w,
          matrix, decoding_data_matrix,
          erases, dm_ids) < 0){
      free(erases);
      free(decoding_data_matrix);

      return NULL;
    }
  }


  matIdx = 0;
  for (kIdx = 0; kIdx < k; ++kIdx) {

    if (erases[kIdx] == 1) {
      *(mat_idx + matIdx) = kIdx;
      memcpy((decoding_matrix + matIdx * k * w * w), decoding_data_matrix + kIdx * k * w * w , sizeof(int) * k * w * w);
      matIdx = matIdx + 1;
    }
  }

  for (mIdx = 0; mIdx < m; ++mIdx) {
    if (erases[mIdx + kIdx] == 1) {
      *(mat_idx + matIdx) = mIdx + k;
      //Generate the vector for restoring
      memset((decoding_matrix + matIdx * k * w * w), 0, sizeof(int) * k * w * w);
      gcrs_generate_coding_vector(k,m,w,mIdx,
          matrix, decoding_data_matrix, (decoding_matrix + matIdx * k * w * w),
          erases);
      matIdx = matIdx + 1;
    }
  }

  free(erases);
  free(decoding_data_matrix);

  return decoding_matrix;
}

int *gcrs_erasures_to_erased(int k, int m, int *erasures)
{
  int td;
  int t_non_erased;
  int *erased;
  int i;

  td = k+m;
  erased = talloc(int, td);
  if (erased == NULL) return NULL;
  t_non_erased = td;

  for (i = 0; i < td; i++) erased[i] = 0;

  for (i = 0; erasures[i] != -1; i++) {
    if (erased[erasures[i]] == 0) {
      erased[erasures[i]] = 1;
      t_non_erased--;
      if (t_non_erased < k) {
        free(erased);
        return NULL;
      }
    }
  }
  return erased;
}

int gcrs_generate_coding_vector(int k, int m, int w, int mIdx,
    int *matrix, int *invert_matrix, int *vector,
    int *erases){
  int kIdx, wIdx, mapIdx, mapMissingIdx, rowIdx;
  int mappingMatrixRowIdx;

  //records the position mapped to vector for each k
  int *kMap = talloc(int, k);
  int *kMissingMap = talloc(int, (m+1)); // at most m data block missing;
  int *mappingMatrix = talloc(int, k*w*w);

  if (kMap == NULL || kMissingMap == NULL || mappingMatrix == NULL) {
    free(kMap);
    free(kMissingMap);
    free(mappingMatrix);

    return -1;
  }

  for (kIdx = 0; kIdx < k; ++kIdx) {
    *(kMap + kIdx) = -1;

    if (kIdx <= m) {
      *(kMissingMap + kIdx) = -1;
    }
  }

  mapIdx = 0;
  mapMissingIdx = 0;

  //Reorder vector elements
  for (kIdx = 0; kIdx < k; ++kIdx) {
    if (erases[kIdx] != 1) {
      *(kMap + mapIdx) = kIdx;
      for (rowIdx = 0; rowIdx < w; ++rowIdx) {
        memcpy((vector + mapIdx * w + rowIdx * k * w), (matrix + mIdx * k * w * w + rowIdx * k * w + kIdx * w), sizeof(int) * w);
      }
      ++mapIdx;
    }else{
      *(kMissingMap + mapMissingIdx) = kIdx;
      ++mapMissingIdx;

      // Can't continue if more than m data blocks missing
      if (mapMissingIdx > m) {
        return -1;
      }
    }
  }


  for (rowIdx = 0; rowIdx < w; ++rowIdx) {

    for (mapMissingIdx = 0; *(kMissingMap + mapMissingIdx) != -1; ++mapMissingIdx) {
      memset(mappingMatrix, 0, sizeof(int) * k * w * w);
      mappingMatrixRowIdx = 0;

      for (wIdx = 0; wIdx < w; ++wIdx) {

        if (*(matrix + mIdx * k * w * w + rowIdx * k * w + *(kMissingMap + mapMissingIdx) * w + wIdx) == 1) {
          //We must put the vector for generating the block here
          memcpy((mappingMatrix + mappingMatrixRowIdx * k * w), (invert_matrix + (*(kMissingMap + mapMissingIdx)) * k * w * w + wIdx * k * w), sizeof(int) * k * w);
          ++mappingMatrixRowIdx;
        }
      }

      for (mappingMatrixRowIdx = 0; mappingMatrixRowIdx < w; ++mappingMatrixRowIdx) {
        int columnIdx = 0;
        for (; columnIdx < k*w; ++columnIdx) {
          *(vector + rowIdx * k * w + columnIdx) = (*(vector + rowIdx * k * w + columnIdx) + *(mappingMatrix + mappingMatrixRowIdx * k * w + columnIdx)) % 2;
        }
      }
    }

  }

  //Free what you allocated
  free(kMap);
  free(kMissingMap);
  free(mappingMatrix);

  return 0;
}

void printMatrix(int *mat, int coloum, int row){
  int rIdx, cIdx;

  for (rIdx = 0; rIdx < row; ++rIdx) {
    for (cIdx = 0; cIdx < coloum; ++cIdx) {
      printf("%d ", *(mat + rIdx * coloum + cIdx));
    }
    printf("\n");
  }
}

void gcrs_print_column_encoded_bitmatrix(unsigned int *column_encoded_bitmatrix,
    int k, int m, int w){

  int intIdx, intMatrixIdx = 0;
  int intBitIdx, intSize = sizeof(unsigned int)*8;
  unsigned int intBit = 0x01;

  for (intIdx = 0; intIdx < k*w; ++intIdx) {
    //        printf("\n%u\n",int_encoded_bitmatrix[intMatrixIdx]);
    if (m*w > sizeof(int)*8) {
      for (intBitIdx = 0; intBitIdx < intSize; ++intBitIdx) {
        if ( (column_encoded_bitmatrix[intMatrixIdx] & (intBit << intBitIdx)) != 0) {
          printf("1");
        }else{
          printf("0");
        }
      }
      ++intMatrixIdx;
    }

    for (intBitIdx = 0; intBitIdx < intSize; ++intBitIdx) {
      if ( (column_encoded_bitmatrix[intMatrixIdx] & (intBit << intBitIdx)) != 0) {
        printf("1");
      }else{
        printf("0");
      }
    }

    ++intMatrixIdx;

    printf("\n");

  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 2/10: GCRSMatrix.h
// RELATIVE PATH: crs-cuda/GCRSMatrix.h
////////////////////////////////////////////////////////////////////////////////

//
//  GCRSMatrix.h
//  NoSynFree
//
//  Created by Liu Chengjian on 17/8/29.
//  Copyright (c) 2017 csliu. All rights reserved.
//

#ifndef __NoSynFree__GCRSMatrix__
#define __NoSynFree__GCRSMatrix__

#include <stdio.h>
#include <string.h>
#include <math.h>

int gcrs_check_k_m_w(int k, int m, int w);

int *gcrs_create_bitmatrix(int k, int m, int w);

unsigned int *gcrs_create_column_coding_bitmatrix(int k, int m, int w,
                                                       int *bitmatrix);

int gcrs_create_decoding_data_bitmatrix(int k, int m, int w,
                                            int *matrix, int *decoding_data_matrix,
                                            int *erased, int *dm_ids);
int* gcrs_create_decoding_bitmatrix(int k, int m, int w,
                                        int *matrix, int *mat_idx,
                                        int *erasures, int *dm_ids);

int gcrs_generate_coding_vector(int k, int m, int w, int mIdx,
                                    int *matrix, int *invert_matrix, int *vector,
                                    int *erases);

int *gcrs_erasures_to_erased(int k, int m,
                                 int *erasures);

void printMatrix(int *mat, int coloum, int row);
void gcrs_print_column_encoded_bitmatrix(unsigned int *column_encoded_bitmatrix, int k, int m, int w);


#endif /* defined(__NoSynFree__GCRSMatrix__) */



////////////////////////////////////////////////////////////////////////////////
// FILE 3/10: galois.cu
// RELATIVE PATH: crs-cuda/galois.cu
////////////////////////////////////////////////////////////////////////////////

/* Galois.c
 * James S. Plank
 * April, 2007

Galois.tar - Fast Galois Field Arithmetic Library in C/C++
Copright (C) 2007 James S. Plank

This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

James S. Plank
Department of Electrical Engineering and Computer Science
University of Tennessee
Knoxville, TN 37996
plank@cs.utk.edu

 */

/*
 * Part of jerasure: 
 * $Revision: 1.2 $
 * $Date: 2008/08/19 17:40:58 $
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "galois.h"

#define NONE (10)
#define TABLE (11)
#define SHIFT (12)
#define LOGS (13)
#define SPLITW8 (14)

static int prim_poly[33] = 
{ 0, 
/*  1 */     1, 
/*  2 */    07,
/*  3 */    013,
/*  4 */    023,
/*  5 */    045,
/*  6 */    0103,
/*  7 */    0211,
/*  8 */    0435,
/*  9 */    01021,
/* 10 */    02011,
/* 11 */    04005,
/* 12 */    010123,
/* 13 */    020033,
/* 14 */    042103,
/* 15 */    0100003,
/* 16 */    0210013,
/* 17 */    0400011,
/* 18 */    01000201,
/* 19 */    02000047,
/* 20 */    04000011,
/* 21 */    010000005,
/* 22 */    020000003,
/* 23 */    040000041,
/* 24 */    0100000207,
/* 25 */    0200000011,
/* 26 */    0400000107,
/* 27 */    01000000047,
/* 28 */    02000000011,
/* 29 */    04000000005,
/* 30 */    010040000007,
/* 31 */    static_cast<int>(020000000011), 
/* 32 */    00020000007 };  /* Really 40020000007, but we're omitting the high order bit */

static int mult_type[33] = 
{ NONE, 
/*  1 */   TABLE, 
/*  2 */   TABLE,
/*  3 */   TABLE,
/*  4 */   TABLE,
/*  5 */   TABLE,
/*  6 */   TABLE,
/*  7 */   TABLE,
/*  8 */   TABLE,
/*  9 */   TABLE,
/* 10 */   LOGS,
/* 11 */   LOGS,
/* 12 */   LOGS,
/* 13 */   LOGS,
/* 14 */   LOGS,
/* 15 */   LOGS,
/* 16 */   LOGS,
/* 17 */   LOGS,
/* 18 */   LOGS,
/* 19 */   LOGS,
/* 20 */   LOGS,
/* 21 */   LOGS,
/* 22 */   LOGS,
/* 23 */   SHIFT,
/* 24 */   SHIFT,
/* 25 */   SHIFT,
/* 26 */   SHIFT,
/* 27 */   SHIFT,
/* 28 */   SHIFT,
/* 29 */   SHIFT,
/* 30 */   SHIFT,
/* 31 */   SHIFT,
/* 32 */   SPLITW8 };

static int nw[33] = { 0, (1 << 1), (1 << 2), (1 << 3), (1 << 4), 
(1 << 5), (1 << 6), (1 << 7), (1 << 8), (1 << 9), (1 << 10),
(1 << 11), (1 << 12), (1 << 13), (1 << 14), (1 << 15), (1 << 16),
(1 << 17), (1 << 18), (1 << 19), (1 << 20), (1 << 21), (1 << 22),
(1 << 23), (1 << 24), (1 << 25), (1 << 26), (1 << 27), (1 << 28),
(1 << 29), (1 << 30), (1 << 31), -1 };

static int nwm1[33] = { 0, (1 << 1)-1, (1 << 2)-1, (1 << 3)-1, (1 << 4)-1, 
(1 << 5)-1, (1 << 6)-1, (1 << 7)-1, (1 << 8)-1, (1 << 9)-1, (1 << 10)-1,
(1 << 11)-1, (1 << 12)-1, (1 << 13)-1, (1 << 14)-1, (1 << 15)-1, (1 << 16)-1,
(1 << 17)-1, (1 << 18)-1, (1 << 19)-1, (1 << 20)-1, (1 << 21)-1, (1 << 22)-1,
(1 << 23)-1, (1 << 24)-1, (1 << 25)-1, (1 << 26)-1, (1 << 27)-1, (1 << 28)-1,
(1 << 29)-1, (1 << 30)-1, 0x7fffffff, static_cast<int>(0xffffffff) };
   
static int *galois_log_tables[33] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };

static int *galois_ilog_tables[33] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };

static int *galois_mult_tables[33] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };

static int *galois_div_tables[33] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };

/* Special case for w = 32 */

static int *galois_split_w8[7] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL };

int galois_create_log_tables(int w)
{
  int j, b;

  if (w > 30) return -1;
  if (galois_log_tables[w] != NULL) return 0;
  galois_log_tables[w] = (int *) malloc(sizeof(int)*nw[w]);
  if (galois_log_tables[w] == NULL) return -1; 
  
  galois_ilog_tables[w] = (int *) malloc(sizeof(int)*nw[w]*3);
  if (galois_ilog_tables[w] == NULL) { 
    free(galois_log_tables[w]);
    galois_log_tables[w] = NULL;
    return -1;
  }
  
  for (j = 0; j < nw[w]; j++) {
    galois_log_tables[w][j] = nwm1[w];
    galois_ilog_tables[w][j] = 0;
  } 
  
  b = 1;
  for (j = 0; j < nwm1[w]; j++) {
    if (galois_log_tables[w][b] != nwm1[w]) {
      fprintf(stderr, "Galois_create_log_tables Error: j=%d, b=%d, B->J[b]=%d, J->B[j]=%d (0%o)\n",
              j, b, galois_log_tables[w][b], galois_ilog_tables[w][j], (b << 1) ^ prim_poly[w]);
      exit(1);
    }
    galois_log_tables[w][b] = j;
    galois_ilog_tables[w][j] = b;
    b = b << 1;
    if (b & nw[w]) b = (b ^ prim_poly[w]) & nwm1[w];
  }
  for (j = 0; j < nwm1[w]; j++) {
    galois_ilog_tables[w][j+nwm1[w]] = galois_ilog_tables[w][j];
    galois_ilog_tables[w][j+nwm1[w]*2] = galois_ilog_tables[w][j];
  } 
  galois_ilog_tables[w] += nwm1[w];
  return 0;
}

int galois_logtable_multiply(int x, int y, int w)
{
  int sum_j;

  if (x == 0 || y == 0) return 0;
  
  sum_j = galois_log_tables[w][x] + galois_log_tables[w][y];
  /* if (sum_j >= nwm1[w]) sum_j -= nwm1[w];    Don't need to do this, 
                                   because we replicate the ilog table twice.  */
  return galois_ilog_tables[w][sum_j];
}

int galois_logtable_divide(int x, int y, int w)
{
  int sum_j;
  int z;

  if (y == 0) return -1;
  if (x == 0) return 0; 
  sum_j = galois_log_tables[w][x] - galois_log_tables[w][y];
  /* if (sum_j < 0) sum_j += nwm1[w];   Don't need to do this, because we replicate the ilog table twice.   */
  z = galois_ilog_tables[w][sum_j];
  return z;
}

int galois_create_mult_tables(int w)
{
  int j, x, y, logx;

  if (w >= 14) return -1;

  if (galois_mult_tables[w] != NULL) return 0;
  galois_mult_tables[w] = (int *) malloc(sizeof(int) * nw[w] * nw[w]);
  if (galois_mult_tables[w] == NULL) return -1;
  
  galois_div_tables[w] = (int *) malloc(sizeof(int) * nw[w] * nw[w]);
  if (galois_div_tables[w] == NULL) {
    free(galois_mult_tables[w]);
    galois_mult_tables[w] = NULL;
    return -1;
  }
  if (galois_log_tables[w] == NULL) {
    if (galois_create_log_tables(w) < 0) {
      free(galois_mult_tables[w]);
      free(galois_div_tables[w]);
      galois_mult_tables[w] = NULL;
      galois_div_tables[w] = NULL;
      return -1;
    }
  }

 /* Set mult/div tables for x = 0 */
  j = 0;
  galois_mult_tables[w][j] = 0;   /* y = 0 */
  galois_div_tables[w][j] = -1;
  j++;
  for (y = 1; y < nw[w]; y++) {   /* y > 0 */
    galois_mult_tables[w][j] = 0;
    galois_div_tables[w][j] = 0;
    j++;
  }
  
  for (x = 1; x < nw[w]; x++) {  /* x > 0 */
    galois_mult_tables[w][j] = 0; /* y = 0 */
    galois_div_tables[w][j] = -1;
    j++;
    logx = galois_log_tables[w][x];
    for (y = 1; y < nw[w]; y++) {  /* y > 0 */
      galois_mult_tables[w][j] = galois_ilog_tables[w][logx+galois_log_tables[w][y]]; 
      galois_div_tables[w][j] = galois_ilog_tables[w][logx-galois_log_tables[w][y]]; 
      j++;
    }
  }
  return 0;
}

int galois_ilog(int value, int w)
{
  if (galois_ilog_tables[w] == NULL) {
    if (galois_create_log_tables(w) < 0) {
      fprintf(stderr, "Error: galois_ilog - w is too big.  Sorry\n");
      exit(1);
    }
  }
  return galois_ilog_tables[w][value];
}

int galois_log(int value, int w)
{
  if (galois_log_tables[w] == NULL) {
    if (galois_create_log_tables(w) < 0) {
      fprintf(stderr, "Error: galois_log - w is too big.  Sorry\n");
      exit(1);
    }
  }
  return galois_log_tables[w][value];
}


int galois_shift_multiply(int x, int y, int w)
{
  int prod;
  int i, j, ind;
  int k;
  int scratch[33];

  prod = 0;
  for (i = 0; i < w; i++) {
    scratch[i] = y;
    if (y & (1 << (w-1))) {
      y = y << 1;
      y = (y ^ prim_poly[w]) & nwm1[w];
    } else {
      y = y << 1;
    }
  }
  for (i = 0; i < w; i++) {
    ind = (1 << i);
    if (ind & x) {
      j = 1;
      for (k = 0; k < w; k++) {
        prod = prod ^ (j & scratch[i]);
        j = (j << 1);
      }
    }
  }
  return prod;
}

int galois_single_multiply(int x, int y, int w)
{
  int sum_j;
  int z;

  if (x == 0 || y == 0) return 0;
  
  if (mult_type[w] == TABLE) {
    if (galois_mult_tables[w] == NULL) {
      if (galois_create_mult_tables(w) < 0) {
        fprintf(stderr, "ERROR -- cannot make multiplication tables for w=%d\n", w);
        exit(1);
      }
    }
    return galois_mult_tables[w][(x<<w)|y];
  } else if (mult_type[w] == LOGS) {
    if (galois_log_tables[w] == NULL) {
      if (galois_create_log_tables(w) < 0) {
        fprintf(stderr, "ERROR -- cannot make log tables for w=%d\n", w);
        exit(1);
      }
    }
    sum_j = galois_log_tables[w][x] + galois_log_tables[w][y];
    z = galois_ilog_tables[w][sum_j];
    return z;
  } else if (mult_type[w] == SPLITW8) {
    if (galois_split_w8[0] == NULL) {
      if (galois_create_split_w8_tables() < 0) {
        fprintf(stderr, "ERROR -- cannot make log split_w8_tables for w=%d\n", w);
        exit(1);
      }
    }
    return galois_split_w8_multiply(x, y);
  } else if (mult_type[w] == SHIFT) {
    return galois_shift_multiply(x, y, w);
  }
  fprintf(stderr, "Galois_single_multiply - no implementation for w=%d\n", w);
  exit(1);
}

int galois_multtable_multiply(int x, int y, int w)
{
  return galois_mult_tables[w][(x<<w)|y];
}

int galois_single_divide(int a, int b, int w)
{
  int sum_j;

  if (mult_type[w] == TABLE) {
    if (galois_div_tables[w] == NULL) {
      if (galois_create_mult_tables(w) < 0) {
        fprintf(stderr, "ERROR -- cannot make multiplication tables for w=%d\n", w);
        exit(1);
      }
    }
    return galois_div_tables[w][(a<<w)|b];
  } else if (mult_type[w] == LOGS) {
    if (b == 0) return -1;
    if (a == 0) return 0;
    if (galois_log_tables[w] == NULL) {
      if (galois_create_log_tables(w) < 0) {
        fprintf(stderr, "ERROR -- cannot make log tables for w=%d\n", w);
        exit(1);
      }
    }
    sum_j = galois_log_tables[w][a] - galois_log_tables[w][b];
    return galois_ilog_tables[w][sum_j];
  } else {
    if (b == 0) return -1;
    if (a == 0) return 0;
    sum_j = galois_inverse(b, w);
    return galois_single_multiply(a, sum_j, w);
  }
  fprintf(stderr, "Galois_single_divide - no implementation for w=%d\n", w);
  exit(1);
}

int galois_shift_divide(int a, int b, int w)
{
  int inverse;

  if (b == 0) return -1;
  if (a == 0) return 0;
  inverse = galois_shift_inverse(b, w);
  return galois_shift_multiply(a, inverse, w);
}

int galois_multtable_divide(int x, int y, int w)
{
  return galois_div_tables[w][(x<<w)|y];
}

void galois_w08_region_multiply(char *region,      /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,        /* Number of bytes in region */
                                  char *r2,          /* If r2 != NULL, products go here */
                                  int add)
{
  unsigned char *ur1, *ur2, *cp;
  unsigned char prod;
  int i, srow, j;
  unsigned long l, *lp2;
  unsigned char *lp;
  int sol;

  ur1 = (unsigned char *) region;
  ur2 = (r2 == NULL) ? ur1 : (unsigned char *) r2;

/* This is used to test its performance with respect to just calling galois_single_multiply 
  if (r2 == NULL || !add) {
    for (i = 0; i < nbytes; i++) ur2[i] = galois_single_multiply(ur1[i], multby, 8);
  } else {
    for (i = 0; i < nbytes; i++) {
      ur2[i] = (ur2[i]^galois_single_multiply(ur1[i], multby, 8));
    }
  }
 */

  if (galois_mult_tables[8] == NULL) {
    if (galois_create_mult_tables(8) < 0) {
      fprintf(stderr, "galois_08_region_multiply -- couldn't make multiplication tables\n");
      exit(1);
    }
  }
  srow = multby * nw[8];
  if (r2 == NULL || !add) {
    for (i = 0; i < nbytes; i++) {
      prod = galois_mult_tables[8][srow+ur1[i]];
      ur2[i] = prod;
    }
  } else {
    sol = sizeof(long);
    lp2 = &l;
    lp = (unsigned char *) lp2;
    for (i = 0; i < nbytes; i += sol) {
      cp = ur2+i;
      lp2 = (unsigned long *) cp;
      for (j = 0; j < sol; j++) {
        prod = galois_mult_tables[8][srow+ur1[i+j]];
        lp[j] = prod;
      }
      *lp2 = (*lp2) ^ l;
    }
  }
  return;
}

void galois_w16_region_multiply(char *region,      /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,        /* Number of bytes in region */
                                  char *r2,          /* If r2 != NULL, products go here */
                                  int add)
{
  unsigned short *ur1, *ur2, *cp;
  int prod;
  int i, log1, j, log2;
  unsigned long l, *lp2, *lptop;
  unsigned short *lp;
  int sol;

  ur1 = (unsigned short *) region;
  ur2 = (r2 == NULL) ? ur1 : (unsigned short *) r2;
  nbytes /= 2;


/* This is used to test its performance with respect to just calling galois_single_multiply */
/*
  if (r2 == NULL || !add) {
    for (i = 0; i < nbytes; i++) ur2[i] = galois_single_multiply(ur1[i], multby, 16);
  } else {
    for (i = 0; i < nbytes; i++) {
      ur2[i] = (ur2[i]^galois_single_multiply(ur1[i], multby, 16));
    }
  }
  return;
  */

  if (multby == 0) {
    if (!add) {
      lp2 = (unsigned long *) ur2;
      ur2 += nbytes;
      lptop = (unsigned long *) ur2;
      while (lp2 < lptop) { *lp2 = 0; lp2++; }
    }
    return;
  }
    
  if (galois_log_tables[16] == NULL) {
    if (galois_create_log_tables(16) < 0) {
      fprintf(stderr, "galois_16_region_multiply -- couldn't make log tables\n");
      exit(1);
    }
  }
  log1 = galois_log_tables[16][multby];

  if (r2 == NULL || !add) {
    for (i = 0; i < nbytes; i++) {
      if (ur1[i] == 0) {
        ur2[i] = 0;
      } else {
        prod = galois_log_tables[16][ur1[i]] + log1;
        ur2[i] = galois_ilog_tables[16][prod];
      }
    }
  } else {
    sol = sizeof(long)/2;
    lp2 = &l;
    lp = (unsigned short *) lp2;
    for (i = 0; i < nbytes; i += sol) {
      cp = ur2+i;
      lp2 = (unsigned long *) cp;
      for (j = 0; j < sol; j++) {
        if (ur1[i+j] == 0) {
          lp[j] = 0;
        } else {
          log2 = galois_log_tables[16][ur1[i+j]];
          prod = log2 + log1;
          lp[j] = galois_ilog_tables[16][prod];
        }
      }
      *lp2 = (*lp2) ^ l;
    }
  }
  return; 
}

/* This will destroy mat, by the way */

void galois_invert_binary_matrix(int *mat, int *inv, int rows)
{
  int cols, i, j;
  int tmp;
 
  cols = rows;

  for (i = 0; i < rows; i++) inv[i] = (1 << i);

  /* First -- convert into upper triangular */

  for (i = 0; i < cols; i++) {

    /* Swap rows if we ave a zero i,i element.  If we can't swap, then the 
       matrix was not invertible */

    if ((mat[i] & (1 << i)) == 0) { 
      for (j = i+1; j < rows && (mat[j] & (1 << i)) == 0; j++) ;
      if (j == rows) {
        fprintf(stderr, "galois_invert_matrix: Matrix not invertible!!\n");
        exit(1);
      }
      tmp = mat[i]; mat[i] = mat[j]; mat[j] = tmp;
      tmp = inv[i]; inv[i] = inv[j]; inv[j] = tmp;
    }
 
    /* Now for each j>i, add A_ji*Ai to Aj */
    for (j = i+1; j != rows; j++) {
      if ((mat[j] & (1 << i)) != 0) {
        mat[j] ^= mat[i]; 
        inv[j] ^= inv[i];
      }
    }
  }

  /* Now the matrix is upper triangular.  Start at the top and multiply down */

  for (i = rows-1; i >= 0; i--) {
    for (j = 0; j < i; j++) {
      if (mat[j] & (1 << i)) {
/*        mat[j] ^= mat[i]; */
        inv[j] ^= inv[i];
      }
    }
  } 
}

int galois_inverse(int y, int w)
{

  if (y == 0) return -1;
  if (mult_type[w] == SHIFT || mult_type[w] == SPLITW8) return galois_shift_inverse(y, w);
  return galois_single_divide(1, y, w);
}

int galois_shift_inverse(int y, int w)
{
  int mat2[32];
  int inv2[32];
  int i;
 
  for (i = 0; i < w; i++) {
    mat2[i] = y;

    if (y & nw[w-1]) {
      y = y << 1;
      y = (y ^ prim_poly[w]) & nwm1[w];
    } else {
      y = y << 1;
    }
  }

  galois_invert_binary_matrix(mat2, inv2, w);

  return inv2[0]; 
}

int *galois_get_mult_table(int w)
{
  if (galois_mult_tables[w] == NULL) {
    if (galois_create_mult_tables(w)) {
      return NULL;
    }
  }
  return galois_mult_tables[w];
}

int *galois_get_div_table(int w) 
{
  if (galois_mult_tables[w] == NULL) {
    if (galois_create_mult_tables(w)) {
      return NULL;
    }
  }
  return galois_div_tables[w];
}

int *galois_get_log_table(int w)
{
  if (galois_log_tables[w] == NULL) {
    if (galois_create_log_tables(w)) {
      return NULL;
    }
  }
  return galois_log_tables[w];
}

int *galois_get_ilog_table(int w)
{
  if (galois_ilog_tables[w] == NULL) {
    if (galois_create_log_tables(w)) {
      return NULL;
    }
  }
  return galois_ilog_tables[w];
}

void galois_w32_region_multiply(char *region,      /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,        /* Number of bytes in region */
                                  char *r2,          /* If r2 != NULL, products go here */
                                  int add)
{
  unsigned int *ur1, *ur2;
  int i, j, a, b, accumulator, i8, j8, k;
  int acache[4];

  ur1 = (unsigned int *) region;
  ur2 = (r2 == NULL) ? ur1 : (unsigned int *) r2;
  nbytes /= sizeof(int);

  if (galois_split_w8[0]== NULL) {
    if (galois_create_split_w8_tables() < 0) {
      fprintf(stderr, "galois_32_region_multiply -- couldn't make split multiplication tables\n");
      exit(1);
    }
  }

  /* If we're overwriting r2, then we can't do better than just calling split_multiply.
     We'll inline it here to save on the procedure call overhead */

  i8 = 0;
  for (i = 0; i < 4; i++) {
    acache[i] = (((multby >> i8) & 255) << 8);
    i8 += 8;
  }
  if (!add) {
    for (k = 0; k < nbytes; k++) {
      accumulator = 0;
      for (i = 0; i < 4; i++) {
        a = acache[i];
        j8 = 0;
        for (j = 0; j < 4; j++) {
          b = ((ur1[k] >> j8) & 255);
          accumulator ^= galois_split_w8[i+j][a|b];
          j8 += 8;
        }
      }
      ur2[k] = accumulator;
    }
  } else {
    for (k = 0; k < nbytes; k++) {
      accumulator = 0;
      for (i = 0; i < 4; i++) {
        a = acache[i];
        j8 = 0;
        for (j = 0; j < 4; j++) {
          b = ((ur1[k] >> j8) & 255);
          accumulator ^= galois_split_w8[i+j][a|b];
          j8 += 8;
        }
      }
      ur2[k] = (ur2[k] ^ accumulator);
    }
  }
}

void galois_region_xor(           char *r1,         /* Region 1 */
                                  char *r2,         /* Region 2 */
                                  char *r3,         /* Sum region (r3 = r1 ^ r2) -- can be r1 or r2 */
                                  int nbytes)       /* Number of bytes in region */
{
  long *l1;
  long *l2;
  long *l3;
  long *ltop;
  char *ctop;
  
  ctop = r1 + nbytes;
  ltop = (long *) ctop;
  l1 = (long *) r1;
  l2 = (long *) r2;
  l3 = (long *) r3;
 
  while (l1 < ltop) {
    *l3 = ((*l1)  ^ (*l2));
    l1++;
    l2++;
    l3++;
  }
}

int galois_create_split_w8_tables()
{
  int p1, p2, i, j, p1elt, p2elt, index, ishift, jshift, *table;

  if (galois_split_w8[0] != NULL) return 0;

  if (galois_create_mult_tables(8) < 0) return -1;

  for (i = 0; i < 7; i++) {
    galois_split_w8[i] = (int *) malloc(sizeof(int) * (1 << 16));
    if (galois_split_w8[i] == NULL) {
      for (i--; i >= 0; i--) free(galois_split_w8[i]);
      return -1;
    }
  }

  for (i = 0; i < 4; i += 3) {
    ishift = i * 8;
    for (j = ((i == 0) ? 0 : 1) ; j < 4; j++) {
      jshift = j * 8;
      table = galois_split_w8[i+j];
      index = 0;
      for (p1 = 0; p1 < 256; p1++) {
        p1elt = (p1 << ishift);
        for (p2 = 0; p2 < 256; p2++) {
          p2elt = (p2 << jshift);
          table[index] = galois_shift_multiply(p1elt, p2elt, 32);
          index++;
        }
      }
    }
  }
  return 0;
}

int galois_split_w8_multiply(int x, int y)
{
  int i, j, a, b, accumulator, i8, j8;

  accumulator = 0;
  
  i8 = 0;
  for (i = 0; i < 4; i++) {
    a = (((x >> i8) & 255) << 8);
    j8 = 0;
    for (j = 0; j < 4; j++) {
      b = ((y >> j8) & 255);
      accumulator ^= galois_split_w8[i+j][a|b];
      j8 += 8;
    }
    i8 += 8;
  }
  return accumulator;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/10: galois.h
// RELATIVE PATH: crs-cuda/galois.h
////////////////////////////////////////////////////////////////////////////////

/* Galois.h
 * James S. Plank

Galois.tar - Fast Galois Field Arithmetic Library in C/C++
Copright (C) 2007 James S. Plank

This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

James S. Plank
Department of Computer Science
University of Tennessee
Knoxville, TN 37996
plank@cs.utk.edu

 */

/*
 * Part of jerasure.h: 
 * $Revision: 1.2 $
 * $Date: 2008/08/19 17:40:58 $
 */

#ifndef _GALOIS_H
#define _GALOIS_H

#include <stdio.h>
#include <stdlib.h>

int galois_single_multiply(int a, int b, int w);
int galois_single_divide(int a, int b, int w);
int galois_log(int value, int w);
int galois_ilog(int value, int w);

int galois_create_log_tables(int w);   /* Returns 0 on success, -1 on failure */
int galois_logtable_multiply(int x, int y, int w);
int galois_logtable_divide(int x, int y, int w);

int galois_create_mult_tables(int w);   /* Returns 0 on success, -1 on failure */
int galois_multtable_multiply(int x, int y, int w);
int galois_multtable_divide(int x, int y, int w);

int galois_shift_multiply(int x, int y, int w);
int galois_shift_divide(int x, int y, int w);

int galois_create_split_w8_tables();
int galois_split_w8_multiply(int x, int y);

int galois_inverse(int x, int w);
int galois_shift_inverse(int y, int w);

int *galois_get_mult_table(int w);
int *galois_get_div_table(int w);
int *galois_get_log_table(int w);
int *galois_get_ilog_table(int w);

void galois_region_xor(           char *r1,         /* Region 1 */
                                  char *r2,         /* Region 2 */
                                  char *r3,         /* Sum region (r3 = r1 ^ r2) -- can be r1 or r2 */
                                  int nbytes);      /* Number of bytes in region */

/* These multiply regions in w=8, w=16 and w=32.  They are much faster
   than calling galois_single_multiply.  The regions must be long word aligned. */

void galois_w08_region_multiply(char *region,       /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,       /* Number of bytes in region */
                                  char *r2,         /* If r2 != NULL, products go here.  
                                                       Otherwise region is overwritten */
                                  int add);         /* If (r2 != NULL && add) the produce is XOR'd with r2 */

void galois_w16_region_multiply(char *region,       /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,       /* Number of bytes in region */
                                  char *r2,         /* If r2 != NULL, products go here.  
                                                       Otherwise region is overwritten */
                                  int add);         /* If (r2 != NULL && add) the produce is XOR'd with r2 */

void galois_w32_region_multiply(char *region,       /* Region to multiply */
                                  int multby,       /* Number to multiply by */
                                  int nbytes,       /* Number of bytes in region */
                                  char *r2,         /* If r2 != NULL, products go here.  
                                                       Otherwise region is overwritten */
                                  int add);         /* If (r2 != NULL && add) the produce is XOR'd with r2 */

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/10: jerasure.cu
// RELATIVE PATH: crs-cuda/jerasure.cu
////////////////////////////////////////////////////////////////////////////////

/* jerasure.c
 * James S. Plank

Jerasure - A C/C++ Library for a Variety of Reed-Solomon and RAID-6 Erasure Coding Techniques
Copright (C) 2007 James S. Plank

This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

James S. Plank
Department of Electrical Engineering and Computer Science
University of Tennessee
Knoxville, TN 37996
plank@cs.utk.edu
*/

/*
 * $Revision: 1.2 $
 * $Date: 2008/08/19 17:40:58 $
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "galois.h"
#include "jerasure.h"

#define talloc(type, num) (type *) malloc(sizeof(type)*(num))

static double jerasure_total_xor_bytes = 0;
static double jerasure_total_gf_bytes = 0;
static double jerasure_total_memcpy_bytes = 0;

void jerasure_print_matrix(int *m, int rows, int cols, int w)
{
  int i, j;
  int fw;
  char s[30];
  unsigned int w2;

  if (w == 32) {
    fw = 10;
  } else {
    w2 = (1 << w);
    sprintf(s, "%u", w2-1);
    fw = strlen(s);
  }

  for (i = 0; i < rows; i++) {
    for (j = 0; j < cols; j++) {
      if (j != 0) printf(" ");
      printf("%*u", fw, m[i*cols+j]); 
    }
    printf("\n");
  }
}

void jerasure_print_bitmatrix(int *m, int rows, int cols, int w)
{
  int i, j;

  for (i = 0; i < rows; i++) {
    if (i != 0 && i%w == 0) printf("\n");
    for (j = 0; j < cols; j++) {
      if (j != 0 && j%w == 0) printf(" ");
      printf("%d", m[i*cols+j]); 
    }
    printf("\n");
  }
}

int jerasure_make_decoding_matrix(int k, int m, int w, int *matrix, int *erased, int *decoding_matrix, int *dm_ids)
{
  int i, j, *tmpmat;

  j = 0;
  for (i = 0; j < k; i++) {
    if (erased[i] == 0) {
      dm_ids[j] = i;
      j++;
    }
  }

  tmpmat = talloc(int, k*k);
  if (tmpmat == NULL) { return -1; }
  for (i = 0; i < k; i++) {
    if (dm_ids[i] < k) {
      for (j = 0; j < k; j++) tmpmat[i*k+j] = 0;
      tmpmat[i*k+dm_ids[i]] = 1;
    } else {
      for (j = 0; j < k; j++) {
        tmpmat[i*k+j] = matrix[(dm_ids[i]-k)*k+j];
      }
    }
  }

  i = jerasure_invert_matrix(tmpmat, decoding_matrix, k, w);
  free(tmpmat);
  return i;
}

/* Internal Routine */
int jerasure_make_decoding_bitmatrix(int k, int m, int w, int *matrix, int *erased, int *decoding_matrix, int *dm_ids)
{
  int i, j, *tmpmat;
  int index, mindex;

  j = 0;
  for (i = 0; j < k; i++) {
    if (erased[i] == 0) {
      dm_ids[j] = i;
      j++;
    }
  }

  tmpmat = talloc(int, k*k*w*w);
  if (tmpmat == NULL) { return -1; }
  for (i = 0; i < k; i++) {
    if (dm_ids[i] < k) {
      index = i*k*w*w;
      for (j = 0; j < k*w*w; j++) tmpmat[index+j] = 0;
      index = i*k*w*w+dm_ids[i]*w;
      for (j = 0; j < w; j++) {
        tmpmat[index] = 1;
        index += (k*w+1);
      }
    } else {
      index = i*k*w*w;
      mindex = (dm_ids[i]-k)*k*w*w;
      for (j = 0; j < k*w*w; j++) {
        tmpmat[index+j] = matrix[mindex+j];
      }
    }
  }

  i = jerasure_invert_bitmatrix(tmpmat, decoding_matrix, k*w);
  free(tmpmat);
  return i;
}

int jerasure_matrix_decode(int k, int m, int w, int *matrix, int row_k_ones, int *erasures,
                          char **data_ptrs, char **coding_ptrs, int size)
{
  int i, edd, lastdrive;
  int *tmpids;
  int *erased, *decoding_matrix, *dm_ids;

  if (w != 8 && w != 16 && w != 32) return -1;

  erased = jerasure_erasures_to_erased(k, m, erasures);
  if (erased == NULL) return -1;

  /* Find the number of data drives failed */

  lastdrive = k;

  edd = 0;
  for (i = 0; i < k; i++) {
    if (erased[i]) {
      edd++;
      lastdrive = i;
    }
  }
    
  /* You only need to create the decoding matrix in the following cases:

      1. edd > 0 and row_k_ones is false.
      2. edd > 0 and row_k_ones is true and coding device 0 has been erased.
      3. edd > 1

      We're going to use lastdrive to denote when to stop decoding data.
      At this point in the code, it is equal to the last erased data device.
      However, if we can't use the parity row to decode it (i.e. row_k_ones=0
         or erased[k] = 1, we're going to set it to k so that the decoding 
         pass will decode all data.
   */

  if (!row_k_ones || erased[k]) lastdrive = k;

  dm_ids = NULL;
  decoding_matrix = NULL;

  if (edd > 1 || (edd > 0 && (!row_k_ones || erased[k]))) {
    dm_ids = talloc(int, k);
    if (dm_ids == NULL) {
      free(erased);
      return -1;
    }

    decoding_matrix = talloc(int, k*k);
    if (decoding_matrix == NULL) {
      free(erased);
      free(dm_ids);
      return -1;
    }

    if (jerasure_make_decoding_matrix(k, m, w, matrix, erased, decoding_matrix, dm_ids) < 0) {
      free(erased);
      free(dm_ids);
      free(decoding_matrix);
      return -1;
    }
  }

  /* Decode the data drives.  
     If row_k_ones is true and coding device 0 is intact, then only decode edd-1 drives.
     This is done by stopping at lastdrive.
     We test whether edd > 0 so that we can exit the loop early if we're done.
   */

  for (i = 0; edd > 0 && i < lastdrive; i++) {
    if (erased[i]) {
      jerasure_matrix_dotprod(k, w, decoding_matrix+(i*k), dm_ids, i, data_ptrs, coding_ptrs, size);
      edd--;
    }
  }

  /* Then if necessary, decode drive lastdrive */

  if (edd > 0) {
    tmpids = talloc(int, k);
    for (i = 0; i < k; i++) {
      tmpids[i] = (i < lastdrive) ? i : i+1;
    }
    jerasure_matrix_dotprod(k, w, matrix, tmpids, lastdrive, data_ptrs, coding_ptrs, size);
    free(tmpids);
  }
  
  /* Finally, re-encode any erased coding devices */

  for (i = 0; i < m; i++) {
    if (erased[k+i]) {
      jerasure_matrix_dotprod(k, w, matrix+(i*k), NULL, i+k, data_ptrs, coding_ptrs, size);
    }
  }

  free(erased);
  if (dm_ids != NULL) free(dm_ids);
  if (decoding_matrix != NULL) free(decoding_matrix);

  return 0;
}


int *jerasure_matrix_to_bitmatrix(int k, int m, int w, int *matrix) 
{
  int *bitmatrix;
  int rowelts, rowindex, colindex, elt, i, j, l, x;

  bitmatrix = talloc(int, k*m*w*w);
  if (matrix == NULL) { return NULL; }

  rowelts = k * w;
  rowindex = 0;

  for (i = 0; i < m; i++) {
    colindex = rowindex;
    for (j = 0; j < k; j++) {
      elt = matrix[i*k+j];
      for (x = 0; x < w; x++) {
        for (l = 0; l < w; l++) {
          bitmatrix[colindex+x+l*rowelts] = ((elt & (1 << l)) ? 1 : 0);
        }
        elt = galois_single_multiply(elt, 2, w);
      }
      colindex += w;
    }
    rowindex += rowelts * w;
  }
  return bitmatrix;
}

void jerasure_matrix_encode(int k, int m, int w, int *matrix,
                          char **data_ptrs, char **coding_ptrs, int size)
{
  int i;
  
  if (w != 8 && w != 16 && w != 32) {
    fprintf(stderr, "ERROR: jerasure_matrix_encode() and w is not 8, 16 or 32\n");
    exit(1);
  }

  for (i = 0; i < m; i++) {
    jerasure_matrix_dotprod(k, w, matrix+(i*k), NULL, k+i, data_ptrs, coding_ptrs, size);
  }
}

void jerasure_bitmatrix_dotprod(int k, int w, int *bitmatrix_row,
                             int *src_ids, int dest_id,
                             char **data_ptrs, char **coding_ptrs, int size, int packetsize)
{
  int j, sindex, pstarted, index, x, y;
  char *dptr, *pptr, *bdptr, *bpptr;

  if (size%(w*packetsize) != 0) {
    fprintf(stderr, "jerasure_bitmatrix_dotprod - size %% (w*packetsize)) must be zero\n");
    exit(1);
  }

  bpptr = (dest_id < k) ? data_ptrs[dest_id] : coding_ptrs[dest_id-k];

  for (sindex = 0; sindex < size; sindex += (packetsize*w)) {
    index = 0;
    for (j = 0; j < w; j++) {
      pstarted = 0;
      pptr = bpptr + sindex + j*packetsize;
      for (x = 0; x < k; x++) {
        if (src_ids == NULL) {
          bdptr = data_ptrs[x];
        } else if (src_ids[x] < k) {
          bdptr = data_ptrs[src_ids[x]];
        } else {
          bdptr = coding_ptrs[src_ids[x]-k];
        }
        for (y = 0; y < w; y++) {
          if (bitmatrix_row[index]) {
            dptr = bdptr + sindex + y*packetsize;
            if (!pstarted) {
              memcpy(pptr, dptr, packetsize);
              jerasure_total_memcpy_bytes += packetsize;
              pstarted = 1;
            } else {
              galois_region_xor(pptr, dptr, pptr, packetsize);
              jerasure_total_xor_bytes += packetsize;
            }
          }
          index++;
        }
      }
    }
  }
}

void jerasure_do_parity(int k, char **data_ptrs, char *parity_ptr, int size) 
{
  int i;

  memcpy(parity_ptr, data_ptrs[0], size);
  jerasure_total_memcpy_bytes += size;
  
  for (i = 1; i < k; i++) {
    galois_region_xor(data_ptrs[i], parity_ptr, parity_ptr, size);
    jerasure_total_xor_bytes += size;
  }
}

int jerasure_invert_matrix(int *mat, int *inv, int rows, int w)
{
  int cols, i, j, k, x, rs2;
  int row_start, tmp, inverse;
 
  cols = rows;

  k = 0;
  for (i = 0; i < rows; i++) {
    for (j = 0; j < cols; j++) {
      inv[k] = (i == j) ? 1 : 0;
      k++;
    }
  }

  /* First -- convert into upper triangular  */
  for (i = 0; i < cols; i++) {
    row_start = cols*i;

    /* Swap rows if we ave a zero i,i element.  If we can't swap, then the 
       matrix was not invertible  */

    if (mat[row_start+i] == 0) { 
      for (j = i+1; j < rows && mat[cols*j+i] == 0; j++) ;
      if (j == rows) return -1;
      rs2 = j*cols;
      for (k = 0; k < cols; k++) {
        tmp = mat[row_start+k];
        mat[row_start+k] = mat[rs2+k];
        mat[rs2+k] = tmp;
        tmp = inv[row_start+k];
        inv[row_start+k] = inv[rs2+k];
        inv[rs2+k] = tmp;
      }
    }
 
    /* Multiply the row by 1/element i,i  */
    tmp = mat[row_start+i];
    if (tmp != 1) {
      inverse = galois_single_divide(1, tmp, w);
      for (j = 0; j < cols; j++) { 
        mat[row_start+j] = galois_single_multiply(mat[row_start+j], inverse, w);
        inv[row_start+j] = galois_single_multiply(inv[row_start+j], inverse, w);
      }
    }

    /* Now for each j>i, add A_ji*Ai to Aj  */
    k = row_start+i;
    for (j = i+1; j != cols; j++) {
      k += cols;
      if (mat[k] != 0) {
        if (mat[k] == 1) {
          rs2 = cols*j;
          for (x = 0; x < cols; x++) {
            mat[rs2+x] ^= mat[row_start+x];
            inv[rs2+x] ^= inv[row_start+x];
          }
        } else {
          tmp = mat[k];
          rs2 = cols*j;
          for (x = 0; x < cols; x++) {
            mat[rs2+x] ^= galois_single_multiply(tmp, mat[row_start+x], w);
            inv[rs2+x] ^= galois_single_multiply(tmp, inv[row_start+x], w);
          }
        }
      }
    }
  }

  /* Now the matrix is upper triangular.  Start at the top and multiply down  */

  for (i = rows-1; i >= 0; i--) {
    row_start = i*cols;
    for (j = 0; j < i; j++) {
      rs2 = j*cols;
      if (mat[rs2+i] != 0) {
        tmp = mat[rs2+i];
        mat[rs2+i] = 0; 
        for (k = 0; k < cols; k++) {
          inv[rs2+k] ^= galois_single_multiply(tmp, inv[row_start+k], w);
        }
      }
    }
  }
  return 0;
}

int jerasure_invertible_matrix(int *mat, int rows, int w)
{
  int cols, i, j, k, x, rs2;
  int row_start, tmp, inverse;
 
  cols = rows;

  /* First -- convert into upper triangular  */
  for (i = 0; i < cols; i++) {
    row_start = cols*i;

    /* Swap rows if we ave a zero i,i element.  If we can't swap, then the 
       matrix was not invertible  */

    if (mat[row_start+i] == 0) { 
      for (j = i+1; j < rows && mat[cols*j+i] == 0; j++) ;
      if (j == rows) return 0;
      rs2 = j*cols;
      for (k = 0; k < cols; k++) {
        tmp = mat[row_start+k];
        mat[row_start+k] = mat[rs2+k];
        mat[rs2+k] = tmp;
      }
    }
 
    /* Multiply the row by 1/element i,i  */
    tmp = mat[row_start+i];
    if (tmp != 1) {
      inverse = galois_single_divide(1, tmp, w);
      for (j = 0; j < cols; j++) { 
        mat[row_start+j] = galois_single_multiply(mat[row_start+j], inverse, w);
      }
    }

    /* Now for each j>i, add A_ji*Ai to Aj  */
    k = row_start+i;
    for (j = i+1; j != cols; j++) {
      k += cols;
      if (mat[k] != 0) {
        if (mat[k] == 1) {
          rs2 = cols*j;
          for (x = 0; x < cols; x++) {
            mat[rs2+x] ^= mat[row_start+x];
          }
        } else {
          tmp = mat[k];
          rs2 = cols*j;
          for (x = 0; x < cols; x++) {
            mat[rs2+x] ^= galois_single_multiply(tmp, mat[row_start+x], w);
          }
        }
      }
    }
  }
  return 1;
}

/* Converts a list-style version of the erasures into an array of k+m elements
   where the element = 1 if the index has been erased, and zero otherwise */

int *jerasure_erasures_to_erased(int k, int m, int *erasures)
{
  int td;
  int t_non_erased;
  int *erased;
  int i;

  td = k+m;
  erased = talloc(int, td);
  if (erased == NULL) return NULL;
  t_non_erased = td;

  for (i = 0; i < td; i++) erased[i] = 0;

  for (i = 0; erasures[i] != -1; i++) {
    if (erased[erasures[i]] == 0) {
      erased[erasures[i]] = 1;
      t_non_erased--;
      if (t_non_erased < k) {
        free(erased);
        return NULL;
      }
    }
  }
  return erased;
}
  
void jerasure_free_schedule(int **schedule)
{
  int i;

  for (i = 0; schedule[i][0] >= 0; i++) free(schedule[i]);
  free(schedule[i]);
  free(schedule);
}

void jerasure_free_schedule_cache(int k, int m, int ***cache)
{
  int e1, e2;

  if (m != 2) {
    fprintf(stderr, "jerasure_free_schedule_cache(): m must equal 2\n");
    exit(1);
  }

  for (e1 = 0; e1 < k+m; e1++) {
    for (e2 = 0; e2 < e1; e2++) {
      jerasure_free_schedule(cache[e1*(k+m)+e2]);
    }
    jerasure_free_schedule(cache[e1*(k+m)+e1]);
  }
  free(cache);
}

void jerasure_matrix_dotprod(int k, int w, int *matrix_row,
                          int *src_ids, int dest_id,
                          char **data_ptrs, char **coding_ptrs, int size)
{
  int init;
  char *dptr, *sptr;
  int i;

  if (w != 1 && w != 8 && w != 16 && w != 32) {
    fprintf(stderr, "ERROR: jerasure_matrix_dotprod() called and w is not 1, 8, 16 or 32\n");
    exit(1);
  }

  init = 0;

  dptr = (dest_id < k) ? data_ptrs[dest_id] : coding_ptrs[dest_id-k];

  /* First copy or xor any data that does not need to be multiplied by a factor */

  for (i = 0; i < k; i++) {
    if (matrix_row[i] == 1) {
      if (src_ids == NULL) {
        sptr = data_ptrs[i];
      } else if (src_ids[i] < k) {
        sptr = data_ptrs[src_ids[i]];
      } else {
        sptr = coding_ptrs[src_ids[i]-k];
      }
      if (init == 0) {
        memcpy(dptr, sptr, size);
        jerasure_total_memcpy_bytes += size;
        init = 1;
      } else {
        galois_region_xor(sptr, dptr, dptr, size);
        jerasure_total_xor_bytes += size;
      }
    }
  }

  /* Now do the data that needs to be multiplied by a factor */

  for (i = 0; i < k; i++) {
    if (matrix_row[i] != 0 && matrix_row[i] != 1) {
      if (src_ids == NULL) {
        sptr = data_ptrs[i];
      } else if (src_ids[i] < k) {
        sptr = data_ptrs[src_ids[i]];
      } else {
        sptr = coding_ptrs[src_ids[i]-k];
      }
      switch (w) {
        case 8:  galois_w08_region_multiply(sptr, matrix_row[i], size, dptr, init); break;
        case 16: galois_w16_region_multiply(sptr, matrix_row[i], size, dptr, init); break;
        case 32: galois_w32_region_multiply(sptr, matrix_row[i], size, dptr, init); break;
      }
      jerasure_total_gf_bytes += size;
      init = 1;
    }
  }
}


int jerasure_bitmatrix_decode(int k, int m, int w, int *bitmatrix, int row_k_ones, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize)
{
  int i;
  int *erased;
  int *decoding_matrix;
  int *dm_ids;
  int edd, *tmpids, lastdrive;
  
  erased = jerasure_erasures_to_erased(k, m, erasures);
  if (erased == NULL) return -1;

  /* See jerasure_matrix_decode for the logic of this routine.  This one works just like
     it, but calls the bitmatrix ops instead */

  lastdrive = k;
    
  edd = 0;
  for (i = 0; i < k; i++) {
    if (erased[i]) {
      edd++;
      lastdrive = i;
    } 
  }

  if (row_k_ones != 1 || erased[k]) lastdrive = k;
  
  dm_ids = NULL;
  decoding_matrix = NULL;
  
  if (edd > 1 || (edd > 0 && (row_k_ones != 1 || erased[k]))) {

    dm_ids = talloc(int, k);
    if (dm_ids == NULL) {
      free(erased);
      return -1;
    }
  
    decoding_matrix = talloc(int, k*k*w*w);
    if (decoding_matrix == NULL) {
      free(erased);
      free(dm_ids);
      return -1;
    }
  
    if (jerasure_make_decoding_bitmatrix(k, m, w, bitmatrix, erased, decoding_matrix, dm_ids) < 0) {
      free(erased);
      free(dm_ids);
      free(decoding_matrix);
      return -1;
    }
  }

  for (i = 0; edd > 0 && i < lastdrive; i++) {
    if (erased[i]) {
      jerasure_bitmatrix_dotprod(k, w, decoding_matrix+i*k*w*w, dm_ids, i, data_ptrs, coding_ptrs, size, packetsize);
      edd--;
    }
  }

  if (edd > 0) {
    tmpids = talloc(int, k);
    for (i = 0; i < k; i++) {
      tmpids[i] = (i < lastdrive) ? i : i+1;
    }
    jerasure_bitmatrix_dotprod(k, w, bitmatrix, tmpids, lastdrive, data_ptrs, coding_ptrs, size, packetsize);
    free(tmpids);
  }

  for (i = 0; i < m; i++) {
    if (erased[k+i]) {
      jerasure_bitmatrix_dotprod(k, w, bitmatrix+i*k*w*w, NULL, k+i, data_ptrs, coding_ptrs, size, packetsize);
    }
  }

  free(erased);
  if (dm_ids != NULL) free(dm_ids);
  if (decoding_matrix != NULL) free(decoding_matrix);

  return 0;
}

static char **set_up_ptrs_for_scheduled_decoding(int k, int m, int *erasures, char **data_ptrs, char **coding_ptrs)
{
  int *erased;
  char **ptrs;
  int i, j, x;

  erased = jerasure_erasures_to_erased(k, m, erasures);
  if (erased == NULL) return NULL;

  /* Set up ptrs.  It will be as follows:

       - If data drive i has not failed, then ptrs[i] = data_ptrs[i].
       - If data drive i has failed, then ptrs[i] = coding_ptrs[j], where j is the 
            lowest unused non-failed coding drive.
       - Elements k to k+ddf-1 are data_ptrs[] of the failed data drives.
       - Elements k+ddf to k+ddf+cdf-1 are coding_ptrs[] of the failed data drives.

       The array row_ids contains the ids of ptrs.
       The array ind_to_row_ids contains the row_id of drive i.
  
       However, we're going to set row_ids and ind_to_row in a different procedure.
   */
         
  ptrs = talloc(char *, k+m);

  j = k;
  x = k;
  for (i = 0; i < k; i++) {
    if (erased[i] == 0) {
      ptrs[i] = data_ptrs[i];
    } else {
      while (erased[j]) j++;
      ptrs[i] = coding_ptrs[j-k];
      j++;
      ptrs[x] = data_ptrs[i];
      x++;
    }
  }
  for (i = k; i < k+m; i++) {
    if (erased[i]) {
      ptrs[x] = coding_ptrs[i-k];
      x++;
    }
  }
  free(erased);
  return ptrs;
}

static int set_up_ids_for_scheduled_decoding(int k, int m, int *erasures, int *row_ids, int *ind_to_row)
{
  int *erased;
  int i, j, x;

  erased = jerasure_erasures_to_erased(k, m, erasures);
  if (erased == NULL) return -1;

  /* See set_up_ptrs_for_scheduled_decoding for how these are set */

  j = k;
  x = k;
  for (i = 0; i < k; i++) {
    if (erased[i] == 0) {
      row_ids[i] = i;
      ind_to_row[i] = i;
    } else {
      while (erased[j]) j++;
      row_ids[i] = j;
      ind_to_row[j] = i;
      j++;
      row_ids[x] = i;
      ind_to_row[i] = x;
      x++;
    }
  }
  for (i = k; i < k+m; i++) {
    if (erased[i]) {
      row_ids[x] = i;
      ind_to_row[i] = x;
      x++;
    }
  }
  free(erased);
  return 0;
}

static int **jerasure_generate_decoding_schedule(int k, int m, int w, int *bitmatrix, int *erasures, int smart)
{
  int i, j, x, drive, y, index, z;
  int *decoding_matrix, *inverse, *real_decoding_matrix;
  int *ptr;
  int *row_ids;
  int *ind_to_row;
  int ddf, cdf;
  int **schedule;
  int *b1, *b2;
 
 /* First, figure out the number of data drives that have failed, and the
    number of coding drives that have failed: ddf and cdf */

  ddf = 0;
  cdf = 0;
  for (i = 0; erasures[i] != -1; i++) {
    if (erasures[i] < k) ddf++; else cdf++;
  }
  
  row_ids = talloc(int, k+m);
  ind_to_row = talloc(int, k+m);

  if (set_up_ids_for_scheduled_decoding(k, m, erasures, row_ids, ind_to_row) < 0) return NULL;

  /* Now, we're going to create one decoding matrix which is going to 
     decode everything with one call.  The hope is that the scheduler
     will do a good job.    This matrix has w*e rows, where e is the
     number of erasures (ddf+cdf) */

  real_decoding_matrix = talloc(int, k*w*(cdf+ddf)*w);

  /* First, if any data drives have failed, then initialize the first
     ddf*w rows of the decoding matrix from the standard decoding
     matrix inversion */

  if (ddf > 0) {
    
    decoding_matrix = talloc(int, k*k*w*w);
    ptr = decoding_matrix;
    for (i = 0; i < k; i++) {
      if (row_ids[i] == i) {
        memset(ptr, 0, k*w*w*sizeof(int));
        for (x = 0; x < w; x++) {
          ptr[x+i*w+x*k*w] = 1;
        } 
      } else {
        memcpy(ptr, bitmatrix+k*w*w*(row_ids[i]-k), k*w*w*sizeof(int));
      }
      ptr += (k*w*w);
    }
    inverse = talloc(int, k*k*w*w);
    jerasure_invert_bitmatrix(decoding_matrix, inverse, k*w);

/*    printf("\nMatrix to invert\n");
    jerasure_print_bitmatrix(decoding_matrix, k*w, k*w, w);
    printf("\n");
    printf("\nInverse\n");
    jerasure_print_bitmatrix(inverse, k*w, k*w, w);
    printf("\n"); */

    free(decoding_matrix);
    ptr = real_decoding_matrix;
    for (i = 0; i < ddf; i++) {
      memcpy(ptr, inverse+k*w*w*row_ids[k+i], sizeof(int)*k*w*w);
      ptr += (k*w*w);
    }
    free(inverse);
  } 

  /* Next, here comes the hard part.  For each coding node that needs
     to be decoded, you start by putting its rows of the distribution
     matrix into the decoding matrix.  If there were no failed data
     nodes, then you're done.  However, if there have been failed
     data nodes, then you need to modify the columns that correspond
     to the data nodes.  You do that by first zeroing them.  Then
     whereever there is a one in the distribution matrix, you XOR
     in the corresponding row from the failed data node's entry in
     the decoding matrix.  The whole process kind of makes my head
     spin, but it works.
   */

  for (x = 0; x < cdf; x++) {
    drive = row_ids[x+ddf+k]-k;
    ptr = real_decoding_matrix + k*w*w*(ddf+x);
    memcpy(ptr, bitmatrix+drive*k*w*w, sizeof(int)*k*w*w);

    for (i = 0; i < k; i++) {
      if (row_ids[i] != i) {
        for (j = 0; j < w; j++) {
          memset(ptr+j*k*w+i*w, 0, sizeof(int)*w);
        }
      }  
    }

    /* There's the yucky part */

    index = drive*k*w*w;
    for (i = 0; i < k; i++) {
      if (row_ids[i] != i) {
        b1 = real_decoding_matrix+(ind_to_row[i]-k)*k*w*w;
        for (j = 0; j < w; j++) {
          b2 = ptr + j*k*w;
          for (y = 0; y < w; y++) {
            if (bitmatrix[index+j*k*w+i*w+y]) {
              for (z = 0; z < k*w; z++) {
                b2[z] = b2[z] ^ b1[z+y*k*w];
              }
            }
          }
        }
      }  
    }
  }

/*
  printf("\n\nReal Decoding Matrix\n\n");
  jerasure_print_bitmatrix(real_decoding_matrix, (ddf+cdf)*w, k*w, w);
  printf("\n"); */
  if (smart) {
    schedule = jerasure_smart_bitmatrix_to_schedule(k, ddf+cdf, w, real_decoding_matrix);
  } else {
    schedule = jerasure_dumb_bitmatrix_to_schedule(k, ddf+cdf, w, real_decoding_matrix);
  }
  free(row_ids);
  free(ind_to_row);
  free(real_decoding_matrix);
  return schedule;
}

int jerasure_schedule_decode_lazy(int k, int m, int w, int *bitmatrix, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize, 
                            int smart)
{
  int i, tdone;
  char **ptrs;
  int **schedule;
 
  ptrs = set_up_ptrs_for_scheduled_decoding(k, m, erasures, data_ptrs, coding_ptrs);
  if (ptrs == NULL) return -1;

  schedule = jerasure_generate_decoding_schedule(k, m, w, bitmatrix, erasures, smart);
  if (schedule == NULL) {
    free(ptrs);
    return -1;
  }

  for (tdone = 0; tdone < size; tdone += packetsize*w) {
  jerasure_do_scheduled_operations(ptrs, schedule, packetsize);
    for (i = 0; i < k+m; i++) ptrs[i] += (packetsize*w);
  }

  jerasure_free_schedule(schedule);
  free(ptrs);

  return 0;
}

int jerasure_schedule_decode_cache(int k, int m, int w, int ***scache, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize)
{
  int i, tdone;
  char **ptrs;
  int **schedule;
  int index;
 
  if (erasures[1] == -1) {
    index = erasures[0]*(k+m) + erasures[0];
  } else if (erasures[2] == -1) {
    index = erasures[0]*(k+m) + erasures[1];
  } else {
    return -1;
  }

  schedule = scache[index];

  ptrs = set_up_ptrs_for_scheduled_decoding(k, m, erasures, data_ptrs, coding_ptrs);
  if (ptrs == NULL) return -1;


  for (tdone = 0; tdone < size; tdone += packetsize*w) {
  jerasure_do_scheduled_operations(ptrs, schedule, packetsize);
    for (i = 0; i < k+m; i++) ptrs[i] += (packetsize*w);
  }

  free(ptrs);

  return 0;
}

/* This only works when m = 2 */

int ***jerasure_generate_schedule_cache(int k, int m, int w, int *bitmatrix, int smart)
{
  int ***scache;
  int erasures[3];
  int e1, e2;
 
  /* Ok -- this is yucky, but it's how I'm doing it.  You will make an index out
     of erasures, which will be  e1*(k+m)+(e2).  If there is no e2, then e2 = e1.
     Isn't that clever and confusing.  Sorry.

     We're not going to worry about ordering -- in other words, the schedule for
     e1,e2 will be the same as e2,e1.  They will have the same pointer -- the 
     schedule will not be duplicated. */

  if (m != 2) return NULL;

  scache = talloc(int **, (k+m)*(k+m+1));
  if (scache == NULL) return NULL;
  
  for (e1 = 0; e1 < k+m; e1++) {
    erasures[0] = e1;
    for (e2 = 0; e2 < e1; e2++) {
      erasures[1] = e2;
      erasures[2] = -1;
      scache[e1*(k+m)+e2] = jerasure_generate_decoding_schedule(k, m, w, bitmatrix, erasures, smart);
      scache[e2*(k+m)+e1] = scache[e1*(k+m)+e2];
    }
    erasures[1] = -1;
    scache[e1*(k+m)+e1] = jerasure_generate_decoding_schedule(k, m, w, bitmatrix, erasures, smart);
  }
  return scache;

}

int jerasure_invert_bitmatrix(int *mat, int *inv, int rows)
{
  int cols, i, j, k;
  int tmp;
 
  cols = rows;

  k = 0;
  for (i = 0; i < rows; i++) {
    for (j = 0; j < cols; j++) {
      inv[k] = (i == j) ? 1 : 0;
      k++;
    }
  }

  /* First -- convert into upper triangular */

  for (i = 0; i < cols; i++) {

    /* Swap rows if we have a zero i,i element.  If we can't swap, then the 
       matrix was not invertible */

    if ((mat[i*cols+i]) == 0) { 
      for (j = i+1; j < rows && (mat[j*cols+i]) == 0; j++) ;
      if (j == rows) return -1;
      for (k = 0; k < cols; k++) {
        tmp = mat[i*cols+k]; mat[i*cols+k] = mat[j*cols+k]; mat[j*cols+k] = tmp;
        tmp = inv[i*cols+k]; inv[i*cols+k] = inv[j*cols+k]; inv[j*cols+k] = tmp;
      }
    }
 
    /* Now for each j>i, add A_ji*Ai to Aj */
    for (j = i+1; j != rows; j++) {
      if (mat[j*cols+i] != 0) {
        for (k = 0; k < cols; k++) {
          mat[j*cols+k] ^= mat[i*cols+k]; 
          inv[j*cols+k] ^= inv[i*cols+k];
        }
      }
    }
  }

  /* Now the matrix is upper triangular.  Start at the top and multiply down */

  for (i = rows-1; i >= 0; i--) {
    for (j = 0; j < i; j++) {
      if (mat[j*cols+i]) {
        for (k = 0; k < cols; k++) {
          mat[j*cols+k] ^= mat[i*cols+k]; 
          inv[j*cols+k] ^= inv[i*cols+k];
        }
      }
    }
  } 
  return 0;
}

int jerasure_invertible_bitmatrix(int *mat, int rows)
{
  int cols, i, j, k;
  int tmp;
 
  cols = rows;

  /* First -- convert into upper triangular */

  for (i = 0; i < cols; i++) {

    /* Swap rows if we have a zero i,i element.  If we can't swap, then the 
       matrix was not invertible */

    if ((mat[i*cols+i]) == 0) { 
      for (j = i+1; j < rows && (mat[j*cols+i]) == 0; j++) ;
      if (j == rows) return 0;
      for (k = 0; k < cols; k++) {
        tmp = mat[i*cols+k]; mat[i*cols+k] = mat[j*cols+k]; mat[j*cols+k] = tmp;
      }
    }
 
    /* Now for each j>i, add A_ji*Ai to Aj */
    for (j = i+1; j != rows; j++) {
      if (mat[j*cols+i] != 0) {
        for (k = 0; k < cols; k++) {
          mat[j*cols+k] ^= mat[i*cols+k]; 
        }
      }
    }
  }
  return 1;
}

  
int *jerasure_matrix_multiply(int *m1, int *m2, int r1, int c1, int r2, int c2, int w)
{
  int *product, i, j, k;

  product = (int *) malloc(sizeof(int)*r1*c2);
  for (i = 0; i < r1*c2; i++) product[i] = 0;

  for (i = 0; i < r1; i++) {
    for (j = 0; j < c2; j++) {
      for (k = 0; k < r2; k++) {
        product[i*c2+j] ^= galois_single_multiply(m1[i*c1+k], m2[k*c2+j], w);
      }
    }
  }
  return product;
}

void jerasure_get_stats(double *fill_in)
{
  fill_in[0] = jerasure_total_xor_bytes;
  fill_in[1] = jerasure_total_gf_bytes;
  fill_in[2] = jerasure_total_memcpy_bytes;
  jerasure_total_xor_bytes = 0;
  jerasure_total_gf_bytes = 0;
  jerasure_total_memcpy_bytes = 0;
}

void jerasure_do_scheduled_operations(char **ptrs, int **operations, int packetsize)
{
  char *sptr;
  char *dptr;
  int op;

  for (op = 0; operations[op][0] >= 0; op++) {
    sptr = ptrs[operations[op][0]] + operations[op][1]*packetsize;
    dptr = ptrs[operations[op][2]] + operations[op][3]*packetsize;
    if (operations[op][4]) {
/*      printf("%d,%d %d,%d\n", operations[op][0], 
      operations[op][1], 
      operations[op][2], 
      operations[op][3]); 
      printf("xor(0x%x, 0x%x -> 0x%x, %d)\n", sptr, dptr, dptr, packetsize); */
      galois_region_xor(sptr, dptr, dptr, packetsize);
      jerasure_total_xor_bytes += packetsize;
    } else {
/*      printf("memcpy(0x%x <- 0x%x)\n", dptr, sptr); */
      memcpy(dptr, sptr, packetsize);
      jerasure_total_memcpy_bytes += packetsize;
    }
  }  
}

void jerasure_do_scheduled_operations2(char **ptrs, int **operations, int packetsize, int size, int w)
{
  char *sptr;
  char *dptr;
  int op;
  int i = 0;
  int tdone = 0;

  for (tdone = 0; tdone < size; tdone += packetsize*w) {
	  for (op = 0; operations[op][0] >= 0; op++) {
		sptr = ptrs[operations[op][0]] + i*w*packetsize + operations[op][1]*packetsize;
		dptr = ptrs[operations[op][2]] + i*w*packetsize + operations[op][3]*packetsize;
		if (operations[op][4]) {
	/*      printf("%d,%d %d,%d\n", operations[op][0], 
		  operations[op][1], 
		  operations[op][2], 
		  operations[op][3]); 
		  printf("xor(0x%x, 0x%x -> 0x%x, %d)\n", sptr, dptr, dptr, packetsize); */
		  galois_region_xor(sptr, dptr, dptr, packetsize);
		  jerasure_total_xor_bytes += packetsize;
		} else {
	/*      printf("memcpy(0x%x <- 0x%x)\n", dptr, sptr); */
		  memcpy(dptr, sptr, packetsize);
		  jerasure_total_memcpy_bytes += packetsize;
		}
	  }
	  i++;
  }
}

void jerasure_schedule_encode(int k, int m, int w, int **schedule,
                                   char **data_ptrs, char **coding_ptrs, int size, int packetsize)
{
  char **ptr_copy;
  int i;

  ptr_copy = talloc(char *, (k+m));
  for (i = 0; i < k; i++) ptr_copy[i] = data_ptrs[i];
  for (i = 0; i < m; i++) ptr_copy[i+k] = coding_ptrs[i];

  jerasure_do_scheduled_operations2(ptr_copy, schedule, packetsize, size, w);
  free(ptr_copy);
}
    
int **jerasure_dumb_bitmatrix_to_schedule(int k, int m, int w, int *bitmatrix)
{
  int **operations;
  int op;
  int index, optodo, i, j;

  operations = talloc(int *, k*m*w*w+1);
  op = 0;
  
  index = 0;
  for (i = 0; i < m*w; i++) {
    optodo = 0;
    for (j = 0; j < k*w; j++) {
      if (bitmatrix[index]) {
        operations[op] = talloc(int, 5);
        operations[op][4] = optodo;
        operations[op][0] = j/w;
        operations[op][1] = j%w;
        operations[op][2] = k+i/w;
        operations[op][3] = i%w;
        optodo = 1;
        op++;
        
      }
      index++;
    }
  }
  operations[op] = talloc(int, 5);
  operations[op][0] = -1;
  return operations;
}

int **jerasure_smart_bitmatrix_to_schedule(int k, int m, int w, int *bitmatrix)
{
  int **operations;
  int op;
  int i, j;
  int *diff, *from, *b1, *flink, *blink;
  int *ptr, no, row;
  int optodo;
  int bestrow, bestdiff, top;

/*   printf("Scheduling:\n\n");
  jerasure_print_bitmatrix(bitmatrix, m*w, k*w, w); */

  operations = talloc(int *, k*m*w*w+1);
  op = 0;
  
  diff = talloc(int, m*w);
  from = talloc(int, m*w);
  flink = talloc(int, m*w);
  blink = talloc(int, m*w);

  ptr = bitmatrix;

  bestdiff = k*w+1;
  top = 0;
  for (i = 0; i < m*w; i++) {
    no = 0;
    for (j = 0; j < k*w; j++) {
      no += *ptr;
      ptr++;
    }
    diff[i] = no;
    from[i] = -1;
    flink[i] = i+1;
    blink[i] = i-1;
    if (no < bestdiff) {
      bestdiff = no;
      bestrow = i;
    }
  }

  flink[m*w-1] = -1;
  
  while (top != -1) {
    row = bestrow;
    /* printf("Doing row %d - %d from %d\n", row, diff[row], from[row]);  */

    if (blink[row] == -1) {
      top = flink[row];
      if (top != -1) blink[top] = -1;
    } else {
      flink[blink[row]] = flink[row];
      if (flink[row] != -1) {
        blink[flink[row]] = blink[row];
      }
    }

    ptr = bitmatrix + row*k*w;
    if (from[row] == -1) {
      optodo = 0;
      for (j = 0; j < k*w; j++) {
        if (ptr[j]) {
          operations[op] = talloc(int, 5);
          operations[op][4] = optodo;
          operations[op][0] = j/w;
          operations[op][1] = j%w;
          operations[op][2] = k+row/w;
          operations[op][3] = row%w;
          optodo = 1;
          op++;
        }
      }
    } else {
      operations[op] = talloc(int, 5);
      operations[op][4] = 0;
      operations[op][0] = k+from[row]/w;
      operations[op][1] = from[row]%w;
      operations[op][2] = k+row/w;
      operations[op][3] = row%w;
      op++;
      b1 = bitmatrix + from[row]*k*w;
      for (j = 0; j < k*w; j++) {
        if (ptr[j] ^ b1[j]) {
          operations[op] = talloc(int, 5);
          operations[op][4] = 1;
          operations[op][0] = j/w;
          operations[op][1] = j%w;
          operations[op][2] = k+row/w;
          operations[op][3] = row%w;
          optodo = 1;
          op++;
        }
      }
    }
    bestdiff = k*w+1;
    for (i = top; i != -1; i = flink[i]) {
      no = 1;
      b1 = bitmatrix + i*k*w;
      for (j = 0; j < k*w; j++) no += (ptr[j] ^ b1[j]);
      if (no < diff[i]) {
        from[i] = row;
        diff[i] = no;
      }
      if (diff[i] < bestdiff) {
        bestdiff = diff[i];
        bestrow = i;
      }
    }
  }
  
  operations[op] = talloc(int, 5);
  operations[op][0] = -1;
  free(from);
  free(diff);
  free(blink);
  free(flink);

  return operations;
}

void jerasure_bitmatrix_encode(int k, int m, int w, int *bitmatrix,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize)
{
  int i;

  if (packetsize%sizeof(long) != 0) {
    fprintf(stderr, "jerasure_bitmatrix_encode - packetsize(%d) %% sizeof(long) != 0\n", packetsize);
    exit(1);
  }
  if (size%(packetsize*w) != 0) {
    fprintf(stderr, "jerasure_bitmatrix_encode - size(%d) %% (packetsize(%d)*w(%d))) != 0\n", 
         size, packetsize, w);
    exit(1);
  }

  for (i = 0; i < m; i++) {
    jerasure_bitmatrix_dotprod(k, w, bitmatrix+i*k*w*w, NULL, k+i, data_ptrs, coding_ptrs, size, packetsize);
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 6/10: jerasure.h
// RELATIVE PATH: crs-cuda/jerasure.h
////////////////////////////////////////////////////////////////////////////////

/* jerasure.h - header of kernel procedures
 * James S. Plank

JERASURE - Library for Erasure Coding
Copright (C) 2007 James S. Plank

This library is free software; you can redistribute it and/or
modify it under the terms of the GNU Lesser General Public
License as published by the Free Software Foundation; either
version 2.1 of the License, or (at your option) any later version.

This library is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
Lesser General Public License for more details.

You should have received a copy of the GNU Lesser General Public
License along with this library; if not, write to the Free Software
Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA  02110-1301  USA

James S. Plank
Department of Electrical Engineering and Computer Science
University of Tennessee
Knoxville, TN 37996
plank@cs.utk.edu
*/

/*
 * $Revision: 1.2 $
 * $Date: 2008/08/19 17:40:58 $
 */

#ifndef _JERASURE_H
#define _JERASURE_H

/* This uses procedures from the Galois Field arithmetic library */

#include "galois.h"
//#include "MemTrack.h"

/* ------------------------------------------------------------ */
/* In all of the routines below:

   k = Number of data devices
   m = Number of coding devices
   w = Word size

   data_ptrs = An array of k pointers to data which is size bytes.  
               Size must be a multiple of sizeof(long).
               Pointers must also be longword aligned.
 
   coding_ptrs = An array of m pointers to coding data which is size bytes.

   packetsize = The size of a coding block with bitmatrix coding. 
                When you code with a bitmatrix, you will use w packets
                of size packetsize.

   matrix = an array of k*m integers.  
            It represents an m by k matrix.
            Element i,j is in matrix[i*k+j];

   bitmatrix = an array of k*m*w*w integers.
            It represents an mw by kw matrix.
            Element i,j is in matrix[i*k*w+j];

   erasures = an array of id's of erased devices. 
              Id's are integers between 0 and k+m-1.
              Id's 0 to k-1 are id's of data devices.
              Id's k to k+m-1 are id's of coding devices: 
                  Coding device id = id-k.
              If there are e erasures, erasures[e] = -1.

   schedule = an array of schedule operations.  

              If there are m operations, then schedule[m][0] = -1.

   operation = an array of 5 integers:

          0 = operation: 0 for copy, 1 for xor (-1 for end)
          1 = source device (0 - k+m-1)
          2 = source packet (0 - w-1)
          3 = destination device (0 - k+m-1)
          4 = destination packet (0 - w-1)
 */

/* ---------------------------------------------------------------  */
/* Bitmatrices / schedules ---------------------------------------- */
/*
 - jerasure_matrix_to_bitmatrix turns a m X k matrix in GF(2^w) into a
                              wm X wk bitmatrix (in GF(2)).  This is
                              explained in the Cauchy Reed-Solomon coding
                              paper.

 - jerasure_dumb_bitmatrix_to_schedule turns a bitmatrix into a schedule 
                              using the straightforward algorithm -- just
                              schedule the dot products defined by each
                              row of the matrix.

 - jerasure_smart_bitmatrix_to_schedule turns a bitmatrix into a schedule,
                              but tries to use previous dot products to
                              calculate new ones.  This is the optimization
                              explained in the original Liberation code paper.

 - jerasure_generate_schedule_cache precalcalculate all the schedule for the
                              given distribution bitmatrix.  M must equal 2.
 
 - jerasure_free_schedule frees a schedule that was allocated with 
                              jerasure_XXX_bitmatrix_to_schedule.
 
 - jerasure_free_schedule_cache frees a schedule cache that was created with 
                              jerasure_generate_schedule_cache.
 */

int *jerasure_matrix_to_bitmatrix(int k, int m, int w, int *matrix);
int **jerasure_dumb_bitmatrix_to_schedule(int k, int m, int w, int *bitmatrix);
int **jerasure_smart_bitmatrix_to_schedule(int k, int m, int w, int *bitmatrix);
int ***jerasure_generate_schedule_cache(int k, int m, int w, int *bitmatrix, int smart);

void jerasure_free_schedule(int **schedule);
void jerasure_free_schedule_cache(int k, int m, int ***cache);


/* ------------------------------------------------------------ */
/* Encoding - these are all straightforward.  jerasure_matrix_encode only 
   works with w = 8|16|32.  */

void jerasure_do_parity(int k, char **data_ptrs, char *parity_ptr, int size);

void jerasure_matrix_encode(int k, int m, int w, int *matrix,
                          char **data_ptrs, char **coding_ptrs, int size);

void jerasure_bitmatrix_encode(int k, int m, int w, int *bitmatrix,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize);
void jerasure_schedule_encode(int k, int m, int w, int **schedule,
                                  char **data_ptrs, char **coding_ptrs, int size, int packetsize);

/* ------------------------------------------------------------ */
/* Decoding. -------------------------------------------------- */

/* These return integers, because the matrix may not be invertible. 
   
   The parameter row_k_ones should be set to 1 if row k of the matrix
   (or rows kw to (k+1)w+1) of th distribution matrix are all ones
   (or all identity matrices).  Then you can improve the performance
   of decoding when there is more than one failure, and the parity
   device didn't fail.  You do it by decoding all but one of the data
   devices, and then decoding the last data device from the data devices
   and the parity device.

   jerasure_schedule_decode_lazy generates the schedule on the fly.

   jerasure_matrix_decode only works when w = 8|16|32.

   jerasure_make_decoding_matrix/bitmatrix make the k*k decoding matrix
         (or wk*wk bitmatrix) by taking the rows corresponding to k
         non-erased devices of the distribution matrix, and then
         inverting that matrix.

         You should already have allocated the decoding matrix and
         dm_ids, which is a vector of k integers.  These will be
         filled in appropriately.  dm_ids[i] is the id of element
         i of the survivors vector.  I.e. row i of the decoding matrix
         times dm_ids equals data drive i.

         Both of these routines take "erased" instead of "erasures".
         Erased is a vector with k+m elements, which has 0 or 1 for 
         each device's id, according to whether the device is erased.
 
   jerasure_erasures_to_erased allocates and returns erased from erasures.
    
 */

int jerasure_matrix_decode(int k, int m, int w, 
                          int *matrix, int row_k_ones, int *erasures,
                          char **data_ptrs, char **coding_ptrs, int size);
                          
int jerasure_bitmatrix_decode(int k, int m, int w, 
                            int *bitmatrix, int row_k_ones, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize);

int jerasure_schedule_decode_lazy(int k, int m, int w, int *bitmatrix, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize,
                            int smart);

int jerasure_schedule_decode_cache(int k, int m, int w, int ***scache, int *erasures,
                            char **data_ptrs, char **coding_ptrs, int size, int packetsize);

int jerasure_make_decoding_matrix(int k, int m, int w, int *matrix, int *erased, 
                                  int *decoding_matrix, int *dm_ids);

int jerasure_make_decoding_bitmatrix(int k, int m, int w, int *matrix, int *erased, 
                                  int *decoding_matrix, int *dm_ids);

int *jerasure_erasures_to_erased(int k, int m, int *erasures);

/* ------------------------------------------------------------ */
/* These perform dot products and schedules. -------------------*/
/*
   src_ids is a matrix of k id's (0 - k-1 for data devices, k - k+m-1
   for coding devices) that identify the source devices.  Dest_id is
   the id of the destination device.

   jerasure_matrix_dotprod only works when w = 8|16|32.

   jerasure_do_scheduled_operations executes the schedule on w*packetsize worth of
   bytes from each device.  ptrs is an array of pointers which should have as many
   elements as the highest referenced device in the schedule.

 */
 
void jerasure_matrix_dotprod(int k, int w, int *matrix_row,
                          int *src_ids, int dest_id,
                          char **data_ptrs, char **coding_ptrs, int size);

void jerasure_bitmatrix_dotprod(int k, int w, int *bitmatrix_row,
                             int *src_ids, int dest_id,
                             char **data_ptrs, char **coding_ptrs, int size, int packetsize);

void jerasure_do_scheduled_operations(char **ptrs, int **schedule, int packetsize);

/* ------------------------------------------------------------ */
/* Matrix Inversion ------------------------------------------- */
/*
   The two matrix inversion functions work on rows*rows matrices of
   ints.  If a bitmatrix, then each int will just be zero or one.
   Otherwise, they will be elements of gf(2^w).  Obviously, you can
   do bit matrices with crs_invert_matrix() and set w = 1, but
   crs_invert_bitmatrix will be more efficient.

   The two invertible functions return whether a matrix is invertible.
   They are more efficient than the inverstion functions.

   Mat will be destroyed when the matrix inversion or invertible
   testing is done.  Sorry.

   Inv must be allocated by the caller.

   The two invert_matrix functions return 0 on success, and -1 if the
   matrix is uninvertible.

   The two invertible function simply return whether the matrix is
   invertible.  (0 or 1). Mat will be destroyed.
 */

int jerasure_invert_matrix(int *mat, int *inv, int rows, int w);
int jerasure_invert_bitmatrix(int *mat, int *inv, int rows);
int jerasure_invertible_matrix(int *mat, int rows, int w);
int jerasure_invertible_bitmatrix(int *mat, int rows);

/* ------------------------------------------------------------ */
/* Basic matrix operations -------------------------------------*/
/*
   Each of the print_matrix routines require a w.  In jerasure_print_matrix,
   this is to calculate the field width.  In jerasure_print_bitmatrix, it is
   to put spaces between the bits.

   jerasure_matrix_multiply is a simple matrix multiplier in GF(2^w).  It returns a r1*c2
   matrix, which is the product of the two input matrices.  It allocates
   the product.  Obviously, c1 should equal r2.  However, this is not
   validated by the procedure.  
*/

void jerasure_print_matrix(int *matrix, int rows, int cols, int w);
void jerasure_print_bitmatrix(int *matrix, int rows, int cols, int w);


int *jerasure_matrix_multiply(int *m1, int *m2, int r1, int c1, int r2, int c2, int w);

/* ------------------------------------------------------------ */
/* Stats ------------------------------------------------------ */
/*
  jerasure_get_stats fills in a vector of three doubles:

      fill_in[0] is the number of bytes that have been XOR'd
      fill_in[1] is the number of bytes that have been copied
      fill_in[2] is the number of bytes that have been multiplied
                 by a constant in GF(2^w)

  When jerasure_get_stats() is called, it resets its values.
 */

void jerasure_get_stats(double *fill_in);

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/10: kernels.cu
// RELATIVE PATH: crs-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

__global__ void gcrs_m_1_w_4_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 4;
  int i,j;
  long result = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result = result ^ ( (((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      ++index;
    }
    __syncthreads();

  }

  out[idx] = result;
}

__global__ void gcrs_m_1_w_5_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 5;
  int i,j;
  long result = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result = result ^ ( (((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      ++index;
    }
    __syncthreads();

  }

  out[idx] = result;
}

__global__ void gcrs_m_1_w_6_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 6;
  int i,j;
  long result = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result = result ^ ( (((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      ++index;
    }
    __syncthreads();

  }

  out[idx] = result;
}

__global__ void gcrs_m_1_w_7_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 7;
  int i,j;
  long result = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result = result ^ ( (((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      ++index;
    }
    __syncthreads();

  }

  out[idx] = result;
}

__global__ void gcrs_m_1_w_8_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 8;
  int i,j;
  long result = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result = result ^ ( (((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      ++index;
    }
    __syncthreads();

  }

  out[idx] = result;
}

__global__ void gcrs_m_2_w_4_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 4;
  int i,j;
  long result[2];

  result[0] = 0;
  result[1] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
}

__global__ void gcrs_m_2_w_5_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 5;
  int i,j;
  long result[2];

  result[0] = 0;
  result[1] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
}

__global__ void gcrs_m_2_w_6_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 6;
  int i,j;
  long result[2];

  result[0] = 0;
  result[1] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
}

__global__ void gcrs_m_2_w_7_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 7;
  int i,j;
  long result[2];

  result[0] = 0;
  result[1] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
}

__global__ void gcrs_m_2_w_8_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 8;
  int i,j;
  long result[2];

  result[0] = 0;
  result[1] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
}

__global__ void gcrs_m_3_w_4_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 4;

  int i,j;
  long result[3];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
}

__global__ void gcrs_m_3_w_5_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 5;

  int i,j;
  long result[3];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
}

__global__ void gcrs_m_3_w_6_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 6;

  int i,j;
  long result[3];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
}

__global__ void gcrs_m_3_w_7_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 7;

  int i,j;
  long result[3];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
}

__global__ void gcrs_m_3_w_8_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 8;

  int i,j;
  long result[3];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
}

__global__ void gcrs_m_4_w_4_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 4;
  int i,j;
  long result[4];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;
  result[3] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);
      result[3] = result[3] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 3*w))) >> (group_inner_offset + 3*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
  out[idx + 3 * size] = result[3];
}

__global__ void gcrs_m_4_w_5_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 5;
  int i,j;
  long result[4];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;
  result[3] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);
      result[3] = result[3] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 3*w))) >> (group_inner_offset + 3*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
  out[idx + 3 * size] = result[3];
}

__global__ void gcrs_m_4_w_6_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 6;
  int i,j;
  long result[4];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;
  result[3] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);
      result[3] = result[3] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 3*w))) >> (group_inner_offset + 3*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
  out[idx + 3 * size] = result[3];
}

__global__ void gcrs_m_4_w_7_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 7;
  int i,j;
  long result[4];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;
  result[3] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);
      result[3] = result[3] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 3*w))) >> (group_inner_offset + 3*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
  out[idx + 3 * size] = result[3];
}

__global__ void gcrs_m_4_w_8_coding_dotprod(
  int k, int index, 
  const long *__restrict in, 
  long *__restrict out, 
  const unsigned int *__restrict bm, 
  int size)
{
  extern __shared__ long shared_data[];

  int w = 8;
  int i,j;
  long result[4];

  result[0] = 0;
  result[1] = 0;
  result[2] = 0;
  result[3] = 0;

  const unsigned long fullOneBit = 0xFFFFFFFFFFFFFFFF;

  int worksize_perblock = blockDim.x / w * w;
  const unsigned int idx = worksize_perblock * blockIdx.x + threadIdx.x;

  if (threadIdx.x >= worksize_perblock) {
    return;
  }

  if (idx >= size) {
    return;
  }

  int group_offset = (threadIdx.x / w) * w;
  int group_inner_offset = threadIdx.x % w;
  // row for each thread in the bitmatrix * row size which is k * w

  unsigned int bitInt = 0x01;
  unsigned int matrixInt;

  for ( i = 0; i < k; i++ ) {

    shared_data[threadIdx.x] = *(in + i*size + idx);

    __syncthreads();

#pragma unroll
    for ( j = 0; j < w; j++ ) {
      matrixInt = bm[index];
      result[0] = result[0] ^ ((((matrixInt & (bitInt<< group_inner_offset)) >> group_inner_offset) * fullOneBit) & shared_data[group_offset + j]);
      result[1] = result[1] ^ ((((matrixInt & (bitInt<< (group_inner_offset+w))) >> (group_inner_offset+w)) * fullOneBit) & shared_data[group_offset + j]);
      result[2] = result[2] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 2*w))) >> (group_inner_offset + 2*w)) * fullOneBit) & shared_data[group_offset + j]);
      result[3] = result[3] ^ ((((matrixInt & (bitInt<< (group_inner_offset + 3*w))) >> (group_inner_offset + 3*w)) * fullOneBit) & shared_data[group_offset + j]);

      ++index;
    }
    __syncthreads();

  }

  out[idx] = result[0];
  out[idx + size] = result[1];
  out[idx + 2 * size] = result[2];
  out[idx + 3 * size] = result[3];
}

void m_1_w_4_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_1_w_4_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_1_w_5_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_1_w_5_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_1_w_6_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_1_w_6_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_1_w_7_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_1_w_7_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_1_w_8_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_1_w_8_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}


void m_2_w_4_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_2_w_4_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_2_w_5_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_2_w_5_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_2_w_6_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_2_w_6_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_2_w_7_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_2_w_7_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}


void m_2_w_8_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong) 
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_2_w_8_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_3_w_4_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_3_w_4_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_3_w_5_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_3_w_5_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_3_w_6_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_3_w_6_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_3_w_7_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_3_w_7_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_3_w_8_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_3_w_8_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_4_w_4_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_4_w_4_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_4_w_5_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_4_w_5_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_4_w_6_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_4_w_6_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_4_w_7_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong) 
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_4_w_7_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void m_4_w_8_coding(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong)
{
  dim3 gridDim(blockDimX, 1, 1);
  dim3 blockDim(threadDimX, 1, 1);

  gcrs_m_4_w_8_coding_dotprod<<<gridDim, blockDim, threadDimX*sizeof(long)>>>(
      k, index, (long *)dataPtr, (long *)codeDevPtr, bitMatrixPtr, workSizePerGridInLong);

}

void (*coding_func_array[])(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr, 
    int threadDimX,int blockDimX,
    int workSizePerGridInLong) = {
  m_1_w_4_coding,m_1_w_5_coding,m_1_w_6_coding,m_1_w_7_coding,m_1_w_8_coding,
  m_2_w_4_coding,m_2_w_5_coding,m_2_w_6_coding,m_2_w_7_coding,m_2_w_8_coding,
  m_3_w_4_coding,m_3_w_5_coding,m_3_w_6_coding,m_3_w_7_coding,m_3_w_8_coding,
  m_4_w_4_coding,m_4_w_5_coding,m_4_w_6_coding,m_4_w_7_coding,m_4_w_8_coding
};




////////////////////////////////////////////////////////////////////////////////
// FILE 8/10: main.cu
// RELATIVE PATH: crs-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//  Created by Liu Chengjian on 17/10/9.
//  Copyright (c) 2017 csliu. All rights reserved.
//

#include <cuda.h>
#include "GCRSMatrix.h"
#include "utils.h"
#include "kernels.cu"

int main(int argc, const char * argv[]) {

  if (argc != 3) {
    printf("Usage: ./%s workSizePerDataParityBlockInMB numberOfTasks\n", argv[0]);
    exit(0);
  }

  int bufSize = atoi(argv[1]) * 1024 * 1024; // workSize per data parity block
  int taskNum = atoi(argv[2]);

  double encode_time = 0.0;

#ifdef DUMP
  for (int m = 4; m <= 4; ++m) {
  for (int n = 8; n <= 8; ++n) {  // w is updated in the nested loop
  for (int k = MAX_K; k <= MAX_K; ++k) {
#else
  for (int m = 1; m <= 4; ++m) {
  for (int n = 4; n <= 8; ++n) {  // w is updated in the nested loop
  for (int k = m; k <= MAX_K; ++k) {
#endif

    int w = gcrs_check_k_m_w(k, m, n);
    if (w < 0) continue;

#ifdef DUMP
    printf("k:%d, m:%d w:%d\n",k,m,w);
#endif

    int *bitmatrix = gcrs_create_bitmatrix(k, m, w);
    //printMatrix(bitmatrix, k*w, m*w);

    //  adjust the bufSize
    int bufSizePerTask = align_value(bufSize / taskNum, sizeof(long) * w);
    bufSize = bufSizePerTask * taskNum;

    //  compute the bufSize for the last task
    int bufSizeForLastTask = bufSize - (bufSizePerTask * (taskNum - 1));
#ifdef DUMP
    printf("Total Size:%d Size per task:%d Size for last task:%d\n", 
           bufSize, bufSizePerTask, bufSizeForLastTask);
#endif

    // allocate host buffers
    char* data = (char*) malloc (bufSize * k);
    char* code = (char*) malloc (bufSize * m);

    // initialize host buffer
    generateRandomValue(data, bufSize * k);

    // allocate device buffers
    char* d_data, *d_code;
    cudaMalloc((void**)&d_data, bufSize * k);
    cudaMalloc((void**)&d_code, bufSize * m);

    int dataSizePerAssign = bufSizePerTask * k;
    int codeSizePerAssign = bufSizePerTask * m;

    // pointers to the device buffers
    char** d_data_ptr = (char**) malloc (sizeof(char*) * taskNum);
    char** d_code_ptr = (char**) malloc (sizeof(char*) * taskNum);
    for (int i = 0; i < taskNum; ++i) {
      d_data_ptr[i] = d_data + dataSizePerAssign * i;
      d_code_ptr[i] = d_code + codeSizePerAssign * i;
    }

    // taskSize will determine the number of kernels to run on a device
    int taskSize = 1;
    int mRemain = m;

    // adjust taskSize
    if (m >= MAX_M) {
      taskSize = m / MAX_M;
      if (m % MAX_M != 0) ++taskSize;
    }

#ifdef DUMP
    printf("task size: %d\n", taskSize);
#endif

    // set up kernel execution parameters
    int *mValue = (int*) malloc (sizeof(int) * taskSize);
    int *index = (int*) malloc (sizeof(int) * taskSize);
    coding_func *coding_function_ptrs = (coding_func*) malloc (sizeof(coding_func) * taskSize);

    for (int i = 0; i < taskSize; ++i) {
      if (mRemain < MAX_M) {
        mValue[i] = mRemain;
      }else{
        mValue[i] = MAX_M;
        mRemain = mRemain - MAX_M;
      }

      if (i == 0) {
        index[i] = 0;
      }else{
        index[i] = index[i-1] + k * w;
      }
      coding_function_ptrs[i] = coding_func_array[(mValue[i] - 1) * (MAX_W - MIN_W + 1)+ w - MIN_W];
    }

    //  create and then update encoding bit matrix
    unsigned int *all_columns_bitmatrix = (unsigned int*) malloc (sizeof(unsigned int) * k * w * taskSize);

    int mValueSum = 0;
    for (int i = 0; i < taskSize; ++i) {

      unsigned int *column_bitmatrix = gcrs_create_column_coding_bitmatrix(
          k, mValue[i], w, bitmatrix + k * w * mValueSum * w);

      memcpy((all_columns_bitmatrix + i * k * w), column_bitmatrix, k * w * sizeof(unsigned int));

      free(column_bitmatrix);
      mValueSum += mValue[i];
    }

    // allocate bitmatrix on a device
    unsigned int *d_bitmatrix;
    cudaMalloc((void**)&d_bitmatrix, sizeof(unsigned int) * k * w * taskSize);
    cudaMemcpy(d_bitmatrix, all_columns_bitmatrix,
               sizeof(unsigned int) * k * w * taskSize, cudaMemcpyHostToDevice);

    int warpThreadNum = 32;
    int threadNum = MAX_THREAD_NUM;
    size_t workSizePerWarp = warpThreadNum / w * w;
    size_t workSizePerBlock = threadNum / warpThreadNum * workSizePerWarp * sizeof(size_t);
    size_t blockNum = bufSizePerTask / workSizePerBlock;

    if ((bufSizePerTask % workSizePerBlock) != 0) {
      blockNum = blockNum + 1;
    }

#ifdef DUMP
    printf("#blocks: %zu  blockSize: %d\n", blockNum, threadNum);
#endif

    struct timeval startEncodeTime, endEncodeTime;
    gettimeofday(&startEncodeTime, NULL);

    for (int i = 0; i < taskNum; ++i) {
      int count = (i == taskNum-1) ? bufSizeForLastTask : bufSizePerTask;

      cudaMemcpyAsync(d_data + i * k * bufSizePerTask, 
          data + i * k * bufSizePerTask, (k * count), cudaMemcpyHostToDevice, 0);

      int workSizePerGrid = count / sizeof(long);
      int size = workSizePerGrid * sizeof(long);
      mValueSum = 0;
      for (int j = 0; j < taskSize; ++j) {
        coding_function_ptrs[j](k, index[j], d_data_ptr[i], d_code_ptr[i]+mValueSum*size, 
                                d_bitmatrix, threadNum, blockNum, workSizePerGrid);
        mValueSum += mValue[j];
      }

      cudaMemcpyAsync(
          code + i * m * bufSizePerTask, 
          d_code + i * m * bufSizePerTask, 
          (m * count), cudaMemcpyDeviceToHost, 0);
    }
    cudaDeviceSynchronize();
    gettimeofday(&endEncodeTime, NULL);
    double etime = elapsed_time_in_ms(startEncodeTime, endEncodeTime);
#ifdef DUMP
    printf("Encoding time over %d tasks: %lf (ms)\n", taskNum, etime);
#endif
    encode_time += etime;

#ifdef DUMP
    for (int i = 0; i < bufSize*m; i++) printf("%d\n", code[i]);
    printf("\n");
#endif

    cudaFree(d_data);
    cudaFree(d_code);
    cudaFree(d_bitmatrix);
    free(mValue);
    free(index);
    free(coding_function_ptrs);
    free(bitmatrix);
    free(all_columns_bitmatrix);
    free(d_data_ptr);
    free(d_code_ptr);
    free(code);
    free(data);
  }
  }
  }

  printf("Total encoding time %lf (s)\n", encode_time * 1e-3);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/10: utils.cu
// RELATIVE PATH: crs-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

size_t align_value(size_t valueToAlign, size_t alignMask){
  if (valueToAlign % alignMask != 0) {
    valueToAlign = valueToAlign + (alignMask - valueToAlign % alignMask);
  }

  return valueToAlign;
}

void generateRandomValue(char *data, size_t size){
  srand(123);
  for (size_t idx = 0; idx < size; ++idx) 
    *(data+idx) = rand() % 256;
}

double elapsed_time_in_ms(struct timeval startTime, struct timeval endTime){
  return ((double)(endTime.tv_sec - startTime.tv_sec)) * 1000.0 + 
         ((double)(endTime.tv_usec - startTime.tv_usec)) / 1000.0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/10: utils.h
// RELATIVE PATH: crs-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __UTILS
#define __UTILS

#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

size_t align_value(size_t valueToAlign, size_t alignMask);

void generateRandomValue(char *data, size_t size);
typedef void (*coding_func)(int k, int index,
    char *dataPtr, char *codeDevPtr,
    const unsigned int *bitMatrixPtr,
    int threadDimX,int blockDimX,
    int workSizePerGridInLong);

double elapsed_time_in_ms(struct timeval startTime, struct timeval endTime);
 

#define talloc(type, num) (type *)malloc(sizeof(type) * (num))

#define MIN_K 1
#define MAX_K 4

#define MIN_M 1
#define MAX_M 4

#define MIN_W 4
#define MAX_W 8

#define MAX_K_MULIPLY_M (MAX_K * MAX_M)

#define WARM_UP_SIZE 4

#define MAX_THREAD_NUM 128
#define THREADS_PER_BLOCK 128
#define WARP_SIZE 32

#endif



