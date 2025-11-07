================================================================================
PROGRAM: ge-spmm-cuda
SOURCE FILES: 5
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/5: conv.c
// RELATIVE PATH: data/conv.c
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>

#define ERR fprintf(stderr, "ERR\n");

#define MIN(a,b) (((a)<(b))?(a):(b))
#define MAX(a,b) (((a)>(b))?(a):(b))
#define CEIL(a,b) (((a)+(b)-1)/(b))
#define FTYPE float

#define MFACTOR (32)
#define LOG_MFACTOR (5)
#define BSIZE (1024/1)
#define BF (BSIZE/32)
#define INIT_GRP (10000000)
#define INIT_LIST (-1)
#define BW (128*2)
#define MIN_OCC (BW*3/4)
#define SBSIZE (128)
#define SBF (SBSIZE / 32)
#define DBSIZE (1024)
#define DBF (DBSIZE / 32)
#define SPBSIZE (256)
#define SPBF (SPBSIZE / 32)
#define STHRESHOLD (1024/2)
#define SSTRIDE (STHRESHOLD / SPBF)

#define SIMPLE

struct v_struct {
  int row, col;
  FTYPE val;
  int grp;
};

double vari;
struct v_struct *temp_v, *gold_temp_v;
int sc, nr, nc, ne, gold_ne, npanel, mne, mne_nr;
int nr0;

int *csr_v;
int *csr_e;
FTYPE *csr_ev;
FTYPE *ocsr_ev;

//int *mcsr_v;
int *mcsr_e; // can be short type
int *mcsr_cnt;
int *mcsr_list;

int *baddr, *saddr;
int num_dense;

int *special;
int *special2;
int special_p;



int compare2(const void *a, const void *b)
{
  if (((struct v_struct *)a)->row - ((struct v_struct *)b)->row > 0) return 1;
  if (((struct v_struct *)a)->row - ((struct v_struct *)b)->row < 0) return -1;
  return ((struct v_struct *)a)->col - ((struct v_struct *)b)->col;
}


int main(int argc, char **argv)
{
  FILE *fp;
  FILE *fpo;
  int *loc;
  char buf[300];
  int nflag, sflag;
  int pre_count=0, tmp_ne;
  int i;

  srand(time(NULL));

  fp = fopen(argv[1], "r");
  fpo = fopen(argv[2], "w");
  fgets(buf, 300, fp);
  if(strstr(buf, "symmetric") != NULL || strstr(buf, "Hermitian") != NULL) sflag = 1; // symmetric
  else sflag = 0;
  if(strstr(buf, "pattern") != NULL) nflag = 0; // non-value
  else if(strstr(buf, "complex") != NULL) nflag = -1;
  else nflag = 1;

#ifdef SYM
  sflag = 1;
#endif

  while(1) {
    pre_count++;
    fgets(buf, 300, fp);
    if(strstr(buf, "%") == NULL) break;
  }
  fclose(fp);

  fp = fopen(argv[1], "r");
  for(i=0;i<pre_count;i++)
    fgets(buf, 300, fp);

  fscanf(fp, "%d %d %d", &nr, &nc, &ne);
  nr0 = nr;

  temp_v = (struct v_struct *)malloc(sizeof(struct v_struct)*(ne+1));
  gold_temp_v = (struct v_struct *)malloc(sizeof(struct v_struct)*(ne+1));

  for(i=0;i<ne;i++) {
    fscanf(fp, "%d %d", &temp_v[i].row, &temp_v[i].col);
    temp_v[i].grp = INIT_GRP;
    if(nflag == 0) temp_v[i].val = (FTYPE)(rand()%10);
    else if(nflag == 1) {
      FTYPE ftemp;
      fscanf(fp, " %f ", &ftemp);
      temp_v[i].val = ftemp;
    } else { // complex
      FTYPE ftemp1, ftemp2;
      fscanf(fp, " %f %f ", &ftemp1, &ftemp2);
      temp_v[i].val = ftemp1;
    }

  }
  fclose(fp);
  if(sflag == 1) {
    fprintf(fpo, "%%%MatrixMarket matrix coordinate real symmetric\n");

  } else {
    fprintf(fpo, "%%%MatrixMarket matrix coordinate real general\n");
  }
  fprintf(fpo, "%d %d %d\n", nr, nc ,ne);
  for(i=0;i<ne;i++) {
    fprintf(fpo, "%d %d %d\n", temp_v[i].row, temp_v[i].col, rand()%10);
  }
  fclose(fpo);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/5: kernels.h
// RELATIVE PATH: ge-spmm-cuda/kernels.h
////////////////////////////////////////////////////////////////////////////////

#ifdef __HIPCC__
#define __syncwarp() 
#endif

template<typename T>
__global__ void spmm_test1(
  int A_nrows, int B_ncols,
  const int*__restrict__ A_csrRowPtr,
  const int*__restrict__ A_csrColInd,
  const T*__restrict__ A_csrVal,
  const T*__restrict__ B_dnVal,
        T*__restrict__ C_dnVal)
{
  extern __shared__ int sh[];
  int *colInd_sh = sh;
  T *val_sh = (T *)&sh[(blockDim.y<<5)];
  int shmem_offset = (threadIdx.y<<5);
  int thread_idx = shmem_offset+threadIdx.x;

  int rid = blockDim.y*blockIdx.x+threadIdx.y;

  if (rid<A_nrows) {
    int cid = (blockIdx.y<<5)+threadIdx.x;
    int lb = A_csrRowPtr[rid];
    int hb = A_csrRowPtr[(rid+1)];
    int ptr = lb+threadIdx.x;
    int offset;
    T acc=0;

    if (blockIdx.y != gridDim.y-1) {
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          acc += val_sh[(shmem_offset+kk)]*B_dnVal[offset];
        }
        __syncwarp();
      }
      C_dnVal[(rid*B_ncols+cid)] = acc;
    }
    else {
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          if (cid<B_ncols) {
            acc += val_sh[(shmem_offset+kk)]*B_dnVal[offset];
          }
        }
        __syncwarp();
      }
      if (cid<B_ncols) {
        C_dnVal[(rid*B_ncols+cid)] = acc;
      }
    }
  }
}

template<typename T>
__global__ void spmm_test2(
  int A_nrows, int B_ncols,
  const int*__restrict__ A_csrRowPtr,
  const int*__restrict__ A_csrColInd,
  const T*__restrict__ A_csrVal,
  const T*__restrict__ B_dnVal,
        T*__restrict__ C_dnVal)
{
  extern __shared__ int sh[];
  int *colInd_sh = sh;
  T *val_sh = (T *)&sh[(blockDim.y<<5)];
  int shmem_offset = (threadIdx.y<<5);
  int thread_idx = shmem_offset+threadIdx.x;

  int rid = blockDim.y*blockIdx.x+threadIdx.y;

  if (rid<A_nrows) {
    int cid = (blockIdx.y<<6)+threadIdx.x;
    int lb = A_csrRowPtr[rid];
    int hb = A_csrRowPtr[(rid+1)];
    int ptr = lb+threadIdx.x;
    int offset;
    T acc1=0, acc2=0, val;

    if (blockIdx.y != gridDim.y-1) {
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          val = val_sh[(shmem_offset+kk)];
          acc1 += val*B_dnVal[offset];
          acc2 += val*B_dnVal[offset+32];
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      C_dnVal[offset] = acc1;
      C_dnVal[offset+32] = acc2;
    }
    else {
      int nout = (B_ncols-cid+31)/32;
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          val = val_sh[(shmem_offset+kk)];
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          if (nout>0) {
            acc1 += val*B_dnVal[offset];
          }
          if (nout>1) {
            acc2 += val*B_dnVal[offset+32];  
          }
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      if (nout>0) {
        C_dnVal[offset] = acc1;
      }
      if (nout>1) {
        C_dnVal[(offset+32)] = acc2;
      }
    }
  }
}

template<typename T>
__global__ void spmm_test3(
  int A_nrows, int B_ncols,
  const int*__restrict__ A_csrRowPtr,
  const int*__restrict__ A_csrColInd,
  const T*__restrict__ A_csrVal,
  const T*__restrict__ B_dnVal,
        T*__restrict__ C_dnVal)
{
  extern __shared__ int sh[];
  int *colInd_sh = sh;
  T *val_sh = (T *)&sh[(blockDim.y<<5)];
  int shmem_offset = (threadIdx.y<<5);
  int thread_idx = shmem_offset+threadIdx.x;

  int rid = blockDim.y*blockIdx.x+threadIdx.y;

  if (rid<A_nrows) {
    int cid = (blockIdx.y<<7)+threadIdx.x;
    int lb = A_csrRowPtr[rid];
    int hb = A_csrRowPtr[(rid+1)];
    int ptr = lb+threadIdx.x;
    int offset;
    T acc1=0, acc2=0, acc3=0, acc4=0, val;

    if (blockIdx.y != gridDim.y-1) {
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          val = val_sh[(shmem_offset+kk)];
          acc1 += val*B_dnVal[offset];
          acc2 += val*B_dnVal[offset+32];
          acc3 += val*B_dnVal[offset+64];
          acc4 += val*B_dnVal[offset+96];
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      C_dnVal[offset] = acc1;
      C_dnVal[offset+32] = acc2;
      C_dnVal[offset+64] = acc3;
      C_dnVal[offset+96] = acc4;
    }
    else {
      int nout = (B_ncols-cid+31)/32;
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          val = val_sh[(shmem_offset+kk)];
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          if (nout>0) {
            acc1 += val*B_dnVal[offset];
          }
          if (nout>1) {
            acc2 += val*B_dnVal[offset+32];  
          }
          if (nout>2) {
            acc3 += val*B_dnVal[offset+64];
          }
          if (nout>3) {
            acc4 += val*B_dnVal[offset+96];  
          }
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      if (nout>0) {
        C_dnVal[offset] = acc1;
      }
      if (nout>1) {
        C_dnVal[(offset+32)] = acc2;
      }
      if (nout>2) {
        C_dnVal[(offset+64)] = acc3;
      }
      if (nout>3) {
        C_dnVal[(offset+96)] = acc4;
      }
    }
  }
}

template<typename T>
__global__ void spmm_test4(
  int A_nrows, int B_ncols,
  const int*__restrict__ A_csrRowPtr,
  const int*__restrict__ A_csrColInd,
  const T*__restrict__ A_csrVal,
  const T*__restrict__ B_dnVal,
        T*__restrict__ C_dnVal)
{
  extern __shared__ int sh[];
  int *colInd_sh = sh;
  T *val_sh = (T *)&sh[(blockDim.y<<5)];
  int shmem_offset = (threadIdx.y<<5);
  int thread_idx = shmem_offset+threadIdx.x;

  int rid = blockDim.y*blockIdx.x+threadIdx.y;

  if (rid<A_nrows) {
    int cid = (blockIdx.y<<8)+threadIdx.x;
    int lb = A_csrRowPtr[rid];
    int hb = A_csrRowPtr[(rid+1)];
    int ptr = lb+threadIdx.x;
    int offset;
    T acc1=0, acc2=0, acc3=0, acc4=0, acc5=0,acc6=0,acc7=0,acc8=0,val;

    if (blockIdx.y != gridDim.y-1) {
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          val = val_sh[(shmem_offset+kk)];
          acc1 += val*B_dnVal[offset];
          acc2 += val*B_dnVal[offset+32];
          acc3 += val*B_dnVal[offset+64];
          acc4 += val*B_dnVal[offset+96];
          acc5 += val*B_dnVal[offset+128];
          acc6 += val*B_dnVal[offset+160];
          acc7 += val*B_dnVal[offset+192];
          acc8 += val*B_dnVal[offset+224];
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      C_dnVal[offset] = acc1;
      C_dnVal[offset+32] = acc2;
      C_dnVal[offset+64] = acc3;
      C_dnVal[offset+96] = acc4;
      C_dnVal[offset+128] = acc5;
      C_dnVal[offset+160] = acc6;
      C_dnVal[offset+192] = acc7;
      C_dnVal[offset+224] = acc8;
    }
    else {
      int nout = (B_ncols-cid+31)/32;
      for (int jj=lb; jj<hb; jj+=32) {
        if (ptr<hb) {
          val_sh[thread_idx] = A_csrVal[ptr];
          colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
        }
        __syncwarp();
        ptr += 32;

        for (int kk=0; kk<32&&jj+kk<hb; kk++) {
          val = val_sh[(shmem_offset+kk)];
          offset = colInd_sh[(shmem_offset+kk)] + cid;
          if (nout>0) {
            acc1 += val*B_dnVal[offset];
          }
          if (nout>1) {
            acc2 += val*B_dnVal[offset+32];  
          }
          if (nout>2) {
            acc3 += val*B_dnVal[offset+64];
          }
          if (nout>3) {
            acc4 += val*B_dnVal[offset+96];  
          }
          if (nout>4) {
            acc5 += val*B_dnVal[offset+128];  
          }
          if (nout>5) {
            acc6 += val*B_dnVal[offset+160];  
          }
          if (nout>6) {
            acc7 += val*B_dnVal[offset+192];  
          }
          if (nout>7) {
            acc8 += val*B_dnVal[offset+224];  
          }
        }
        __syncwarp();
      }
      offset = rid*B_ncols+cid;
      if (nout>0) {
        C_dnVal[offset] = acc1;
      }
      if (nout>1) {
        C_dnVal[(offset+32)] = acc2;
      }
      if (nout>2) {
        C_dnVal[(offset+64)] = acc3;
      }
      if (nout>3) {
        C_dnVal[(offset+96)] = acc4;
      }
      if (nout>4) {
        C_dnVal[(offset+128)] = acc5;
      }
      if (nout>5) {
        C_dnVal[(offset+160)] = acc6;
      }
      if (nout>6) {
        C_dnVal[(offset+192)] = acc7;
      }
      if (nout>7) {
        C_dnVal[(offset+224)] = acc8;
      }
    }
  }
}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/5: main.cu
// RELATIVE PATH: ge-spmm-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <vector>
#include <fstream>
#include <chrono>
#include <cuda.h>
#include "kernels.h"

#include "./util/mmio.hpp"
#include "./util/util.hpp"

// validate GPU results
#define VALIDATE

#define checkCudaError( a ) \
do { \
  if (cudaSuccess != (a)) { \
    fprintf(stderr, "CUDA runtime error in line %d of file %s \
        : %s \n", __LINE__, __FILE__, cudaGetErrorString(cudaGetLastError()) ); \
    CLEANUP("Exit.");   \
    exit(EXIT_FAILURE); \
  } \
} while(0)

#define CLEANUP(s) \
  do { \
    printf("%s", s); \
    if (A_data) free(A_data); \
    if (A_indptr) free(A_indptr); \
    if (A_indices) free(A_indices); \
    if (B) free(B); \
    if (C) free(C); \
    if (golden) free(golden); \
    if (A_data_dev) cudaFree(A_data_dev); \
    if (A_indptr_dev) cudaFree(A_indptr_dev); \
    if (A_indices_dev) cudaFree(A_indices_dev); \
    if (B_dev) cudaFree(B_dev); \
    if (C_dev) cudaFree(C_dev); \
    cudaDeviceReset(); \
    fflush(stdout); \
  } while (0)

void spmmWrapper(
    int method, int tile_row, int A_nrows, int B_ncols, 
    int *A_rowPtr, int *A_colInd, float *A_val, float *B, float *C)
{
  const int smem_bytes = 32*tile_row*(sizeof(int)+sizeof(float));
  switch(method) {
    case 1:
      spmm_test1<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+31)/32, 1), 
                          dim3(32, tile_row, 1),
                          smem_bytes, 0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C);
      break;
    case 2:
      spmm_test2<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+63)/64, 1),
                          dim3(32, tile_row, 1),
                          smem_bytes, 0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C);
      break;
    case 3:
      spmm_test3<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+127)/128, 1),
                          dim3(32, tile_row, 1),
                          smem_bytes, 0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C);
      break;
    case 4:
      spmm_test4<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+255)/256, 1),
                          dim3(32, tile_row, 1),
                          smem_bytes, 0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C);
      break;
    default: printf("Please choose one of the methods 1,2,3,4\n");
  }
}


int main(int argc, char** argv) {
  if (argc != 4) {
    printf("Usage: %s <matrix file> <tile row> <repeat>\n", argv[0]);
    return 1;
  }

  int A_nrows, A_ncols, nnz, B_ncols;
  int max_ncols=256; // 256, 512

  std::vector<int> row_indices;
  std::vector<int> col_indices;
  std::vector<float> values;

  // Host allocate
  int* A_indptr = 0;
  int* A_indices = 0;
  float* A_data = 0;
  float* B = 0;
  float* C = 0;
  float* golden = 0;

  // Device allocate
  float* A_data_dev = nullptr;
  int* A_indices_dev = nullptr;
  int* A_indptr_dev = nullptr;
  float* B_dev = nullptr;
  float* C_dev = nullptr;

  printf("reading data file ...\n");
  readMtx<float>(argv[1], row_indices, col_indices, values, A_nrows, A_ncols, nnz);

  const int tile_row = atoi(argv[2]);
  const int repeat = atoi(argv[3]);

  A_data = (float *)malloc(nnz*sizeof(A_data[0]));
  A_indptr = (int *)malloc((A_nrows+1)*sizeof(A_indptr[0]));
  A_indices = (int *)malloc(nnz*sizeof(A_indices[0]));
  B = (float *)malloc((max_ncols*A_ncols)*sizeof(B[0]));

  if ( !A_data || !A_indices || !A_indptr || !B ) {
    CLEANUP("Host malloc failed\n");
    return 1;
  }

#ifdef VALIDATE
  C = (float *)malloc((A_nrows*max_ncols)*sizeof(C[0]));
  golden = (float *)malloc((A_nrows*max_ncols)*sizeof(golden[0]));
  if (!C || !golden) {
    CLEANUP("Host malloc failed\n");
    return 1;
  }
#endif

  /* format conversation COO -> CSR */
  for (int i=0; i<A_nrows+1; i++) {
    A_indptr[i] = 0;
  }
  for (int n=0; n<nnz; n++) {
    int row = row_indices[n];
    if (row>=A_nrows) fprintf(stderr, "out of bound row\n");
    A_indptr[row+1]++;
  }
  for (int n=1; n<A_nrows+1; n++) {
    A_indptr[n] += A_indptr[n-1];
  }
  for (int n=0; n<nnz; n++) {
    int ptr = A_indptr[row_indices[n]];
    if (col_indices[n]>A_ncols) fprintf(stderr, "out of bound column\n");
    A_indices[ptr] = col_indices[n];
    // A_data[ptr] = values[n];
    A_data[ptr] = 1;
    ptr++;
    A_indptr[row_indices[n]]=ptr;
  }
  for (int n=A_nrows-1; n>0; n--) {
    A_indptr[n] = A_indptr[n-1];
  }
  A_indptr[0] = 0; // COO->CSR finish

  printf("read file ok. N=%d nnz=%d\n", A_nrows, nnz);

  /* random assign */
  srand(123);
  for (int i=0; i<max_ncols*A_ncols; i++)
    B[i] = float(rand()%100 - 50)/100;

#ifdef VALIDATE
  for (int i=0; i<A_nrows; i++) {
    for (int k=0; k<max_ncols; k++) {
      float acc = 0.f;
      for (int ptr=A_indptr[i]; ptr<A_indptr[i+1]; ptr++) {
        acc += A_data[ptr]*B[(max_ncols*A_indices[ptr]+k)];
      }
      golden[(max_ncols*i+k)] = acc;
    }
  }
#endif

  // allocate device memory 
  cudaError_t cudaStat1, cudaStat2, cudaStat3, cudaStat4, cudaStat5;
  cudaStat1 = cudaMalloc((void**)&A_indptr_dev, (A_nrows+1)*sizeof(A_indptr_dev[0]));
  cudaStat2 = cudaMalloc((void**)&A_indices_dev, nnz*sizeof(A_indices_dev[0]));
  cudaStat3 = cudaMalloc((void**)&A_data_dev, nnz*sizeof(A_data_dev[0]));
  cudaStat4 = cudaMalloc((void**)&B_dev, max_ncols*A_ncols*sizeof(B_dev[0]));
  cudaStat5 = cudaMalloc((void**)&C_dev, max_ncols*A_nrows*sizeof(C_dev[0]));
  if ((cudaStat1 != cudaSuccess) || (cudaStat2 != cudaSuccess) || 
      (cudaStat3 != cudaSuccess) || (cudaStat4 != cudaSuccess) ||
      (cudaStat5 != cudaSuccess)) CLEANUP("device memory allocation failed");

  checkCudaError(cudaMemcpy(A_indptr_dev, A_indptr, (A_nrows+1)*sizeof(A_indptr_dev[0]), cudaMemcpyHostToDevice));
  checkCudaError(cudaMemcpy(A_indices_dev, A_indices, nnz*sizeof(A_indices_dev[0]), cudaMemcpyHostToDevice));
  checkCudaError(cudaMemcpy(A_data_dev, A_data, nnz*sizeof(A_data_dev[0]), cudaMemcpyHostToDevice));
  checkCudaError(cudaMemcpy(B_dev, B, max_ncols*A_ncols*sizeof(B_dev[0]), cudaMemcpyHostToDevice));

  // execute spmm
  bool ok = true;
  for (B_ncols=256; B_ncols<=max_ncols; B_ncols *= 2) {
    NEXT_METHOD:
    for (int method=1; method<5; method++) {
      checkCudaError(cudaMemset((void*)C_dev, 0, A_nrows*B_ncols*sizeof(C_dev[0])));

      cudaDeviceSynchronize();
      auto start = std::chrono::steady_clock::now();

      for (int i=0; i<repeat; i++)
        spmmWrapper(method, tile_row,  A_nrows, B_ncols, A_indptr_dev,
                    A_indices_dev, A_data_dev, B_dev, C_dev);

      cudaDeviceSynchronize();
      auto end = std::chrono::steady_clock::now();
      auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
      printf("Average kernel (method %d) execution time %f (us)\n", method, (time * 1e-3f) / repeat);

      checkCudaError(cudaMemcpy(C, C_dev, A_nrows*B_ncols*sizeof(C[0]), cudaMemcpyDeviceToHost));
      #ifdef VALIDATE
      for (int i=0; i<A_nrows; i++) 
        for (int j=0; j<B_ncols; j++) 
          if ( fabs((C[(i*B_ncols+j)] - golden[(i*B_ncols+j)])) > 1e-2 ) {
            printf("b_ncols %d kernel method %d: results mismatch %f %f\n",
                    B_ncols, method, C[(i*B_ncols+j)], golden[(i*B_ncols+j)]);
            ok = false;
            goto NEXT_METHOD;
          }
      #endif
    }
  }

  CLEANUP("");
  printf("%s\n", ok ? "PASS" : "FAIL");
  
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/5: mmio.hpp
// RELATIVE PATH: util/mmio.hpp
////////////////////////////////////////////////////////////////////////////////

/* 
*   Matrix Market I/O library for ANSI C
*
*   See http://math.nist.gov/MatrixMarket for details.
*
*
*/

#ifndef MM_IO_HPP
#define MM_IO_HPP

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cctype>

#define MM_MAX_LINE_LENGTH 1025
#define MatrixMarketBanner "%%MatrixMarket"
#define MM_MAX_TOKEN_LENGTH 64

typedef char MM_typecode[4];

char *mm_typecode_to_str(MM_typecode matcode);

int mm_read_banner(FILE *f, MM_typecode *matcode);
int mm_read_mtx_crd_size(FILE *f, int *M, int *N, int *nz);
int mm_read_mtx_array_size(FILE *f, int *M, int *N);

int mm_write_banner(FILE *f, MM_typecode matcode);
int mm_write_mtx_crd_size(FILE *f, int M, int N, int nz);
int mm_write_mtx_array_size(FILE *f, int M, int N);


/********************* MM_typecode query fucntions ***************************/

#define mm_is_matrix(typecode)  ((typecode)[0]=='M')

#define mm_is_sparse(typecode)  ((typecode)[1]=='C')
#define mm_is_coordinate(typecode)((typecode)[1]=='C')
#define mm_is_dense(typecode) ((typecode)[1]=='A')
#define mm_is_array(typecode) ((typecode)[1]=='A')

#define mm_is_complex(typecode) ((typecode)[2]=='C')
#define mm_is_real(typecode)    ((typecode)[2]=='R')
#define mm_is_pattern(typecode) ((typecode)[2]=='P')
#define mm_is_integer(typecode) ((typecode)[2]=='I')

#define mm_is_symmetric(typecode)((typecode)[3]=='S')
#define mm_is_general(typecode) ((typecode)[3]=='G')
#define mm_is_skew(typecode)  ((typecode)[3]=='K')
#define mm_is_hermitian(typecode)((typecode)[3]=='H')

int mm_is_valid(MM_typecode matcode);   /* too complex for a macro */


/********************* MM_typecode modify fucntions ***************************/

#define mm_set_matrix(typecode) ((*typecode)[0]='M')
#define mm_set_coordinate(typecode) ((*typecode)[1]='C')
#define mm_set_array(typecode)  ((*typecode)[1]='A')
#define mm_set_dense(typecode)  mm_set_array(typecode)
#define mm_set_sparse(typecode) mm_set_coordinate(typecode)

#define mm_set_complex(typecode)((*typecode)[2]='C')
#define mm_set_real(typecode) ((*typecode)[2]='R')
#define mm_set_pattern(typecode)((*typecode)[2]='P')
#define mm_set_integer(typecode)((*typecode)[2]='I')


#define mm_set_symmetric(typecode)((*typecode)[3]='S')
#define mm_set_general(typecode)((*typecode)[3]='G')
#define mm_set_skew(typecode) ((*typecode)[3]='K')
#define mm_set_hermitian(typecode)((*typecode)[3]='H')

#define mm_clear_typecode(typecode) ((*typecode)[0]=(*typecode)[1]= \
                  (*typecode)[2]=' ',(*typecode)[3]='G')

#define mm_initialize_typecode(typecode) mm_clear_typecode(typecode)


/********************* Matrix Market error codes ***************************/


#define MM_COULD_NOT_READ_FILE  11
#define MM_PREMATURE_EOF    12
#define MM_NOT_MTX        13
#define MM_NO_HEADER      14
#define MM_UNSUPPORTED_TYPE   15
#define MM_LINE_TOO_LONG    16
#define MM_COULD_NOT_WRITE_FILE 17


/******************** Matrix Market internal definitions ********************

   MM_matrix_typecode: 4-character sequence

            ojbect    sparse/     data        storage 
                  dense       type        scheme

   string position:  [0]        [1]     [2]         [3]

   Matrix typecode:  M(atrix)  C(oord)    R(eal)    G(eneral)
                    A(array)  C(omplex)   H(ermitian)
                      P(attern)   S(ymmetric)
                        I(nteger) K(kew)

 ***********************************************************************/

#define MM_MTX_STR    "matrix"
#define MM_ARRAY_STR  "array"
#define MM_DENSE_STR  "array"
#define MM_COORDINATE_STR "coordinate" 
#define MM_SPARSE_STR "coordinate"
#define MM_COMPLEX_STR  "complex"
#define MM_REAL_STR   "real"
#define MM_INT_STR    "integer"
#define MM_GENERAL_STR  "general"
#define MM_SYMM_STR   "symmetric"
#define MM_HERM_STR   "hermitian"
#define MM_SKEW_STR   "skew-symmetric"
#define MM_PATTERN_STR  "pattern"


/*  high level routines */

int mm_write_mtx_crd(char fname[], int M, int N, int nz, int I[], int J[],
     double val[], MM_typecode matcode);
int mm_read_mtx_crd_data(FILE *f, int M, int N, int nz, int I[], int J[],
    double val[], MM_typecode matcode);
int mm_read_mtx_crd_entry(FILE *f, int *I, int *J, double *real, double *img,
      MM_typecode matcode);

int mm_read_unsymmetric_sparse(const char *fname, int *M_, int *N_, int *nz_,
                double **val_, int **I_, int **J_);

int mm_read_unsymmetric_sparse(const char *fname, int *M_, int *N_, int *nz_,
                double **val_, int **I_, int **J_)
{
    FILE *f;
    MM_typecode matcode;
    int M, N, nz;
    int i;
    double *val;
    int *I, *J;
 
    if ((f = fopen(fname, "r")) == NULL)
            return -1;
 
 
    if (mm_read_banner(f, &matcode) != 0)
    {
        printf("mm_read_unsymetric: Could not process Matrix Market banner ");
        printf(" in file [%s]\n", fname);
        return -1;
    }
 
 
 
    if ( !(mm_is_real(matcode) && mm_is_matrix(matcode) &&
            mm_is_sparse(matcode)))
    {
        fprintf(stderr, "Sorry, this application does not support ");
        fprintf(stderr, "Market Market type: [%s]\n",
                mm_typecode_to_str(matcode));
        return -1;
    }
 
    /* find out size of sparse matrix: M, N, nz .... */
 
    if (mm_read_mtx_crd_size(f, &M, &N, &nz) !=0)
    {
        fprintf(stderr, "read_unsymmetric_sparse(): could not parse matrix size.\n");
        return -1;
    }
 
    *M_ = M;
    *N_ = N;
    *nz_ = nz;
 
    /* reseve memory for matrices */
 
    I = (int *) malloc(nz * sizeof(int));
    J = (int *) malloc(nz * sizeof(int));
    val = (double *) malloc(nz * sizeof(double));
 
    *val_ = val;
    *I_ = I;
    *J_ = J;
 
    /* NOTE: when reading in doubles, ANSI C requires the use of the "l"  */
    /*   specifier as in "%lg", "%lf", "%le", otherwise errors will occur */
    /*  (ANSI C X3.159-1989, Sec. 4.9.6.2, p. 136 lines 13-15)            */
 
    for (i=0; i<nz; i++)
    {
        int u = fscanf(f, "%d %d %lg\n", &I[i], &J[i], &val[i]);
        I[i]--;  /* adjust from 1-based to 0-based */
        J[i]--;
    }
    fclose(f);
 
    return 0;
}

int mm_is_valid(MM_typecode matcode)
{
    if (!mm_is_matrix(matcode)) return 0;
    if (mm_is_dense(matcode) && mm_is_pattern(matcode)) return 0;
    if (mm_is_real(matcode) && mm_is_hermitian(matcode)) return 0;
    if (mm_is_pattern(matcode) && (mm_is_hermitian(matcode) || 
                mm_is_skew(matcode))) return 0;
    return 1;
}

int mm_read_banner(FILE *f, MM_typecode *matcode)
{
    char line[MM_MAX_LINE_LENGTH];
    char banner[MM_MAX_TOKEN_LENGTH];
    char mtx[MM_MAX_TOKEN_LENGTH]; 
    char crd[MM_MAX_TOKEN_LENGTH];
    char data_type[MM_MAX_TOKEN_LENGTH];
    char storage_scheme[MM_MAX_TOKEN_LENGTH];
    char *p;


    mm_clear_typecode(matcode);  

    if (fgets(line, MM_MAX_LINE_LENGTH, f) == NULL) 
        return MM_PREMATURE_EOF;

    if (sscanf(line, "%s %s %s %s %s", banner, mtx, crd, data_type, 
        storage_scheme) != 5)
        return MM_PREMATURE_EOF;

    for (p=mtx; *p!='\0'; *p=tolower(*p),p++);  /* convert to lower case */
    for (p=crd; *p!='\0'; *p=tolower(*p),p++);  
    for (p=data_type; *p!='\0'; *p=tolower(*p),p++);
    for (p=storage_scheme; *p!='\0'; *p=tolower(*p),p++);

    /* check for banner */
    if (strncmp(banner, MatrixMarketBanner, strlen(MatrixMarketBanner)) != 0)
        return MM_NO_HEADER;

    /* first field should be "mtx" */
    if (strcmp(mtx, MM_MTX_STR) != 0)
        return  MM_UNSUPPORTED_TYPE;
    mm_set_matrix(matcode);


    /* second field describes whether this is a sparse matrix (in coordinate
            storgae) or a dense array */


    if (strcmp(crd, MM_SPARSE_STR) == 0)
        mm_set_sparse(matcode);
    else
    if (strcmp(crd, MM_DENSE_STR) == 0)
            mm_set_dense(matcode);
    else
        return MM_UNSUPPORTED_TYPE;
    

    /* third field */

    if (strcmp(data_type, MM_REAL_STR) == 0)
        mm_set_real(matcode);
    else
    if (strcmp(data_type, MM_COMPLEX_STR) == 0)
        mm_set_complex(matcode);
    else
    if (strcmp(data_type, MM_PATTERN_STR) == 0)
        mm_set_pattern(matcode);
    else
    if (strcmp(data_type, MM_INT_STR) == 0)
        mm_set_integer(matcode);
    else
        return MM_UNSUPPORTED_TYPE;
    

    /* fourth field */

    if (strcmp(storage_scheme, MM_GENERAL_STR) == 0)
        mm_set_general(matcode);
    else
    if (strcmp(storage_scheme, MM_SYMM_STR) == 0)
        mm_set_symmetric(matcode);
    else
    if (strcmp(storage_scheme, MM_HERM_STR) == 0)
        mm_set_hermitian(matcode);
    else
    if (strcmp(storage_scheme, MM_SKEW_STR) == 0)
        mm_set_skew(matcode);
    else
        return MM_UNSUPPORTED_TYPE;
        

    return 0;
}

int mm_write_mtx_crd_size(FILE *f, int M, int N, int nz)
{
    if (fprintf(f, "%d %d %d\n", M, N, nz) != 3)
        return MM_COULD_NOT_WRITE_FILE;
    else 
        return 0;
}

int mm_read_mtx_crd_size(FILE *f, int *M, int *N, int *nz )
{
    char line[MM_MAX_LINE_LENGTH];
    int num_items_read;

    /* set return null parameter values, in case we exit with errors */
    *M = *N = *nz = 0;

    /* now continue scanning until you reach the end-of-comments */
    do 
    {
        if (fgets(line,MM_MAX_LINE_LENGTH,f) == NULL) 
            return MM_PREMATURE_EOF;
    }while (line[0] == '%');

    /* line[] is either blank or has M,N, nz */
    if (sscanf(line, "%d %d %d", M, N, nz) == 3)
        return 0;
        
    else
    do
    { 
        num_items_read = fscanf(f, "%d %d %d", M, N, nz); 
        if (num_items_read == EOF) return MM_PREMATURE_EOF;
    }
    while (num_items_read != 3);

    return 0;
}


int mm_read_mtx_array_size(FILE *f, int *M, int *N)
{
    char line[MM_MAX_LINE_LENGTH];
    int num_items_read;
    /* set return null parameter values, in case we exit with errors */
    *M = *N = 0;
  
    /* now continue scanning until you reach the end-of-comments */
    do 
    {
        if (fgets(line,MM_MAX_LINE_LENGTH,f) == NULL) 
            return MM_PREMATURE_EOF;
    }while (line[0] == '%');

    /* line[] is either blank or has M,N, nz */
    if (sscanf(line, "%d %d", M, N) == 2)
        return 0;
        
    else /* we have a blank line */
    do
    { 
        num_items_read = fscanf(f, "%d %d", M, N); 
        if (num_items_read == EOF) return MM_PREMATURE_EOF;
    }
    while (num_items_read != 2);

    return 0;
}

int mm_write_mtx_array_size(FILE *f, int M, int N)
{
    if (fprintf(f, "%d %d\n", M, N) != 2)
        return MM_COULD_NOT_WRITE_FILE;
    else 
        return 0;
}



/*-------------------------------------------------------------------------*/

/******************************************************************/
/* use when I[], J[], and val[]J, and val[] are already allocated */
/******************************************************************/

int mm_read_mtx_crd_data(FILE *f, int M, int N, int nz, int I[], int J[],
        double val[], MM_typecode matcode)
{
    int i;
    if (mm_is_complex(matcode))
    {
        for (i=0; i<nz; i++)
            if (fscanf(f, "%d %d %lg %lg", &I[i], &J[i], &val[2*i], &val[2*i+1])
                != 4) return MM_PREMATURE_EOF;
    }
    else if (mm_is_real(matcode))
    {
        for (i=0; i<nz; i++)
        {
            if (fscanf(f, "%d %d %lg\n", &I[i], &J[i], &val[i])
                != 3) return MM_PREMATURE_EOF;

        }
    }

    else if (mm_is_pattern(matcode))
    {
        for (i=0; i<nz; i++)
            if (fscanf(f, "%d %d", &I[i], &J[i])
                != 2) return MM_PREMATURE_EOF;
    }
    else
        return MM_UNSUPPORTED_TYPE;

    return 0;
        
}

int mm_read_mtx_crd_entry(FILE *f, int *I, int *J,
        double *real, double *imag, MM_typecode matcode)
{
    if (mm_is_complex(matcode))
    {
            if (fscanf(f, "%d %d %lg %lg", I, J, real, imag)
                != 4) return MM_PREMATURE_EOF;
    }
    else if (mm_is_real(matcode))
    {
            if (fscanf(f, "%d %d %lg\n", I, J, real)
                != 3) return MM_PREMATURE_EOF;

    }

    else if (mm_is_pattern(matcode))
    {
            if (fscanf(f, "%d %d", I, J) != 2) return MM_PREMATURE_EOF;
    }
    else
        return MM_UNSUPPORTED_TYPE;

    return 0;
        
}


/************************************************************************
    mm_read_mtx_crd()  fills M, N, nz, array of values, and return
                        type code, e.g. 'MCRS'

                        if matrix is complex, values[] is of size 2*nz,
                            (nz pairs of real/imaginary values)
************************************************************************/

int mm_read_mtx_crd(char *fname, int *M, int *N, int *nz, int **I, int **J, 
        double **val, MM_typecode *matcode)
{
    int ret_code;
    FILE *f;

    if (strcmp(fname, "stdin") == 0) f=stdin;
    else
    if ((f = fopen(fname, "r")) == NULL)
        return MM_COULD_NOT_READ_FILE;


    if ((ret_code = mm_read_banner(f, matcode)) != 0)
        return ret_code;

    if (!(mm_is_valid(*matcode) && mm_is_sparse(*matcode) && 
            mm_is_matrix(*matcode)))
        return MM_UNSUPPORTED_TYPE;

    if ((ret_code = mm_read_mtx_crd_size(f, M, N, nz)) != 0)
        return ret_code;


    *I = (int *)  malloc(*nz * sizeof(int));
    *J = (int *)  malloc(*nz * sizeof(int));
    *val = NULL;

    if (mm_is_complex(*matcode))
    {
        *val = (double *) malloc(*nz * 2 * sizeof(double));
        ret_code = mm_read_mtx_crd_data(f, *M, *N, *nz, *I, *J, *val, 
                *matcode);
        if (ret_code != 0) return ret_code;
    }
    else if (mm_is_real(*matcode))
    {
        *val = (double *) malloc(*nz * sizeof(double));
        ret_code = mm_read_mtx_crd_data(f, *M, *N, *nz, *I, *J, *val, 
                *matcode);
        if (ret_code != 0) return ret_code;
    }

    else if (mm_is_pattern(*matcode))
    {
        ret_code = mm_read_mtx_crd_data(f, *M, *N, *nz, *I, *J, *val, 
                *matcode);
        if (ret_code != 0) return ret_code;
    }

    if (f != stdin) fclose(f);
    return 0;
}

int mm_write_banner(FILE *f, MM_typecode matcode)
{
    char *str = mm_typecode_to_str(matcode);
    int ret_code;

    ret_code = fprintf(f, "%s %s\n", MatrixMarketBanner, str);
    free(str);
    if (ret_code !=2 )
        return MM_COULD_NOT_WRITE_FILE;
    else
        return 0;
}

int mm_write_mtx_crd(char fname[], int M, int N, int nz, int I[], int J[],
        double val[], MM_typecode matcode)
{
    FILE *f;
    int i;

    if (strcmp(fname, "stdout") == 0) 
        f = stdout;
    else
    if ((f = fopen(fname, "w")) == NULL)
        return MM_COULD_NOT_WRITE_FILE;
    
    /* print banner followed by typecode */
    fprintf(f, "%s ", MatrixMarketBanner);
    fprintf(f, "%s\n", mm_typecode_to_str(matcode));

    /* print matrix sizes and nonzeros */
    fprintf(f, "%d %d %d\n", M, N, nz);

    /* print values */
    if (mm_is_pattern(matcode))
        for (i=0; i<nz; i++)
            fprintf(f, "%d %d\n", I[i], J[i]);
    else
    if (mm_is_real(matcode))
        for (i=0; i<nz; i++)
            fprintf(f, "%d %d %20.16g\n", I[i], J[i], val[i]);
    else
    if (mm_is_complex(matcode))
        for (i=0; i<nz; i++)
            fprintf(f, "%d %d %20.16g %20.16g\n", I[i], J[i], val[2*i], 
                        val[2*i+1]);
    else
    {
        if (f != stdout) fclose(f);
        return MM_UNSUPPORTED_TYPE;
    }

    if (f !=stdout) fclose(f);

    return 0;
}
  

/**
*  Create a new copy of a string s.  mm_strdup() is a common routine, but
*  not part of ANSI C, so it is included here.  Used by mm_typecode_to_str().
*
*/
char *mm_strdup(const char *s)
{
  int len = strlen(s);
  char *s2 = (char *) malloc((len+1)*sizeof(char));
  return strcpy(s2, s);
}

char  *mm_typecode_to_str(MM_typecode matcode)
{
    char buffer[MM_MAX_LINE_LENGTH];
    char const *types[4];
    char *mm_strdup(const char *);

    /* check for MTX type */
    if (mm_is_matrix(matcode)) 
        types[0] = MM_MTX_STR;

    /* check for CRD or ARR matrix */
    if (mm_is_sparse(matcode))
        types[1] = MM_SPARSE_STR;
    else
    if (mm_is_dense(matcode))
        types[1] = MM_DENSE_STR;
    else
        return NULL;

    /* check for element data type */
    if (mm_is_real(matcode))
        types[2] = MM_REAL_STR;
    else
    if (mm_is_complex(matcode))
        types[2] = MM_COMPLEX_STR;
    else
    if (mm_is_pattern(matcode))
        types[2] = MM_PATTERN_STR;
    else
    if (mm_is_integer(matcode))
        types[2] = MM_INT_STR;
    else
        return NULL;


    /* check for symmetry type */
    if (mm_is_general(matcode))
        types[3] = MM_GENERAL_STR;
    else
    if (mm_is_symmetric(matcode))
        types[3] = MM_SYMM_STR;
    else 
    if (mm_is_hermitian(matcode))
        types[3] = MM_HERM_STR;
    else 
    if (mm_is_skew(matcode))
        types[3] = MM_SKEW_STR;
    else
        return NULL;

    sprintf(buffer,"%s %s %s %s", types[0], types[1], types[2], types[3]);
    return mm_strdup(buffer);

}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/5: util.hpp
// RELATIVE PATH: util/util.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef GRB_UTIL_HPP
#define GRB_UTIL_HPP

#include <vector>
#include <iostream>
#include <typeinfo>
#include <cstdio>
#include <tuple>
#include <algorithm>
#include <sys/resource.h>
#include <sys/time.h>
#include <string>

#include <boost/program_options.hpp>

#include "mmio.hpp"
// #include "graphblas/types.hpp"

// Utility functions

namespace po = boost::program_options;

// void parseArgs( int argc, char**argv, po::variables_map& vm ) {
//   // Declare the supported options
//   po::options_description desc("Allowed options");
//   desc.add_options()
//     ("help", "produce help message")
//     ("ta", po::value<int>()->default_value(32), "threads per A row")
//     ("tb", po::value<int>()->default_value(32), "B slab width")
//     ("nt", po::value<int>()->default_value(128), "threads per block")
//     // ("BM", po::value<int>()->default_value(4), "number of row in output each block computes")
//     // ("BN", po::value<int>()->default_value(128),"number of columns in output each block computes")
//     // ("TN", po::value<int>()->default_value(64), "blockDim.x")
//     ("mode", po::value<std::string>()->default_value("fixedrow"), 
//        "row or column")
//     ("split", po::value<bool>()->default_value(false), 
//        "split spgemm computation")
//     ("iter", po::value<int>()->default_value(1000), "number of iterations")
//     ("device", po::value<int>()->default_value(0), "GPU device number")
//     ("nrows", po::value<int>()->default_value(100), "number of dense rows in A")
//     ("ncols", po::value<int>()->default_value(100), "number of dense cols in A")
//     ("max_ncols", po::value<int>()->default_value(64), "number of columns in B")
//     ("dense", po::value<int>()->default_value(1), "number of rows in dense")
//     ("debug", po::value<bool>()->default_value(false), "debug on")
//   ;

//   po::store(po::parse_command_line(argc, argv, desc), vm);
//   po::notify(vm);

//   // Note: No help message is produced if Boost Unittest Framework is also used
//   if( vm.count("help") ) {
//     std::cout << desc << "\n";
//     return;
//   }
// }

template<typename T>
bool compare(const std::tuple<int,
                              int,
                              T,
                              int> &lhs, 
             const std::tuple<int,
                              int,
                              T,
                              int> &rhs)
{
  int a = std::get<0>(lhs);
  int b = std::get<0>(rhs);
  int c = std::get<1>(lhs);
  int d = std::get<1>(rhs);
  if( a==b ) return c < d;
  else return a < b;
}

template<typename T>
void customSort( std::vector<int>& row_indices,
                 std::vector<int>& col_indices,
                 std::vector<T>& values )
{
  int nvals = row_indices.size();
  std::vector<std::tuple<int,
                         int,
                         T,
                         int> > my_tuple;

  for(int i=0;i<nvals;++i){
    my_tuple.push_back(std::make_tuple( row_indices[i], col_indices[i], 
                values[i], i));
  }
  std::sort( my_tuple.begin(), my_tuple.end(), compare<T> );
    
  std::vector<int> v1 = row_indices;
  std::vector<int> v2 = col_indices;
  std::vector<T>                v3 = values;

  for(int i=0;i<nvals;++i){
    int index= std::get<3>(my_tuple[i]);
    row_indices[i] = v1[index];
    col_indices[i] = v2[index];
    values[i]      = v3[index];
  }
}

template<typename T, typename mtxT>
void readTuples( std::vector<int>& row_indices,
                 std::vector<int>& col_indices,
                 std::vector<T>& values,
                 const int nvals,
                 FILE* f)
{
  int row_ind, col_ind;
  T value;
  mtxT raw_value;
  char type_str[3];
  type_str[0] = '%';
  if( typeid(mtxT)==typeid(int) )
    type_str[1] = 'd';
  else if( typeid(mtxT)==typeid(float) )
    type_str[1] = 'f';

  // Currently checks if there are fewer rows than promised
  // Could add check for edges in diagonal of adjacency matrix
  for( int i=0; i<nvals; i++ ) {
    if( fscanf(f, "%d", &row_ind)==EOF ) {
      std::cout << "Error: not enough rows in mtx file.\n";
      return;
    } else {
      int u = fscanf(f, "%d", &col_ind);

      // Convert 1-based indexing MTX to 0-based indexing C++
      row_indices.push_back(row_ind-1);
      col_indices.push_back(col_ind-1);

      u = fscanf(f, type_str, &raw_value);
      value = (T) raw_value;

      values.push_back(value);
      //std::cout << value << std::endl;
      //std::cout << "The first row is " << row_ind-1 << " " <<  col_ind-1
      //<< std::endl;

      // Finds max csr row.
      /*int csr_max = 0;
      int csr_current = 0;
      int csr_row = 0;
      int csr_first = 0;

      if( i!=0 ) {
        if( col_ind-1==0 ) csr_first++;
        if( col_ind-1==col_indices[i-1] )
          csr_current++;
        else {
          csr_current++;
          if( csr_current > csr_max ) {
            csr_max = csr_current;
            csr_current = 0;
            //csr_row = row_indices[i-1];
          } else
            csr_current = 0;
        }
      }*/
  }}
  //std::cout << "The biggest row was " << csr_row << " with " << csr_max << 
  //" elements.\n";
  //std::cout << "The first row has " << csr_first << " elements.\n";
}

template<typename T>
void readTuples( std::vector<int>& row_indices,
                 std::vector<int>& col_indices,
                 std::vector<T>& values,
                 const int nvals,
                 FILE* f)
{
  int row_ind, col_ind;
  T value = (T) 1.0;

  // Currently checks if there are fewer rows than promised
  // Could add check for edges in diagonal of adjacency matrix
  for( int i=0; i<nvals; i++ ) {
    if( fscanf(f, "%d", &row_ind)==EOF ) {
      std::cout << "Error: not enough rows in mtx file.\n";
      return;
    } else {
      int u = fscanf(f, "%d", &col_ind);

      // Convert 1-based indexing MTX to 0-based indexing C++
      row_indices.push_back(row_ind-1);
      col_indices.push_back(col_ind-1);
      values.push_back(value);

      // Finds max csr row.
      /*int csr_max = 0;
      int csr_current = 0;
      int csr_row = 0;
      int csr_first = 0;

      if( i!=0 ) {
        if( col_ind-1==0 ) csr_first++;
        if( col_ind-1==col_indices[i-1] )
          csr_current++;
        else {
          csr_current++;
          if( csr_current > csr_max ) {
            csr_max = csr_current;
            csr_current = 0;
            csr_row = row_indices[i-1];
          } else
            csr_current = 0;
        }
      }*/
  }}
  //std::cout << "The biggest row was " << csr_row << " with " << csr_max << 
  //" elements.\n";
  //std::cout << "The first row has " << csr_first << " elements.\n";
}

template<typename T>
void makeSymmetric( std::vector<int>& row_indices, 
                    std::vector<int>& col_indices,
                    std::vector<T>& values, 
                    int& nvals,
                    bool remove_self_loops=true ) {
  //std::cout << nvals << std::endl;

  for( int i=0; i<nvals; i++ ) {
    if( col_indices[i] != row_indices[i] ) {
      row_indices.push_back( col_indices[i] );
      col_indices.push_back( row_indices[i] );
      values.push_back( values[i] );
    }
  }

  nvals = row_indices.size();
  //std::cout << nvals << std::endl;

  // Sort
  customSort<T>( row_indices, col_indices, values );

  int curr = col_indices[0];
  int last;
  int curr_row = row_indices[0];
  int last_row;

  for( int i=0; i<nvals; i++ ) {
    last = curr;
    last_row = curr_row;
    curr = col_indices[i];
    curr_row = row_indices[i];

    // Self-loops (TODO: make self-loops contingent on whether we 
    // are doing graph algorithm or matrix multiplication)
    if( remove_self_loops && curr_row == curr )
      col_indices[i] = -1;

  // Duplicates
    // if( curr == last && curr_row == last_row ) {
    if ( i>0 && curr==last && curr_row==last_row ) {
      //printf("Curr: %d, Last: %d, Curr_row: %d, Last_row: %d\n", curr, last, 
    //  curr_row, last_row );
      col_indices[i] = -1;
  }}

  int shift = 0;

  // Remove self-loops and duplicates marked -1.
  int back = 0;
  for( int i=0; i+shift<nvals; i++ ) {
    if(col_indices[i] == -1) {
      for( ; back<=nvals; shift++ ) {
        back = i+shift;
        if( col_indices[back] != -1 ) {
          col_indices[i] = col_indices[back];
          row_indices[i] = row_indices[back];
          col_indices[back] = -1;
          break;
  }}}}

  nvals = nvals-shift;
  row_indices.resize(nvals);
  col_indices.resize(nvals);
  //std::cout << nvals << std::endl;
  values.resize(nvals);
}

template<typename T>
int readMtx( const char *fname,
             std::vector<int>& row_indices,
             std::vector<int>& col_indices,
             std::vector<T>& values,
             int& nrows,
             int& ncols,
             int& nvals)
            //  const bool DEBUG )
{
  int ret_code;
  MM_typecode matcode;
  FILE *f;

  if ((f = fopen(fname, "r")) == NULL) {
    printf( "File %s not found", fname );
    exit(1);
  }

  // Read MTX banner
  if (mm_read_banner(f, &matcode) != 0) {
    printf("Could not process Matrix Market banner.\n");
    exit(1);
  }

  // Read MTX Size
  if ((ret_code = mm_read_mtx_crd_size(f, &nrows, &ncols, &nvals)) !=0)
    exit(1);

  if (mm_is_integer(matcode))
    readTuples<T, int>( row_indices, col_indices, values, nvals, f );
  else if (mm_is_real(matcode))
    readTuples<T, float>( row_indices, col_indices, values, nvals, f );
  else if (mm_is_pattern(matcode))
    readTuples<T>( row_indices, col_indices, values, nvals, f );

  // If graph is symmetric, replicate it out in memory
  if( mm_is_symmetric(matcode) )
  // If user wants to treat MTX as a directed graph
  //if( undirected )
    makeSymmetric<T>( row_indices, col_indices, values, nvals);
  customSort<T>( row_indices, col_indices, values );

  // if( DEBUG ) mm_write_banner(stdout, matcode);
  // if( DEBUG ) mm_write_mtx_crd_size(stdout, nrows, ncols, nvals);

  return ret_code; //TODO: parse ret_code
}

template<typename T>
void printArray( const char* str, const T *array, int length=40 )
{
  if( length>40 ) length=40;
  std::cout << str << ":\n";
  for( int i=0;i<length;i++ )
    std::cout << "[" << i << "]:" << array[i] << " ";
  std::cout << "\n";
}

template<typename T>
void printArray( const char* str, std::vector<T>& array, int length=40 )
{
  if( length>40 ) length=40;
  std::cout << str << ":\n";
  for( int i=0;i<length;i++ )
    std::cout << "[" << i << "]:" << array[i] << " ";
  std::cout << "\n";
}

#endif  // GRB_UTIL_HPP


