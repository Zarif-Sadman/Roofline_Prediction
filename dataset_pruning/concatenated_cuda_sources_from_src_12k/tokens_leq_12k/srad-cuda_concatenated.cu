================================================================================
PROGRAM: srad-cuda
SOURCE FILES: 12
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/12: compress_kernel.cu
// RELATIVE PATH: srad-cuda/compress_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// statistical kernel
__global__ void compress(  const long d_Ne, fp *d_I)
{
  int bx = blockIdx.x;                      // get current horizontal block index
  int tx = threadIdx.x;                     // get current horizontal thread index
  int ei = (bx*NUMBER_THREADS)+tx;          // unique thread id, more threads than actual elements !!!

  // copy input to output & log uncompress
  if(ei<d_Ne){                              // do only for the number of elements, omit extra threads

    d_I[ei] = log(d_I[ei])*(fp)255;             // exponentiate input IMAGE and copy to output image

  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/12: extract_kernel.cu
// RELATIVE PATH: srad-cuda/extract_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// statistical kernel
__global__ void extract(const  long d_Ne, fp *d_I)
{ 

  // indexes
  int bx = blockIdx.x;                      // get current horizontal block index
  int tx = threadIdx.x;                     // get current horizontal thread index
  int ei = (bx*NUMBER_THREADS)+tx;          // unique thread id, more threads than actual elements !!!

  // copy input to output & log uncompress
  if(ei<d_Ne){                              // do only for the number of elements, omit extra threads

    d_I[ei] = exp(d_I[ei]/(fp)255);             // exponentiate input IMAGE and copy to output image

  }

}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/12: graphics.c
// RELATIVE PATH: srad-cuda/graphics.c
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>

//  WRITE FUNCTION

void write_graphics(
    const char* filename,
    fp* input, 
    int data_rows, 
    int data_cols, 
    int major,
    int data_range){

  //================================================================================80
  //  VARIABLES
  //================================================================================80

  FILE* fid;
  int i, j;

  //================================================================================80
  //  CREATE/OPEN FILE FOR WRITING
  //================================================================================80

  fid = fopen(filename, "w");
  if( fid == NULL ){
    printf( "The file was not created/opened for writing\n" );
    return;
  }

  //================================================================================80
  //  WRITE PGM FILE HEADER
  //================================================================================80

  fprintf(fid, "P2\n");
  fprintf(fid, "%d %d\n", data_cols, data_rows);
  fprintf(fid, "%d\n", data_range);

  //================================================================================80
  //  WRITE VALUES TO THE FILE
  //================================================================================80

  // if matrix is saved row major in memory (C)
  if(major==0){
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%d ", (int)input[i*data_cols+j]);
      }
      fprintf(fid, "\n");
    }
  }
  // if matrix is saved column major in memory (MATLAB)
  else{
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%d ", (int)input[j*data_rows+i]);
      }
      fprintf(fid, "\n");
    }
  }

  //================================================================================80
  //  CLOSE FILE
  //================================================================================80

  fclose(fid);

}

//====================================================================================================100
//====================================================================================================100
//  READ FUNCTION
//====================================================================================================100
//====================================================================================================100

bool read_graphics(
    const char* filename,
    fp* input,
    int data_rows, 
    int data_cols,
    int major){

  //================================================================================80
  //  VARIABLES
  //================================================================================80

  FILE* fid;
  int i, j;
  char c;
  int temp;

  //================================================================================80
  //  OPEN FILE FOR READING
  //================================================================================80

  fid = fopen(filename, "r");
  if( fid == NULL ){
    printf( "The file was not opened for reading\n" );
    return false;
  }

  //================================================================================80
  //  SKIP PGM FILE HEADER
  //================================================================================80

  i = 0;
  while(i<3){
    c = fgetc(fid);
    if(c == '\n'){
      i = i+1;
    }
  };

  //================================================================================80
  //  READ VALUES FROM THE FILE
  //================================================================================80

  if(major==0){                                // if matrix is saved row major in memory (C)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fscanf(fid, "%d", &temp);
        input[i*data_cols+j] = (fp)temp;
      }
    }
  }
  else{                                        // if matrix is saved column major in memory (MATLAB)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fscanf(fid, "%d", &temp);
        input[j*data_rows+i] = (fp)temp;
      }
    }
  }

  //================================================================================80
  //  CLOSE FILE
  //================================================================================80

  fclose(fid);
  return true;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/12: include.h
// RELATIVE PATH: srad-cuda/include.h
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <stdio.h>
#include <string.h>

#include <mex.h>

#include <define.h>

#include <print.c>

#include <prepare_kernel.cu>
#include <extract_kernel.cu>
#include <reduce_kernel.cu>
#include <srad_kernel.cu>
#include <srad2_kernel.cu>
#include <compress_kernel.cu>


////////////////////////////////////////////////////////////////////////////////
// FILE 5/12: main.cu
// RELATIVE PATH: srad-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

//====================================================================================================100
//    UPDATE
//====================================================================================================100

//    2006.03   Rob Janiczek
//        --creation of prototype version
//    2006.03   Drew Gilliam
//        --rewriting of prototype version into current version
//        --got rid of multiple function calls, all code in a  
//         single function (for speed)
//        --code cleanup & commenting
//        --code optimization efforts   
//    2006.04   Drew Gilliam
//        --added diffusion coefficent saturation on [0,1]
//    2009.12 Lukasz G. Szafaryn
//    -- reading from image, command line inputs
//    2010.01 Lukasz G. Szafaryn
//    --comments


#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <cuda.h>

#include "main.h"
#include "extract_kernel.cu"
#include "prepare_kernel.cu"
#include "reduce_kernel.cu"
#include "srad_kernel.cu"
#include "srad2_kernel.cu"
#include "compress_kernel.cu"
#include "graphics.c"
#include "resize.c"
#include "timer.c"

int main(int argc, char *argv []) {

  // time
  long long time0;
  long long time1;
  long long time2;
  long long time3;
  long long time4;
  long long time5;
  long long time6;
  long long time7;
  long long time8;
  long long time9;
  long long time10;
  long long time11;
  long long time12;

  time0 = get_time();

  // inputs image, input paramenters
  fp* image_ori;  // original input image
  int image_ori_rows;
  int image_ori_cols;
  long image_ori_elem;

  // inputs image, input paramenters
  fp* image; // input image
  int Nr,Nc; // IMAGE nbr of rows/cols/elements
  long Ne;

  // algorithm parameters
  int niter; // nbr of iterations
  fp lambda; // update step size

    // size of IMAGE
  int r1,r2,c1,c2; // row/col coordinates of uniform ROI
  long NeROI; // ROI nbr of elements

  // surrounding pixel indicies
  int *iN,*iS,*jE,*jW;    

  // counters
  int iter; // primary loop
  long i,j; // image row/col

  // memory sizes
  int mem_size_i;
  int mem_size_j;
  int mem_size_single;

  //================================================================================80
  //   GPU VARIABLES
  //================================================================================80

  // CUDA kernel execution parameters
  dim3 threads;
  int blocks_x;
  dim3 blocks;
  dim3 blocks2;

  // matrix memory size
  int mem_size;

  // HOST
  int no;
  int mul;
  fp total;
  fp total2;
  fp meanROI;
  fp meanROI2;
  fp varROI;
  fp q0sqr;

  // DEVICE
  fp* d_sums; // partial sum
  fp* d_sums2;
  int* d_iN;
  int* d_iS;
  int* d_jE;
  int* d_jW;
  fp* d_dN; 
  fp* d_dS; 
  fp* d_dW; 
  fp* d_dE;
  fp* d_I; // input IMAGE on DEVICE
  fp* d_c;

  time1 = get_time();

  //================================================================================80
  //   GET INPUT PARAMETERS
  //================================================================================80

  if(argc != 5){
    printf("Usage: %s <repeat> <lambda> <number of rows> <number of columns>\n", argv[0]);
    return 1;
  }
  else{
    niter = atoi(argv[1]);
    lambda = atof(argv[2]);
    Nr = atoi(argv[3]);
    Nc = atoi(argv[4]);
  }

  time2 = get_time();

  //================================================================================80
  //   READ IMAGE (SIZE OF IMAGE HAS TO BE KNOWN)
  //================================================================================80

    // read original image
  image_ori_rows = 502;
  image_ori_cols = 458;
  image_ori_elem = image_ori_rows * image_ori_cols;
  image_ori = (fp*)malloc(sizeof(fp) * image_ori_elem);

  const char* input_image_path = "../data/srad/image.pgm";
  if ( !read_graphics(input_image_path, image_ori, image_ori_rows, image_ori_cols, 1) ) { 
    printf("ERROR: failed to read input image at %s\n", input_image_path);
    if (image_ori != NULL) free(image_ori);
    return -1;
  }

  time3 = get_time();

  //================================================================================80
  //   RESIZE IMAGE (ASSUMING COLUMN MAJOR STORAGE OF image_orig)
  //================================================================================80

  Ne = Nr*Nc;

  image = (fp*)malloc(sizeof(fp) * Ne);

  resize(image_ori, image_ori_rows, image_ori_cols, image, Nr, Nc, 1);

  time4 = get_time();

  //================================================================================80
  //   SETUP
  //================================================================================80

  r1     = 0;      // top row index of ROI
  r2     = Nr - 1; // bottom row index of ROI
  c1     = 0;      // left column index of ROI
  c2     = Nc - 1; // right column index of ROI

  // ROI image size
  NeROI = (r2-r1+1)*(c2-c1+1); // number of elements in ROI, ROI size

  // allocate variables for surrounding pixels
  mem_size_i = sizeof(int) * Nr;
  iN = (int *)malloc(mem_size_i) ;  // north surrounding element
  iS = (int *)malloc(mem_size_i) ;  // south surrounding element
  mem_size_j = sizeof(int) * Nc;    
  jW = (int *)malloc(mem_size_j) ;  // west surrounding element
  jE = (int *)malloc(mem_size_j) ;  // east surrounding element

  // N/S/W/E indices of surrounding pixels (every element of IMAGE)
  for (i=0; i<Nr; i++) {
    iN[i] = i-1;                            // holds index of IMAGE row above
    iS[i] = i+1;                            // holds index of IMAGE row below
  }
  for (j=0; j<Nc; j++) {
    jW[j] = j-1;                            // holds index of IMAGE column on the left
    jE[j] = j+1;                            // holds index of IMAGE column on the right
  }

  // N/S/W/E boundary conditions, fix surrounding indices outside boundary of image
  iN[0]    = 0;                             // changes IMAGE top row index from -1 to 0
  iS[Nr-1] = Nr-1;                          // changes IMAGE bottom row index from Nr to Nr-1 
  jW[0]    = 0;                             // changes IMAGE leftmost column index from -1 to 0
  jE[Nc-1] = Nc-1;                          // changes IMAGE rightmost column index from Nc to Nc-1

  //================================================================================80
  //   GPU SETUP
  //================================================================================80

  // allocate memory for entire IMAGE on DEVICE
  mem_size = sizeof(fp) * Ne; // get the size of float representation of input IMAGE
  cudaMalloc((void **)&d_I, mem_size);

  // allocate memory for coordinates on DEVICE
  cudaMalloc((void **)&d_iN, mem_size_i);
  cudaMemcpy(d_iN, iN, mem_size_i, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&d_iS, mem_size_i);
  cudaMemcpy(d_iS, iS, mem_size_i, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&d_jE, mem_size_j);
  cudaMemcpy(d_jE, jE, mem_size_j, cudaMemcpyHostToDevice);
  cudaMalloc((void **)&d_jW, mem_size_j);
  cudaMemcpy(d_jW, jW, mem_size_j, cudaMemcpyHostToDevice);

  // allocate memory for partial sums on DEVICE
  cudaMalloc((void **)&d_sums, mem_size);
  cudaMalloc((void **)&d_sums2, mem_size);

  // allocate memory for derivatives
  cudaMalloc((void **)&d_dN, mem_size);
  cudaMalloc((void **)&d_dS, mem_size);
  cudaMalloc((void **)&d_dW, mem_size);
  cudaMalloc((void **)&d_dE, mem_size);

  // allocate memory for coefficient on DEVICE
  cudaMalloc((void **)&d_c, mem_size);

  //checkCUDAError("setup");

  //================================================================================80
  //   KERNEL EXECUTION PARAMETERS
  //================================================================================80

  // all kernels operating on entire matrix
  threads.x = NUMBER_THREADS;        // define the number of threads in the block
  threads.y = 1;
  blocks_x = Ne/threads.x;
  if (Ne % threads.x != 0){          // compensate for division remainder above by adding one grid
    blocks_x = blocks_x + 1;                                  
  }
  blocks.x = blocks_x;               // define the number of blocks in the grid
  blocks.y = 1;

  time5 = get_time();

  //================================================================================80
  //   COPY INPUT TO GPU
  //================================================================================80

  cudaMemcpy(d_I, image, mem_size, cudaMemcpyHostToDevice);

  time6 = get_time();

  //================================================================================80
  //   SCALE IMAGE DOWN FROM 0-255 TO 0-1 AND EXTRACT
  //================================================================================80

  extract<<<blocks, threads>>>(Ne, d_I);

  //checkCUDAError("extract");
  cudaDeviceSynchronize();

  time7 = get_time();

  //================================================================================80
  //   COMPUTATION
  //================================================================================80

  // printf("iterations: ");

  // execute main loop
  for (iter=0; iter<niter; iter++){  // do for the number of iterations input parameter

  // printf("%d ", iter);
  // fflush(NULL);

    // execute square kernel
    prepare<<<blocks, threads>>>(Ne, d_I, d_sums, d_sums2);

    //checkCUDAError("prepare");

    // performs subsequent reductions of sums
    blocks2.x = blocks.x;            // original number of blocks
    blocks2.y = blocks.y;                        
    no = Ne;                         // original number of sum elements
    mul = 1;                         // original multiplier

    while(blocks2.x != 0){

      //checkCUDAError("before reduce");

      // run kernel
      reduce<<<blocks2, threads>>>(Ne, no, mul, d_sums, d_sums2);
      //checkCUDAError("reduce");

      // update execution parameters
      no = blocks2.x;                // get current number of elements
      if(blocks2.x == 1){
        blocks2.x = 0;
      }
      else{
        mul = mul * NUMBER_THREADS;  // update the increment
        blocks_x = blocks2.x/threads.x;   // number of blocks
        if (blocks2.x % threads.x != 0){  // compensate for division remainder above by adding one grid
          blocks_x = blocks_x + 1;
        }
        blocks2.x = blocks_x;
        blocks2.y = 1;
      }

      //checkCUDAError("after reduce");
    }

    //checkCUDAError("before copy sum");

    // copy total sums to device
    mem_size_single = sizeof(fp) * 1;
    cudaMemcpy(&total, d_sums, mem_size_single, cudaMemcpyDeviceToHost);
    cudaMemcpy(&total2, d_sums2, mem_size_single, cudaMemcpyDeviceToHost);

    //checkCUDAError("copy sum");

    // calculate statistics
    meanROI  = total / fp(NeROI);             // gets mean (average) value of element in ROI
    meanROI2 = meanROI * meanROI;             //
    varROI = (total2 / fp(NeROI)) - meanROI2; // gets variance of ROI                
    q0sqr = varROI / meanROI2;                // gets standard deviation of ROI

    // execute srad kernel
    srad<<<blocks, threads>>>(
                  lambda,                // SRAD coefficient 
                  Nr,                    // # of rows in input image
                  Nc,                    // # of columns in input image
                  Ne,                    // # of elements in input image
                  d_iN,                  // indices of North surrounding pixels
                  d_iS,                  // indices of South surrounding pixels
                  d_jE,                  // indices of East surrounding pixels
                  d_jW,                  // indices of West surrounding pixels
                  d_dN,                  // North derivative
                  d_dS,                  // South derivative
                  d_dW,                  // West derivative
                  d_dE,                  // East derivative
                  q0sqr,                 // standard deviation of ROI 
                  d_c,                   // diffusion coefficient
                  d_I);                  // output image

    //checkCUDAError("srad");

    // execute srad2 kernel
    srad2<<<blocks, threads>>>(
                  lambda,                // SRAD coefficient 
                  Nr,                    // # of rows in input image
                  Nc,                    // # of columns in input image
                  Ne,                    // # of elements in input image
                  d_iN,                  // indices of North surrounding pixels
                  d_iS,                  // indices of South surrounding pixels
                  d_jE,                  // indices of East surrounding pixels
                  d_jW,                  // indices of West surrounding pixels
                  d_dN,                  // North derivative
                  d_dS,                  // South derivative
                  d_dW,                  // West derivative
                  d_dE,                  // East derivative
                  d_c,                   // diffusion coefficient
                  d_I);                  // output image

    //checkCUDAError("srad2");
  }

  cudaDeviceSynchronize();

  // printf("\n");

  time8 = get_time();

  //================================================================================80
  //   SCALE IMAGE UP FROM 0-1 TO 0-255 AND COMPRESS
  //================================================================================80

  compress<<<blocks, threads>>>(Ne, d_I);

  //checkCUDAError("compress");
  cudaDeviceSynchronize();

  time9 = get_time();

  //================================================================================80
  //   COPY RESULTS BACK TO CPU
  //================================================================================80

  cudaMemcpy(image, d_I, mem_size, cudaMemcpyDeviceToHost);

  //checkCUDAError("copy back");

  time10 = get_time();

  //================================================================================80
  //   WRITE IMAGE AFTER PROCESSING
  //================================================================================80

  write_graphics(
          "image_out.pgm",
          image,
          Nr,
          Nc,
          1,
          255);

  time11 = get_time();

  //================================================================================80
  //  DEALLOCATE
  //================================================================================80

  free(image_ori);
  free(image);
  free(iN); 
  free(iS); 
  free(jW); 
  free(jE);

  cudaFree(d_I);
  cudaFree(d_c);
  cudaFree(d_iN);
  cudaFree(d_iS);
  cudaFree(d_jE);
  cudaFree(d_jW);
  cudaFree(d_dN);
  cudaFree(d_dS);
  cudaFree(d_dE);
  cudaFree(d_dW);
  cudaFree(d_sums);
  cudaFree(d_sums2);

  time12 = get_time();

  //================================================================================80
  //  DISPLAY TIMING
  //================================================================================80

  printf("Time spent in different stages of the application:\n");
  printf("%15.12f s, %15.12f %% : SETUP VARIABLES\n",
      (float) (time1-time0) / 1000000, (float) (time1-time0) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : READ COMMAND LINE PARAMETERS\n",
      (float) (time2-time1) / 1000000, (float) (time2-time1) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : READ IMAGE FROM FILE\n",
      (float) (time3-time2) / 1000000, (float) (time3-time2) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : RESIZE IMAGE\n", 
      (float) (time4-time3) / 1000000, (float) (time4-time3) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : GPU DRIVER INIT, CPU/GPU SETUP, MEMORY ALLOCATION\n",
      (float) (time5-time4) / 1000000, (float) (time5-time4) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : COPY DATA TO CPU->GPU\n",
      (float) (time6-time5) / 1000000, (float) (time6-time5) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : EXTRACT IMAGE\n", 
      (float) (time7-time6) / 1000000, (float) (time7-time6) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : COMPUTE (%d iterations)\n", 
      (float) (time8-time7) / 1000000, (float) (time8-time7) / (float) (time12-time0) * 100, niter);
  printf("%15.12f s, %15.12f %% : COMPRESS IMAGE\n", 
      (float) (time9-time8) / 1000000, (float) (time9-time8) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : COPY DATA TO GPU->CPU\n", 
      (float) (time10-time9) / 1000000, (float) (time10-time9) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : SAVE IMAGE INTO FILE\n", 
      (float) (time11-time10) / 1000000, (float) (time11-time10) / (float) (time12-time0) * 100);
  printf("%15.12f s, %15.12f %% : FREE MEMORY\n", 
      (float) (time12-time11) / 1000000, (float) (time12-time11) / (float) (time12-time0) * 100);
  printf("Total time:\n");
  printf("%.12f s\n", (float) (time12-time0) / 1000000);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/12: main.h
// RELATIVE PATH: srad-cuda/main.h
////////////////////////////////////////////////////////////////////////////////

//====================================================================================================100
//====================================================================================================100
//	DEFINE
//====================================================================================================100
//====================================================================================================100

#define fp float

#define NUMBER_THREADS 256



////////////////////////////////////////////////////////////////////////////////
// FILE 7/12: prepare_kernel.cu
// RELATIVE PATH: srad-cuda/prepare_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// statistical kernel
__global__ void prepare(const  long d_Ne,
                      const fp *d_I,       // pointer to output image (DEVICE GLOBAL MEMORY)
                      fp *d_sums,          // pointer to input image (DEVICE GLOBAL MEMORY)
                      fp *d_sums2)
{

  // indexes
  int bx = blockIdx.x;                     // get current horizontal block index
  int tx = threadIdx.x;                    // get current horizontal thread index
  int ei = (bx*NUMBER_THREADS)+tx;         // unique thread id, more threads than actual elements !!!

  // copy input to output & log uncompress
  if(ei<d_Ne){                             // do only for the number of elements, omit extra threads

    d_sums[ei] = d_I[ei];
    d_sums2[ei] = d_I[ei]*d_I[ei];

  }

}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/12: reduce_kernel.cu
// RELATIVE PATH: srad-cuda/reduce_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// statistical kernel
__global__ void reduce(const  long d_Ne,  // number of elements in array
                    const int d_no,       // number of sums to reduce
                    const int d_mul,      // increment
                    fp *d_sums,           // pointer to partial sums variable (DEVICE GLOBAL MEMORY)
                    fp *d_sums2){

  // indexes
    int bx = blockIdx.x;                  // get current horizontal block index
  int tx = threadIdx.x;                   // get current horizontal thread index
  int ei = (bx*NUMBER_THREADS)+tx;        // unique thread id, more threads than actual elements !!!
  int nf = NUMBER_THREADS-(gridDim.x*NUMBER_THREADS-d_no);        // number of elements assigned to last block
  int df = 0;                             // divisibility factor for the last block

  // statistical
  __shared__ fp d_psum[NUMBER_THREADS];   // data for block calculations allocated by every block in its shared memory
  __shared__ fp d_psum2[NUMBER_THREADS];

  // counters
  int i;

  // copy data to shared memory
  if(ei<d_no){                            // do only for the number of elements, omit extra threads

    d_psum[tx] = d_sums[ei*d_mul];
    d_psum2[tx] = d_sums2[ei*d_mul];

  }

  // Lingjie Zhang modifited at Nov 1 / 2015
    __syncthreads();
    // end Lingjie Zhang's modification

  // reduction of sums if all blocks are full (rare case)  
  if(nf == NUMBER_THREADS){
    // sum of every 2, 4, ..., NUMBER_THREADS elements
    for(i=2; i<=NUMBER_THREADS; i=2*i){
      // sum of elements
      if((tx+1) % i == 0){                      // every ith
        d_psum[tx] = d_psum[tx] + d_psum[tx-i/2];
        d_psum2[tx] = d_psum2[tx] + d_psum2[tx-i/2];
      }
      // synchronization
      __syncthreads();
    }
    // final sumation by last thread in every block
    if(tx==(NUMBER_THREADS-1)){                      // block result stored in global memory
      d_sums[bx*d_mul*NUMBER_THREADS] = d_psum[tx];
      d_sums2[bx*d_mul*NUMBER_THREADS] = d_psum2[tx];
    }
  }
  // reduction of sums if last block is not full (common case)
  else{ 
    // for full blocks (all except for last block)
    if(bx != (gridDim.x - 1)){                      //
      // sum of every 2, 4, ..., NUMBER_THREADS elements
      for(i=2; i<=NUMBER_THREADS; i=2*i){                //
        // sum of elements
        if((tx+1) % i == 0){                    // every ith
          d_psum[tx] = d_psum[tx] + d_psum[tx-i/2];
          d_psum2[tx] = d_psum2[tx] + d_psum2[tx-i/2];
        }
        // synchronization
        __syncthreads();                      //
      }
      // final sumation by last thread in every block
      if(tx==(NUMBER_THREADS-1)){                    // block result stored in global memory
        d_sums[bx*d_mul*NUMBER_THREADS] = d_psum[tx];
        d_sums2[bx*d_mul*NUMBER_THREADS] = d_psum2[tx];
      }
    }
    // for not full block (last block)
    else{                                //
      // figure out divisibility
      for(i=2; i<=NUMBER_THREADS; i=2*i){                //
        if(nf >= i){
          df = i;
        }
      }
      // sum of every 2, 4, ..., NUMBER_THREADS elements
      for(i=2; i<=df; i=2*i){                      //
        // sum of elements (only busy threads)
        if((tx+1) % i == 0 && tx<df){                // every ith
          d_psum[tx] = d_psum[tx] + d_psum[tx-i/2];
          d_psum2[tx] = d_psum2[tx] + d_psum2[tx-i/2];
        }
        // synchronization (all threads)
        __syncthreads();                      //
      }
      // remainder / final summation by last thread
      if(tx==(df-1)){                    //
        // compute the remainder and final summation by last busy thread
        for(i=(bx*NUMBER_THREADS)+df; i<(bx*NUMBER_THREADS)+nf; i++){            //
          d_psum[tx] = d_psum[tx] + d_sums[i];
          d_psum2[tx] = d_psum2[tx] + d_sums2[i];
        }
        // final sumation by last thread in every block
        d_sums[bx*d_mul*NUMBER_THREADS] = d_psum[tx];
        d_sums2[bx*d_mul*NUMBER_THREADS] = d_psum2[tx];
      }
    }
  }

}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/12: resize.c
// RELATIVE PATH: srad-cuda/resize.c
////////////////////////////////////////////////////////////////////////////////

//====================================================================================================100
//====================================================================================================100
//	RESIZE FUNCTION
//====================================================================================================100
//====================================================================================================100

void resize(	fp* input, 
					int input_rows,
					int input_cols,
					fp* output,
					int output_rows,
					int output_cols,
					int major){

	//================================================================================80
	//	VARIABLES
	//================================================================================80

	int i, j;
	int i2, j2;

	//================================================================================80
	//	COMPUTATION
	//================================================================================80 

	//============================================================60
	//	ROW MAJOR
	//============================================================60

	if(major == 0){																												// do if data is saved row major

		for(i=0, i2=0; i<output_rows; i++, i2++){
			if(i2>=input_rows){
				i2 = i2 - input_rows;
			}
			for(j=0, j2=0; j<output_cols; j++, j2++){
				if(j2>=input_cols){
					j2 = j2 - input_cols;
				}
				output[i*output_cols+j] = input[i2*input_cols+j2];
			}
		}

	}

	//============================================================60
	//	COLUMN MAJOR
	//============================================================60

	else{																															// do if data is saved column major

		for(j=0, j2=0; j<output_cols; j++, j2++){
			if(j2>=input_cols){
				j2 = j2 - input_cols;
			}
			for(i=0, i2=0; i<output_rows; i++, i2++){
				if(i2>=input_rows){
					i2 = i2 - input_rows;
				}
				output[j*output_rows+i] = input[j2*input_rows+i2];
			}
		}

	}

}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/12: srad2_kernel.cu
// RELATIVE PATH: srad-cuda/srad2_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// srad kernel
__global__ void srad2(const  fp d_lambda, 
                    const int d_Nr, 
                    const int d_Nc, 
                    const long d_Ne, 
                    const int *d_iN, 
                    const int *d_iS, 
                    const int *d_jE, 
                    const int *d_jW,
                    const fp *d_dN, 
                    const fp *d_dS, 
                    const fp *d_dE, 
                    const fp *d_dW, 
                    const fp *d_c, 
                    fp *d_I)
{

  // indexes
    int bx = blockIdx.x;                  // get current horizontal block index
  int tx = threadIdx.x;                   // get current horizontal thread index
  int ei = bx*NUMBER_THREADS+tx;          // more threads than actual elements !!!
  int row;                                // column, x position
  int col;                                // row, y position

  // variables
  fp d_cN,d_cS,d_cW,d_cE;
  fp d_D;

  // figure out row/col location in new matrix
  row = (ei+1) % d_Nr - 1;                // (0-n) row
  col = (ei+1) / d_Nr + 1 - 1;            // (0-n) column
  if((ei+1) % d_Nr == 0){
    row = d_Nr - 1;
    col = col - 1;
  }

  if(ei<d_Ne){                            // make sure that only threads matching jobs run

    // diffusion coefficent
    d_cN = d_c[ei];                       // north diffusion coefficient
    d_cS = d_c[d_iS[row] + d_Nr*col];     // south diffusion coefficient
    d_cW = d_c[ei];                       // west diffusion coefficient
    d_cE = d_c[row + d_Nr * d_jE[col]];   // east diffusion coefficient

    // divergence (equ 58)
    d_D = d_cN*d_dN[ei] + d_cS*d_dS[ei] + d_cW*d_dW[ei] + d_cE*d_dE[ei];// divergence

    // image update (equ 61) (every element of IMAGE)
    d_I[ei] = d_I[ei] + (fp)0.25*d_lambda*d_D;// updates image (based on input time step and divergence)

  }

}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/12: srad_kernel.cu
// RELATIVE PATH: srad-cuda/srad_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// srad kernel
__global__ void srad(  fp d_lambda, 
                   const int d_Nr, 
                   const int d_Nc, 
                   const long d_Ne, 
                   const int *d_iN, 
                   const int *d_iS, 
                   const int *d_jE, 
                   const int *d_jW, 
                   fp *d_dN, 
                   fp *d_dS, 
                   fp *d_dE, 
                   fp *d_dW, 
                   const fp d_q0sqr, 
                   fp *d_c, 
                   const fp *d_I)
{

  // indexes
  int bx = blockIdx.x;                    // get current horizontal block index
  int tx = threadIdx.x;                   // get current horizontal thread index
  int ei = bx*NUMBER_THREADS+tx;          // more threads than actual elements !!!
  int row;                                // column, x position
  int col;                                // row, y position

  // variables
  fp d_Jc;
  fp d_dN_loc, d_dS_loc, d_dW_loc, d_dE_loc;
  fp d_c_loc;
  fp d_G2,d_L,d_num,d_den,d_qsqr;
  
  // figure out row/col location in new matrix
  row = (ei+1) % d_Nr - 1;                // (0-n) row
  col = (ei+1) / d_Nr + 1 - 1;            // (0-n) column
  if((ei+1) % d_Nr == 0){
    row = d_Nr - 1;
    col = col - 1;
  }
  
  if(ei<d_Ne){                            // make sure that only threads matching jobs run
    
    // directional derivatives, ICOV, diffusion coefficent
    d_Jc = d_I[ei];                       // get value of the current element
    
    // directional derivates (every element of IMAGE)(try to copy to shared memory or temp files)
    d_dN_loc = d_I[d_iN[row] + d_Nr*col] - d_Jc;            // north direction derivative
    d_dS_loc = d_I[d_iS[row] + d_Nr*col] - d_Jc;            // south direction derivative
    d_dW_loc = d_I[row + d_Nr*d_jW[col]] - d_Jc;            // west direction derivative
    d_dE_loc = d_I[row + d_Nr*d_jE[col]] - d_Jc;            // east direction derivative
           
    // normalized discrete gradient mag squared (equ 52,53)
    d_G2 = (d_dN_loc*d_dN_loc + d_dS_loc*d_dS_loc + d_dW_loc*d_dW_loc + d_dE_loc*d_dE_loc) / (d_Jc*d_Jc);  // gradient (based on derivatives)
    
    // normalized discrete laplacian (equ 54)
    d_L = (d_dN_loc + d_dS_loc + d_dW_loc + d_dE_loc) / d_Jc;      // laplacian (based on derivatives)

    // ICOV (equ 31/35)
    d_num  = ((fp)0.5*d_G2) - (((fp)1.0/(fp)16.0)*(d_L*d_L)) ;            // num (based on gradient and laplacian)
    d_den  = (fp)1 + ((fp)0.25*d_L);                        // den (based on laplacian)
    d_qsqr = d_num/(d_den*d_den);                    // qsqr (based on num and den)
   
    // diffusion coefficent (equ 33) (every element of IMAGE)
    d_den = (d_qsqr-d_q0sqr) / (d_q0sqr * ((fp)1.0+d_q0sqr)) ;        // den (based on qsqr and q0sqr)
    d_c_loc = (fp)1.0 / ((fp)1.0+d_den) ;                    // diffusion coefficient (based on den)
      
    // saturate diffusion coefficent to 0-1 range
    if (d_c_loc < 0){                          // if diffusion coefficient < 0
      d_c_loc = 0;                          // ... set to 0
    }
    else if (d_c_loc > 1){                        // if diffusion coefficient > 1
      d_c_loc = 1;                          // ... set to 1
    }

    // save data to global memory
    d_dN[ei] = d_dN_loc; 
    d_dS[ei] = d_dS_loc; 
    d_dW[ei] = d_dW_loc; 
    d_dE[ei] = d_dE_loc;
    d_c[ei] = d_c_loc;
      
  }
  
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/12: timer.c
// RELATIVE PATH: srad-cuda/timer.c
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <sys/time.h>

 // Returns the current system time in microseconds
long long get_time() {
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (tv.tv_sec * 1000000) + tv.tv_usec;
}


