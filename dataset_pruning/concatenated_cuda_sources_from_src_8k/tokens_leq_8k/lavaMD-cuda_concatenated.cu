================================================================================
PROGRAM: lavaMD-cuda
SOURCE FILES: 7
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/7: kernel.h
// RELATIVE PATH: lavaMD-cuda/kernel.h
////////////////////////////////////////////////////////////////////////////////

__global__ void md ( const box_str* d_box_gpu,
    const FOUR_VECTOR* d_rv_gpu,
    const fp* d_qv_gpu,
    FOUR_VECTOR* d_fv_gpu,
    const fp alpha, 
    int dim_cpu_number_boxes) 
{

  __shared__ FOUR_VECTOR rA_shared[100];
  __shared__ FOUR_VECTOR rB_shared[100];
  __shared__ fp qB_shared[100];

  int bx = blockIdx.x; 
  int tx = threadIdx.x;
  int wtx = tx;

  //--------------------------------------------------------------------------------------------------------------------------------------------------------------------------180
  //  DO FOR THE NUMBER OF BOXES
  //--------------------------------------------------------------------------------------------------------------------------------------------------------------------------180

  if(bx<dim_cpu_number_boxes){

    //------------------------------------------------------------------------------------------------------------------------------------------------------160
    //  Extract input parameters
    //------------------------------------------------------------------------------------------------------------------------------------------------------160

    // parameters
    fp a2 = 2*alpha*alpha;

    // home box
    int first_i;
    // (enable the line below only if wanting to use shared memory)

    // nei box
    int pointer;
    int k = 0;
    int first_j;
    int j = 0;
    // (enable the two lines below only if wanting to use shared memory)

    // common
    fp r2;
    fp u2;
    fp vij;
    fp fs;
    fp fxij;
    fp fyij;
    fp fzij;
    THREE_VECTOR d;

    //------------------------------------------------------------------------------------------------------------------------------------------------------160
    //  Home box
    //------------------------------------------------------------------------------------------------------------------------------------------------------160

    //----------------------------------------------------------------------------------------------------------------------------------140
    //  Setup parameters
    //----------------------------------------------------------------------------------------------------------------------------------140

    // home box - box parameters
    first_i = d_box_gpu[bx].offset;

    //----------------------------------------------------------------------------------------------------------------------------------140
    //  Copy to shared memory
    //----------------------------------------------------------------------------------------------------------------------------------140

    // (enable the section below only if wanting to use shared memory)
    // home box - shared memory
    while(wtx<NUMBER_PAR_PER_BOX){
      rA_shared[wtx] = d_rv_gpu[first_i+wtx];
      wtx = wtx + NUMBER_THREADS;
    }
    wtx = tx;

    // (enable the section below only if wanting to use shared memory)
    // synchronize threads  - not needed, but just to be safe for now
    __syncthreads();

    //------------------------------------------------------------------------------------------------------------------------------------------------------160
    //  nei box loop
    //------------------------------------------------------------------------------------------------------------------------------------------------------160

    // loop over nei boxes of home box
    for (k=0; k<(1+d_box_gpu[bx].nn); k++){

      //----------------------------------------50
      //  nei box - get pointer to the right box
      //----------------------------------------50

      if(k==0){
        pointer = bx;                          // set first box to be processed to home box
      }
      else{
        pointer = d_box_gpu[bx].nei[k-1].number;              // remaining boxes are nei boxes
      }

      //----------------------------------------------------------------------------------------------------------------------------------140
      //  Setup parameters
      //----------------------------------------------------------------------------------------------------------------------------------140

      // nei box - box parameters
      first_j = d_box_gpu[pointer].offset;

      //----------------------------------------------------------------------------------------------------------------------------------140
      //  Setup parameters
      //----------------------------------------------------------------------------------------------------------------------------------140

      // (enable the section below only if wanting to use shared memory)
      // nei box - shared memory
      while(wtx<NUMBER_PAR_PER_BOX){
        rB_shared[wtx] = d_rv_gpu[first_j+wtx];
        qB_shared[wtx] = d_qv_gpu[first_j+wtx];
        wtx = wtx + NUMBER_THREADS;
      }
      wtx = tx;

      // (enable the section below only if wanting to use shared memory)
      // synchronize threads because in next section each thread accesses data brought in by different threads here
      __syncthreads();

      //----------------------------------------------------------------------------------------------------------------------------------140
      //  Calculation
      //----------------------------------------------------------------------------------------------------------------------------------140

      // loop for the number of particles in the home box
      while(wtx<NUMBER_PAR_PER_BOX){

        // loop for the number of particles in the current nei box
        for (j=0; j<NUMBER_PAR_PER_BOX; j++){

          r2 = rA_shared[wtx].v + rB_shared[j].v - DOT(rA_shared[wtx],rB_shared[j]); 
          u2 = a2*r2;
          vij= exp(-u2);
          fs = 2*vij;
          d.x = rA_shared[wtx].x  - rB_shared[j].x;
          fxij=fs*d.x;
          d.y = rA_shared[wtx].y  - rB_shared[j].y;
          fyij=fs*d.y;
          d.z = rA_shared[wtx].z  - rB_shared[j].z;
          fzij=fs*d.z;
          d_fv_gpu[first_i+wtx].v +=  qB_shared[j]*vij;
          d_fv_gpu[first_i+wtx].x +=  qB_shared[j]*fxij;
          d_fv_gpu[first_i+wtx].y +=  qB_shared[j]*fyij;
          d_fv_gpu[first_i+wtx].z +=  qB_shared[j]*fzij;

        }

        // increment work thread index
        wtx = wtx + NUMBER_THREADS;

      }

      // reset work index
      wtx = tx;

      // synchronize after finishing force contributions from current nei box not to cause conflicts when starting next box
      __syncthreads();

      //----------------------------------------------------------------------------------------------------------------------------------140
      //  Calculation END
      //----------------------------------------------------------------------------------------------------------------------------------140

    }

    //------------------------------------------------------------------------------------------------------------------------------------------------------160
    //  nei box loop END
    //------------------------------------------------------------------------------------------------------------------------------------------------------160

  }

}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/7: main.cu
// RELATIVE PATH: lavaMD-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <string.h>
#include <cuda.h>
#include "./util/timer/timer.h"
#include "./util/num/num.h"
#include "./main.h"
#include "kernel.h"

int main(  int argc, char *argv [])
{
  // counters
  int i, j, k, l, m, n;

  // system memory
  par_str par_cpu;
  dim_str dim_cpu;
  box_str* box_cpu;
  FOUR_VECTOR* rv_cpu;
  fp* qv_cpu;
  FOUR_VECTOR* fv_cpu;
  int nh;

  printf("WG size of kernel = %d \n", NUMBER_THREADS);

  // assing default values
  dim_cpu.arch_arg = 0;
  dim_cpu.cores_arg = 1;
  dim_cpu.boxes1d_arg = 1;

  // go through arguments
  if(argc==3){
    for(dim_cpu.cur_arg=1; dim_cpu.cur_arg<argc; dim_cpu.cur_arg++){
      // check if -boxes1d
      if(strcmp(argv[dim_cpu.cur_arg], "-boxes1d")==0){
        // check if value provided
        if(argc>=dim_cpu.cur_arg+1){
          // check if value is a number
          if(isInteger(argv[dim_cpu.cur_arg+1])==1){
            dim_cpu.boxes1d_arg = atoi(argv[dim_cpu.cur_arg+1]);
            if(dim_cpu.boxes1d_arg<0){
              printf("ERROR: Wrong value to -boxes1d argument, cannot be <=0\n");
              return 0;
            }
            dim_cpu.cur_arg = dim_cpu.cur_arg+1;
          }
          // value is not a number
          else{
            printf("ERROR: Value to -boxes1d argument in not a number\n");
            return 0;
          }
        }
        // value not provided
        else{
          printf("ERROR: Missing value to -boxes1d argument\n");
          return 0;
        }
      }
      // unknown
      else{
        printf("ERROR: Unknown argument\n");
        return 0;
      }
    }
    // Print configuration
    printf("Configuration used: arch = %d, cores = %d, boxes1d = %d\n", dim_cpu.arch_arg, dim_cpu.cores_arg, dim_cpu.boxes1d_arg);
  }
  else{
    printf("Provide boxes1d argument, example: -boxes1d 16");
    return 0;
  }

  par_cpu.alpha = 0.5;

  // total number of boxes
  dim_cpu.number_boxes = dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg; 

  // how many particles space has in each direction
  dim_cpu.space_elem = dim_cpu.number_boxes * NUMBER_PAR_PER_BOX;
  dim_cpu.space_mem = dim_cpu.space_elem * sizeof(FOUR_VECTOR);
  dim_cpu.space_mem2 = dim_cpu.space_elem * sizeof(fp);

  // box array
  dim_cpu.box_mem = dim_cpu.number_boxes * sizeof(box_str);

  // allocate boxes
  box_cpu = (box_str*)malloc(dim_cpu.box_mem);

  // initialize number of home boxes
  nh = 0;

  // home boxes in z direction
  for(i=0; i<dim_cpu.boxes1d_arg; i++){
    // home boxes in y direction
    for(j=0; j<dim_cpu.boxes1d_arg; j++){
      // home boxes in x direction
      for(k=0; k<dim_cpu.boxes1d_arg; k++){

        // current home box
        box_cpu[nh].x = k;
        box_cpu[nh].y = j;
        box_cpu[nh].z = i;
        box_cpu[nh].number = nh;
        box_cpu[nh].offset = nh * NUMBER_PAR_PER_BOX;

        // initialize number of neighbor boxes
        box_cpu[nh].nn = 0;

        // neighbor boxes in z direction
        for(l=-1; l<2; l++){
          // neighbor boxes in y direction
          for(m=-1; m<2; m++){
            // neighbor boxes in x direction
            for(n=-1; n<2; n++){

              // check if (this neighbor exists) and (it is not the same as home box)
              if(    (((i+l)>=0 && (j+m)>=0 && (k+n)>=0)==true && ((i+l)<dim_cpu.boxes1d_arg && (j+m)<dim_cpu.boxes1d_arg && (k+n)<dim_cpu.boxes1d_arg)==true)  &&
                  (l==0 && m==0 && n==0)==false  ){

                // current neighbor box
                box_cpu[nh].nei[box_cpu[nh].nn].x = (k+n);
                box_cpu[nh].nei[box_cpu[nh].nn].y = (j+m);
                box_cpu[nh].nei[box_cpu[nh].nn].z = (i+l);
                box_cpu[nh].nei[box_cpu[nh].nn].number =  (box_cpu[nh].nei[box_cpu[nh].nn].z * dim_cpu.boxes1d_arg * dim_cpu.boxes1d_arg) + 
                  (box_cpu[nh].nei[box_cpu[nh].nn].y * dim_cpu.boxes1d_arg) + 
                  box_cpu[nh].nei[box_cpu[nh].nn].x;
                box_cpu[nh].nei[box_cpu[nh].nn].offset = box_cpu[nh].nei[box_cpu[nh].nn].number * NUMBER_PAR_PER_BOX;

                // increment neighbor box
                box_cpu[nh].nn = box_cpu[nh].nn + 1;

              }

            } // neighbor boxes in x direction
          } // neighbor boxes in y direction
        } // neighbor boxes in z direction

        // increment home box
        nh = nh + 1;

      } // home boxes in x direction
    } // home boxes in y direction
  } // home boxes in z direction

  //  PARAMETERS, DISTANCE, CHARGE AND FORCE

  // random generator seed set to random value - time in this case
  srand(2);

  // input (distances)
  rv_cpu = (FOUR_VECTOR*)malloc(dim_cpu.space_mem);
  for(i=0; i<dim_cpu.space_elem; i=i+1){
    rv_cpu[i].v = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].x = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].y = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
    rv_cpu[i].z = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
  }

  // input (charge)
  qv_cpu = (fp*)malloc(dim_cpu.space_mem2);
  for(i=0; i<dim_cpu.space_elem; i=i+1){
    qv_cpu[i] = (rand()%10 + 1) / 10.0;      // get a number in the range 0.1 - 1.0
  }

  // output (forces)
  fv_cpu = (FOUR_VECTOR*)malloc(dim_cpu.space_mem);
  for(i=0; i<dim_cpu.space_elem; i=i+1){
    fv_cpu[i].v = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].x = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].y = 0;                // set to 0, because kernels keeps adding to initial value
    fv_cpu[i].z = 0;                // set to 0, because kernels keeps adding to initial value
  }

  long long start = get_time();

  int dim_cpu_number_boxes = dim_cpu.number_boxes;

  dim_cpu.space_elem = dim_cpu.number_boxes * NUMBER_PAR_PER_BOX;
  dim_cpu.space_mem = dim_cpu.space_elem * sizeof(FOUR_VECTOR);
  dim_cpu.space_mem2 = dim_cpu.space_elem * sizeof(fp);

  box_str* d_box_gpu;
  FOUR_VECTOR* d_rv_gpu;
  fp* d_qv_gpu;
  FOUR_VECTOR* d_fv_gpu;
  
  cudaMalloc ((void**)&d_box_gpu, dim_cpu.box_mem);
  cudaMalloc ((void**)&d_rv_gpu, dim_cpu.space_mem);
  cudaMalloc ((void**)&d_qv_gpu, dim_cpu.space_mem2);
  cudaMalloc ((void**)&d_fv_gpu, dim_cpu.space_mem);

  cudaMemcpy(d_box_gpu, box_cpu, dim_cpu.box_mem, cudaMemcpyHostToDevice); 
  cudaMemcpy(d_rv_gpu, rv_cpu, dim_cpu.space_mem, cudaMemcpyHostToDevice); 
  cudaMemcpy(d_qv_gpu, qv_cpu, dim_cpu.space_mem2, cudaMemcpyHostToDevice); 
  cudaMemcpy(d_fv_gpu, fv_cpu, dim_cpu.space_mem, cudaMemcpyHostToDevice); 

  cudaDeviceSynchronize();
  long long kstart = get_time();

  md<<<dim_cpu_number_boxes, NUMBER_THREADS>>>(
    d_box_gpu, d_rv_gpu, d_qv_gpu, d_fv_gpu, par_cpu.alpha, dim_cpu_number_boxes);

  cudaDeviceSynchronize();
  long long kend = get_time();

  cudaMemcpy(fv_cpu, d_fv_gpu, dim_cpu.space_mem, cudaMemcpyDeviceToHost); 

  cudaFree(d_box_gpu);
  cudaFree(d_rv_gpu);
  cudaFree(d_qv_gpu);
  cudaFree(d_fv_gpu);

  long long end = get_time();
  printf("Device offloading time:\n"); 
  printf("%.12f s\n", (float) (end-start) / 1000000); 

  printf("Kernel execution time:\n"); 
  printf("%.12f s\n", (float) (kend-kstart) / 1000000); 

  // dump results
#ifdef OUTPUT
  FILE *fptr;
  fptr = fopen("result.txt", "w");  
  for(i=0; i<dim_cpu.space_elem; i=i+1){
    fprintf(fptr, "%f, %f, %f, %f\n", fv_cpu[i].v, fv_cpu[i].x, fv_cpu[i].y, fv_cpu[i].z);
  }
  fclose(fptr);
#endif         

  free(rv_cpu);
  free(qv_cpu);
  free(fv_cpu);
  free(box_cpu);

  return 0; 
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/7: main.h
// RELATIVE PATH: lavaMD-cuda/main.h
////////////////////////////////////////////////////////////////////////////////

//===============================================================================================================================================================================================================200
//	DEFINE / INCLUDE
//===============================================================================================================================================================================================================200

#define fp float

#define NUMBER_PAR_PER_BOX 100							// keep this low to allow more blocks that share shared memory to run concurrently, code does not work for larger than 110, more speedup can be achieved with larger number and no shared memory used

//#define NUMBER_THREADS 128								// this should be roughly equal to NUMBER_PAR_PER_BOX for best performance
// Parameterized work group size
#ifdef RD_WG_SIZE_0_0
        #define NUMBER_THREADS RD_WG_SIZE_0_0
#elif defined(RD_WG_SIZE_0)
        #define NUMBER_THREADS RD_WG_SIZE_0
#elif defined(RD_WG_SIZE)
        #define NUMBER_THREADS RD_WG_SIZE
#else
        #define NUMBER_THREADS 128
#endif




#define DOT(A,B) ((A.x)*(B.x)+(A.y)*(B.y)+(A.z)*(B.z))	// STABLE

//===============================================================================================================================================================================================================200
//	STRUCTURES
//===============================================================================================================================================================================================================200

typedef struct
{
	fp x, y, z;

} THREE_VECTOR;

typedef struct
{
	fp v, x, y, z;

} FOUR_VECTOR;

typedef struct nei_str
{

	// neighbor box
	int x, y, z;
	int number;
	long offset;

} nei_str;

typedef struct box_str
{

	// home box
	int x, y, z;
	int number;
	long offset;

	// neighbor boxes
	int nn;
	nei_str nei[26];

} box_str;

typedef struct par_str
{

	fp alpha;

} par_str;

typedef struct dim_str
{

	// input arguments
	int cur_arg;
	int arch_arg;
	int cores_arg;
	int boxes1d_arg;

	// system memory
	long number_boxes;
	long box_mem;
	long space_elem;
	long space_mem;
	long space_mem2;

} dim_str;

//===============================================================================================================================================================================================================200
//	FUNCTION PROTOTYPES
//===============================================================================================================================================================================================================200

int 
main(	int argc, 
		char *argv []);

//===============================================================================================================================================================================================================200
//	END
//===============================================================================================================================================================================================================200




////////////////////////////////////////////////////////////////////////////////
// FILE 4/7: num.cu
// RELATIVE PATH: num/num.cu
////////////////////////////////////////////////////////////////////////////////

#ifdef __cplusplus
extern "C" {
#endif

//===============================================================================================================================================================================================================200
//	DESCRIPTION
//===============================================================================================================================================================================================================200

// Returns:	0 if string does not represent integer
//			1 if string represents integer

//===============================================================================================================================================================================================================200
//	NUM CODE
//===============================================================================================================================================================================================================200

//======================================================================================================================================================150
//	ISINTEGER FUNCTION
//======================================================================================================================================================150

int isInteger(char *str){

	//====================================================================================================100
	//	make sure it's not empty
	//====================================================================================================100

	if (*str == '\0'){
		return 0;
	}

	//====================================================================================================100
	//	if any digit is not a number, return false
	//====================================================================================================100

	for(; *str != '\0'; str++){
		if (*str < 48 || *str > 57){	// digit characters (need to include . if checking for float)
			return 0;
		}
	}

	//====================================================================================================100
	//	it got past all my checks so I think it's a number
	//====================================================================================================100

	return 1;
}

//===============================================================================================================================================================================================================200
//	END NUM CODE
//===============================================================================================================================================================================================================200

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/7: num.h
// RELATIVE PATH: num/num.h
////////////////////////////////////////////////////////////////////////////////

#ifdef __cplusplus
extern "C" {
#endif

//===============================================================================================================================================================================================================200
//	FILE HEADER
//===============================================================================================================================================================================================================200

//======================================================================================================================================================150
//	ISINTEGER FUNCTION PROTOTYPE
//======================================================================================================================================================150

int isInteger(char *str);

//===============================================================================================================================================================================================================200
//	END FILE HEADER
//===============================================================================================================================================================================================================200

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/7: timer.cu
// RELATIVE PATH: timer/timer.cu
////////////////////////////////////////////////////////////////////////////////

#ifdef __cplusplus
extern "C" {
#endif

//===============================================================================================================================================================================================================200
//	TIMER CODE
//===============================================================================================================================================================================================================200

//======================================================================================================================================================150
//	INCLUDE/DEFINE
//======================================================================================================================================================150

#include <stdlib.h>
#include <sys/time.h>

//======================================================================================================================================================150
//	FUNCTIONS
//======================================================================================================================================================150

//====================================================================================================100
//	DISPLAY TIME
//====================================================================================================100

 // Returns the current system time in microseconds
long long get_time() {
	struct timeval tv;
	gettimeofday(&tv, NULL);
	return (tv.tv_sec * 1000000) + tv.tv_usec;
}

//===============================================================================================================================================================================================================200
//	END TIMER CODE
//===============================================================================================================================================================================================================200

#ifdef __cplusplus
}
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/7: timer.h
// RELATIVE PATH: timer/timer.h
////////////////////////////////////////////////////////////////////////////////

#ifdef __cplusplus
extern "C" {
#endif

//===============================================================================================================================================================================================================200
//	TIMER HEADER
//===============================================================================================================================================================================================================200

//======================================================================================================================================================150
//	FUNCTION PROTOTYPES
//======================================================================================================================================================150

long long get_time();

//===============================================================================================================================================================================================================200
//	END TIMER HEADER
//===============================================================================================================================================================================================================200

#ifdef __cplusplus
}
#endif


