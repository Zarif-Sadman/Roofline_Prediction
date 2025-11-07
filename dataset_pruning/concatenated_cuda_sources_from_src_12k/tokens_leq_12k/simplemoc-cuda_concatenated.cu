================================================================================
PROGRAM: simplemoc-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: SimpleMOC-kernel_header.h
// RELATIVE PATH: simplemoc-cuda/SimpleMOC-kernel_header.h
////////////////////////////////////////////////////////////////////////////////

#ifndef __SimpleMOC_header
#define __SimpleMOC_header


#include<stdio.h>
#include<stdlib.h>
#include<math.h>
#include<string.h>
#include<time.h>
#include<stdbool.h>
#include<limits.h>
#include<assert.h>
#include<pthread.h>
#include<unistd.h>

#ifdef OPENMP
#include<omp.h>
#endif


// #define q0[g] simd_vecs[g].s0
// #define q1[g] simd_vecs[g].s1
// #define q2[g]  simd_vecs[g].s2
// #define sigT[g] simd_vecs[g].s3
// #define tau[g] simd_vecs[g].s4
// #define sigT2[g] simd_vecs[g].s5
// #define expVal[g]  simd_vecs[g].s6
// #define reuse[g]   simd_vecs[g].s7
// #define flux_integral[g]  simd_vecs[g].s8
// #define tally[g]  simd_vecs[g].s9
// #define t1[g]  simd_vecs[g].sa
// #define t2[g]  simd_vecs[g].sb
// #define t3[g]  simd_vecs[g].sc
// #define t4[g]  simd_vecs[g].sd

// User inputs
typedef struct{
	int source_2D_regions;
	int source_3D_regions;
	int coarse_axial_intervals;
	int fine_axial_intervals;
	int decomp_assemblies_ax; // Number of subdomains per assembly axially
	long segments;
	int egroups;
	int nthreads;
	int repeat;
	size_t nbytes;
} Input;

// Source Region Structure
typedef struct{
	float * fine_flux;
	float * fine_source;
	float * sigT;
} Source;

// Local SIMD Vector Arrays
typedef struct{
	float * q0;
	float * q1;
	float * q2;
	float * sigT;
	float * tau;
	float * sigT2;
	float * expVal;
	float * reuse;
	float * flux_integral;
	float * tally;
	float * t1;
	float * t2;
	float * t3;
	float * t4;
} SIMD_Vectors;


void attenuate_segment( Input * __restrict I, Source * __restrict S,
		int QSR_id, int FAI_id, float * __restrict state_flux,
		SIMD_Vectors * __restrict simd_vecs);

// init.c
Source * aligned_initialize_sources( Input * I );
Source * initialize_sources( Input * I );
Source* copy_sources( Input * I, Source *S ); 
Input * set_default_input( void );
SIMD_Vectors aligned_allocate_simd_vectors(Input * I);
SIMD_Vectors allocate_simd_vectors(Input * I);
double get_time(void);

// io.c
void logo(int version);
void center_print(const char *s, int width);
void border_print(void);
void fancy_int( int a );
void print_input_summary(Input * input);
void read_CLI( int argc, char * argv[], Input * input );
void print_CLI_error(void);
void read_input_file( Input * I, char * fname);

// papi.c
void papi_serial_init(void);
void counter_init( int *eventset, int *num_papi_events, Input * I );
void counter_stop( int * eventset, int num_papi_events, Input * I );


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: init.cu
// RELATIVE PATH: simplemoc-cuda/init.cu
////////////////////////////////////////////////////////////////////////////////

#include "SimpleMOC-kernel_header.h"

// Gets I from user and sets defaults
Input * set_default_input( void )
{
  Input * I = (Input *) malloc(sizeof(Input));

  I->source_2D_regions = 5000;
  I->coarse_axial_intervals = 27;
  I->fine_axial_intervals = 5;
  I->decomp_assemblies_ax = 20; // Number of subdomains per assembly axially
#ifdef VERIFY
  I->segments = 1;
#else
  I->segments = 50000000;
#endif
  I->egroups = 128;
  I->repeat = 1;
  return I;
}

Source * initialize_sources( Input * I )
{
  I->nbytes = 0;

  // Source Data Structure Allocation
  Source * sources = (Source *) malloc( I->source_3D_regions * sizeof(Source));
  I->nbytes += I->source_3D_regions * sizeof(Source);

  // Allocate Fine Source Data
  float * data = (float *) malloc(
      I->source_3D_regions * I->fine_axial_intervals *
      I->egroups * sizeof(float));
  I->nbytes += I->source_3D_regions * I->fine_axial_intervals * I->egroups * sizeof(float);
  for( int i = 0; i < I->source_3D_regions; i++ )
    sources[i].fine_source = &data[i*I->fine_axial_intervals*I->egroups];

  // Allocate Fine Flux Data
  data = (float *) malloc(
      I->source_3D_regions * I->fine_axial_intervals * I->egroups * sizeof(float));
  I->nbytes += I->source_3D_regions * I->fine_axial_intervals * I->egroups * sizeof(float);
  for( int i = 0; i < I->source_3D_regions; i++ )
    sources[i].fine_flux = &data[i*I->fine_axial_intervals*I->egroups];

  // Allocate SigT
  data = (float *) malloc( I->source_3D_regions * I->egroups * sizeof(float));
  I->nbytes += I->source_3D_regions * I->egroups * sizeof(float);
  for( int i = 0; i < I->source_3D_regions; i++ )
    sources[i].sigT = &data[i * I->egroups];

  // Initialize fine source and flux to random numbers
  for( int i = 0; i < I->source_3D_regions; i++ )
    for( int j = 0; j < I->fine_axial_intervals; j++ )
      for( int k = 0; k < I->egroups; k++ )
      {
        sources[i].fine_source[j * I->egroups + k] = rand() / (float)RAND_MAX;
        sources[i].fine_flux[j * I->egroups + k] = rand() / (float)RAND_MAX;
      }

  // Initialize SigT Values
  for( int i = 0; i < I->source_3D_regions; i++ )
    for( int j = 0; j < I->egroups; j++ )
      sources[i].sigT[j] = rand() / (float) RAND_MAX;

  return sources;
}



SIMD_Vectors allocate_simd_vectors(Input * I)
{
  SIMD_Vectors A;
  float * ptr = (float * ) malloc( I->egroups * 14 * sizeof(float));
  A.q0 = ptr;
  ptr += I->egroups;
  A.q1 = ptr;
  ptr += I->egroups;
  A.q2 = ptr;
  ptr += I->egroups;
  A.sigT = ptr;
  ptr += I->egroups;
  A.tau = ptr;
  ptr += I->egroups;
  A.sigT2 = ptr;
  ptr += I->egroups;
  A.expVal = ptr;
  ptr += I->egroups;
  A.reuse = ptr;
  ptr += I->egroups;
  A.flux_integral = ptr;
  ptr += I->egroups;
  A.tally = ptr;
  ptr += I->egroups;
  A.t1 = ptr;
  ptr += I->egroups;
  A.t2 = ptr;
  ptr += I->egroups;
  A.t3 = ptr;
  ptr += I->egroups;
  A.t4 = ptr;

  return A;
}

// Timer function. Depends on if compiled with MPI, openmp, or vanilla
double get_time(void)
{
#ifdef OPENMP
  return omp_get_wtime();
#endif

  time_t time;
  time = clock();

  return (double) time / (double) CLOCKS_PER_SEC;
}

Source* copy_sources( Input * I, Source *S ) 
{
  Source * sources = (Source *) malloc( sizeof(Source));

  sources->fine_source = NULL;
  sources->fine_flux = NULL;
  sources->sigT = NULL;

  // Allocate Fine Source Data
  posix_memalign((void**)&(sources->fine_source), 1024,  I->source_3D_regions * I->fine_axial_intervals *
      I->egroups * sizeof(float));

  // Allocate Fine Flux Data
  posix_memalign((void**)&(sources->fine_flux), 1024,  I->source_3D_regions * I->fine_axial_intervals *
      I->egroups * sizeof(float));

  // Allocate SigT
  posix_memalign((void**)&(sources->sigT), 1024,  I->source_3D_regions * I->egroups * sizeof(float));

  // Initialize fine source and flux 
  for( int i = 0; i < I->source_3D_regions; i++ )
    for( int j = 0; j < I->fine_axial_intervals; j++ )
      for( int k = 0; k < I->egroups; k++ )
      {
        sources->fine_source[i * (I->egroups) * (I->fine_axial_intervals) + j * I->egroups + k] 
          = S[i].fine_source[j * I->egroups + k];

        sources->fine_flux[i * (I->egroups) * (I->fine_axial_intervals) + j * I->egroups + k] 
          = S[i].fine_flux[j * I->egroups + k];
      }

  // Initialize 1-D SigT Values
  for( int i = 0; i < I->source_3D_regions; i++ )
    for( int j = 0; j < I->egroups; j++ )
      sources->sigT[i*(I->egroups)+j] = S[i].sigT[j]; 

  return sources;

}




////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: io.cu
// RELATIVE PATH: simplemoc-cuda/io.cu
////////////////////////////////////////////////////////////////////////////////

#include "SimpleMOC-kernel_header.h"

// Prints program logo
void logo(int version)
{
	border_print();
	printf(
"   __           __        ___        __   __           ___  __        ___     \n"
"  /__` |  |\\/| |__) |    |__   |\\/| /  \\ /  ` __ |__/ |__  |__) |\\ | |__  |   \n"
"  .__/ |  |  | |    |___ |___  |  | \\__/ \\__,    |  \\ |___ |  \\ | \\| |___ |___\n" 
	);
	printf("\n");
	border_print();
	printf("\n");

	center_print("Developed at", 79);
	center_print("The Massachusetts Institute of Technology", 79);
	center_print("and", 79);
	center_print("Argonne National Laboratory", 79);
	printf("\n");
	char v[100];
	sprintf(v, "Version: %d", version);
	center_print(v, 79);
	printf("\n");
	border_print();
}

// Prints Section titles in center of 80 char terminal
void center_print(const char *s, int width)
{
	int length = strlen(s);
	int i;
	for (i=0; i<=(width-length)/2; i++) {
		fputs(" ", stdout);
	}
	fputs(s, stdout);
	fputs("\n", stdout);
}

// Prints a border
void border_print(void)
{
	printf(
	"==================================================================="
	"=============\n");
}

// Prints comma separated integers - for ease of reading
void fancy_int( int a )
{
    if( a < 1000 )
        printf("%d\n",a);

    else if( a >= 1000 && a < 1000000 )
        printf("%d,%03d\n", a / 1000, a % 1000);

    else if( a >= 1000000 && a < 1000000000 )
        printf("%d,%03d,%03d\n", a / 1000000, (a % 1000000) / 1000, a % 1000 );

    else if( a >= 1000000000 )
        printf("%d,%03d,%03d,%03d\n",
               a / 1000000000,
               (a % 1000000000) / 1000000,
               (a % 1000000) / 1000,
               a % 1000 );
    else
        printf("%d\n",a);
}

// Prints out the summary of User input
void print_input_summary(Input * I)
{
	center_print("INPUT SUMMARY", 79);
	border_print();
	#ifdef OPENMP
	printf("%-25s%d\n", "Number of Threads:", I->nthreads);
	#endif
	printf("%-25s%d\n", "Kernel execution times:", I->repeat);
	printf("%-25s%d\n", "Energy Groups:", I->egroups);
	printf("%-25s%d\n", "2D Source Regions:", I->source_2D_regions);
	printf("%-25s%d\n", "Coarse Axial Intervals:", I->coarse_axial_intervals);
	printf("%-25s%d\n", "Fine Axial Intervals:", I->fine_axial_intervals);
	printf("%-25s%d\n", "Axial Decomposition:", I->decomp_assemblies_ax);
	printf("%-25s%d\n", "3D Source Regions:", I->source_3D_regions);
	printf("%-25s", "Segments:"); fancy_int(I->segments);
	printf("%-25s%.2f\n", "Memory Estimate (MB):", I->nbytes/1024.0/1024.0);
	border_print();
}

// reads command line inputs and applies options
void read_CLI( int argc, char * argv[], Input * input )
{
	// defaults to max threads on the system	
	#ifdef OPENMP
	input->nthreads = omp_get_num_procs();
	#else
	input->nthreads = 1;
	#endif
	
	// Collect Raw Input
	for( int i = 1; i < argc; i++ )
	{
		char * arg = argv[i];

		// nthreads (-t)
		if( strcmp(arg, "-t") == 0 )
		{
			if( ++i < argc )
				input->nthreads = atoi(argv[i]);
			else
				print_CLI_error();
		}

		// segments (-s)
		else if( strcmp(arg, "-s") == 0 )
		{
			if( ++i < argc )
#ifdef VERIFY
				input->segments = 1;
#else
				input->segments = atoi(argv[i]);
#endif
			else
				print_CLI_error();
		}
		
		// egroups (-e)
		else if( strcmp(arg, "-e") == 0 )
		{
			if( ++i < argc )
				input->egroups = atoi(argv[i]);
			else
				print_CLI_error();
		}
		else if( strcmp(arg, "-n") == 0 )
		{
			if( ++i < argc )
#ifdef VERIFY
				input->repeat = 1;
#else
				input->repeat = atoi(argv[i]);
#endif
			else
				print_CLI_error();
		}
		else
			print_CLI_error();
	}


	// Validate nthreads
	if( input->nthreads < 1 )
		print_CLI_error();
}

// print error to screen, inform program options
void print_CLI_error(void)
{
	printf("Usage: ./SimpleMOC <options>\n");
	printf("Options include:\n");
	printf("  -t <threads>        Number of OpenMP threads to run\n");
	printf("  -s <segments>       Number of segments to process\n");
	printf("  -e <energy groups>  Number of energy groups\n");
	printf("  -n <kernel runs>    Number of kernel execution on a device (GPU)\n");
	exit(1);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: main.cu
// RELATIVE PATH: simplemoc-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <cuda.h>
#include "SimpleMOC-kernel_header.h"

// host 
void attenuate_segment(
    Input *I, Source *S,
    int QSR_id, int FAI_id, float *state_flux,
    SIMD_Vectors *simd_vecs)
{
  // Unload local vector vectors
  float *q0 =            simd_vecs->q0;
  float *q1 =            simd_vecs->q1;
  float *q2 =            simd_vecs->q2;
  float *sigT =          simd_vecs->sigT;
  float *tau =           simd_vecs->tau;
  float *sigT2 =         simd_vecs->sigT2;
  float *expVal =        simd_vecs->expVal;
  float *reuse =         simd_vecs->reuse;
  float *flux_integral = simd_vecs->flux_integral;
  float *tally =         simd_vecs->tally;
  float *t1 =            simd_vecs->t1;
  float *t2 =            simd_vecs->t2;
  float *t3 =            simd_vecs->t3;
  float *t4 =            simd_vecs->t4;

  // Some placeholder constants - In the full app some of these are
  // calculated based off position in geometry. This treatment
  // shaves off a few FLOPS, but is not significant compared to the
  // rest of the function.
  const float dz = 0.1f;
  const float zin = 0.3f; 
  const float weight = 0.5f;
  const float mu = 0.9f;
  const float mu2 = 0.3f;
  const float ds = 0.7f;

  const int egroups = I->egroups;

  // load fine source region flux vector
  float * FSR_flux = &S[QSR_id].fine_flux[FAI_id * egroups];

  if( FAI_id == 0 )
  {
    float * f2 = &S[QSR_id].fine_source[FAI_id*egroups]; 
    float * f3 = &S[QSR_id].fine_source[(FAI_id+1)*egroups]; 
    // cycle over energy groups
#ifdef INTEL
#pragma vector
#elif defined IBM
#pragma vector_level(10)
#endif
    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y2 = f2[g];
      const float y3 = f3[g];

      // do linear "fitting"
      const float c0 = y2;
      const float c1 = (y3 - y2) / dz;

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin;
      q1[g] = c1;
      q2[g] = 0;
    }
  }
  else if ( FAI_id == I->fine_axial_intervals - 1 )
  {
    float * f1 = &S[QSR_id].fine_source[(FAI_id-1)*egroups]; 
    float * f2 = &S[QSR_id].fine_source[FAI_id*egroups]; 
    // cycle over energy groups
#ifdef INTEL
#pragma vector
#elif defined IBM
#pragma vector_level(10)
#endif
    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y1 = f1[g];
      const float y2 = f2[g];

      // do linear "fitting"
      const float c0 = y2;
      const float c1 = (y2 - y1) / dz;

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin;
      q1[g] = c1;
      q2[g] = 0;
    }
  }
  else
  {
    float * f1 = &S[QSR_id].fine_source[(FAI_id-1)*egroups]; 
    float * f2 = &S[QSR_id].fine_source[FAI_id*egroups]; 
    float * f3 = &S[QSR_id].fine_source[(FAI_id+1)*egroups]; 
    // cycle over energy groups
#ifdef INTEL
#pragma vector
#elif defined IBM
#pragma vector_level(10)
#endif
    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y1 = f1[g]; 
      const float y2 = f2[g];
      const float y3 = f3[g];

      // do quadratic "fitting"
      const float c0 = y2;
      const float c1 = (y1 - y3) / (2.f*dz);
      const float c2 = (y1 - 2.f*y2 + y3) / (2.f*dz*dz);

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin + c2*zin*zin;
      q1[g] = c1 + 2.f*c2*zin;
      q2[g] = c2;
    }
  }


  // cycle over energy groups
#ifdef INTEL
#pragma vector
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    // load total cross section
    sigT[g] = S[QSR_id].sigT[g];

    // calculate common values for efficiency
    tau[g] = sigT[g] * ds;
    sigT2[g] = sigT[g] * sigT[g];
  }


  // cycle over energy groups
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    expVal[g] = 1.f - expf( -tau[g] ); // exp is faster on many architectures
  }

  // Flux Integral

  // Re-used Term
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    reuse[g] = tau[g] * (tau[g] - 2.f) + 2.f * expVal[g] 
      / (sigT[g] * sigT2[g]); 
  }


  //#pragma vector alignednontemporal
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    // add contribution to new source flux
    flux_integral[g] = (q0[g] * tau[g] + (sigT[g] * state_flux[g] - q0[g])
        * expVal[g]) / sigT2[g] + q1[g] * mu * reuse[g] + q2[g] * mu2 
      * (tau[g] * (tau[g] * (tau[g] - 3.f) + 6.f) - 6.f * expVal[g]) 
      / (3.f * sigT2[g] * sigT2[g]);
  }


#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    // Prepare tally
    tally[g] = weight * flux_integral[g];
  }

#ifdef INTEL
#pragma vector
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    FSR_flux[g] += tally[g];
  }


  // Term 1
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    t1[g] = q0[g] * expVal[g] / sigT[g];  
  }
  // Term 2
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    t2[g] = q1[g] * mu * (tau[g] - expVal[g]) / sigT2[g]; 
  }
  // Term 3
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    t3[g] =  q2[g] * mu2 * reuse[g];
  }
  // Term 4
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    t4[g] = state_flux[g] * (1.f - expVal[g]);
  }

#ifdef VERIFY
  for( int g = 0; g < egroups; g++) {
    printf("q0[%d] = %f\n", g, q0[g]);
    printf("q1[%d] = %f\n", g, q1[g]);
    printf("q2[%d] = %f\n", g, q2[g]);
    printf("sigT[%d] = %f\n", g, sigT[g]);
    printf("tau[%d] = %f\n", g, tau[g]);
    printf("sigT2[%d] = %f\n", g, sigT2[g]);
    printf("expVal[%d] = %f\n", g, expVal[g]);
    printf("reuse[%d] = %f\n", g, reuse[g]);
    printf("flux_integral[%d] = %f\n", g, flux_integral[g]);
    printf("tally[%d] = %f\n", g, tally[g]);
    printf("t1[%d] = %f\n", g, t1[g]);
    printf("t2[%d] = %f\n", g, t2[g]);
    printf("t3[%d] = %f\n", g, t3[g]);
    printf("t4[%d] = %f\n", g, t4[g]);
  }
#endif

  // Total psi
#ifdef INTEL
#pragma vector aligned
#elif defined IBM
#pragma vector_level(10)
#endif
  for( int g = 0; g < egroups; g++)
  {
    state_flux[g] = t1[g] + t2[g] + t3[g] + t4[g];
  }
}  

__global__
void att (
  const int*__restrict__ QSR_id_acc,
  const int*__restrict__ FAI_id_acc,
  float*__restrict__ fine_flux_acc,
  float*__restrict__ fine_source_acc,
  float*__restrict__ sigT_acc,
  float*__restrict__ state_flux_acc,
  float*__restrict__ v_acc,
  const int fine_axial_intervals,
  const int egroups,
  const int segments )
{
  int gid = blockIdx.x*blockDim.x+threadIdx.x;
  if (gid >= segments) return; 

  const float dz = 0.1f;
  const float zin = 0.3f; 
  const float weight = 0.5f;
  const float mu = 0.9f;
  const float mu2 = 0.3f;
  const float ds = 0.7f;

  int QSR_id = QSR_id_acc[gid];
  int FAI_id = FAI_id_acc[gid];

  // load fine source region flux vector
  int offset = QSR_id * fine_axial_intervals * egroups;

  float *FSR_flux = fine_flux_acc + offset + FAI_id * egroups;

  float* q0 = v_acc;
  float* q1 = v_acc + egroups;
  float* q2 = v_acc + egroups * 2;
  float* sigT = v_acc + egroups * 3;
  float* tau = v_acc + egroups * 4;
  float* sigT2 = v_acc + egroups * 5;
  float* expVal = v_acc + egroups * 6;
  float* reuse = v_acc + egroups * 7;
  float* flux_integral = v_acc + egroups * 8;
  float* tally = v_acc + egroups * 9;
  float* t1 = v_acc + egroups * 10;
  float* t2 = v_acc + egroups * 11;
  float* t3 = v_acc + egroups * 12;
  float* t4 = v_acc + egroups * 13;

  if( FAI_id == 0 )
  {
    float * f2 = fine_source_acc + offset + FAI_id*egroups;
    float * f3 = fine_source_acc + offset + (FAI_id+1)*egroups; 
    // cycle over energy groups
    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y2 = f2[g];
      const float y3 = f3[g];

      // do linear "fitting"
      const float c0 = y2;
      const float c1 = (y3 - y2) / dz;

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin;
      q1[g] = c1;
      q2[g] = 0;
    }
  }
  else if ( FAI_id == fine_axial_intervals - 1 )
  {
    float * f1 = fine_source_acc + offset + (FAI_id-1)*egroups; 
    float * f2 = fine_source_acc + offset + FAI_id*egroups; 

    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y1 = f1[g];
      const float y2 = f2[g];

      // do linear "fitting"
      const float c0 = y2;
      const float c1 = (y2 - y1) / dz;

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin;
      q1[g] = c1;
      q2[g] = 0;
    }
  }
  else
  {
    float * f1 = fine_source_acc + offset + (FAI_id-1)*egroups; 
    float * f2 = fine_source_acc + offset + FAI_id*egroups; 
    float * f3 = fine_source_acc + offset + (FAI_id+1)*egroups; 
    // cycle over energy groups
    for( int g = 0; g < egroups; g++)
    {
      // load neighboring sources
      const float y1 = f1[g]; 
      const float y2 = f2[g];
      const float y3 = f3[g];

      // do quadratic "fitting"
      const float c0 = y2;
      const float c1 = (y1 - y3) / (2.f*dz);
      const float c2 = (y1 - 2.f*y2 + y3) / (2.f*dz*dz);

      // calculate q0, q1, q2
      q0[g] = c0 + c1*zin + c2*zin*zin;
      q1[g] = c1 + 2.f*c2*zin;
      q2[g] = c2;
    }
  }


  // cycle over energy groups
  offset = QSR_id * egroups;
  for( int g = 0; g < egroups; g++)
  {
    // load total cross section
    sigT[g] = sigT_acc[offset + g];

    // calculate common values for efficiency
    tau[g] = sigT[g] * ds;
    sigT2[g] = sigT[g] * sigT[g];

    expVal[g] = 1.f - exp( -tau[g] ); // exp is faster on many architectures
    reuse[g] = tau[g] * (tau[g] - 2.f) + 2.f * expVal[g] / (sigT[g] * sigT2[g]); 

    // add contribution to new source flux
    flux_integral[g] = (q0[g] * tau[g] + (sigT[g] * state_flux_acc[g] - q0[g])
        * expVal[g]) / sigT2[g] + q1[g] * mu * reuse[g] + q2[g] * mu2 
      * (tau[g] * (tau[g] * (tau[g] - 3.f) + 6.f) - 6.f * expVal[g]) 
      / (3.f * sigT2[g] * sigT2[g]);

    tally[g] = weight * flux_integral[g];
    FSR_flux[g] += tally[g];
    t1[g] = q0[g] * expVal[g] / sigT[g];  
    t2[g] = q1[g] * mu * (tau[g] - expVal[g]) / sigT2[g]; 
    t3[g] = q2[g] * mu2 * reuse[g];
    t4[g] = state_flux_acc[g] * (1.f - expVal[g]);
    state_flux_acc[g] = t1[g]+t2[g]+t3[g]+t4[g];
  }
}

int main( int argc, char * argv[] )
{
  unsigned int seed = 2;

  srand(seed);

  // Get Inputs
  Input * I = set_default_input();
  read_CLI( argc, argv, I );

  // Calculate Number of 3D Source Regions
  I->source_3D_regions = (int) ceil((double)I->source_2D_regions *
      I->coarse_axial_intervals / I->decomp_assemblies_ax);

  logo(4); // Based on the 4th version

  // Build Source data (needed when verification is disabled)
  Source *S = initialize_sources(I); 

  // Build Device data from Source data
  Source *S2 = copy_sources(I, S); 

  print_input_summary(I);

  center_print("SIMULATION", 79);
  border_print();
  printf("Attentuating fluxes across segments...\n");

  // Run Simulation Kernel Loop

  // Host allocation
  SIMD_Vectors simd_vecs = allocate_simd_vectors(I);

  float * state_flux = (float *) malloc(I->egroups * sizeof(float));

  // Device allocation
  float * state_flux_device = NULL;
  posix_memalign( (void**)&state_flux_device, 1024, I->egroups * sizeof(float));

  int* QSR_id_arr = NULL;
  int* FAI_id_arr = NULL;
  posix_memalign( (void**)&QSR_id_arr, 1024, sizeof(int) * I->segments );
  posix_memalign( (void**)&FAI_id_arr, 1024, sizeof(int) * I->segments );

  // initialize the state flux 
  for( int i = 0; i < I->egroups; i++ ) {
    state_flux_device[i] = rand_r(&seed) / (float) RAND_MAX;
    state_flux[i] = state_flux_device[i];
  }

  // Verification is performed for one segment;
  // Attentate segment is not run on CPU to reduce simulation time
  for( long i = 0; i < I->segments; i++ )
  {
    // Pick Random QSR
    int QSR_id = rand_r(&seed) % I->source_3D_regions;

    // for device
    QSR_id_arr[i] = QSR_id;

    // Pick Random Fine Axial Interval
    int FAI_id = rand_r(&seed) % I->fine_axial_intervals;

    // for device
    FAI_id_arr[i] = FAI_id;

    // Attenuate Segment for one segment
#ifdef VERIFY
    attenuate_segment( I, S, QSR_id, FAI_id, state_flux, &simd_vecs);
#endif
  }

#ifdef VERIFY
  float* simd_vecs_debug = (float*) malloc (sizeof(float)*I->egroups*14);
#endif

  double start = get_time();

  int fine_axial_intervals = I->fine_axial_intervals;
  int egroups = I->egroups;
  int segments = I->segments;

  int *d_QSR_id;
  int *d_FAI_id;
  float *d_fine_flux;
  float *d_fine_source;
  float *d_sigT;
  float* d_state_flux;
  float* d_simd_vecs;

  cudaMalloc((void**)&d_QSR_id, sizeof(int)*I->segments);
  cudaMemcpy(d_QSR_id, QSR_id_arr, sizeof(int)*I->segments, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_FAI_id, sizeof(int)*I->segments);
  cudaMemcpy(d_FAI_id, FAI_id_arr, sizeof(int)*I->segments, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_fine_flux, 
      sizeof(float) * I->source_3D_regions * I->fine_axial_intervals * I->egroups);

  cudaMemcpy(d_fine_flux, S2->fine_flux, 
      sizeof(float) * I->source_3D_regions * I->fine_axial_intervals * I->egroups,
      cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_fine_source, sizeof(float)*
      I->source_3D_regions * I->fine_axial_intervals * I->egroups);

  cudaMemcpy(d_fine_source, S2->fine_source, 
      sizeof(float) * I->source_3D_regions * I->fine_axial_intervals * I->egroups,
      cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_sigT, sizeof(float)*I->source_3D_regions * I->egroups);
  cudaMemcpy(d_sigT, S2->sigT, 
      sizeof(float) * I->source_3D_regions * I->egroups,
      cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_state_flux, sizeof(float)*I->egroups);
  cudaMemcpy(d_state_flux, state_flux_device,
      sizeof(float) * I->egroups,
      cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_simd_vecs, sizeof(float)*I->egroups*14);

  dim3 grids ((segments+127)/128*128);
  dim3 threads (128);

  double kstart = get_time();

  for (int n = 0; n < I->repeat; n++) 
    att<<<grids, threads>>>(
        d_QSR_id,
        d_FAI_id,
        d_fine_flux,
        d_fine_source,
        d_sigT,
        d_state_flux,
        d_simd_vecs,
        fine_axial_intervals,
        egroups,
        segments );

  cudaDeviceSynchronize();
  double kstop = get_time();

  cudaMemcpy(state_flux_device, d_state_flux, 
      sizeof(float) * I->egroups,
      cudaMemcpyDeviceToHost);

  cudaMemcpy(S2->fine_flux, d_fine_flux, 
      sizeof(float) * I->source_3D_regions * I->fine_axial_intervals * I->egroups,
      cudaMemcpyDeviceToHost);

#ifdef VERIFY
  cudaMemcpy(simd_vecs_debug, d_simd_vecs, 
    sizeof(float) * I->egroups * 14,
    cudaMemcpyDeviceToHost);
#endif

  cudaFree(d_QSR_id);
  cudaFree(d_FAI_id);
  cudaFree(d_fine_flux);
  cudaFree(d_fine_source);
  cudaFree(d_sigT);
  cudaFree(d_state_flux);
  cudaFree(d_simd_vecs);
  
  double stop = get_time();
  printf("Simulation Complete.\n");

#ifdef VERIFY
  const float* q0 = simd_vecs_debug;
  const float* q1 = simd_vecs_debug + egroups;
  const float* q2 = simd_vecs_debug + egroups * 2;
  const float* sigT = simd_vecs_debug + egroups * 3;
  const float* tau = simd_vecs_debug + egroups * 4;
  const float* sigT2 = simd_vecs_debug + egroups * 5;
  const float* expVal = simd_vecs_debug + egroups * 6;
  const float* reuse = simd_vecs_debug + egroups * 7;
  const float* flux_integral = simd_vecs_debug + egroups * 8;
  const float* tally = simd_vecs_debug + egroups * 9;
  const float* t1 = simd_vecs_debug + egroups * 10;
  const float* t2 = simd_vecs_debug + egroups * 11;
  const float* t3 = simd_vecs_debug + egroups * 12;
  const float* t4 = simd_vecs_debug + egroups * 13;
  for (int g = 0; g < I->egroups; g++) {
    printf("q0[%d] = %f\n", g, q0[g]);
    printf("q1[%d] = %f\n", g, q1[g]);
    printf("q2[%d] = %f\n", g, q2[g]);
    printf("sigT[%d] = %f\n", g, sigT[g]);
    printf("tau[%d] = %f\n", g, tau[g]);
    printf("sigT2[%d] = %f\n", g, sigT2[g]);
    printf("expVal[%d] = %f\n", g, expVal[g]);
    printf("reuse[%d] = %f\n", g, reuse[g]);
    printf("flux_integral[%d] = %f\n", g, flux_integral[g]);
    printf("tally[%d] = %f\n", g, tally[g]);
    printf("t1[%d] = %f\n", g, t1[g]);
    printf("t2[%d] = %f\n", g, t2[g]);
    printf("t3[%d] = %f\n", g, t3[g]);
    printf("t4[%d] = %f\n", g, t4[g]);
  }
  
  bool error = false;
  for (int i = 0; i < I->egroups; i++) {
    if ( fabs(state_flux_device[i] - state_flux[i]) > 1e-1 ) {
      printf("%f %f\n", state_flux_device[i], state_flux[i]);
      error = true;
      break;
    }
  }
  if (error)
    printf("Fail\n");
  else
    printf("Success\n");
  
 #endif
  
  border_print();
  center_print("RESULTS SUMMARY", 79);
  border_print();

  printf("%-25s%.3lf seconds\n", "Total kernel time:", kstop-kstart);
  printf("%-25s%.3lf seconds\n", "Device offload time:", stop-start);

  double tpi = ((double) (kstop - kstart) / (I->repeat) /
                (double)I->segments / (double) I->egroups) * 1.0e9;
  printf("%-25s%.3lf ns\n", "Time per Intersection:", tpi);
  border_print();

  free(simd_vecs.q0);
  free(state_flux);
  free(QSR_id_arr);
  free(FAI_id_arr);
  free(state_flux_device);

  free(S2->fine_source);
  free(S2->fine_flux);
  free(S2->sigT);
  free(S2);
  free(S[0].fine_source);
  free(S[0].fine_flux);
  free(S[0].sigT);
  free(S);
  free(I);
  return 0;
}


