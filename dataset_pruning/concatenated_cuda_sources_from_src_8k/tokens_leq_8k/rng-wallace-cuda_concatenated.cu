================================================================================
PROGRAM: rng-wallace-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: constants.h
// RELATIVE PATH: rng-wallace-cuda/constants.h
////////////////////////////////////////////////////////////////////////////////

// ************************************************
// constants.h
// authors: Lee Howes and David B. Thomas
//
// Exactly what it says on the tin. Constant 
// definitions to support the cuda code.
// Define block sizes, number of random
// numbers to generate in a sequence,
// memory offsets etc etc.
// ************************************************

#ifndef _CONSTANTS_H_
#define _CONSTANTS_H_

// Use fast trig functions, drastically changes execution
// time for the Box-Muller, but fast trig appears to give
// adequate random number quality as per the tests
// executed.
#define USE_FAST_TRIG 1

const float PI = 3.14159265f;


// ****************************
// Wallace parameters

const unsigned WALLACE_POOL_SIZE=2048;	// number of random numbers per wallace pool. Must be multiple of 16 for alignment
const unsigned WALLACE_POOL_SIZE_MASK=WALLACE_POOL_SIZE-1;
const unsigned WALLACE_RUNS_PER_THREAD=2;
const unsigned WALLACE_NUM_THREADS=WALLACE_POOL_SIZE/(4*WALLACE_RUNS_PER_THREAD);		// each thread transforms four values from pool
const unsigned WALLACE_MAX_OUTPUTS_PER_ITERATION=4; // maximum number of outputs per iteration if combine count is 1
#define WALLACE_OUTPUT_COMBINE_COUNT_DEF 1
const unsigned WALLACE_OUTPUT_COMBINE_COUNT=WALLACE_OUTPUT_COMBINE_COUNT_DEF;		// combine this many pool samples for each aggregate (can be 1,2 or 4)
const unsigned WALLACE_NUM_BLOCKS = 16384;
const unsigned WALLACE_NUM_POOL_PASSES=1;

const unsigned WALLACE_NUM_OUTPUTS_PER_RUN=1; //2048;

const unsigned WALLACE_NUM_RANDOM_NUMBERS_PER_THREAD=WALLACE_NUM_OUTPUTS_PER_RUN*WALLACE_RUNS_PER_THREAD*WALLACE_MAX_OUTPUTS_PER_ITERATION;
const unsigned WALLACE_TOTAL_NUM_THREADS = WALLACE_NUM_BLOCKS * WALLACE_NUM_THREADS;
const unsigned WALLACE_TOTAL_POOL_SIZE=WALLACE_POOL_SIZE*WALLACE_NUM_BLOCKS;
const unsigned WALLACE_NUM_RANDOM_NUMBERS_PER_BLOCK = WALLACE_NUM_RANDOM_NUMBERS_PER_THREAD*WALLACE_NUM_THREADS;
const unsigned WALLACE_OUTPUT_SIZE=WALLACE_NUM_RANDOM_NUMBERS_PER_BLOCK * WALLACE_NUM_BLOCKS;


// EAch block (threads in a block share) needs a chi2 value for each pool transform
const unsigned WALLACE_CHI2_VALUES_PER_BLOCK = WALLACE_NUM_OUTPUTS_PER_RUN;
// Chi2 is total number of values needed divided by number of values produced per iteration per block.
const unsigned WALLACE_CHI2_COUNT = WALLACE_CHI2_VALUES_PER_BLOCK*WALLACE_NUM_BLOCKS;

const unsigned WALLACE_CHI2_OFFSET=WALLACE_POOL_SIZE;
const unsigned WALLACE_CHI2_SHARED_SIZE = 1;


// ****************************
// Tausworth parameters
const unsigned TAUSWORTHE_NUM_THREADS = 256;
const unsigned TAUSWORTHE_NUM_BLOCKS = 16;
const unsigned TAUSWORTHE_TOTAL_NUM_THREADS = TAUSWORTHE_NUM_THREADS * TAUSWORTHE_NUM_BLOCKS;
const unsigned TAUSWORTHE_NUM_SEEDS_PER_GENERATOR = 4;
const unsigned TAUSWORTHE_NUM_SEEDS = TAUSWORTHE_NUM_BLOCKS * TAUSWORTHE_NUM_THREADS * TAUSWORTHE_NUM_SEEDS_PER_GENERATOR ;
const unsigned TAUSWORTHE_NUM_OUTPUTS_PER_RUN = WALLACE_NUM_OUTPUTS_PER_RUN;
const unsigned TAUSWORTHE_SEED_SIZE = TAUSWORTHE_NUM_THREADS*4;
const unsigned TAUSWORTHE_TOTAL_SEED_SIZE = TAUSWORTHE_SEED_SIZE * TAUSWORTHE_NUM_BLOCKS;
const unsigned TAUSWORTHE_NUM_RANDOM_NUMBERS_PER_THREAD = TAUSWORTHE_NUM_OUTPUTS_PER_RUN * 8;
const unsigned TAUSWORTHE_NUM_RANDOM_NUMBERS_PER_BLOCK = TAUSWORTHE_NUM_RANDOM_NUMBERS_PER_THREAD*TAUSWORTHE_NUM_THREADS;
const unsigned TAUSWORTHE_OUTPUT_SIZE=TAUSWORTHE_NUM_RANDOM_NUMBERS_PER_BLOCK * TAUSWORTHE_NUM_BLOCKS;


// ****************************
// Asian parameters
const unsigned ASIAN_TIME_STEPS=256;
const unsigned ASIAN_PATHS_PER_SIM=256;
// This will be the larger of the thread counts
const unsigned ASIAN_NUM_PARAMETER_VALUES = TAUSWORTHE_TOTAL_NUM_THREADS;

// EAch block (threads in a block share) needs a chi2 value for each pool transform
const unsigned ASIAN_WALLACE_CHI2_VALUES_PER_BLOCK = (ASIAN_PATHS_PER_SIM * ASIAN_TIME_STEPS/4) ;
// Chi2 is total number of values needed divided by number of values produced per iteration per block.
const unsigned ASIAN_WALLACE_CHI2_COUNT = WALLACE_NUM_BLOCKS*ASIAN_WALLACE_CHI2_VALUES_PER_BLOCK;

const unsigned WALLACE_CHI2_OFFSET_ASIAN=WALLACE_POOL_SIZE;


// ****************************
// Lookback parameters
const unsigned LOOKBACK_MAX_T = (4096-256)/TAUSWORTHE_NUM_THREADS;	
const unsigned LOOKBACK_NUM_PARAMETER_VALUES = TAUSWORTHE_TOTAL_NUM_THREADS;
const unsigned LOOKBACK_PATHS_PER_SIM=512;
const unsigned LOOKBACK_TAUSWORTHE_NUM_BLOCKS=16;
const unsigned LOOKBACK_TAUSWORTHE_NUM_THREADS=256;


// ****************************
// Trig functions

#if USE_FAST_TRIG
#define mc_sinf __sinf
#define mc_cosf __cosf
#define mc_logf __logf
#else
#define mc_sinf sinf
#define mc_cosf cosf
#define mc_logf logf
#endif


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cu
// RELATIVE PATH: rng-wallace-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <chrono>
#include <cuda.h>

#include "rand_helpers.h"
#include "constants.h"
#include "wallace_kernel.cu"

int main(int argc, char* argv[]) {
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  // host buffers
  float *hostPool = (float *) malloc(4 * WALLACE_TOTAL_POOL_SIZE);
  for (unsigned i = 0; i < WALLACE_TOTAL_POOL_SIZE; i++) {
    float x = RandN();
    hostPool[i] = x;
  }

  float* rngChi2Corrections = (float *) malloc(4 * WALLACE_CHI2_COUNT);
  for (unsigned int i = 0; i < WALLACE_CHI2_COUNT; i++)
  {
    rngChi2Corrections[i] = MakeChi2Scale(WALLACE_TOTAL_POOL_SIZE);
  }
  float* randomNumbers = (float *) malloc(4 * WALLACE_OUTPUT_SIZE);

  // device buffers
  float *device_randomNumbers;
  float *devicerngChi2Corrections;
  float *devPool;
  cudaMalloc((void **) &devPool, 4 * WALLACE_TOTAL_POOL_SIZE);
  cudaMalloc((void **) &devicerngChi2Corrections, 4 * WALLACE_CHI2_COUNT);
  cudaMalloc((void **) &device_randomNumbers, 4 * WALLACE_OUTPUT_SIZE);

  cudaMemcpy(devPool, hostPool, 4 * WALLACE_TOTAL_POOL_SIZE, cudaMemcpyHostToDevice);
  cudaMemcpy(devicerngChi2Corrections, rngChi2Corrections,
             4 * WALLACE_CHI2_COUNT, cudaMemcpyHostToDevice);

  dim3 rng_wallace_grid(WALLACE_NUM_BLOCKS, 1, 1);
  dim3 rng_wallace_threads(WALLACE_NUM_THREADS, 1, 1);
  const unsigned seed = 1;

  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    rng_wallace <<< rng_wallace_grid, rng_wallace_threads >>> (
        seed, devPool, device_randomNumbers, devicerngChi2Corrections);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average kernel execution time: %f (s)\n", time * 1e-9f / repeat);

  cudaMemcpy(randomNumbers, device_randomNumbers,
             4 * WALLACE_OUTPUT_SIZE, cudaMemcpyDeviceToHost);
#ifdef DEBUG
  // random numbers are different for each i iteration 
  for (unsigned int n = 0; n < WALLACE_OUTPUT_SIZE; n++) 
    printf("%.3f\n", randomNumbers[n]);
#endif

  free(rngChi2Corrections);
  free(randomNumbers);
  free(hostPool);
  cudaFree(devicerngChi2Corrections);
  cudaFree(device_randomNumbers);
  cudaFree(devPool);
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: rand_helpers.h
// RELATIVE PATH: rng-wallace-cuda/rand_helpers.h
////////////////////////////////////////////////////////////////////////////////

// ************************************************
// rand_helpers.h
// authors: Lee Howes and David B. Thomas
//
// Contains support code for the random number
// generation necessary for initialising the 
// cuda simulations correctly.
// 
// Ziggurat code taken from Marsaglia's
// paper.
// ************************************************

#ifndef __rand_helpers_h
#define __rand_helpers_h

// RNG choices
#define USE_ZIGGURAT 0
#define USE_GSL 0


#include <math.h>
#include <assert.h>

#if USE_GSL
#include <gsl/gsl_rng.h>
#include <gsl/gsl_randist.h>
#endif


unsigned Kiss()
{
	static unsigned z=362436069, w=521288629, jsr=123456789, jcong=380116160;

	z=36969*(z&65535)+(z>>16);
	w=18000*(w&65535)+(w>>16);
	unsigned mwc=(z<<16)+w;
	jsr^=(jsr<<17);
	jsr^=(jsr>>13);
	jsr^=(jsr<<5);
	jcong=69069*jcong+1234567;
	return (mwc^jcong)+jsr;
}

double Rand()
{
	unsigned long long x=Kiss();
	x=(x<<32)|Kiss();
	return x*5.4210108624275221703311375920553e-20;
}

#if USE_GSL
const gsl_rng_type **t, **t0;
gsl_rng *rng;
bool initialised = false;

void initRand()
{
    gsl_rng_env_setup();

    t0 = gsl_rng_types_setup ();

    printf ("Available generators:\n");

    for (t = t0; *t != 0; t++)
    {
        printf ("%s\n", (*t)->name);
        if( strcmp("mt19937_1999", (*t)->name) == 0 ) break;
    }

    rng = gsl_rng_alloc (*t);
}

double RandN()
{
    return gsl_ran_gaussian_ziggurat  (rng, 1.0);

}
#else

#if USE_ZIGGURAT

/* Period parameters */  
#define CPU_MT_N 624
#define CPU_MT_M 397
#define MATRIX_A 0x9908b0dfUL   /* constant vector a */
#define CPU_MT_UPPER_MASK 0x80000000UL /* most significant w-r bits */
#define CPU_MT_LOWER_MASK 0x7fffffffUL /* least significant r bits */

// MT
unsigned long init[4]={0x123, 0x234, 0x345, 0x456}, length=4;

static unsigned long mt[CPU_MT_N]; /* the array for the state vector  */
static int mti=CPU_MT_N+1; /* mti==N+1 means mt[N] is not initialized */

/* initializes mt[N] with a seed */
void init_genrand(unsigned long s)
{
    mt[0]= s & 0xffffffffUL;
    for (mti=1; mti<CPU_MT_N; mti++) {
        mt[mti] = 
	    (1812433253UL * (mt[mti-1] ^ (mt[mti-1] >> 30)) + mti); 
        /* See Knuth TAOCP Vol2. 3rd Ed. P.106 for multiplier. */
        /* In the previous versions, MSBs of the seed affect   */
        /* only MSBs of the array mt[].                        */
        /* 2002/01/09 modified by Makoto Matsumoto             */
        mt[mti] &= 0xffffffffUL;
        /* for >32 bit machines */
    }
}

/* initialize by an array with array-length */
/* init_key is the array for initializing keys */
/* key_length is its length */
/* slight change for C++, 2004/2/26 */
void init_by_array(unsigned long init_key[], int key_length)
{
    int i, j, k;
    init_genrand(19650218UL);
    i=1; j=0;
    k = (CPU_MT_N>key_length ? CPU_MT_N : key_length);
    for (; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i-1] ^ (mt[i-1] >> 30)) * 1664525UL))
          + init_key[j] + j; /* non linear */
        mt[i] &= 0xffffffffUL; /* for WORDSIZE > 32 machines */
        i++; j++;
        if (i>=CPU_MT_N) { mt[0] = mt[CPU_MT_N-1]; i=1; }
        if (j>=key_length) j=0;
    }
    for (k=CPU_MT_N-1; k; k--) {
        mt[i] = (mt[i] ^ ((mt[i-1] ^ (mt[i-1] >> 30)) * 1566083941UL))
          - i; /* non linear */
        mt[i] &= 0xffffffffUL; /* for WORDSIZE > 32 machines */
        i++;
        if (i>=CPU_MT_N) { mt[0] = mt[CPU_MT_N-1]; i=1; }
    }

    mt[0] = 0x80000000UL; /* MSB is 1; assuring non-zero initial array */ 
}

/* generates a random number on [0,0xffffffff]-interval */
unsigned long genrand_int32(void)
{
    unsigned long y;
    static unsigned long mag01[2]={0x0UL, MATRIX_A};
    /* mag01[x] = x * MATRIX_A  for x=0,1 */

    if (mti >= CPU_MT_N) { /* generate N words at one time */
        int kk;

        if (mti == CPU_MT_N+1)   /* if init_genrand() has not been called, */
            init_genrand(5489UL); /* a default initial seed is used */

        for (kk=0;kk<CPU_MT_N-CPU_MT_M;kk++) {
            y = (mt[kk]&CPU_MT_UPPER_MASK)|(mt[kk+1]&CPU_MT_LOWER_MASK);
            mt[kk] = mt[kk+CPU_MT_M] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        for (;kk<CPU_MT_N-1;kk++) {
            y = (mt[kk]&CPU_MT_UPPER_MASK)|(mt[kk+1]&CPU_MT_LOWER_MASK);
            mt[kk] = mt[kk+(CPU_MT_M-CPU_MT_N)] ^ (y >> 1) ^ mag01[y & 0x1UL];
        }
        y = (mt[CPU_MT_N-1]&CPU_MT_UPPER_MASK)|(mt[0]&CPU_MT_LOWER_MASK);
        mt[CPU_MT_N-1] = mt[CPU_MT_M-1] ^ (y >> 1) ^ mag01[y & 0x1UL];

        mti = 0;
    }
  
    y = mt[mti++];

    /* Tempering */
    y ^= (y >> 11);
    y ^= (y << 7) & 0x9d2c5680UL;
    y ^= (y << 15) & 0xefc60000UL;
    y ^= (y >> 18);

    return y;
}

double genrand_real2(void)
{
    return genrand_int32()*(1.0/4294967296.0); 
    /* divided by 2^32 */
}

double genrand_real3(void)
{
    return (((double)genrand_int32()) + 0.5)*(1.0/4294967296.0); 
    /* divided by 2^32 */
}


// ZIGGURAT
#define abs(X) abs((int)X)
//#define SHR3 (jz=jsr, jsr^=(jsr<<13), jsr^=(jsr>>17), jsr^=(jsr<<5),jz+jsr)
#define SHR3 genrand_int32()
//#define UNI (.5 + (signed) SHR3 * .2328306e-9)
#define UNI genrand_real3()  
#define RandN() (hz=SHR3, iz=hz&127, (abs(hz)<kn[iz])? hz*wn[iz] : nfix())

static unsigned long iz,jz,jsr=123456789,kn[128],ke[256];
static long hz; static float wn[128],fn[128], we[256],fe[256];

float nfix(void) { /*provides RNOR if #define cannot */
    const float r = 3.442620f; static float x, y;
    for(;;){ x=hz*wn[iz];
        if(iz==0){ 
            do{
                x=-log(UNI)*0.2904764; 
                y=-log(UNI);
            } while(y+y<x*x);
            return (hz>0)? r+x : -r-x;
        }
        if( fn[iz]+UNI*(fn[iz-1]-fn[iz]) < exp(-.5*x*x) ) return x;
        hz=SHR3; iz=hz&127;if(abs(hz)<kn[iz]) return (hz*wn[iz]);
    } 
}


/*--------This procedure sets the seed and creates the tables------*/
void initRand() {
    unsigned long jsrseed = 123456789;
    const double m1 = 2147483648.0, m2 = 4294967296.;
    double dn=3.442619855899,tn=dn,vn=9.91256303526217e-3, q;
    double de=7.697117470131487, te=de, ve=3.949659822581572e-3;
    int i; jsr=jsrseed;

    /* Tables for RNOR: */ q=vn/exp(-.5*dn*dn);
    kn[0]=(dn/q)*m1; kn[1]=0;
    wn[0]=q/m1; wn[127]=dn/m1;
    fn[0]=1.; fn[127]=exp(-.5*dn*dn);
    for(i=126;i>=1;i--) {
        dn=sqrt(-2.*log(vn/dn+exp(-.5*dn*dn)));
        kn[i+1]=(dn/tn)*m1; tn=dn;
        fn[i]=exp(-.5*dn*dn); wn[i]=dn/m1; 
    }

    /* Tables for REXP */ q = ve/exp(-de);
    ke[0]=(de/q)*m2; ke[1]=0;
    we[0]=q/m2; we[255]=de/m2;
    fe[0]=1.; fe[255]=exp(-de);
    for(i=254;i>=1;i--) {
        de=-log(ve/de+exp(-de));
        ke[i+1]= (de/te)*m2; te=de;
        fe[i]=exp(-de); we[i]=de/m2;
    }

    init_by_array(init, length);
}







#else

void initRand()
{

}

double RandN()
{
	static bool cached=false;
	static double cn;

	if(cached){
		cached=false;
		return cn;
	}

	double a=sqrt(-2*log(Rand()));
	double b=6.283185307179586476925286766559*Rand();
	cn=sin(b)*a;
	cached=true;
	return cos(b)*a;
}
#endif // USE_ZIGGURAT
#endif // USE_GSL

double MakeChi2Scale(unsigned N)
{
	const double chic1 = sqrt ( sqrt (1.0 - 1.0 / N));
	const double chic2 = sqrt (1.0 - chic1 * chic1);
	return chic1+chic2*RandN();
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: wallace_kernel.cu
// RELATIVE PATH: rng-wallace-cuda/wallace_kernel.cu
////////////////////////////////////////////////////////////////////////////////

// ************************************************
// wallace_kernel.cu
// authors: Lee Howes and David B. Thomas
//
// Wallace random number generator demonstration code.
//
// Contains code both for simply generating the
// next number, such that can be called by
// the options simulations and also for generatedRandomNumberPoolting
// directly into a memory buffer.
//
// Note that in this code, unlike in the descriptions in the chapter, we have given
// each thread a pair of 4 element transforms to perform, each using
// a slightly different hadamard matrix. The reason behind this is that
// the complexity of computation caused a register shortage when 
// 512 threads were needed (2048 pool/4) which is solved by doubling
// the number of values computed per thread and halving the number
// of threads.
// ************************************************


__device__ void Hadamard4x4a(float &p, float &q, float &r, float &s)
{
	float t = (p + q + r + s) / 2;
	p = p - t;
	q = q - t;
	r = t - r;
	s = t - s;
}

__device__ void Hadamard4x4b(float &p, float &q, float &r, float &s)
{
	float t = (p + q + r + s) / 2;
	p = t - p;
	q = t - q;
	r = r - t;
	s = s - t;
}


__global__ void rng_wallace(unsigned m_seed, float *globalPool, float *generatedRandomNumberPool, float *chi2Corrections)
{

  __shared__ float pool[WALLACE_POOL_SIZE + WALLACE_CHI2_SHARED_SIZE];

	const unsigned lcg_a = 241;
	const unsigned lcg_c = 59;
	const unsigned lcg_m = 256;
	const unsigned mod_mask = lcg_m - 1;

	unsigned offset = __mul24(WALLACE_POOL_SIZE, blockIdx.x);

  #pragma unroll
	for (int i = 0; i < 8; i++)
	  pool[threadIdx.x + WALLACE_NUM_THREADS * i] = globalPool[offset + threadIdx.x + WALLACE_NUM_THREADS * i];

	__syncthreads();

	// Loop generating generatedRandomNumberPools repeatedly
	for (int loop = 0; loop < WALLACE_NUM_OUTPUTS_PER_RUN; loop++)
	{

		m_seed = (1664525U * m_seed + 1013904223U) & 0xFFFFFFFF;

		unsigned intermediate_address = __mul24(loop, 8 * WALLACE_TOTAL_NUM_THREADS) + 
			__mul24(8 * WALLACE_NUM_THREADS, blockIdx.x) + threadIdx.x;

		if (threadIdx.x == 0)
			pool[WALLACE_CHI2_OFFSET] = chi2Corrections[__mul24(blockIdx.x, WALLACE_NUM_OUTPUTS_PER_RUN) + loop];
		__syncthreads();
		float chi2CorrAndScale = pool[WALLACE_CHI2_OFFSET];
		for (int i = 0; i < 8; i++)
		{
			generatedRandomNumberPool[intermediate_address + i * WALLACE_NUM_THREADS] = 
				pool[__mul24(i, WALLACE_NUM_THREADS) + threadIdx.x] * chi2CorrAndScale;
		}

		float rin0_0, rin1_0, rin2_0, rin3_0, rin0_1, rin1_1, rin2_1, rin3_1;
		for (int i = 0; i < WALLACE_NUM_POOL_PASSES; i++)
		{
			unsigned seed = (m_seed + threadIdx.x) & mod_mask;
			__syncthreads();
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin0_0 = pool[((seed << 3))];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin1_0 = pool[((seed << 3) + 1)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin2_0 = pool[((seed << 3) + 2)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin3_0 = pool[((seed << 3) + 3)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin0_1 = pool[((seed << 3) + 4)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin1_1 = pool[((seed << 3) + 5)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin2_1 = pool[((seed << 3) + 6)];
			seed = (__mul24(seed, lcg_a) + lcg_c) & mod_mask;
			rin3_1 = pool[((seed << 3) + 7)];

			__syncthreads();

			Hadamard4x4a(rin0_0, rin1_0, rin2_0, rin3_0);
			pool[0 * WALLACE_NUM_THREADS + threadIdx.x] = rin0_0;
			pool[1 * WALLACE_NUM_THREADS + threadIdx.x] = rin1_0;
			pool[2 * WALLACE_NUM_THREADS + threadIdx.x] = rin2_0;
			pool[3 * WALLACE_NUM_THREADS + threadIdx.x] = rin3_0;

			Hadamard4x4b(rin0_1, rin1_1, rin2_1, rin3_1);
			pool[4 * WALLACE_NUM_THREADS + threadIdx.x] = rin0_1;
			pool[5 * WALLACE_NUM_THREADS + threadIdx.x] = rin1_1;
			pool[6 * WALLACE_NUM_THREADS + threadIdx.x] = rin2_1;
			pool[7 * WALLACE_NUM_THREADS + threadIdx.x] = rin3_1;

			__syncthreads();
		}
	}

	__syncthreads();

  #pragma unroll
	for (int i = 0; i < 8; i++)
	  globalPool[offset + threadIdx.x + WALLACE_NUM_THREADS * i] = pool[threadIdx.x + WALLACE_NUM_THREADS * i];
}



