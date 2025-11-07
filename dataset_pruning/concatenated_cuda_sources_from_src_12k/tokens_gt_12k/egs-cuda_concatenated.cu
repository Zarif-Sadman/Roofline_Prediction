================================================================================
PROGRAM: egs-cuda
SOURCE FILES: 7
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/7: EGS.h
// RELATIVE PATH: egs-cuda/EGS.h
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * CUDA_EGS.h, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * CUDA EGS
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

#include <stdlib.h>
#include <stdio.h>
#include <cstdarg>
#include <string>
#include <time.h>
#include <math.h>
#include <cuda_runtime.h>
#include <iostream>
#include <fstream>

using namespace std;


/*****************
 * CONFIGURATION *
 *****************/

// If you want to use an energy spectrum for the source, uncomment the following line,
// if you want to use a monoenergetic source, comment the following line.

#define USE_ENERGY_SPECTRUM

// If you want to measure the average number of iterations of the inner loop perfored in one
// iteration of the outer loop, uncomment the following line. This number provides a good
// indication of the average thread idleness, but will probably slighly decrease the overall
// performance of the simulation.

#define DO_LIST_DEPTH_COUNT


// warp size
#define WARP_SIZE 32

// number of multiprocessors
#define NUM_MULTIPROC 80

// The following is the number of warps in each block. This should be large enough to ensure
// a good occupancy, but it is limited by the available registers and shared memory.
#define SIMULATION_WARPS_PER_BLOCK 16

// The following is the number of blocks that are launched for each multiprocessor. There is
// probably no reason for this to be much larger than 1. More blocks require more global memory.
#define SIMULATION_BLOCKS_PER_MULTIPROC 1

// The following is the number of iterations of the outer loop per simulation kernel. A larger
// number will increase the performance of the simulation because fewer kernels launches will
// be necessary, which all have an overhead cost. However, a larger number will also increase 
// the accumulative effect of single precision rounding errors, thus potentially decreasing
// the accuracy of the simulation.
#define SIMULATION_ITERATIONS 32768



/*************
 * CONSTANTS *
 *************/

#define PI                          3.1415926535F
#define ELECTRON_REST_MASS_FLOAT    0.5110034F          // MeV * c^(-2)
#define ELECTRON_REST_MASS_DOUBLE   0.5110034           // MeV * c^(-2)
#define HC_INVERSE                  80.65506856998F     // (hc)^(-1) in (Angstrom * MeV)^(-1)
#define TWICE_HC2                   0.000307444456F     // 2*(hc)^2 in (Angstrom * Mev)^2

// category names
// p primary (never scattered)
// c compton (Compton scattered once)
// r rayleigh (Rayleigh scattered once)
// m multiple (scattered more than once)
// t total (all photons)
const char categories[] = "pcrmt";

// buffer to read or write strings
#define CHARLEN	1024
char charBuffer[CHARLEN];

const char *input_file;
const char *egsphant_file = "./data/EGS_phantom_32.egsphant";
const char *pegs_file = "./data/EGS_phantom.pegs4dat";
const char *MT_params_file = "./data/MTGP_3217_0-8191.bin";
const char *photon_xsections = "./data/si"; 
const char *atomic_ff_file = "./data/pgs4form.dat";
const char *spec_file = "./data/tungsten-80kVp-4mmAl.spectrum";


/**********************************
 * MISCELLANEOUS TYPE DEFINITIONS *
 **********************************/

typedef unsigned char           uchar;

// the different indices of a thread
typedef struct indices {
    uint b;     // index of the block in the grid
    uchar w;    // index of the warp in the block
    uchar t;    // index of the thread in the warp
    uint p;     // index of the particle on the stack
} indices;


/**************************
 * SIMULATION DEFINITIONS *
 **************************/

// the number of blocks used to run the simulation kernel
#define SIMULATION_NUM_BLOCKS (SIMULATION_BLOCKS_PER_MULTIPROC * NUM_MULTIPROC)

// all data of one particle
typedef struct particle_t {
    uchar   status;     // the current (or next) simulation step for this particle
    uchar   reserved;   // currently not used
    char    charge;     // charge of the particle (always 0, since only photons are considered)
    bool    process;    // bool indicating whether the particle needs to perform the current 
                        // simulation step
    float   e;          // energy
    float   wt;         // statistical weight
    uint    region;     // current region
    uint    latch;      // variable for tracking scatter events
    
    // position
    float   x;
    float   y;
    float   z;

    // direction
    float   u;
    float   v;
    float   w;
} particle_t;

// we split up the data for each particle into 16-byte (128-bit) blocks (one uint4) so that we get
// coalesced global memory accesses
typedef struct stack_t {
    
    // 1st block
    uint4   *a;
    /* consists of
    uchar   status;     // 1 byte
    uchar   reserved;   // 1 byte
    char    charge;     // 1 byte
    bool    process;    // 1 byte
    float   e;          // 4 bytes
    float   wt;         // 4 bytes
    uint    region;     // 4 bytes
    */

    // 2nd block
    uint4   *b;
    /* consists of
    uint    latch;      // 4 bytes
    float   x;          // 4 bytes
    float   y;          // 4 bytes
    float   z;          // 4 bytes
    */

    // 3rd block
    uint4   *c;
    /* consists of
    float   u;          // 4 bytes
    float   v;          // 4 bytes
    float   w;          // 4 bytes
    [not used]          // 4 bytes
    */
} stack_t;

stack_t     d_stack;
__constant__ stack_t    stack;

enum particle_status {
    p_cutoff_discard    = 0x00,
    p_user_discard      = 0x01,
    p_photon_step       = 0x02,
    p_rayleigh          = 0x03,
    p_compton           = 0x04,
    p_photo             = 0x05,
    p_pair              = 0x06,
    p_new_particle      = 0x07,
    p_empty             = 0x08 
};

// number of different particle statuses
#define NUM_CAT 9
// number of different detector categories (primary, compton, rayleigh, multiple)
#define NUM_DETECTOR_CAT 4

// number of blocks of the summing kernel
#define SUM_DETECTOR_NUM_BLOCKS (2 * NUM_DETECTOR_CAT)
// warps per block of the summing kernel
#define SUM_DETECTOR_WARPS_PER_BLOCK 32


// list depth counter
#ifdef DO_LIST_DEPTH_COUNT
__shared__ uint list_depth_shared[SIMULATION_WARPS_PER_BLOCK];
__shared__ uint num_inner_iterations_shared[SIMULATION_WARPS_PER_BLOCK];
typedef ulong total_list_depth_t[SIMULATION_NUM_BLOCKS];
typedef ulong total_num_inner_iterations_t[SIMULATION_NUM_BLOCKS];
total_list_depth_t *d_total_list_depth, *h_total_list_depth;
total_num_inner_iterations_t *d_total_num_inner_iterations, *h_total_num_inner_iterations;
__constant__ total_list_depth_t *total_list_depth;
__constant__ total_num_inner_iterations_t *total_num_inner_iterations;
#endif

__shared__ uint step_counters_shared[SIMULATION_WARPS_PER_BLOCK][NUM_CAT];
__shared__ double combined_weight_list_shared[SIMULATION_WARPS_PER_BLOCK];
__shared__ float weight_list_shared[SIMULATION_WARPS_PER_BLOCK][WARP_SIZE];

typedef float *detector_scores_t[SIMULATION_NUM_BLOCKS][NUM_DETECTOR_CAT];
typedef double total_weights_t[SIMULATION_NUM_BLOCKS];
typedef ulong total_step_counts_t[SIMULATION_NUM_BLOCKS][NUM_CAT];

detector_scores_t d_detector_scores_count, d_detector_scores_energy;
double *d_detector_totals_count[NUM_DETECTOR_CAT], *d_detector_totals_energy[NUM_DETECTOR_CAT];
total_weights_t *d_total_weights;
total_step_counts_t *d_total_step_counts, *h_total_step_counts;

__constant__ detector_scores_t detector_scores_count, detector_scores_energy;
__constant__ double *detector_totals_count[NUM_DETECTOR_CAT], *detector_totals_energy[NUM_DETECTOR_CAT];
__constant__ total_weights_t *total_weights;
__constant__ total_step_counts_t *total_step_counts;


/********************************
 * MERSENNE TWISTER DEFINITIONS *
 ********************************/

#define MT_EXP 3217
// number of elements in the status array
#define MT_N (MT_EXP / 32 + 1)
// next larger multiple of WARP_SIZE
#define MT_NUM_STATUS (((MT_N - 1) / WARP_SIZE + 1) * WARP_SIZE)
// number of random numbers that each thread can use until a status update is necessary
#define MT_NUM_PER_THREAD (MT_N / WARP_SIZE)
#define MT_TABLE_SIZE 16

typedef struct MT_input_param {
    uint    mexp;
    uint    bit_size;
    uint    id;
    uint    M;              // also called pos in the MTGP code
    uint    sh1;
    uint    sh2;
    uint    tbl[4];
    uint    tmp_tbl[4];
    uint    mask;
} MT_input_param;

typedef struct MT_param {
    uint    M;
    uint    sh1;
    uint    sh2;
    uint    mask;
} MT_param;

typedef struct MT_tables_t {
    uint    recursion[MT_TABLE_SIZE];
    uint    tempering[MT_TABLE_SIZE];
} MT_tables_t;

__shared__  MT_param    MT_params_shared[SIMULATION_WARPS_PER_BLOCK];
__shared__  uint        MT_statuses_shared[SIMULATION_WARPS_PER_BLOCK][MT_N];
__shared__  MT_tables_t MT_tables_shared[SIMULATION_WARPS_PER_BLOCK];
__shared__  uchar       rand_idx_shared[SIMULATION_WARPS_PER_BLOCK];
__shared__  float       random_array_shared[SIMULATION_WARPS_PER_BLOCK][WARP_SIZE * MT_NUM_PER_THREAD];

MT_param    *h_MT_params, *d_MT_params;
uint		*h_MT_statuses, *d_MT_statuses;
MT_tables_t *d_MT_tables;

__constant__ uint *MT_statuses;
__constant__ MT_param *MT_params;
__constant__ MT_tables_t *MT_tables;



/************************
 * GEOMETRY DEFINITIONS *
 ************************/

// source
typedef struct source_t {
#ifdef USE_ENERGY_SPECTRUM
    uint    n;
    float   *xi, *wi;
    int     *bin;
#else
	float   energy;
#endif
    float3  source_point;
    float   rectangle_z;
    float2  rectangle_min;
    float2  rectangle_max;
    float2  rectangle_size;
    float   rectangle_area;
} source_t; 

typedef struct detector_t {
    float3  center;
    float2  d;
    uint2   N;
} detector_t;

typedef struct phantom_t {
    uint3   N;
    float   *x_bounds;
    float   *y_bounds;
    float   *z_bounds;
} phantom_t;

detector_t  h_detector;
source_t    h_source;
phantom_t   h_phantom;

__constant__    detector_t  detector;
__constant__    source_t    source;
__constant__    phantom_t   phantom;



/*******************************
 * SIMULATION DATA DEFINITIONS *
 *******************************/

#define BOUND_COMPTON_MASK 0x000EU
#define VACUUM 0xFFFFU
#define VACUUM_STEP 1E8F
#define EPSGMFP 1E-5F
#define SMALL_POLAR_ANGLE_THRESHOLD 1E-20F

enum region_flags {
    f_rayleigh              = 0x0001U,                  // 0000 0000 0000 0001
    f_bound_compton         = 0x0002U,                  // 0000 0000 0000 0010
    f_bound_compton_2       = 0x0006U,                  // 0000 0000 0000 0110
    f_bound_compton_3       = 0x000AU,                  // 0000 0000 0000 1010
    f_bound_compton_4       = 0x000EU,                  // 0000 0000 0000 1110
    f_atomic_relaxation     = 0x0010U,                  // 0000 0000 0001 0000
    f_photo_electron_angular_distribution = 0x0020U,    // 0000 0000 0010 0000
    f_range_rejection       = 0x0040U                   // 0000 0000 0100 0000
};

typedef struct __align__(16) region_data_t {
    ushort  med;
    ushort  flags;
    float   rhof;
    float   pcut;
    float   ecut;
} region_data_t;

region_data_t *d_region_data;
__constant__ region_data_t *region_data;



/**************************
 * MEDIA DATA DEFINITIONS *
 **************************/

const char *data_dir;





////////////////////////////////////////////////////////////////////////////////
// FILE 2/7: bmp.c
// RELATIVE PATH: egs-cuda/bmp.c
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
    bmp.c - read and write bmp images.
    Distributed with Xplanet.  
    Copyright (C) 2002 Hari Nair <hari@alumni.caltech.edu>

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with this program; if not, write to the Free Software
    Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA  02111-1307  USA
****************************************************************************/
#ifdef CUDA_EGS

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct BMPHeader
{
    char bfType[2];       /* "BM" */
    int bfSize;           /* Size of file in bytes */
    int bfReserved;       /* set to 0 */
    int bfOffBits;        /* Byte offset to actual bitmap data (= 54) */
    int biSize;           /* Size of BITMAPINFOHEADER, in bytes (= 40) */
    int biWidth;          /* Width of image, in pixels */
    int biHeight;         /* Height of images, in pixels */
    short biPlanes;       /* Number of planes in target device (set to 1) */
    short biBitCount;     /* Bits per pixel (24 in this case) */
    int biCompression;    /* Type of compression (0 if no compression) */
    int biSizeImage;      /* Image size, in bytes (0 if no compression) */
    int biXPelsPerMeter;  /* Resolution in pixels/meter of display device */
    int biYPelsPerMeter;  /* Resolution in pixels/meter of display device */
    int biClrUsed;        /* Number of colors in the color table (if 0, use 
                             maximum allowed by biBitCount) */
    int biClrImportant;   /* Number of important colors.  If 0, all colors 
                             are important */
};

int read_bmp(const char *filename, int *width, int *height, unsigned char *rgb)
{
    fprintf(stderr, "Sorry, reading of .bmp files isn't supported yet.\n");
    return(0);
}

int write_bmp(const char *filename, int width, int height, char *rgb)
{
    int i, j, ipos;
    int bytesPerLine;
    unsigned char *line;

    FILE *file;
    struct BMPHeader bmph;

    /* The length of each line must be a multiple of 4 bytes */

    bytesPerLine = (3 * (width + 1) / 4) * 4;

    strncpy(bmph.bfType, "BM", 2);
    bmph.bfOffBits = 54;
    bmph.bfSize = bmph.bfOffBits + bytesPerLine * height;
    bmph.bfReserved = 0;
    bmph.biSize = 40;
    bmph.biWidth = width;
    bmph.biHeight = height;
    bmph.biPlanes = 1;
    bmph.biBitCount = 24;
    bmph.biCompression = 0;
    bmph.biSizeImage = bytesPerLine * height;
    bmph.biXPelsPerMeter = 0;
    bmph.biYPelsPerMeter = 0;
    bmph.biClrUsed = 0;       
    bmph.biClrImportant = 0; 

    file = fopen (filename, "wb");
    if (file == NULL) return(0);
  
    fwrite(&bmph.bfType, 2, 1, file);
    fwrite(&bmph.bfSize, 4, 1, file);
    fwrite(&bmph.bfReserved, 4, 1, file);
    fwrite(&bmph.bfOffBits, 4, 1, file);
    fwrite(&bmph.biSize, 4, 1, file);
    fwrite(&bmph.biWidth, 4, 1, file);
    fwrite(&bmph.biHeight, 4, 1, file);
    fwrite(&bmph.biPlanes, 2, 1, file);
    fwrite(&bmph.biBitCount, 2, 1, file);
    fwrite(&bmph.biCompression, 4, 1, file);
    fwrite(&bmph.biSizeImage, 4, 1, file);
    fwrite(&bmph.biXPelsPerMeter, 4, 1, file);
    fwrite(&bmph.biYPelsPerMeter, 4, 1, file);
    fwrite(&bmph.biClrUsed, 4, 1, file);
    fwrite(&bmph.biClrImportant, 4, 1, file);
  
    line = (unsigned char *)malloc(bytesPerLine);
    if (line == NULL)
    {
        fprintf(stderr, "Can't allocate memory for BMP file.\n");
        return(0);
    }

    for (i = height - 1; i >= 0; i--)
    {
        for (j = 0; j < width; j++)
        {
            ipos = 3 * (width * i + j);
            line[3*j] = rgb[ipos + 2];
            line[3*j+1] = rgb[ipos + 1];
            line[3*j+2] = rgb[ipos];
        }
        fwrite(line, bytesPerLine, 1, file);
    }

    free(line);
    fclose(file);

    return(1);
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/7: init.cu
// RELATIVE PATH: egs-cuda/init.cu
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * init.cu, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * CUDA EGS
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

#ifdef CUDA_EGS

// remove all control characters (possibly including spaces) from a string
string trim(string str, bool allowSpace) {
  string trimmed;
  for (uint i = 0; i < str.length(); i++) {
    char c = str[i];
    if ((c > 32) || (allowSpace && (c == 32)))
      trimmed += c;
  }
  return trimmed;
}

// read the Mersenne Twister (MT) parameters from the parameter file, initialize the MTs 
// with the given seed and copy the relevant data to the device
void init_MTs(uint seed) {
  // read MT parameters from file generated with MTGPDC
  FILE *params = fopen(MT_params_file, "rb");
  if (params == NULL)
    printf("Could not open the MT parameter file \"%s\".\n", MT_params_file);

  uint num = SIMULATION_WARPS_PER_BLOCK * SIMULATION_NUM_BLOCKS;
  MT_input_param *input_MTs = (MT_input_param*)malloc(num * sizeof(MT_input_param));
  fread(input_MTs, sizeof(MT_input_param), num, params);
  fclose(params);

  // initialize MTs that will run on GPU
  h_MT_params = (MT_param*)malloc(num * sizeof(MT_param));
  h_MT_statuses = (uint*)malloc(num * MT_NUM_STATUS * sizeof(uint));

  // create look-up tables and store them in textures
  uint size_tbl = num * sizeof(MT_tables_t);
  MT_tables_t *h_MT_tables = (MT_tables_t*)malloc(size_tbl);
  memset(h_MT_tables, 0, size_tbl);

  // calculate table entries, copy parameters and initialize the MT
  for (uint block = 0; block < SIMULATION_NUM_BLOCKS; block++) {
    for (uint warp = 0; warp < SIMULATION_WARPS_PER_BLOCK; warp++) {

      // set up indices for the table and the MT from the input array
      int MT_idx = block * SIMULATION_WARPS_PER_BLOCK + warp;

      // calculate table entries
      for (uint i = 1; i < MT_TABLE_SIZE; i++) {
        for (uint j = 1, k = 0; j <= i; j <<= 1, k++) {
          if (i & j) {
            h_MT_tables[MT_idx].recursion[i] ^= input_MTs[MT_idx].tbl[k];
            h_MT_tables[MT_idx].tempering[i] ^= input_MTs[MT_idx].tmp_tbl[k];
          }
        }
      }

      // change tempering table to produce float output
      for (uint i = 0; i < MT_TABLE_SIZE; i++)
        h_MT_tables[MT_idx].tempering[i] = (h_MT_tables[MT_idx].tempering[i] >> 9) | 0x3F800001U;

      // copy parameters
      h_MT_params[MT_idx].M = input_MTs[MT_idx].M;
      h_MT_params[MT_idx].sh1 = input_MTs[MT_idx].sh1;
      h_MT_params[MT_idx].sh2 = input_MTs[MT_idx].sh2;
      h_MT_params[MT_idx].mask = input_MTs[MT_idx].mask;

      // initilize the state using the given seed
      uint hidden_seed = h_MT_tables[MT_idx].recursion[4] ^ (h_MT_tables[MT_idx].recursion[8] << 16);
      uint tmp = hidden_seed;
      tmp += tmp >> 16;
      tmp += tmp >> 8;

      memset(&h_MT_statuses[MT_idx * MT_NUM_STATUS], tmp & 0xFF, sizeof(uint) * MT_N);
      h_MT_statuses[MT_idx * MT_NUM_STATUS] = seed;
      h_MT_statuses[MT_idx * MT_NUM_STATUS + 1] = hidden_seed;
      for (uint i = 1; i < MT_N; i++)
        h_MT_statuses[MT_idx * MT_NUM_STATUS + i] ^= 0x6C078965U * (h_MT_statuses[MT_idx * MT_NUM_STATUS + i-1] ^ (h_MT_statuses[MT_idx * MT_NUM_STATUS + i-1] >> 30)) + i;
    }
  }

  // allocate device memory for tables
  cudaMalloc(&d_MT_tables, size_tbl);

  // copy tables to device
  cudaMemcpy(d_MT_tables, h_MT_tables, size_tbl, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(MT_tables, &d_MT_tables, sizeof(MT_tables_t*));

  // allocate memory on device for MTs and copy data from host to device
  cudaMalloc(&d_MT_params, num * sizeof(MT_param));
  cudaMalloc(&d_MT_statuses, num * MT_NUM_STATUS * sizeof(uint));
  cudaMemcpy(d_MT_params, h_MT_params, num * sizeof(MT_param), cudaMemcpyHostToDevice);
  cudaMemcpy(d_MT_statuses, h_MT_statuses, num * MT_NUM_STATUS * sizeof(uint), cudaMemcpyHostToDevice);

  cudaMemcpyToSymbol(MT_params, &d_MT_params, sizeof(MT_param*));
  cudaMemcpyToSymbol(MT_statuses, &d_MT_statuses, sizeof(uint*));

  // free host memory that's no longer used
  free(input_MTs);
  free(h_MT_params);
  free(h_MT_statuses);
  free(h_MT_tables);
}

// allocate memory for the stack and associated counters
void init_stack() {
  uint stack_size = SIMULATION_NUM_BLOCKS * SIMULATION_WARPS_PER_BLOCK * WARP_SIZE;

  cudaMalloc(&d_stack.a, stack_size * sizeof(uint4));
  cudaMalloc(&d_stack.b, stack_size * sizeof(uint4));
  cudaMalloc(&d_stack.c, stack_size * sizeof(uint4));
  cudaMemcpyToSymbol(stack, &d_stack, sizeof(stack_t));

  // allocate step counts on host
  h_total_step_counts = (total_step_counts_t*)malloc(sizeof(total_step_counts_t));

  // init step counts on the device
  cudaMalloc(&d_total_step_counts, sizeof(total_step_counts_t));
  cudaMemset(d_total_step_counts, 0, sizeof(total_step_counts_t));
  cudaMemcpyToSymbol(total_step_counts, &d_total_step_counts, sizeof(total_step_counts_t*));

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  h_total_list_depth = (total_list_depth_t*)malloc(sizeof(total_list_depth_t));
  h_total_num_inner_iterations = (total_num_inner_iterations_t*)malloc(sizeof(total_num_inner_iterations_t));

  cudaMalloc(&d_total_list_depth, sizeof(total_list_depth_t));
  cudaMemset(d_total_list_depth, 0, sizeof(total_list_depth_t));
  cudaMemcpyToSymbol(total_list_depth, &d_total_list_depth, sizeof(total_list_depth_t*));

  cudaMalloc(&d_total_num_inner_iterations, sizeof(total_num_inner_iterations_t));
  cudaMemset(d_total_num_inner_iterations, 0, sizeof(total_num_inner_iterations_t));
  cudaMemcpyToSymbol(total_num_inner_iterations, &d_total_num_inner_iterations, sizeof(total_num_inner_iterations_t*));
#endif
}

// read the source parameters from the input file and copy the relevant data to the device
void init_source() {

  // we are using an energy spectrum
#ifdef USE_ENERGY_SPECTRUM

  // read spectrum file, copied from egs_spectra.cpp
  ifstream sdata(spec_file);
  if (!sdata)
    printf("Could not open spectrum file \"%s\".\n", spec_file);

  char title[1024];
  sdata.getline(title,1023);
  if( sdata.eof() || sdata.fail() || !sdata.good() ) {
    printf("Could not read the title of spectrum file \"%s\".\n", spec_file);
  }
  if( sdata.eof() || sdata.fail() || !sdata.good() ) {
    printf("Could not read the spectrum type and the number of bins in spectrum file \"%s\".\n", spec_file);
  }
  double dum; int nbin, mode;
  sdata >> nbin >> dum >> mode;
  if( sdata.eof() || sdata.fail() || !sdata.good() ) {
    printf("Could not read the spectrum type and the number of bins in spectrum file \"%s\".\n", spec_file);
  }
  if( nbin < 2 ) {
    printf("The number of bins in the spectrum must be at least 2, but found %d in the spectrum file \"%s\".\n", nbin, spec_file);
  }
  if( mode < 0 || mode > 2 ) {
    printf("Unknown spectrum type %d found in spectrum file \"%s\"\n", mode, spec_file);
  }

  double *en_array, *f_array; int ibin;
  f_array = new double [nbin];
  if( mode == 0 || mode == 1 ) {
    en_array = new double [nbin+1];
    en_array[0] = dum; ibin=1;
  }
  else {
    en_array = new double [nbin]; ibin=0;
  }
  for(int j=0; j<nbin; j++) {
    sdata >> en_array[ibin++] >> f_array[j];
    if( sdata.eof() || sdata.fail() || !sdata.good() ) {
      printf("Could not read line %d in spectrum file \"%s\"\n", j+2, spec_file);
      delete [] en_array; delete [] f_array;
    }
    if( mode != 2 && ibin > 1 ) {
      if( en_array[ibin-1] <= en_array[ibin-2] ) {
        printf("Energies are not in increasing order on lines %d and %d in the spectrum file \"%s\".\n", j+2, j+1, spec_file);
      }
    }
    if( mode == 0 ) 
      f_array[j]/=(en_array[ibin-1]-en_array[ibin-2]);
  }

  sdata.close();

  int itype = 1;
  if( mode == 2 ) itype = 0;
  else if( mode == 3 ) itype = 2;
  int nb = itype == 1 ? nbin+1 : nbin;

  int type = itype;
  int Type = itype;

  uint n = nb;
  uint np = n;
  h_source.n = n;

  double *xi = new double[n];
  double *fi = new double[n]; 
  double *wi = new double[n]; 
  int *bin = new int[n];

  double *x = en_array;
  double *f = f_array;

  for(int i=0; i<np; i++) { xi[i] = x[i]; fi[i] = f[i]; }
  if( Type ) xi[np] = x[np]; 
  if( Type == 2 ) fi[np] = f[np];

  double *fcum = new double[np]; bool *not_done = new bool[np];
  double sum = 0, sum1 = 0; int i;
  for(i=0; i<np; i++) {
    if( type == 0 ) fcum[i] = fi[i];
    else if( type == 1 ) fcum[i] = fi[i]*(xi[i+1]-xi[i]);
    else fcum[i] = 0.5*(fi[i]+fi[i+1])*(xi[i+1]-xi[i]);
    sum += fcum[i]; wi[i] = 1; bin[i] = 0; 
    not_done[i] = true; wi[i] = 1;
    if( type == 0 ) sum1 += fcum[i]*xi[i];
    else if( type == 1 ) sum1 += 0.5*fcum[i]*(xi[i+1]+xi[i]);
    else sum1 += fcum[i]*(fi[i]*(2*xi[i]+xi[i+1])+
        fi[i+1]*(xi[i]+2*xi[i+1]))/(3*(fi[i]+fi[i+1]));
  }

  for(i=0; i<np; i++) fi[i] /= sum;
  sum /= np;  int jh, jl; 
  for(i=0; i<np-1; i++) {
    for(jh=0; jh<np-1; jh++) {
      if(not_done[jh] && fcum[jh] > sum) break;
    }
    for(jl=0; jl<np-1; jl++) {
      if(not_done[jl] && fcum[jl] < sum) break;
    }
    double aux = sum - fcum[jl];
    fcum[jh] -= aux; not_done[jl] = false;
    wi[jl] = fcum[jl]/sum; bin[jl] = jh;
  }
  delete [] fcum; delete [] not_done;

  delete [] en_array; delete [] f_array;

  // convert to float
  float *xif = (float*)malloc(n * sizeof(float));
  float *wif = (float*)malloc(n * sizeof(float));

  for (int i = 0; i < n; i++) {
    xif[i] = (float)xi[i];
    wif[i] = (float)wi[i];
  }

  // copy data to device
  cudaMalloc(&h_source.xi, n * sizeof(float));
  cudaMalloc(&h_source.wi, n * sizeof(float));
  cudaMalloc(&h_source.bin, n * sizeof(int));

  cudaMemcpy(h_source.xi, xif, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(h_source.wi, wif, n * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(h_source.bin, bin, n * sizeof(float), cudaMemcpyHostToDevice);

  free(xif);
  free(wif);
  delete[] xi;
  delete[] fi;
  delete[] wi;
  delete[] bin;

  // we are using a monoenergetic source
#else

  // read source energy from the input file
  float e = 0.08;
  h_source.energy = e;

#endif

  // read source position from the input file
  float p1 = 0, p2 = 0, p3 = -30;
  h_source.source_point = make_float3(p1, p2, p3);

  // read collimator rectangle from the input file
  float r1 = -6.4, r2 = -6.4, r3 = 6.4, r4 = 6.4;
  h_source.rectangle_min = make_float2(r1, r2);
  h_source.rectangle_max = make_float2(r3, r4);

  // read source collimator z coordinate from the input file
  float z = -6.4;
  h_source.rectangle_z = z;

  h_source.rectangle_size = make_float2(h_source.rectangle_max.x - h_source.rectangle_min.x, 
      h_source.rectangle_max.y - h_source.rectangle_min.y);
  h_source.rectangle_area = h_source.rectangle_size.x * h_source.rectangle_size.y;

  cudaMemcpyToSymbol(source, &h_source, sizeof(source));

  printf("\nSource\n");
#ifdef USE_ENERGY_SPECTRUM
  printf("  Spectrum file . . . . . . . %s\n", spec_file);
#else
  printf("  Energy  . . . . . . . . . . %f\n", h_source.energy);
#endif
  printf("  Position  . . . . . . . . . x = %f, y = %f, z = %f\n", h_source.source_point.x, h_source.source_point.y, h_source.source_point.z);
  printf("  Collimator\n");
  printf("    x . . . . . . . . . . . . min = %f, max = %f\n", h_source.rectangle_min.x, h_source.rectangle_max.x);
  printf("    y . . . . . . . . . . . . min = %f, max = %f\n", h_source.rectangle_min.y, h_source.rectangle_max.y);
  printf("    z . . . . . . . . . . . . %f\n", h_source.rectangle_z);
}

// read the detector parameters from the input file and copy the relevant data to the device
void init_detector() {
  float p1 = 0, p2 = 0, p3 = 30;

  h_detector.center = make_float3(p1, p2, p3);

  // read detector size from the input file
  int s1 = 512, s2 = 512;
  h_detector.N = make_uint2(s1, s2);

  // read detector pixel size from the input file
  float ps1 = 0.1, ps2 = 0.1;
  h_detector.d = make_float2(ps1, ps2);

  // copy detector parameters to the device
  cudaMemcpyToSymbol(detector, &h_detector, sizeof(detector));

  // init detector scores on the device
  uint size_det_f = h_detector.N.x * h_detector.N.y * sizeof(float);
  uint size_det_d = h_detector.N.x * h_detector.N.y * sizeof(double);

  for (uchar i = 0; i < SIMULATION_NUM_BLOCKS; i++) {
    for (uchar j = 0; j < NUM_DETECTOR_CAT; j++) {
      cudaMalloc(&d_detector_scores_count[i][j], size_det_f);
      cudaMemset(d_detector_scores_count[i][j], 0, size_det_f);
      cudaMalloc(&d_detector_scores_energy[i][j], size_det_f);
      cudaMemset(d_detector_scores_energy[i][j], 0, size_det_f);
    }
  }

  for (uchar i = 0; i < NUM_DETECTOR_CAT; i++) {
    cudaMalloc(&d_detector_totals_count[i], size_det_d);
    cudaMemset(d_detector_totals_count[i], 0, size_det_d);
    cudaMalloc(&d_detector_totals_energy[i], size_det_d);
    cudaMemset(d_detector_totals_energy[i], 0, size_det_d);
  }

  cudaMemcpyToSymbol(detector_scores_count, &d_detector_scores_count, sizeof(detector_scores_t));
  cudaMemcpyToSymbol(detector_scores_energy, &d_detector_scores_energy, sizeof(detector_scores_t));
  cudaMemcpyToSymbol(detector_totals_count, &d_detector_totals_count, sizeof(d_detector_totals_count));
  cudaMemcpyToSymbol(detector_totals_energy, &d_detector_totals_energy, sizeof(d_detector_totals_energy));

  // init total weights on the device
  cudaMalloc(&d_total_weights, sizeof(total_weights_t));
  cudaMemset(d_total_weights, 0, sizeof(total_weights_t));
  cudaMemcpyToSymbol(total_weights, &d_total_weights, sizeof(total_weights_t*));

  printf("\nDetector\n");
  printf("  Position  . . . . . . . . . x = %f, y = %f, z = %f\n", h_detector.center.x, h_detector.center.y, h_detector.center.z);
  printf("  Size (pixels) . . . . . . . x = %d, y = %d\n", h_detector.N.x, h_detector.N.y);
  printf("  Pixel size  . . . . . . . . x = %f, y = %f\n", h_detector.d.x, h_detector.d.y);
}

// populate the region data with the values read from the egsphant file and copy it to the device
void init_regions(uint nreg, medium_t **media, int *media_indices, float *densities) {
  uint size = (nreg + 1) * sizeof(region_data_t);
  region_data_t *h_region_data = (region_data_t*)malloc(size);

  // region 0 is outside of simulation geometry
  h_region_data[0].med = VACUUM;
  h_region_data[0].flags = 0;
  h_region_data[0].rhof = 0.0F;
  h_region_data[0].pcut = 0.0F;
  h_region_data[0].ecut = 0.0F;

  for (uint i = 1; i < nreg + 1; i++) {
    ushort med = media_indices[i - 1] - 1;
    h_region_data[i].med = med;
    if (med == VACUUM) {
      h_region_data[i].flags = 0;
      h_region_data[i].rhof = 0.0F;
      h_region_data[i].pcut = 0.0F;
      h_region_data[i].ecut = 0.0F;
    } 
    else {
      h_region_data[i].flags = f_rayleigh;
      if (densities[i - 1] == 0.0F)
        h_region_data[i].rhof = 1.0F;
      else
        h_region_data[i].rhof = densities[i - 1] / (float)media[med]->rho;
      h_region_data[i].pcut = (float)media[med]->ap;
      h_region_data[i].ecut = (float)media[med]->ae;
    }
  }

  // allocate device memory region data
  cudaMalloc(&d_region_data, size);

  // copy region data to device
  cudaMemcpy(d_region_data, h_region_data, size, cudaMemcpyHostToDevice);
  cudaMemcpyToSymbol(region_data, &d_region_data, sizeof(region_data_t*));

  // free host memory
  free(h_region_data);
}

// read the egsphant file and copy the phantom data to the device
void init_phantom() {
  // read egsphant file
  FILE *f = fopen(egsphant_file, "r");
  if (f == NULL)    printf("Could not open the phantom file \"%s\".\n", egsphant_file);

  int nmed = 0; // number of media
  if (fscanf(f, "%d\n", &nmed) != 1)
    printf("Could not read the number of media form the phantom file \"%s\".\n", egsphant_file);

  // read media names
  string *media_names = new string[nmed];
  for (int i = 0; i < nmed; i++) {
    char mBuf[1024];
    if (!fgets(mBuf, 1024, f))
      printf("Could not read medium name (i = %d) in the phantom file \"%s\".\n", i , egsphant_file);
    media_names[i] = trim(string(mBuf), true);
    if (media_names[i].compare("") == 0)
      printf("Medium name cannot be empty (i = %d) in the phantom file \"%s\".\n", i , egsphant_file);
  }

  // skip next line (contains dummy input)
  char dummyBuf[1024];
  fgets(dummyBuf, 1024, f);

  // read voxel numbers
  int nx, ny, nz;
  if (fscanf(f, "%d %d %d\n", &nx, &ny, &nz) != 3)
    printf("Could not read the voxel numbers in the phantom file \"%s\".\n", egsphant_file);

  // read voxel boundaries
  float *x_bounds = (float*)malloc((nx + 1) * sizeof(float));
  for (int i = 0; i <= nx; i++) {
    if (fscanf(f, "%f", x_bounds + i) != 1)
      printf("Could not read x coordinate of voxel boundary (i = %d) in the phantom file \"%s\".\n", i , egsphant_file);
  }
  float *y_bounds = (float*)malloc((ny + 1) * sizeof(float));
  for (int i = 0; i <= ny; i++) {
    if (fscanf(f, "%f", y_bounds + i) != 1)
      printf("Could not read y coordinate of voxel boundary (i = %d) in the phantom file \"%s\".\n", i , egsphant_file);
  }
  float *z_bounds = (float*)malloc((nz + 1) * sizeof(float));
  for (int i = 0; i <= nz; i++) {
    if (fscanf(f, "%f", z_bounds + i) != 1)
      printf("Could not read z coordinate of voxel boundary (i = %d) in the phantom file \"%s\".\n", i , egsphant_file);
  }

  // read media indices
  int *media_indices = (int*)malloc(nx * ny * nz * sizeof(int));
  for (int z = 0; z < nz; z++) {
    for (int y = 0; y < ny; y++) {
      for (int x = 0; x < nx; x++) {
        if (fscanf(f, "%1d", media_indices + x + y * nx + z * nx * ny) != 1)
          printf("Could not read media index (x = %d, y = %d, z = %d) in the phantom file \"%s\".\n", x, y, z , egsphant_file);
      }
    }

    // skip blank line
    char dummyBuf[1024];
    fgets(dummyBuf, 1024, f);
    if (trim(string(dummyBuf), false).compare("") != 0)
      printf("Expected empty line but found \"%s\" (z = %d) in the phantom file \"%s\".\n", dummyBuf, z, egsphant_file);
  }

  // read densities
  float *densities = (float*)malloc(nx * ny * nz * sizeof(float));
  for (int z = 0; z < nz; z++) {
    for (int y = 0; y < ny; y++) {
      for (int x = 0; x < nx; x++) {
        if (fscanf(f, "%f", densities + x + y * nx + z * nx * ny) != 1)
          printf("Could not read density (x = %d, y = %d, z = %d) in the phantom file \"%s\".\n", x, y, z , egsphant_file);
      }
    }

    // skip blank line
    char dummyBuf[1024];
    fgets(dummyBuf, 1024, f);
    if (trim(string(dummyBuf), false).compare("") != 0)
      printf("Expected empty line but found \"%s\" (z = %d) in the phantom file \"%s\".\n", dummyBuf, z, egsphant_file);
  }

  fclose(f);

  // copy phantom data to device
  h_phantom.N.x = nx;
  h_phantom.N.y = ny;
  h_phantom.N.z = nz;

  cudaMalloc(&h_phantom.x_bounds, (nx + 1) * sizeof(float));
  cudaMalloc(&h_phantom.y_bounds, (ny + 1) * sizeof(float));
  cudaMalloc(&h_phantom.z_bounds, (nz + 1) * sizeof(float));

  cudaMemcpy(h_phantom.x_bounds, x_bounds, (nx + 1) * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(h_phantom.y_bounds, y_bounds, (ny + 1) * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(h_phantom.z_bounds, z_bounds, (nz + 1) * sizeof(float), cudaMemcpyHostToDevice);

  cudaMemcpyToSymbol(phantom, &h_phantom, sizeof(phantom));

  free(x_bounds);
  free(y_bounds);
  free(z_bounds);

  // init media
  medium_t **media = init_media(nmed, media_names);

  // init regions
  init_regions(nx * ny * nz, media, media_indices, densities);

  free(media);
  free(media_indices);
  free(densities);
}

// call the above functions to perfrom the initialization
void init(uint seed) {
  init_MTs(seed);
  init_stack();
  init_source();
  init_detector();
  init_phantom();
}

// free all allocated memory on the host and the device
void free_all() {
  cudaFree(d_MT_tables);
  cudaFree(d_MT_params);
  cudaFree(d_MT_statuses);

  cudaFree(d_stack.a);
  cudaFree(d_stack.b);
  cudaFree(d_stack.c);

  cudaFree(d_total_step_counts);
  free(h_total_step_counts);
  cudaFree(d_total_weights);

  for (uchar i = 0; i < SIMULATION_NUM_BLOCKS; i++) {
    for (uchar j = 0; j < NUM_DETECTOR_CAT; j++) {
      cudaFree(d_detector_scores_count[i][j]);
      cudaFree(d_detector_scores_energy[i][j]);
    }
  }

  for (uchar i = 0; i < NUM_DETECTOR_CAT; i++) {
    cudaFree(d_detector_totals_count[i]);
    cudaFree(d_detector_totals_energy[i]);
  }

#ifdef USE_ENERGY_SPECTRUM
  cudaFree(h_source.xi);
  cudaFree(h_source.wi);
  cudaFree(h_source.bin);
#endif

  cudaFree(h_phantom.x_bounds);
  cudaFree(h_phantom.y_bounds);
  cudaFree(h_phantom.z_bounds);

  cudaFree(d_region_data);
  cudaFree(d_ge);
  cudaFree(d_gmfp);
  cudaFree(d_gbr1);
  cudaFree(d_gbr2);
  cudaFree(d_cohe);
  cudaFree(d_pmax);
  cudaFree(d_rayleigh_data);
  cudaFree(d_i_array);


  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  cudaFree(d_total_list_depth);
  cudaFree(d_total_num_inner_iterations);
  free(h_total_list_depth);
  free(h_total_num_inner_iterations);
#endif
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/7: kernels.cu
// RELATIVE PATH: egs-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * kernels.cu, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

#ifdef CUDA_EGS
#define MASK 0xFFFFFFFF

/* * * * * * * * * * * * * * *
 * General Helper Functions  *
 * * * * * * * * * * * * * * */

// the maximum number of ULPs that two floats may differ and still be considered "almost equal"
#define MAX_ULPS 20

// check whether two floats are almost equal
// taken from http://www.cygnus-software.com/papers/comparingfloats/comparingfloats.htm
__device__ bool almostEqual(float A, float B) {
  // Make sure maxUlps is non-negative and small enough that the
  // default NAN won't compare as equal to anything.

  // Make aInt lexicographically ordered as a twos-complement int
  int aInt = *(int*)&A;
  if (aInt < 0)
    aInt = 0x80000000 - aInt;

  // Make bInt lexicographically ordered as a twos-complement int
  int bInt = *(int*)&B;
  if (bInt < 0)
    bInt = 0x80000000 - bInt;

  int intDiff = abs(aInt - bInt);
  if (intDiff <= MAX_ULPS)
    return true;

  return false;
}

// calculate indices of this thread
__device__ indices get_indices() {
  indices idx;
  // index of the block in the grid
  idx.b = blockIdx.y * gridDim.x + blockIdx.x;

  // index of the particle on the stack
  idx.p = idx.b * blockDim.x + threadIdx.x;

  // index of the warp in the block
  idx.w = threadIdx.x / WARP_SIZE;

  // index of the thread in the warp
  idx.t = threadIdx.x % WARP_SIZE;

  return idx;
}



/* * * * * * * * * * * * * * * * * * *
 * Random Number Generator Functions *
 * * * * * * * * * * * * * * * * * * */

/****************************************************************************
 * ALL THESE FUNCTIONS MUST *ALWAYS* BE CALLED BY *ALL* THREADS IN THE WARP *
 ****************************************************************************/

// update the array with random numbers for one warp
// This implements the Mersenne Twister for Graphic Processors (MTGP) and the
// code is largely based on the code available at http://www.math.sci.hiroshima-u.ac.jp/~m-mat/MT/MTGP/index.html
__device__ __noinline__ void MT_generate_array() {
  indices idx = get_indices();

  volatile uint *status = MT_statuses_shared[idx.w];
  volatile float *random_array = random_array_shared[idx.w];

  uint M = MT_params_shared[idx.w].M;
  uint mask = MT_params_shared[idx.w].mask;
  uint sh1 = MT_params_shared[idx.w].sh1;
  uint sh2 = MT_params_shared[idx.w].sh2;

  int first_bound = MT_N - M;
  if (first_bound > WARP_SIZE * MT_NUM_PER_THREAD)
    first_bound = WARP_SIZE * MT_NUM_PER_THREAD;

  // update first min(N - M, MT_NUM_PER_WARP) elements
  for (uint i = idx.t; i < first_bound; i += WARP_SIZE) {
    // recursion
    uint x = (status[i] & mask) ^ status[i + 1];
    x ^= x << sh1;
    x ^= status[i + M] >> sh2;
    x ^= MT_tables_shared[idx.w].recursion[x & 0x0FU];

    // temper output and fill random array
    uint t = status[i + M - 1];
    t ^= t >> 16;
    t ^= t >> 8;
    // set the last bit to 1 to get a float in the range (1,2) (excluding endpoints)
    t = ((x >> 9) ^ MT_tables_shared[idx.w].tempering[t & 0x0FU]) | 0x01U;
    random_array[i] = *((float*)&t) - 1.0F;

    // update status
    status[i] = x;
  }

  // update remaining elements
  for (int i = first_bound + idx.t; i < MT_N; i += WARP_SIZE) {
    // recursion
    uint x = (status[i] & mask) ^ status[i + 1 - (i + 1 >= MT_N ? MT_N : 0)];
    x ^= x << sh1;
    x ^= status[i + M - (i + M >= MT_N ? MT_N : 0)] >> sh2;
    x ^= MT_tables_shared[idx.w].recursion[x & 0x0FU];

    // temper output and fill random array
    if (i < WARP_SIZE * MT_NUM_PER_THREAD) {
      uint t = status[i + M - 1 - (i + M - 1 >= MT_N ? MT_N : 0)];
      t ^= t >> 16;
      t ^= t >> 8;
      t = ((x >> 9) ^ MT_tables_shared[idx.w].tempering[t & 0x0FU]) | 0x01U;
      random_array[i] = *((float*)&t) - 1.0F;
    }

    // update status
    status[i] = x;
  }
}

// read the status of the MT for this warp from global memory
__device__ void MT_read_status(indices idx) {
  uint MT_idx = idx.b * SIMULATION_WARPS_PER_BLOCK + idx.w;

  volatile uchar *rand_idx = rand_idx_shared;
  if (idx.t == 0) {
    MT_params_shared[idx.w] = MT_params[MT_idx];
    rand_idx[idx.w] = 0;
  }

  for (uint i = idx.t; i < MT_N; i += WARP_SIZE)
    MT_statuses_shared[idx.w][i] = MT_statuses[MT_idx * MT_NUM_STATUS + i];

  ((uint*)&(MT_tables_shared[idx.w]))[idx.t] = ((uint*)&(MT_tables[MT_idx]))[idx.t];

  MT_generate_array();
}

// write the status of the MT for this warp to global memory
__device__ void MT_write_status(indices idx) {
  uint MT_idx = idx.b * SIMULATION_WARPS_PER_BLOCK + idx.w;

  for (uint i = idx.t; i < MT_N; i += WARP_SIZE)
    MT_statuses[MT_idx * MT_NUM_STATUS + i] = MT_statuses_shared[idx.w][i];
}

// get the next random number
__device__ float get_rand(indices idx) {
  volatile uchar *rand_idx = rand_idx_shared;
  int i = rand_idx[idx.w] + 1;

  // all random numbers int he current array have been used, update the array
  if (i >= MT_NUM_PER_THREAD) {
    MT_generate_array();
    i = 0;
  }

  if (idx.t == 0)
    rand_idx[idx.w] = i;

  // return the random number for this thread
  return random_array_shared[idx.w][i * WARP_SIZE + idx.t];
}



/* * * * * * * * * * * *
 * Geometry Functions  *
 * * * * * * * * * * * */

// Determine the index i such that the point p lies between bounds[i] and bounds[i+1].
// Code was taken from the function isWhere of the class EGS_PlanesT in the file
// egs_planes.h (v 1.17 2009/07/06) and the function findRegion of the class EGS_BaseGeometry
// in the file egs_base_geometry.h (v 1.26 2008/09/22) of the EGSnrc C++ Class Library.
__device__ int isWhere(float p, uint nreg, float *bounds) {
  if ((p < bounds[0]) || (p > bounds[nreg]))
    return -1;
  if (nreg == 1)
    return 0;

  int ml = 0;
  int mu = nreg;
  while (mu - ml > 1) {
    int mav = (ml + mu) / 2;
    if (p <= bounds[mav])
      mu = mav; 
    else 
      ml = mav;
  }
  return  mu - 1;
}

// Determine the distance t to the next voxel boundary for the particle p and return
// the region index that the particle will enter.
// Code was taken from the function howfar of the class EGS_XYZGeometry in the file
// egs_nd_geometry.h (v 1.26 2009/07/06) of the EGSnrc C++ Class Library.
// Our region indices are shifted by 1 because our outside region is 0, while
// the outside region in the EGSnrc C++ Class Library is -1.
__device__ uint howfar(indices idx, particle_t &p, float &t) {
  if (p.region > 0) {
    // because of the above mentioned shift, we have to substract 1
    uint ir = p.region - 1;

    int iz = ir / (phantom.N.x * phantom.N.y); 
    ir -= iz * phantom.N.x * phantom.N.y; 
    int iy = ir / phantom.N.x;
    int ix = ir - iy * phantom.N.x;
    uint inew = p.region;

    if (p.u > 0.0F) {
      float d = (phantom.x_bounds[ix + 1] - p.x) / p.u;
      if (d <= t) { 
        t = d; 
        if (ix + 1 < phantom.N.x) 
          inew = p.region + 1; 
        else 
          inew = 0;
      }
    }
    else if (p.u < 0.0F) {
      float d = (phantom.x_bounds[ix] - p.x) / p.u;
      if (d <= t) { 
        t = d; 
        if (ix - 1 >= 0) 
          inew = p.region - 1; 
        else 
          inew = 0;
      }
    }

    if (p.v > 0.0F) {
      float d = (phantom.y_bounds[iy + 1] - p.y) / p.v;
      if (d <= t) { 
        t = d; 
        if (iy + 1 < phantom.N.y) 
          inew = p.region + phantom.N.x; 
        else 
          inew = 0;
      }
    }
    else if (p.v < 0.0F) {
      float d = (phantom.y_bounds[iy] - p.y) / p.v;
      if (d <= t) { 
        t = d; 
        if (iy - 1 >= 0) 
          inew = p.region - phantom.N.x; 
        else 
          inew = 0;
      }
    }

    if (p.w > 0.0F) {
      float d = (phantom.z_bounds[iz + 1] - p.z) / p.w;
      if (d <= t) { 
        t = d; 
        if (iz + 1 < phantom.N.z) 
          inew = p.region + phantom.N.x * phantom.N.y; 
        else 
          inew = 0;
      }
    }
    else if (p.w < 0.0F) {
      float d = (phantom.z_bounds[iz] - p.z) / p.w;
      if (d <= t) { 
        t = d; 
        if (iz - 1 >= 0) 
          inew = p.region - phantom.N.x * phantom.N.y; 
        else 
          inew = 0;
      }
    }

    return inew;
  }
  // this part corresponds to the function howfarFromOut of the class EGS_XYZGeometry 
  // in the file egs_nd_geometry.h (v 1.26 2009/07/06) of the EGSnrc C++ Class Library
  else {
    int ix, iy, iz;
    float t1;

    ix = -1;
    if ((p.x <= phantom.x_bounds[0]) && (p.u > 0.0F)) {
      t1 = (phantom.x_bounds[0] - p.x) / p.u; 
      ix = 0;
    }
    else if ((p.x >= phantom.x_bounds[phantom.N.x]) && (p.u < 0.0F)) {
      t1 = (phantom.x_bounds[phantom.N.x] - p.x) / p.u; 
      ix = phantom.N.x - 1;
    }

    if ((ix >= 0) && (t1 <= t)) {
      float y1 = p.y + p.v * t1;
      iy = isWhere(y1, phantom.N.y, phantom.y_bounds);

      if (iy >= 0) {
        float z1 = p.z + p.w * t1;
        iz = isWhere(z1, phantom.N.z, phantom.z_bounds);

        if (iz >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1;             
        }
      }
    }

    iy = -1;
    if ((p.y <= phantom.y_bounds[0]) && (p.v > 0.0F)) {
      t1 = (phantom.y_bounds[0] - p.y) / p.v; 
      iy = 0;
    }
    else if ((p.y >= phantom.y_bounds[phantom.N.y]) && (p.v < 0.0F)) {
      t1 = (phantom.y_bounds[phantom.N.y] - p.y) / p.v; 
      iy = phantom.N.y - 1;
    }

    if ((iy >= 0) && (t1 <= t)) {
      float x1 = p.x + p.u * t1;
      ix = isWhere(x1, phantom.N.x, phantom.x_bounds);

      if (ix >= 0) {
        float z1 = p.z + p.w * t1;
        iz = isWhere(z1, phantom.N.z, phantom.z_bounds);

        if (iz >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1; 
        }
      }
    }

    iz = -1;
    if ((p.z <= phantom.z_bounds[0]) && (p.w > 0.0F)) {
      t1 = (phantom.z_bounds[0] - p.z) / p.w; 
      iz = 0;
    }
    else if ((p.z >= phantom.z_bounds[phantom.N.z]) && (p.w < 0.0F)) {
      t1 = (phantom.z_bounds[phantom.N.z] - p.z) / p.w; 
      iz = phantom.N.z - 1;
    }

    if ((iz >= 0) && (t1 <= t)) {
      float x1 = p.x + p.u * t1;
      ix = isWhere(x1, phantom.N.x, phantom.x_bounds);

      if (ix >= 0) {
        float y1 = p.y + p.v * t1;
        iy = isWhere(y1, phantom.N.y, phantom.y_bounds);

        if (iy >= 0) {
          t = t1; 
          return ix + iy * phantom.N.x + iz * phantom.N.x * phantom.N.y + 1; 
        }
      }
    }

    return 0;
  }
}

/**********************************************************************
 * THIS FUNCTION MUST *ALWAYS* BE CALLED BY *ALL* THREADS IN THE WARP *
 **********************************************************************/
// This is the subroutine UPHI(IENTRY,LVL) with IENTRY = 2 and LVL = 1 in the file 
// egsnrc.mortran (v 1.72 2011/05/05) of the EGSnrc code system.
// However, note that we are not using the box method implemented in the macro 
// $SELECT-AZIMUTHAL-ANGLE, because that involves a sampling loop and then all
// threads would have to wait until the last thread has finished the loop. Calculating
// sin and cos with __sincosf is not that expensive, so we use that instead.
// Note that this is based on assumption and was not experimentally verified.
__device__ void uphi21(indices idx, float costhe, float sinthe, particle_t &p) {
  float r1 = get_rand(idx);

  if (p.process) {
    float phi = 2.0F * 3.14159265F * r1;
    float cosphi, sinphi;
    __sincosf(phi, &sinphi, &cosphi);

    float sinps2 = p.u * p.u + p.v * p.v;
    // small polar angle
    if (sinps2 < SMALL_POLAR_ANGLE_THRESHOLD) {
      p.u = sinthe * cosphi;
      p.v = sinthe * sinphi;
      p.w = p.w * costhe;
    }
    else {
      float sinpsi = sqrt(sinps2);
      float us = sinthe * cosphi;
      float vs = sinthe * sinphi;
      float sindel = p.v / sinpsi;
      float cosdel = p.u / sinpsi;

      p.u = p.w * cosdel * us - sindel * vs + p.u * costhe; 
      p.v = p.w * sindel * us + cosdel * vs + p.v * costhe;
      p.w = -sinpsi * us + p.w * costhe;
    }
  }
}

// Add the weight wt and energy e to the pixel (x,y) in the category cat. atomicAdd is
// used to avoid data hazards if multiple threads try to update the same pixel at the 
// same time.
__device__ void score_pixel(indices idx, int x, int y, uchar cat, float wt, float e) {
  // score the particle if the pixel is on the detector
  if ((x >= 0) && (x < (int)detector.N.x) &&
      (y >= 0) && (y < (int)detector.N.y)) {
    atomicAdd(&detector_scores_count[idx.b][cat][y * detector.N.x + x], wt);
    atomicAdd(&detector_scores_energy[idx.b][cat][y * detector.N.x + x], e);
  }
}


/* * * * * * * * * * * * * * *
 * Simulation Step Functions *
 * * * * * * * * * * * * * * */

// Create a new particle.
// This is essentially the function getNextParticle of the class EGS_CollimatedSource in the
// EGSnrc C++ Class Library with a source shape EGS_PointShape, target shape EGS_RectangleShape
// and a spectrum EGS_MonoEnergy or EGS_TabulatedSpectrum (the underlying EGS_AliasTable has 
// type = 1, i.e. it is a histogram).
__device__ void new_particle(indices idx, particle_t &p, volatile float *weight_list) {
  float r1 = get_rand(idx);
  float r2 = get_rand(idx);

  // for spectrum
#ifdef USE_ENERGY_SPECTRUM
  float r3 = get_rand(idx);
  float r4 = get_rand(idx); 
#endif

  if (p.process) {
    // set charge and next step
    p.charge = 0;
    p.reserved = 0;
    p.status = p_photon_step;

    // set energy and region
    p.region = 0;

#ifdef USE_ENERGY_SPECTRUM
    float aj = r3 * (float)source.n; 
    int j = (int)aj; 
    aj -= j;
    if (aj > source.wi[j])
      j = source.bin[j];

    float x = source.xi[j]; 
    float dx = source.xi[j+1] - x;

    p.e = x + dx * r4;
#else
    p.e = source.energy;
#endif

    // set source point
    p.x = source.source_point.x;
    p.y = source.source_point.y;
    p.z = source.source_point.z;

    // target point is uniformly distributed on rectangle
    float3 target_point = make_float3(source.rectangle_min.x + source.rectangle_size.x * r1, 
        source.rectangle_min.y + source.rectangle_size.y * r2, 
        source.rectangle_z);

    // calculate direction
    p.u = target_point.x - p.x;
    p.v = target_point.y - p.y;
    p.w = target_point.z - p.z;

    // normalize direction
    float d2i = 1 / (p.u * p.u + p.v * p.v + p.w * p.w);
    float di = sqrtf(d2i);
    p.u *= di;
    p.v *= di;
    p.w *= di;

    // calculate weight and set latch
    p.wt = source.rectangle_area * fabsf(p.w) * d2i;
    weight_list[idx.t] = p.wt;
    p.latch = 0;
  }    
  else
    weight_list[idx.t] = 0.0F;
}

// Photon energy fell below the cutoff energy, destroy the photon.
__device__ void cutoff_discard(indices idx, particle_t &p) {
  if (p.process)
    p.status = p_empty;
}

// Propagate the photon to the detector.
__device__ void user_discard(indices idx, particle_t &p) {
  if (!p.process)
    return;

  p.status = p_empty;

  // do not score if...
  if ((p.charge != 0) ||   // it is not a photon
      (p.region != 0) ||   // it is not in region 0 (outside)
      (p.w == 0.0F)) {     // it is not going parallel to the z direction
    return;
  }

  // propagate to image plane
  float delta = (detector.center.z - p.z) / p.w;

  // photon does not hit the detector
  if (delta < 0.0F)
    return;

  float2 pos = make_float2(p.x + delta * p.u,
      p.y + delta * p.v);

  // find pixel where the photon hits the detector
  float2 pix = make_float2((pos.x - detector.center.x) / detector.d.x + (float)detector.N.x / 2.0F,
      (pos.y - detector.center.y) / detector.d.y + (float)detector.N.y / 2.0F);

  float2 lower = make_float2(floorf(pix.x), floorf(pix.y));
  float2 upper = make_float2(ceilf(pix.x), ceilf(pix.y));

  int split = 0;
  int2 pixel;

  // split pixels if photon hits detector very close to pixel boundaries
  if (almostEqual(pix.x, lower.x)) {
    split += 1;
    pixel.x = (int)lower.x;
  } else if (almostEqual(pix.x, upper.x)) {
    split += 1;
    pixel.x = (int)upper.x;
  }
  else
    pixel.x = (int)lower.x;

  if (almostEqual(pix.y, lower.y)) {
    split += 2;
    pixel.y = (int)lower.y;
  } else if (almostEqual(pix.y, upper.y)) {
    split += 2;
    pixel.y = (int)upper.y;
  }
  else
    pixel.y = (int)lower.y;

  ushort num_compton = p.latch & 0xFFFFU;
  ushort num_rayleigh = p.latch >> 16;
  uchar cat = 0;

  if ((num_compton == 0) && (num_rayleigh == 0))
    cat = 0;
  else if ((num_compton == 1) && (num_rayleigh == 0))
    cat = 1;
  else if ((num_compton == 0) && (num_rayleigh == 1))
    cat = 2;
  else
    cat = 3;

  switch (split) {
    case 0:
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e * p.wt);
      break;

    case 1:
      p.wt /= 2.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y, cat, p.wt, p.e);
      break;

    case 2:
      p.wt /= 2.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x, pixel.y - 1, cat, p.wt, p.e);
      break;

    case 3:
      p.wt /= 4.0F;
      p.e *= p.wt;
      score_pixel(idx, pixel.x, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y, cat, p.wt, p.e);
      score_pixel(idx, pixel.x, pixel.y - 1, cat, p.wt, p.e);
      score_pixel(idx, pixel.x - 1, pixel.y - 1, cat, p.wt, p.e);
      break;
  }
}

// Transport the photon one step through the phantom and determine which (if any) interaction
// takes place next.
// This is the subroutine PHOTON in the file egsnrc.mortran (v 1.72 2011/05/05) of the EGSnrc 
// code system.
__device__ void photon_step(indices idx, particle_t &p) {
  region_data_t reg_dat = region_data[p.region];

  if (p.process) {
    if (p.e <= reg_dat.pcut)
      p.status = p_cutoff_discard;
    else if (p.wt <= 0.0F)
      p.status = p_user_discard;       
  }

  float r1 = get_rand(idx);
  float dpmfp = -logf(r1);

  float gle = logf(p.e);
  int lgle = 0;
  float gmfpr0 = 0.0F;
  float tstep = 0.0F;
  float gmfp_val = 0.0F;
  float cohfac = 0.0F;
  ushort old_medium = reg_dat.med;

  if (p.process && (p.status == p_photon_step)) {
    if (reg_dat.med == VACUUM)
      tstep = VACUUM_STEP;
    else {
      float2 ge_dat = ge[reg_dat.med];
      lgle = (int)(ge_dat.x + ge_dat.y * gle);
      float2 gmfp_dat = gmfp[reg_dat.med * MXGE + lgle];
      gmfpr0 = gmfp_dat.x + gmfp_dat.y * gle;

      gmfp_val = gmfpr0 / reg_dat.rhof;

      if ((reg_dat.flags & f_rayleigh) > 0) {
        float2 cohe_dat = cohe[reg_dat.med * MXGE + lgle];
        cohfac = cohe_dat.x + cohe_dat.y * gle; 
        gmfp_val *= cohfac;
      }
      tstep = gmfp_val * dpmfp;
    }

    // HOWFAR
    uint new_region = howfar(idx, p, tstep);

    char idisc = 0;
    if (new_region == 0) {
      if (reg_dat.med == VACUUM)
        idisc = 1;
      else
        idisc = -1;
    }

    if (idisc > 0) {
      p.region = 0;
      p.status = p_user_discard;
    }
    else {
      p.x += p.u * tstep;
      p.y += p.v * tstep;
      p.z += p.w * tstep;

      if (reg_dat.med != VACUUM) 
        dpmfp = fmax(0.0F, dpmfp - tstep / gmfp_val);

      old_medium = reg_dat.med;

      if (new_region != p.region) {
        p.region = new_region;
        reg_dat = region_data[new_region];
      }

      if (p.e <= reg_dat.pcut)
        p.status = p_cutoff_discard;
      else if (idisc < 0)
        p.status = p_user_discard;
    } 
  }

  // determine next step if not already discarded 

  bool process = p.process && (p.status == p_photon_step);

  if (process && ((reg_dat.med != old_medium) || (reg_dat.med == VACUUM) || (dpmfp >= EPSGMFP))) {
    p.status = p_photon_step;
    process = false;
  }

  float r2 = get_rand(idx);
  if (process && ((reg_dat.flags & f_rayleigh) > 0)) {
    if (r2 < 1.0F - cohfac) {
      p.status = p_rayleigh;
      process = false;
    }
  }

  float r3 = get_rand(idx);
  if (process) {
    float2 gbr1_dat = gbr1[reg_dat.med * MXGE + lgle];
    float gbr1_val = gbr1_dat.x + gbr1_dat.y * gle;
    float2 gbr2_dat = gbr2[reg_dat.med * MXGE + lgle];
    float gbr2_val = gbr2_dat.x + gbr2_dat.y * gle;

    if ((r3 <= gbr1_val) && (p.e > 2.0F * ELECTRON_REST_MASS_FLOAT))
      p.status = p_pair;
    else {
      if (r3 < gbr2_val)
        p.status = p_compton; 
      else
        p.status = p_photo;
    }
  }
}

// Perform a Rayleigh interaction.
// This is the subroutine egs_rayleigh_sampling in the file egsnrc.mortran (v 1.72 2011/05/05) 
// of the EGSnrc code system.
__device__ void rayleigh(indices idx, particle_t &p) {
  region_data_t reg_dat;

  if (p.process) {
    reg_dat = region_data[p.region];
    p.status = p_photon_step;

    // count scatter event
    p.latch += (1 << 16);
  }

  float xmax = 0.0F;
  float pmax_val = 0.0F;

  if (p.process) {
    float gle = logf(p.e);
    float2 ge_dat = ge[reg_dat.med];
    int lgle = (int)(ge_dat.x + ge_dat.y * gle);

    float2 pmax_dat = pmax[reg_dat.med * MXGE + lgle];
    pmax_val = pmax_dat.x + pmax_dat.y * gle; 
    xmax = HC_INVERSE * p.e;
  }

  int dwi = RAYCDFSIZE - 1;
  int ibin = 0;
  int ib = 0;

  float xv = 0.0F;
  float costhe = 0.0F;
  float costhe2 = 0.0F;
  float sinthe = 0.0F;

  bool loop_done = !p.process;

  do {
    bool inner_loop_done = loop_done;

    do {
      float r1 = get_rand(idx);

      if (!inner_loop_done) {
        float temp = r1 * pmax_val;
        // indexing in C starts at 0 and not 1 as in FORTRAN
        ibin = (int)(temp * (float)dwi);
        ib = i_array[reg_dat.med * RAYCDFSIZE + ibin] - 1;
        int next_ib = i_array[reg_dat.med * RAYCDFSIZE + ibin + 1] - 1;

        if (next_ib > ib) {
          do {
            rayleigh_data_t ray_dat = rayleigh_data[reg_dat.med * MXRAYFF + ib + 1];
            if ((temp < ray_dat.fcum) || (ib >= RAYCDFSIZE - 2))
              break;
            ib++;
          } while (true);
        }

        rayleigh_data_t ray_dat = rayleigh_data[reg_dat.med * MXRAYFF + ib];
        temp = (temp - ray_dat.fcum) * ray_dat.c_array;
        xv = ray_dat.xgrid * expf(logf(1.0F + temp) * ray_dat.b_array);

        if (xv < xmax)
          inner_loop_done = true;
      }

    } while (!__all_sync(MASK, inner_loop_done));

    float r2 = get_rand(idx);

    if (!loop_done) {
      xv = xv / p.e;
      costhe = 1.0F - TWICE_HC2 * xv * xv;
      costhe2 = costhe * costhe;

      if (2.0F * r2 < 1.0F + costhe2)
        loop_done = true;
    }

  } while (!__all_sync(MASK, loop_done));

  sinthe = sqrtf(1.0F - costhe2);
  uphi21(idx, costhe, sinthe, p);
}

// Perform a Compton interaction.
// This is a simplified version of the subroutine COMPT in the file egsnrc.mortran (v 1.72 2011/05/05) 
// of the EGSnrc code system. The simplification is that we do not consider bound compton scattering,
// that we always use Klein-Nishina and do not create an electron.
__device__ void compton(indices idx, particle_t &p) {
  if (p.process) {
    p.status = p_photon_step;

    // count scatter event
    p.latch += 1;
  }

  float ko = p.e / ELECTRON_REST_MASS_FLOAT;
  float broi = 1.0F + 2.0F * ko;
  float bro = 1.0F / broi;

  // sampling loop
  bool loop_done = !p.process;

  float sinthe = 0.0F;
  float costhe = 0.0F;
  float br = 0.0F;

  do {
    float r1 = get_rand(idx);
    float r2 = get_rand(idx);
    float r3 = get_rand(idx);

    if (!loop_done) {
      if (ko > 2.0F) {
        float broi2 = broi * broi;
        float alph1 = logf(broi);
        float alph2 = ko * (broi + 1.0F) * bro * bro;
        float alpha = alph1 + alph2;

        if (r1 * alpha < alph1)
          br = expf(alph1 * r2) * bro;
        else
          br = sqrtf(r2 * broi2 + 1.0F - r2) * bro;

        costhe = (1.0F - br) / (ko * br);
        sinthe = fmax(0.0F, costhe * (2.0F - costhe));
        float aux = 1.0F + br * br;
        float rejf3 = aux - br * sinthe;

        if (r3 * aux < rejf3)
          loop_done = true;
      }
      else {
        float bro1 = 1.0F - bro;
        float rejmax = broi + bro;

        br = bro + bro1 * r1;
        costhe = (1.0F - br) / (ko * br);
        sinthe = fmax(0.0F, costhe * (2.0F - costhe));
        float rejf3 = 1.0F + br * br - br * sinthe;
        if (r2 * br * rejmax < rejf3)
          loop_done = true;
      }
    }

  } while (!__all_sync(MASK, loop_done));

  costhe = 1.0F - costhe;
  sinthe = sqrtf(sinthe);

  if (p.process)
    p.e *= br;

  uphi21(idx, costhe, sinthe, p);
}

// Perform a pair production interaction. Since we do not consider electrons, we just destroy the photon.
__device__ void pair_production(indices idx, particle_t &p) {
  if (p.process)
    p.status = p_empty;
}

// Perform a photo electric interaction. Since we do not consider electrons, we just destroy the photon.
__device__ void photo(indices idx, particle_t &p) {
  if (p.process)
    p.status = p_empty;
}


/* * * * * *
 * Kernels *
 * * * * * */

// this is the simulation kernel
/* * * * * * * * * * * * * * * * * * * * * * * * * *
 * Number of blocks: SIMULATION_NUM_BLOCKS         *
 * Number of warps:  SIMULATION_WARPS_PER_BLOCK    *
 * * * * * * * * * * * * * * * * * * * * * * * * * */
__global__ void simulation_step_kernel(bool init, bool limit_reached) {
  indices idx = get_indices();

  volatile uint *step_counters = step_counters_shared[idx.w];
  volatile float *weight_list = weight_list_shared[idx.w];
  volatile double *combined_weight_list = combined_weight_list_shared;

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  volatile uint *list_depth = list_depth_shared;
  volatile uint *num_inner_iterations = num_inner_iterations_shared;
#endif

  // reset detector pixels
  for (uint i = 0; i < NUM_DETECTOR_CAT; i++) {
    for (uint j = threadIdx.x; j < detector.N.x * detector.N.y; j += blockDim.x) {
      detector_scores_count[idx.b][i][j] = 0.0F;
      detector_scores_energy[idx.b][i][j] = 0.0F;
    }
  }

  __syncthreads();

  // reset step counts
  if (idx.t < NUM_CAT)
    step_counters[idx.t] = 0;

  // reset weight counter
  if (idx.t == 0)
    combined_weight_list[idx.w] = 0.0F;

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  if (idx.t == 0) {
    list_depth[idx.w] = 0;
    num_inner_iterations[idx.w] = 0;
  }
#endif

  // read MT status
  MT_read_status(idx);

  particle_t p;

  // read particle from stack
  uint4 tmp = stack.a[idx.p];
  p.status = ((uchar*)&tmp.x)[0];
  p.reserved = ((uchar*)&tmp.x)[1];
  p.charge = ((uchar*)&tmp.x)[2];
  p.process = ((uchar*)&tmp.x)[3];
  p.e = *(float*)&tmp.y;
  p.wt = *(float*)&tmp.z;
  p.region = tmp.w;

  tmp = stack.b[idx.p];
  p.latch = tmp.x;
  p.x = *(float*)&tmp.y;
  p.y = *(float*)&tmp.z;
  p.z = *(float*)&tmp.w;

  tmp = stack.c[idx.p];
  p.u = *(float*)&tmp.x;
  p.v = *(float*)&tmp.y;
  p.w = *(float*)&tmp.z;

  if (init)
    p.status = p_new_particle;

  bool done;

  for (uint i = 0; i < SIMULATION_ITERATIONS; i++) {

    // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
    if (idx.t == 0)
      num_inner_iterations[idx.w] += 1;
#endif

    done = false;
    if ((p.status == p_empty) && (!limit_reached))
      p.status = p_new_particle;

    // photon step
    p.process = (p.status == p_photon_step);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      photon_step(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_photon_step] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // new particle
    p.process = (p.status == p_new_particle);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      new_particle(idx, p, weight_list);

      // add the weights together
      if (idx.t == 0) {
        double combined_weight = 0.0F;

        for (uchar j = 0; j < WARP_SIZE; j++)
          combined_weight += (double)weight_list[j];

        combined_weight_list[idx.w] += combined_weight;
      }

      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_new_particle] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // user discard
    p.process = (p.status == p_user_discard);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      user_discard(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_user_discard] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // compton
    p.process = (p.status == p_compton);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      compton(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_compton] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // photoelectric effect
    p.process = (p.status == p_photo);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      photo(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_photo] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // rayleigh
    p.process = (p.status == p_rayleigh);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      rayleigh(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_rayleigh] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // pair production
    p.process = (p.status == p_pair);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      pair_production(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_pair] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }
    if (__all_sync(MASK, done))
      continue;

    // cutoff discard
    p.process = (p.status == p_cutoff_discard);
    done |= p.process;
    if (__any_sync(MASK, p.process)) {
      cutoff_discard(idx, p);
      uint count_mask = __ballot_sync(MASK, p.process);
      if (idx.t == 0) {
        step_counters[p_cutoff_discard] += __popc(count_mask);
#ifdef DO_LIST_DEPTH_COUNT
        list_depth[idx.w] += 1;
#endif
      }
    }

    if ((__all_sync(MASK, !done)) && (limit_reached))
      break;

  }

  __syncthreads();

  // combine the counters in shared memory and write them to global memory
  if (threadIdx.x < NUM_CAT) {
    uint total_count = 0;

    // step through the warps
    for (uchar i = 0; i < SIMULATION_WARPS_PER_BLOCK; i++)
      total_count += step_counters_shared[i][threadIdx.x];

    (*total_step_counts)[idx.b][threadIdx.x] = total_count;
  }

  // combine the weights in shared memory and write them to global memory
  if (threadIdx.x == 0) {
    double total_weight = 0.0F;

    // step through the warps
    for (uchar i = 0; i < SIMULATION_WARPS_PER_BLOCK; i++)
      total_weight += combined_weight_list[i];

    if (total_weight > 0.0F)
      (*total_weights)[idx.b] += total_weight;
  }

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  if (threadIdx.x == 0) {
    uint tot_list_depth = 0;
    uint tot_it = 0;

    for (uchar i =0; i < SIMULATION_WARPS_PER_BLOCK; i++) {
      tot_list_depth += list_depth[i];
      tot_it += num_inner_iterations[i];
    }

    (*total_list_depth)[idx.b] = tot_list_depth;
    (*total_num_inner_iterations)[idx.b] = tot_it;
  }
#endif

  // write particle back to stack
  ((uchar*)&tmp.x)[0] = p.status;
  ((uchar*)&tmp.x)[1] = p.reserved;
  ((uchar*)&tmp.x)[2] = p.charge;
  ((uchar*)&tmp.x)[3] = p.process;
  tmp.y = *(uint*)&p.e;
  tmp.z = *(uint*)&p.wt;
  tmp.w = p.region;
  stack.a[idx.p] = tmp;

  tmp.x = p.latch;
  tmp.y = *(uint*)&p.x;
  tmp.z = *(uint*)&p.y;
  tmp.w = *(uint*)&p.z;
  stack.b[idx.p] = tmp;

  tmp.x = *(uint*)&p.u;
  tmp.y = *(uint*)&p.v;
  tmp.z = *(uint*)&p.w;
  stack.c[idx.p] = tmp;

  // write MT status
  MT_write_status(idx);
}

// this is the summing kernel
/* * * * * * * * * * * * * * * * * * * * * * * * * *
 * Number of blocks: SUM_DETECTOR_NUM_BLOCKS       *
 * Number of warps:  SUM_DETECTOR_WARPS_PER_BLOCK  *
 * * * * * * * * * * * * * * * * * * * * * * * * * */
__global__ void sum_detector_scores_kernel() {
  bool do_count = blockIdx.x / NUM_DETECTOR_CAT;
  uchar cat = blockIdx.x % NUM_DETECTOR_CAT;

  detector_scores_t *scores;
  double *totals;
  if (do_count) {
    scores = &detector_scores_count;
    totals = detector_totals_count[cat];
  }
  else {
    scores = &detector_scores_energy;
    totals = detector_totals_energy[cat];
  }

  for (uint i = threadIdx.x; i < detector.N.x * detector.N.y; i += blockDim.x) {
    double total = 0.0F;

    for (uint j = 0; j < SIMULATION_NUM_BLOCKS; j++)
      total += (double)((*scores)[j][cat][i]);

    totals[i] += total;
  }
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/7: main.cu
// RELATIVE PATH: egs-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * main.cu, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * CUDA EGS
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

#define CUDA_EGS

#include "EGS.h"
#include "output.c"
#include "media.c"
#include "init.cu"
#include "kernels.cu"


uint read_step_counts(ulong *this_total, ulong *grand_total) {
  clock_t start = clock();
  cudaMemcpy(h_total_step_counts, d_total_step_counts, sizeof(total_step_counts_t), cudaMemcpyDeviceToHost);

  for (uchar i = 0; i < NUM_CAT; i++) {
    this_total[i] = 0;
    for (uchar j = 0; j < SIMULATION_NUM_BLOCKS; j++)
      this_total[i] += (*h_total_step_counts)[j][i];

    grand_total[i] += this_total[i];
  }

  clock_t stop = clock();

  return stop - start;
}

int main(int argc, char **argv) {

  // record start time
  clock_t tic = clock();

  // set RNG seed
  uint seed = 1325631759;

  // check whether GPU device is available
  int deviceCount = 0;
  cudaGetDeviceCount(&deviceCount);
  if (deviceCount == 0) {
    printf("CUDA device is not available. Exit.\n");
    return 0;
  }
  
  int GPUId = 0;

  cudaSetDevice(GPUId);

  printf("  Phantom . . . . . . . . . . %s\n", egsphant_file);

  printf("  PEGS4 file  . . . . . . . . %s\n", pegs_file);

  ulong num_histories = 100000000;
  printf("  Histories . . . . . . . . . %zu\n", num_histories);

  printf("  MT parameter file . . . . . %s\n", MT_params_file);

  printf("  Photon xsections  . . . . . %s\n", photon_xsections);

  printf("  Atomic ff file  . . . . . . %s\n", atomic_ff_file);

  printf("  Spectrum file  . . . . . . %s\n", spec_file);

  // write settings
  printf("\nSettings\n");
  printf("  Warps per block . . . . . . %d\n", SIMULATION_WARPS_PER_BLOCK);
  printf("  Blocks per multiprocessor . %d\n", SIMULATION_BLOCKS_PER_MULTIPROC);
  printf("  Iterations outer loop . . . %d\n", SIMULATION_ITERATIONS);
#ifdef USE_ENERGY_SPECTRUM
  printf("  USE_ENERGY_SPECTRUM . . . . enabled\n");
#else
  printf("  USE_ENERGY_SPECTRUM . . . . disabled\n");
#endif
#ifdef DO_LIST_DEPTH_COUNT
  printf("  DO_LIST_DEPTH_COUNT . . . . enabled\n");
#else
  printf("  DO_LIST_DEPTH_COUNT . . . . disabled\n");
#endif

  // perform initialization
  init(seed);

  clock_t tic2 = clock();

  cudaEvent_t start, stop; 
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  float elapsed;
  float time_sim = 0.0F;
  float time_sum = 0.0F;
  uint time_copy = 0;

  ulong this_total[NUM_CAT];
  ulong grand_total[NUM_CAT];
  for (uchar i = 0; i < NUM_CAT; i++)
    grand_total[i] = 0;

  bool limit_reached = grand_total[p_new_particle] >= num_histories;
  ulong num_in_progress = 0;
  bool init = true;

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  ulong list_depth = 0;
  ulong num_it = 0;
#endif

  printf("simulation running, wait for ETA...");
  do {
    // do simulation step
    cudaEventRecord(start);
    simulation_step_kernel<<<dim3(SIMULATION_BLOCKS_PER_MULTIPROC, NUM_MULTIPROC), SIMULATION_WARPS_PER_BLOCK * WARP_SIZE>>>(init, limit_reached);
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    time_sim += elapsed;
    init = false;

    // sum detector scores
    cudaEventRecord(start);
    sum_detector_scores_kernel<<<SUM_DETECTOR_NUM_BLOCKS, SUM_DETECTOR_WARPS_PER_BLOCK * WARP_SIZE>>>();
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&elapsed, start, stop);
    time_sum += elapsed;

    // copy counts from device
    time_copy += read_step_counts(this_total, grand_total);
    ulong num_finished_histories = grand_total[p_new_particle];
    limit_reached = num_finished_histories >= num_histories;

    // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
    cudaMemcpy(h_total_list_depth, d_total_list_depth, sizeof(total_list_depth_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_total_num_inner_iterations, d_total_num_inner_iterations, sizeof(total_num_inner_iterations_t), cudaMemcpyDeviceToHost);
    for (uchar i = 0; i < SIMULATION_NUM_BLOCKS; i++) {
      list_depth += (*h_total_list_depth)[i];
      num_it += (*h_total_num_inner_iterations)[i];
    }
#endif

    // count number of particles in progress
    num_in_progress = 0;
    num_in_progress += this_total[p_cutoff_discard];
    num_in_progress += this_total[p_user_discard];
    num_in_progress += this_total[p_photon_step];
    num_in_progress += this_total[p_rayleigh];
    num_in_progress += this_total[p_compton];
    num_in_progress += this_total[p_photo];
    num_in_progress += this_total[p_pair];
    num_in_progress += this_total[p_new_particle];

    // calculate ETA and display progress
    clock_t tac = clock();
    elapsed = (float)(tac - tic) / (float)CLOCKS_PER_SEC;
    float complete = (float)num_finished_histories / (float)num_histories;
    float eta = elapsed / complete - elapsed;
    if (eta < 0.0F)
      eta = 0.0F;

    printf("\r%zu (%.2f%%) histories started, elapsed time: %.0f, ETA: %.0f   ",
           num_finished_histories, 100.0F * complete, elapsed, eta);

  } while (num_in_progress > 0);
  printf("\r");

  printf("\nSimulation step counts\n");
  printf("  Cutoff discard  . . . . . . %zu\n", grand_total[p_cutoff_discard]);
  printf("  User discard  . . . . . . . %zu\n", grand_total[p_user_discard]);
  printf("  Photon step . . . . . . . . %zu\n", grand_total[p_photon_step]);
  printf("  Rayleigh  . . . . . . . . . %zu\n", grand_total[p_rayleigh]);
  printf("  Compton . . . . . . . . . . %zu\n", grand_total[p_compton]);
  printf("  Photo . . . . . . . . . . . %zu\n", grand_total[p_photo]);
  printf("  Pair  . . . . . . . . . . . %zu\n", grand_total[p_pair]);
  printf("  New particles . . . . . . . %zu\n", grand_total[p_new_particle]);

  // list depth counter
#ifdef DO_LIST_DEPTH_COUNT
  printf("\nDivergence\n");
  printf("  Total different steps . . . %zu\n", list_depth);
  printf("  Total iterations  . . . . . %zu\n", num_it);
  printf("  Average different steps . . %f\n", (double)list_depth / (double)num_it);
  printf("  Average active threads  . . %.2f %% (at least)\n", 100.0 * (double)num_it / (double)list_depth);
#endif

  cudaEventDestroy(start);
  cudaEventDestroy(stop);

  // copy results
  clock_t copy_tic = clock();
  uint size_det = h_detector.N.x * h_detector.N.y * sizeof(double);

  double *detector_results_count[NUM_DETECTOR_CAT + 1];
  double *detector_results_energy[NUM_DETECTOR_CAT + 1];
  detector_results_count[NUM_DETECTOR_CAT] = (double*)malloc(size_det);
  detector_results_energy[NUM_DETECTOR_CAT] = (double*)malloc(size_det);

  for (uchar i = 0; i < NUM_DETECTOR_CAT; i++) {
    detector_results_count[i] = (double*)malloc(size_det);
    detector_results_energy[i] = (double*)malloc(size_det);

    // copy detector totals from device
    cudaMemcpy(detector_results_count[i], d_detector_totals_count[i], size_det, cudaMemcpyDeviceToHost);
    cudaMemcpy(detector_results_energy[i], d_detector_totals_energy[i], size_det, cudaMemcpyDeviceToHost);
  }

  total_weights_t h_total_weights;
  cudaMemcpy(h_total_weights, d_total_weights, sizeof(total_weights_t), cudaMemcpyDeviceToHost);

  clock_t copy_tac = clock();
  time_copy += (copy_tac - copy_tic);

  double total_weight = 0.0F;
  for (uchar i = 0; i < SIMULATION_NUM_BLOCKS; i++)
    total_weight += h_total_weights[i];

  double average_weight = total_weight / (double)grand_total[p_new_particle];
  for (uint i = 0; i < h_detector.N.x * h_detector.N.y; i++) {
    double total_count = 0.0F;
    double total_energy = 0.0F;

    for (uchar j = 0; j < NUM_DETECTOR_CAT; j++) {
      detector_results_count[j][i] /= average_weight;
      detector_results_energy[j][i] /= average_weight;

      total_count += detector_results_count[j][i];
      total_energy += detector_results_energy[j][i];
    }

    detector_results_count[NUM_DETECTOR_CAT][i] = total_count;
    detector_results_energy[NUM_DETECTOR_CAT][i] = total_energy;
  }

  write_output("./", "count", detector_results_count);
  write_output("./", "energy", detector_results_energy);

  for (uchar i = 0; i <= NUM_DETECTOR_CAT; i++) {
    free(detector_results_count[i]);
    free(detector_results_energy[i]);
  }

  free_all();

  clock_t tac = clock();

  float time_copy_f = (float)time_copy / (float)CLOCKS_PER_SEC * 1000.0F;
  float total_time = (float)(tac - tic) / (float)CLOCKS_PER_SEC * 1000.0F;
  float init_time = (float)(tic2 - tic) / (float)CLOCKS_PER_SEC * 1000.0F;
  float total_cpu_time = (float)(tac - tic2) / (float)CLOCKS_PER_SEC * 1000.0F;
  float other = total_time - time_copy_f - time_sim - time_sum;

  printf("\nTiming statistics\n");
  printf("  Elapsed time  . . . . . . . %.2f ms (%.2f %%)\n", total_time, 100.0);
  printf("  Total CPU/GPU . . . . . . . %.2f ms (%.2f %%)\n", total_cpu_time, 100.0F * total_cpu_time / total_time);
  printf("  Simulation kernel . . . . . %.2f ms (%.2f %%)\n", time_sim, 100.0F * time_sim / total_time);
  printf("  Summing kernel  . . . . . . %.2f ms (%.2f %%)\n", time_sum, 100.0F * time_sum / total_time);
  printf("  Copying . . . . . . . . . . %.2f ms (%.2f %%)\n", time_copy_f, 100.0F * time_copy_f / total_time);
  printf("  Other . . . . . . . . . . . %.2f ms (%.2f %%)\n", other, 100.0F * other / total_time);
  printf("  Initialization. . . . . . . %.2f ms (%.2f %%)\n", init_time, 100.0F * init_time / total_time);

  printf("\nHistories per ms: %f\n", (float)grand_total[p_new_particle] / total_time);

  return 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 6/7: media.c
// RELATIVE PATH: egs-cuda/media.c
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * media.c, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * CUDA EGS
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

/* This file basically implements the subroutine HATCH of the original EGSnrc code.
 * HATCH is a pretty long subroutine and calls various other subroutines which are
 * also implemented here. HATCH reads the PEGS4 file and initializes all the media
 * data. Here, this is done with the function init_media at the end of the file.
 * Most of the code was taken from the file egsnrc.mortran (v 1.72 2011/05/05) of 
 * the EGSnrc code system. Additional code was added to copy data to the device and
 * read certain files.
 */

#ifdef CUDA_EGS

#define MXGE        200
#define MXRAYFF     100
#define RAYCDFSIZE  100
#define MXELEMENT   100
#define MXSHELL     6

typedef struct element_t {
  char    symbol[2];
  double  z;
  double  wa;
  double  pz;
  double  rhoz;
} element_t;

typedef struct medium_t {
  string  *name;
  double  rho;
  double  rlc;
  double  ae, ap;
  double  ue, up;
  uint    ne;
  element_t *elements;
  int     iunrst, epstfl, iaprim;
} medium_t;

typedef struct __align__(16) rayleigh_data_t {
  float   xgrid;
  float   fcum;
  float   b_array;
  float   c_array;
} rayleigh_data_t;

double binding_energies[MXSHELL][MXELEMENT];

float2          *d_ge, *d_gmfp, *d_gbr1, *d_gbr2, *d_cohe, *d_pmax;
rayleigh_data_t *d_rayleigh_data;
uint            *d_i_array;

__constant__ float2             *ge, *gmfp, *gbr1, *gbr2, *cohe, *pmax;
__constant__ rayleigh_data_t    *rayleigh_data;
__constant__ uint               *i_array;

ulong abs_diff(ulong a, ulong b) {
  if (a > b)
    return a - b;
  else
    return b - a;
}

void read_xsec_data(const char *file, uint ndat[MXELEMENT], double2 *data[MXELEMENT]) {
  FILE *f = fopen(file, "r");
  bool ok = f != NULL;

  if (ok) {
    for (uint i = 0; i < MXELEMENT; i++) {
      uint n;
      if (fscanf(f, "%u\n", &n) != 1) {
        ok = false;
        break;
      }
      ndat[i] = n;      
      data[i] = (double2*)malloc(n * sizeof(double2));

      for (uint j = 0; j < n; j++) {
        double2 dat;
        if (fscanf(f, "%lf %lf", &dat.x, &dat.y) != 2) {
          ok = false;
          break;
        }
        data[i][j] = dat;
      }

      if (!ok)
        break;  
    }
  }

  if (f) fclose(f);

  if (!ok) printf("Could not read the data file \"%s\".\n", file);
}

void read_ff_data(const char *file, double xval[MXRAYFF], double aff[MXELEMENT][MXRAYFF]) {
  // read atomic form factors from file
  FILE *f = fopen(file, "r");

  bool ok = f != NULL;

  if (ok) {
    // read momentum transfer values
    for (uint i = 0; i < MXRAYFF; i++) {
      if (fscanf(f, "%lf", &xval[i]) != 1) {
        ok = false;
        break;
      }
    }
  }

  if (ok) {
    // read elemental form factors
    for (uint i = 0; i < MXELEMENT; i++) {
      for (uint j = 0; j < MXRAYFF; j++) {
        if (fscanf(f, "%lf", &aff[i][j]) != 1) {
          ok = false;
          break;
        }
      }
      if (!ok)
        break;
    }
  }

  if (f) fclose(f);

  if (!ok) printf("Could not read the atomic form factors file \"%s\".\n", file);
}

void heap_sort(uint n, double *values, uint *indices) {
  for (uint i = 0; i < n; i++)
    indices[i] = i + 1;

  if (n < 2)
    return;

  uint l = n / 2 + 1;
  uint idx = n;

  uint i, j;
  double last_value;
  uint last_idx;

  do {
    if (l > 1) {
      l--;
      last_value = values[l - 1];
      last_idx = l;
    }
    else {
      last_value = values[idx - 1];
      last_idx = indices[idx - 1];
      values[idx - 1] = values[0];
      indices[idx - 1] = indices[0];
      idx--;
      if (idx == 0) {
        values[0] = last_value;
        indices[0] = last_idx;
        return;
      }
    }

    i = l;
    j = 2 * l;

    do {
      if (j > idx)
        break;
      if (j < idx) {
        if (values[j - 1] < values[j])
          j++;
      }
      if (last_value < values[j - 1]) {
        values[i - 1] = values[j - 1];
        indices[i - 1] = indices[j - 1];
        i = j;
        j = 2 * j;
      }
      else
        j = idx + 1;
    } while (true);

    values[i - 1] = last_value;
    indices[i - 1] = last_idx;
  } while (true);
}

double *get_data(uint flag, uint ne, uint ndat[MXELEMENT], double2 *data[MXELEMENT], double *z_sorted, double *pz_sorted, double2 ge) {
  double *res = (double*)malloc(MXGE * sizeof(double));

  for (uint i = 0; i < MXGE; i++)
    res[i] = 0.0F;

  for (uint i = 0; i < ne; i++) {
    uint z = (uint)(z_sorted[i] + 0.5F) - 1;
    uint n = ndat[z];
    double2 *in_dat;
    double eth;

    if (flag == 0) {
      in_dat = (double2*)malloc(n * sizeof(double2));
      for (uint j = 0; j < n; j++)
        in_dat[j] = data[z][j];
    }
    else {
      in_dat = (double2*)malloc((n + 1) * sizeof(double2));
      for (uint j = 0; j < n; j++)
        in_dat[j + 1] = data[z][j];

      if (flag == 1)
        eth = 2.0 * ((double)ELECTRON_REST_MASS_FLOAT);
      else 
        eth = 4.0 * ((double)ELECTRON_REST_MASS_FLOAT);

      n++;

      for (uint j = 1; j < n; j++)
        in_dat[j].y -= 3.0 * log(1.0 - eth / exp(in_dat[j].x));

      in_dat[0] = make_double2(log(eth), in_dat[1].y);
    }

    for (uint j = 0; j < MXGE; j++) {
      double gle = ((double)j - ge.x) / ge.y;
      double e = exp(gle);
      double sig;

      if ((gle < in_dat[0].x) || (gle >= in_dat[n - 1].x)) {
        if (flag == 0) 
          printf("Energy %f is outside the available data range of %f to %f.\n", e, exp(in_dat[0].x), exp(in_dat[n - 1].x));
        else {
          if (gle < in_dat[0].x)
            sig = 0.0F;
          else
            sig = exp(in_dat[n - 1].y);
        }
      }
      else {
        uint k;
        for (k = 0; k < n - 1; k++) {
          if ((gle >= in_dat[k].x) && (gle < in_dat[k + 1].x))
            break;
        }
        double p = (gle - in_dat[k].x) / (in_dat[k + 1].x - in_dat[k].x);
        sig = exp(p * in_dat[k + 1].y + (1.0F - p) * in_dat[k].y);
      }
      if ((flag != 0) && (e > eth))
        sig *= (1.0F - eth / e) * (1.0F - eth / e) * (1.0F - eth / e);

      res[j] += pz_sorted[i] * sig;
    }

    free(in_dat);
  }

  return res;
}

double kn_sigma0(double e) {
  float con = 0.1274783851F;

  double ko = e / ((double)ELECTRON_REST_MASS_FLOAT);
  if (ko < 0.01)
    return 8.0 * con / 3.0 * (1.0 - ko * (2.0 - ko * (5.2 -13.3 * ko))) / ((double)ELECTRON_REST_MASS_FLOAT);

  double c1 = 1.0 / (ko * ko);
  double c2 = 1.0 - 2.0 * (1.0 + ko) * c1;
  double c3 = (1.0 + 2.0 * ko) * c1;
  double eps2 = 1.0;
  double eps1 = 1.0 / (1.0 + 2.0 * ko);

  return (c1 * (1.0 / eps1 - 1.0 / eps2) + c2 * log(eps2 / eps1) + eps2 * (c3 + 0.5 * eps2) - eps1 * (c3 + 0.5 * eps1)) / e * ((double)con);
}

uint read_pegs_file(const char *pegs_file, uint nmed, string *media_names, medium_t **media, bool *found) {
  FILE *pegs = fopen(pegs_file, "r");

  if (!pegs) 
    printf("Could not open the PEGS file \"%s\".\n", pegs_file);

  uint media_found = 0;

  do {
    // read line from pegs file
    char buffer[80];
    fgets(buffer, 80, pegs);
    string line(buffer);

    // here starts a medium definition
    if (line.find(" MEDIUM=") == 0) {
      string name_with_spaces = line.substr(8, 24);
      string name = "";
      // read name up to first space
      for (uint i = 0; i < 24; i++) {
        if (name_with_spaces[i] != ' ')
          name += name_with_spaces[i];
        else
          break;
      }

      // see whether this is required medium
      bool required = false;
      uint med_idx;
      for (uint i = 0; i < nmed; i++) {
        if (name == media_names[i]) {
          required = true;
          med_idx = i;
          break;
        }
      }

      if (!required)
        continue;

      // we have found the i'th required medium
      medium_t *medium = (medium_t*)malloc(sizeof(medium_t));
      medium->name = new string(name);
      medium->ne = 0;

      // read the next line containing the density, number of elements and flags
      fgets(buffer, 80, pegs);
      line = string(buffer);
      uint idx = 0;
      bool ok = true;

      do {
        size_t pos_comma = line.find(',', idx);
        if (pos_comma == string::npos)
          pos_comma = line.length();

        string entry = line.substr(idx, pos_comma - idx);
        idx = pos_comma + 1;

        size_t pos_equal = entry.find('=');
        if (pos_equal == string::npos)
          continue;

        string name_with_spaces = entry.substr(0, pos_equal);
        string name = "";
        for (uint i = 0; i < name_with_spaces.length(); i++) {
          if (name_with_spaces[i] != ' ')
            name += name_with_spaces[i];
        }
        string value = entry.substr(pos_equal + 1, entry.length() - pos_equal - 1);

        if (name == "RHO") {
          double d;
          if (sscanf(value.c_str(), "%lf", &d) != 1) {
            ok = false;
            break;
          }
          medium->rho = d;
        }
        else if (name == "NE") {
          uint u;
          if (sscanf(value.c_str(), "%u", &u) != 1) {
            ok = false;
            break;
          }
          medium->ne = u;
        }
        else if (name == "IUNRST") {
          int i;
          if (sscanf(value.c_str(), "%d", &i) != 1) {
            ok = false;
            break;
          }
          medium->iunrst = i;
        }
        else if (name == "EPSTFL") {
          int i;
          if (sscanf(value.c_str(), "%d", &i) != 1) {
            ok = false;
            break;
          }
          medium->epstfl = i;
        }
        else if (name == "IAPRIM") {
          int i;
          if (sscanf(value.c_str(), "%d", &i) != 1) {
            ok = false;
            break;
          }
          medium->iaprim = i;
        }

      } while (idx < line.length());

      if (!ok)
        continue;

      // read elements
      medium->elements = (element_t*)malloc(medium->ne * sizeof(element_t));
      for (uint i = 0; i < medium->ne; i++) {
        element_t element;

        fgets(buffer, 80, pegs);
        line = string(buffer);
        idx = 0;

        do {
          size_t pos_comma = line.find(',', idx);
          if (pos_comma == string::npos)
            pos_comma = line.length();

          string entry = line.substr(idx, pos_comma - idx);
          idx = pos_comma + 1;

          size_t pos_equal = entry.find('=');
          if (pos_equal == string::npos)
            continue;

          string name_with_spaces = entry.substr(0, pos_equal);
          string name = "";
          for (uint i = 0; i < name_with_spaces.length(); i++) {
            if (name_with_spaces[i] != ' ')
              name += name_with_spaces[i];
          }
          string value = entry.substr(pos_equal + 1, entry.length() - pos_equal - 1);

          if (name == "ASYM") {
            if (value.length() < 2) {
              ok = false;
              break;
            }
            element.symbol[0] = value[0];
            element.symbol[1] = value[1];
          }
          else if (name == "Z") {
            double d;
            if (sscanf(value.c_str(), "%lf", &d) != 1) {
              ok = false;
              break;
            }
            element.z = d;
          }
          else if (name == "A") {
            double d;
            if (sscanf(value.c_str(), "%lf", &d) != 1) {
              ok = false;
              break;
            }
            element.wa = d;
          }
          else if (name == "PZ") {
            double d;
            if (sscanf(value.c_str(), "%lf", &d) != 1) {
              ok = false;
              break;
            }
            element.pz = d;
          }
          else if (name == "RHOZ") {
            double d;
            if (sscanf(value.c_str(), "%lf", &d) != 1) {
              ok = false;
              break;
            }
            element.rhoz = d;
          }

        } while (idx < line.length());

        if (!ok)
          break;

        medium->elements[i] = element;
      }

      if (!ok)
        continue;

      // read next line that contines rlc, ae, ap, ue, up
      if (fscanf(pegs, "%lf %lf %lf %lf %lf\n", &medium->rlc, &medium->ae, &medium->ap, &medium->ue, &medium->up) != 5)
        continue;

      // save the medium and mark it found
      found[med_idx] = true;
      media[med_idx] = medium;
      media_found++;
    }

  } while ((media_found < nmed) && (!feof(pegs)));

  fclose(pegs);

  return media_found;
}

void init_user_photon(uint nmed, medium_t **media, const char *photon_xsections, const char *comp_xsections) {
  // read photon cross sections data
  uint photo_ndat[MXELEMENT];
  uint rayleigh_ndat[MXELEMENT];
  uint pair_ndat[MXELEMENT];
  uint triplet_ndat[MXELEMENT];

  double2 *photo_xsec_data[MXELEMENT];
  double2 *rayleigh_xsec_data[MXELEMENT];
  double2 *pair_xsec_data[MXELEMENT];
  double2 *triplet_xsec_data[MXELEMENT];

  string prefix = string(photon_xsections);
  read_xsec_data((prefix + "_photo.data").c_str(), photo_ndat, photo_xsec_data);
  read_xsec_data((prefix + "_rayleigh.data").c_str(), rayleigh_ndat, rayleigh_xsec_data);
  read_xsec_data((prefix + "_pair.data").c_str(), pair_ndat, pair_xsec_data);
  read_xsec_data((prefix + "_triplet.data").c_str(), triplet_ndat, triplet_xsec_data);

  for (uint i = 0; i < MXELEMENT; i++) {
    uint n = photo_ndat[i];
    uint k = 0;
    for (uint j = n - 1; j > 1; j--) {
      if (photo_xsec_data[i][j].x - photo_xsec_data[i][j - 1].x < 1.0E-5F)
        binding_energies[k++][i] = exp(photo_xsec_data[i][j].x);
      if (k >= 3)
        break;
    }
  }

  // allocate memory
  double2 *h_ge = (double2*)malloc(nmed * sizeof(double2));
  double2 *h_gmfp = (double2*)malloc(nmed * MXGE * sizeof(double2));
  double2 *h_gbr1 = (double2*)malloc(nmed * MXGE * sizeof(double2));
  double2 *h_gbr2 = (double2*)malloc(nmed * MXGE * sizeof(double2));
  double2 *h_cohe = (double2*)malloc(nmed * MXGE * sizeof(double2));

  for (uint i = 0; i < nmed; i++) {
    medium_t m = *media[i];
    h_ge[i].y = (double)(MXGE - 1) / log(m.up / m.ap);
    // indexing starts at 0 and not at 1 as in FORTRAN, i.e. subtract 1
    h_ge[i].x = -h_ge[i].y * log(m.ap);

    double sumA = 0.0F;
    double sumZ = 0.0F;

    double *z_sorted = (double*)malloc(m.ne * sizeof(double));
    for (uint j = 0; j < m.ne; j++) {
      z_sorted[j] = m.elements[j].z;
      sumA += m.elements[j].pz * m.elements[j].wa;
      sumZ += m.elements[j].pz * m.elements[j].z;
    }

    //double con1 = sumZ * m.rho / (sumA * 1.6605655F); // apparently not used
    double con2 = m.rho / (sumA * ((double)1.6605655F));

    uint *sorted = (uint*)malloc(m.ne * sizeof(uint));
    heap_sort(m.ne, z_sorted, sorted);
    // indexing starts at 0 and not at 1 as in FORTRAN, i.e. subtract 1
    for (uint j = 0; j < m.ne; j++)
      sorted[j] -= 1;

    double *pz_sorted = (double*)malloc(m.ne * sizeof(double));
    for (uint j = 0; j < m.ne; j++)
      pz_sorted[j] = m.elements[sorted[j]].pz;

    double *sig_photo = get_data(0, m.ne, photo_ndat, photo_xsec_data, z_sorted, pz_sorted, h_ge[i]);
    double *sig_rayleigh = get_data(0, m.ne, rayleigh_ndat, rayleigh_xsec_data, z_sorted, pz_sorted, h_ge[i]);
    double *sig_pair = get_data(1, m.ne, pair_ndat, pair_xsec_data, z_sorted, pz_sorted, h_ge[i]);
    double *sig_triplet = get_data(2, m.ne, triplet_ndat, triplet_xsec_data, z_sorted, pz_sorted, h_ge[i]);

    // do bound compton here

    double gle;
    double gmfp;
    double gbr1;
    double gbr2;
    double cohe;

    double gmfp_old = 0.0F;
    double gbr1_old = 0.0F;
    double gbr2_old = 0.0F;
    double cohe_old = 0.0F;

    for (uint j = 0; j < MXGE; j++) {
      gle = ((double)j - h_ge[i].x) / h_ge[i].y;
      double e = exp(gle);
      double sig_kn = sumZ * kn_sigma0(e);

      // do bound compton here

      double sig_p = sig_pair[j] + sig_triplet[j];
      double sigma = sig_kn + sig_p + sig_photo[j];
      gmfp = 1.0 / (sigma * con2);
      gbr1 = sig_p / sigma;
      gbr2 = gbr1 + sig_kn / sigma;
      cohe = sigma / (sig_rayleigh[j] + sigma);

      if (j > 0) {
        uint idx = i * MXGE + j - 1;
        h_gmfp[idx].y = (gmfp - gmfp_old) * h_ge[i].y;
        h_gmfp[idx].x = gmfp - h_gmfp[idx].y * gle;
        h_gbr1[idx].y = (gbr1 - gbr1_old) * h_ge[i].y;
        h_gbr1[idx].x = gbr1 - h_gbr1[idx].y * gle;
        h_gbr2[idx].y = (gbr2 - gbr2_old) * h_ge[i].y;
        h_gbr2[idx].x = gbr2 - h_gbr2[idx].y * gle;
        h_cohe[idx].y = (cohe - cohe_old) * h_ge[i].y;
        h_cohe[idx].x = cohe - h_cohe[idx].y * gle;
      }

      gmfp_old = gmfp;
      gbr1_old = gbr1;
      gbr2_old = gbr2;
      cohe_old = cohe;
    }

    uint idx = i * MXGE + MXGE - 1;

    h_gmfp[idx].y = h_gmfp[idx - 1].y;
    h_gmfp[idx].x = gmfp - h_gmfp[idx].y * gle;
    h_gbr1[idx].y = h_gbr1[idx - 1].y;
    h_gbr1[idx].x = gbr1 - h_gbr1[idx].y * gle;
    h_gbr2[idx].y = h_gbr2[idx - 1].y;
    h_gbr2[idx].x = gbr2 - h_gbr2[idx].y * gle;
    h_cohe[idx].y = h_cohe[idx - 1].y;
    h_cohe[idx].x = cohe - h_cohe[idx].y * gle;

    free(z_sorted);
    free(sorted);
    free(pz_sorted);

    free(sig_photo);
    free(sig_rayleigh);
    free(sig_pair);
    free(sig_triplet);
  }

  for (uint i = 0; i < MXELEMENT; i++) {
    free(photo_xsec_data[i]);
    free(rayleigh_xsec_data[i]);
    free(pair_xsec_data[i]);
    free(triplet_xsec_data[i]);
  }

  // convert to floats
  float2 *h_ge_f = (float2*)malloc(nmed * sizeof(float2));
  float2 *h_gmfp_f = (float2*)malloc(nmed * MXGE * sizeof(float2));
  float2 *h_gbr1_f = (float2*)malloc(nmed * MXGE * sizeof(float2));
  float2 *h_gbr2_f = (float2*)malloc(nmed * MXGE * sizeof(float2));
  float2 *h_cohe_f = (float2*)malloc(nmed * MXGE * sizeof(float2));

  for (uint i = 0; i < nmed; i++)
    h_ge_f[i] = make_float2((float)h_ge[i].x, (float)h_ge[i].y);

  for (uint i = 0; i < nmed * MXGE; i++) {
    h_gmfp_f[i] = make_float2((float)h_gmfp[i].x, (float)h_gmfp[i].y);
    h_gbr1_f[i] = make_float2((float)h_gbr1[i].x, (float)h_gbr1[i].y);
    h_gbr2_f[i] = make_float2((float)h_gbr2[i].x, (float)h_gbr2[i].y);
    h_cohe_f[i] = make_float2((float)h_cohe[i].x, (float)h_cohe[i].y);
  }

  // free host double memory
  free(h_ge);
  free(h_gmfp);
  free(h_gbr1);
  free(h_gbr2);
  free(h_cohe);

  // allocate device memory
  cudaMalloc(&d_ge, nmed * sizeof(float2));
  cudaMalloc(&d_gmfp, nmed * MXGE * sizeof(float2));
  cudaMalloc(&d_gbr1, nmed * MXGE * sizeof(float2));
  cudaMalloc(&d_gbr2, nmed * MXGE * sizeof(float2));
  cudaMalloc(&d_cohe, nmed * MXGE * sizeof(float2));

  // copy data to device
  cudaMemcpy(d_ge, h_ge_f, nmed * sizeof(float2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_gmfp, h_gmfp_f, nmed * MXGE * sizeof(float2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_gbr1, h_gbr1_f, nmed * MXGE * sizeof(float2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_gbr2, h_gbr2_f, nmed * MXGE * sizeof(float2), cudaMemcpyHostToDevice);
  cudaMemcpy(d_cohe, h_cohe_f, nmed * MXGE * sizeof(float2), cudaMemcpyHostToDevice);

  cudaMemcpyToSymbol(ge, &d_ge, sizeof(float2*));
  cudaMemcpyToSymbol(gmfp, &d_gmfp, sizeof(float2*));
  cudaMemcpyToSymbol(gbr1, &d_gbr1, sizeof(float2*));
  cudaMemcpyToSymbol(gbr2, &d_gbr2, sizeof(float2*));
  cudaMemcpyToSymbol(cohe, &d_cohe, sizeof(float2*));

  // free host single memory
  free(h_ge_f);
  free(h_gmfp_f);
  free(h_gbr1_f);
  free(h_gbr2_f);
  free(h_cohe_f);
}

void init_rayleigh_data(uint nmed, medium_t **media) {
  double xval[MXRAYFF];
  double aff[MXELEMENT][MXRAYFF];

  read_ff_data(atomic_ff_file, xval, aff);

  // allocate memory
  double *h_ff = (double*)malloc(MXRAYFF * nmed * sizeof(double));
  double *h_xgrid = (double*)malloc(MXRAYFF * nmed * sizeof(double));
  double *h_fcum = (double*)malloc(MXRAYFF * nmed * sizeof(double)); 
  double *h_b_array = (double*)malloc(MXRAYFF * nmed * sizeof(double)); 
  double *h_c_array = (double*)malloc(MXRAYFF * nmed * sizeof(double)); 
  uint *h_i_array = (uint*)malloc(RAYCDFSIZE * nmed * sizeof(uint)); 
  double *h_pe_array = (double*)malloc(MXGE * nmed * sizeof(double)); 
  double2 *h_pmax = (double2*)malloc(MXGE * nmed * sizeof(double2));

  for (uint i = 0; i < nmed; i++) {
    // calculate form factor using independent atom model
    for (uint j = 0; j < MXRAYFF; j++) {
      double ff_val = 0.0;
      h_xgrid[i * MXRAYFF + j] = xval[j];

      for (uint k = 0; k < media[i]->ne; k ++) {
        uint z = (uint)media[i]->elements[k].z - 1;
        ff_val += media[i]->elements[k].pz * aff[z][j] * aff[z][j];
      }

      h_ff[i * MXRAYFF + j] = sqrt(ff_val);
    }

    // to avoid log(0)
    /*if (*((ulong*)&h_xgrid[i * MXRAYFF]) == 0) {
      ulong zero = 1;
      h_xgrid[i * MXRAYFF] = *((double*)&zero);
      }*/
    if (h_xgrid[i * MXRAYFF] < 1E-6)
      h_xgrid[i * MXRAYFF] = ((double)0.0001F);

    // calculate rayleigh data (subroutine prepare_rayleigh_data)

    double2 ge;
    ge.y = (double)(MXGE - 1) / log(media[i]->up / media[i]->ap);
    // indexing starts at 0 and not at 1 as in FORTRAN, i.e. subtract 1
    ge.x = -ge.y * log(media[i]->ap);

    double emin = exp(-ge.x / ge.y);
    double emax = exp(((double)MXGE - 1.0 - ge.x) / ge.y);

    // to avoid log (0)
    for (uint j = 0; j < MXRAYFF; j++) {
      if (*((ulong*)&h_ff[i * MXRAYFF + j]) == 0) {
        ulong zero = 1;
        h_ff[i * MXRAYFF + j] = *((double*)&zero);
      }
    }

    /**********************************************************
     * Calculate the cumulative distribution
     *********************************************************/
    double sum0 = 0.0;
    h_fcum[i * MXRAYFF] = 0.0;

    for (uint j = 0; j < MXRAYFF - 1; j++) {
      double b = log(h_ff[i * MXRAYFF + j + 1] / h_ff[i * MXRAYFF + j]) / log(h_xgrid[i * MXRAYFF + j + 1] / h_xgrid[i * MXRAYFF + j]);
      h_b_array[i * MXRAYFF + j] = b;
      double x1 = h_xgrid[i * MXRAYFF + j];
      double x2 = h_xgrid[i * MXRAYFF + j + 1];
      double pow_x1 = pow(x1, 2.0 * b);
      double pow_x2 = pow(x2, 2.0 * b);
      sum0 += h_ff[i * MXRAYFF + j] * h_ff[i * MXRAYFF + j] * (x2 * x2 * pow_x2 - x1 * x1 * pow_x1) / ((1.0 + b) * pow_x1);
      h_fcum[i * MXRAYFF + j + 1] = sum0;
    }

    h_b_array[i * MXRAYFF + MXRAYFF - 1] = 0.0;

    /*************************************************************
     * Now the maximum cumulative probability as a function of
     * incident photon energy. We have xmax = 2*E*20.60744/m, so
     * pe_array(E) = fcum(xmax)
     **************************************************************/
    //double dle = log(media[i]->up / media[i]->ap) / ((double)MXGE - 1.0);
    double dle = log(emax / emin) / ((double)MXGE - 1.0);
    uint idx = 1;

    for (uint j = 1; j <= MXGE; j++) {
      //double e = media[i]->ap * exp(dle * ((double)j - 1.0));
      double e = emin * exp(dle * ((double)j - 1.0));
      double xmax = 20.607544 * 2.0 * e / ELECTRON_REST_MASS_DOUBLE;
      uint k = 1;
      for (k = 1; k <= MXRAYFF - 1; k++) {
        if ((xmax >= h_xgrid[i * MXRAYFF + k - 1]) && (xmax < h_xgrid[i * MXRAYFF + k]))
          break;
      }
      idx = k;
      double b = h_b_array[i * MXRAYFF + idx - 1];
      double x1 = h_xgrid[i * MXRAYFF + idx - 1];
      double x2 = xmax;
      double pow_x1 = pow(x1, 2.0 * b);
      double pow_x2 = pow(x2, 2.0 * b);
      h_pe_array[i * MXGE + j - 1] = h_fcum[i * MXRAYFF + idx - 1] + h_ff[i * MXRAYFF + idx - 1] * h_ff[i * MXRAYFF + idx - 1] * 
        (x2 * x2 * pow_x2 - x1 * x1 * pow_x1) / ((1.0 + b) * pow_x1);
    }

    h_i_array[i * RAYCDFSIZE + RAYCDFSIZE - 1] = idx;

    /***********************************************************************
     * Now renormalize data so that pe_array(emax)=1
     * Note that we make pe_array(j) slightly larger so that fcum(xmax) is
     * never underestimated when interpolating
     ***********************************************************************/
    double anorm = 1.0 / sqrt(h_pe_array[i * MXGE + MXGE - 1]);
    double anorm1 = 1.005 / h_pe_array[i * MXGE + MXGE - 1];
    double anorm2 = 1.0 / h_pe_array[i * MXGE + MXGE - 1];

    for (uint j = 0; j < MXGE; j++) {
      h_pe_array[i * MXGE + j] *= anorm1;
      if (h_pe_array[i * MXGE + j] > 1.0)
        h_pe_array[i * MXGE + j] = 1.0;
    }

    for (uint j = 0; j < MXRAYFF; j++) {
      h_ff[i * MXRAYFF + j] *= anorm;
      h_fcum[i * MXRAYFF + j] *= anorm2;
      h_c_array[i * MXRAYFF + j] = (1.0 + h_b_array[i * MXRAYFF + j]) / 
        ((h_xgrid[i * MXRAYFF + j] * h_ff[i * MXRAYFF + j]) * (h_xgrid[i * MXRAYFF + j] * h_ff[i * MXRAYFF + j]));
    }

    /***********************************************************************
     * Now prepare uniform cumulative bins
     ***********************************************************************/
    double dw = 1.0 / ((double)RAYCDFSIZE - 1.0);
    double xold = h_xgrid[i * MXRAYFF + 0];
    uint ibin = 1;
    double b = h_b_array[i * MXRAYFF + 0];
    double pow_x1 = pow(h_xgrid[i * MXRAYFF + 0], 2.0 * b);
    h_i_array[i * MXRAYFF + 0] = 1;

    for (uint j = 2; j <= RAYCDFSIZE - 1; j++) {
      double w = dw;
      do {
        double x1 = xold;
        double x2 = h_xgrid[i * MXRAYFF + ibin];
        double t = x1 * x1 * pow(x1, 2.0 * b);
        double pow_x2 = pow(x2, 2.0 * b);
        double aux = h_ff[i * MXRAYFF + ibin - 1] * h_ff[i * MXRAYFF + ibin - 1] * (x2 * x2 * pow_x2 - t) / ((1.0 + b) * pow_x1);
        if (aux > w) {
          xold = exp(log(t + w * (1.0 + b) * pow_x1 / (h_ff[i * MXRAYFF + ibin - 1] * h_ff[i * MXRAYFF + ibin - 1])) / (2.0 + 2.0 * b));
          h_i_array[i * RAYCDFSIZE + j - 1] = ibin;
          break;
        }
        w -= aux;
        xold = x2;
        ibin++;
        b = h_b_array[i * MXRAYFF + ibin - 1];
        pow_x1 = pow(xold, 2.0 * b);
      } while (true);
    }

    /*************************************************************************
     * Change definition of b_array because that's what is needed at run time
     **************************************************************************/
    for (uint j = 0; j < MXRAYFF; j++)
      h_b_array[i * MXRAYFF + j] = 0.5 / (1.0 + h_b_array[i * MXRAYFF + j]);

    // prepare coefficients for pmax interpolation
    //dle = log(media[i]->up / media[i]->ap) / ((double)MXGE - 1.0);
    //double dlei = 1.0 / dle;

    for (uint j = 0; j < MXGE - 1; j++) {
      double gle = ((double)j - ge.x) / ge.y;
      h_pmax[i * MXGE + j].y = (h_pe_array[i * MXGE + j + 1] - h_pe_array[i * MXGE + j]) * ge.y;
      h_pmax[i * MXGE + j].x = h_pe_array[i * MXGE + j] - h_pmax[i * MXGE + j].y * gle;
    }

    h_pmax[i * MXGE + MXGE - 1] = h_pmax[i * MXGE + MXGE - 2];

  }

  // convert to floats
  rayleigh_data_t *h_rayleigh_data = (rayleigh_data_t*)malloc(nmed * MXRAYFF * sizeof(rayleigh_data_t));
  float2 *h_pmax_f = (float2*)malloc(nmed * MXGE * sizeof(float2));

  for (uint i = 0; i < nmed * MXRAYFF; i++) {
    h_rayleigh_data[i].xgrid = (float)h_xgrid[i];
    h_rayleigh_data[i].fcum = (float)h_fcum[i];
    h_rayleigh_data[i].b_array = (float)h_b_array[i];
    h_rayleigh_data[i].c_array = (float)h_c_array[i];
  }

  for (uint i = 0; i < nmed * MXGE; i++)
    h_pmax_f[i] = make_float2((float)h_pmax[i].x, (float)h_pmax[i].y);

  // free host double memory
  free(h_ff);
  free(h_xgrid);
  free(h_fcum);
  free(h_b_array);
  free(h_c_array);
  free(h_pe_array);
  free(h_pmax);

  // allocate device memory
  cudaMalloc(&d_rayleigh_data, nmed * MXRAYFF * sizeof(rayleigh_data_t));
  cudaMalloc(&d_i_array, nmed * RAYCDFSIZE * sizeof(uint));
  cudaMalloc(&d_pmax, nmed * MXGE * sizeof(float2));

  // copy data to device
  cudaMemcpy(d_rayleigh_data, h_rayleigh_data, nmed * MXRAYFF * sizeof(rayleigh_data_t), cudaMemcpyHostToDevice);
  cudaMemcpy(d_i_array, h_i_array, nmed * RAYCDFSIZE * sizeof(uint), cudaMemcpyHostToDevice);
  cudaMemcpy(d_pmax, h_pmax_f, nmed * MXGE * sizeof(float2), cudaMemcpyHostToDevice);

  cudaMemcpyToSymbol(rayleigh_data, &d_rayleigh_data, sizeof(rayleigh_data_t*));
  cudaMemcpyToSymbol(i_array, &d_i_array, sizeof(int*));
  cudaMemcpyToSymbol(pmax, &d_pmax, sizeof(float2*));

  // free host single memory
  free(h_rayleigh_data);
  free(h_i_array);
  free(h_pmax_f);
}

medium_t** init_media(uint nmed, string *media_names) {
  // read the data of the required media from the pegs file    
  medium_t **media = (medium_t**)malloc(nmed * sizeof(medium_t*));

  bool *found = (bool*)malloc(nmed * sizeof(bool));
  for (uint i = 0; i < nmed; i++)
    found[i] = false;

  uint media_found = read_pegs_file(pegs_file, nmed, media_names, media, found);

  // did not find all media
  if (media_found < nmed) {
    if (nmed - media_found > 1)
      printf("\nERROR: The following media were not found or could not be read from the PEGS file:");
    else
      printf("\nERROR: The following mediun was not found or could not be read from the PEGS file:");

    for (uint i = 0; i < nmed; i++) {
      if (!found[i])
        printf(" %s", media_names[i].c_str());
    }

    free(found);

    exit(10029);
  }

  free(found);

  // at this point we have found and read all required media

  // init the photon data using the specified cross sections files
  init_user_photon(nmed, media, photon_xsections, "");

  // init rayleigh data
  init_rayleigh_data(nmed, media);

  return media;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/7: output.c
// RELATIVE PATH: egs-cuda/output.c
////////////////////////////////////////////////////////////////////////////////

/****************************************************************************
 *
 * output.c, Version 1.0.0 Mon 09 Jan 2012
 *
 * ----------------------------------------------------------------------------
 *
 * CUDA EGS
 * Copyright (C) 2012 CancerCare Manitoba
 *
 * The latest version of CUDA EGS and additional information are available online at 
 * http://www.physics.umanitoba.ca/~elbakri/cuda_egs/ and http://www.lippuner.ca/cuda_egs
 *
 * CUDA EGS is free software; you can redistribute it and/or modify it under the 
 * terms of the GNU General Public License as published by the Free Software 
 * Foundation; either version 2 of the License, or (at your option) any later
 * version.                                       
 *                                                                           
 * CUDA EGS is distributed in the hope that it will be useful, but WITHOUT ANY 
 * WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS 
 * FOR A PARTICULAR PURPOSE. See the GNU General Public License for more 
 * details.                              
 *                                                                           
 * You should have received a copy of the GNU General Public License along with
 * this program; if not, write to the Free Software Foundation, Inc., 
 * 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 *
 * ----------------------------------------------------------------------------
 *
 *   Contact:
 *
 *   Jonas Lippuner
 *   Email: jonas@lippuner.ca 
 *
 ****************************************************************************/

#ifdef CUDA_EGS

#include "bmp.c"

// get time
void getTime() {
  time_t rawtime;
  struct tm *timeinfo;
  time(&rawtime);
  timeinfo = localtime(&rawtime);
  strftime(charBuffer, CHARLEN, "%I:%M:%S %p on %A, %B %d, %Y", timeinfo);
}

// check output prefix
void checkOutputPrefix(int ret, string output_prefix) {

  // get the absolute path of the output prefix

  string testFile = "test";
  uint i = 0;
  char buf[10];
  FILE *t;

  while (true) {
    sprintf(buf, "%d", i);
    t = fopen((testFile + string(buf)).c_str(), "r");
    // the test file already exists, don't change it
    if (t) {
      fclose(t);
      t = NULL;
      i++;
    }
    // the test file does not exist
    else {
      bool success = true;

      // try creating the file
      t = fopen((testFile + string(buf)).c_str(), "w");

      // file successfully created
      if (t) {
        // try writing to the file
        if (fprintf(t, "test") != 4)
          success = false;
        if (fclose(t))
          success = false;
        if (remove((testFile + string(buf)).c_str()))
          success = false;

      }
      // file could not be created
      else
        success = false;

      if (!success) {
        printf("ERROR (%d): Could not create output files with output prefix \"%s\". Please make sure the specified path exists and is writable.\n", ret, output_prefix.c_str());
        exit(ret);
      }
      else
        break;
    }
  }
}

// create a bitmap file of the detector data with a value of 0 being black and the largest data value being white
void saveBitmap(const char *filePath, float *data, int num) {
  // find highest photon count
  double highestCount = data[0];
  int i;
  for (i = 0; i < num; i++) {
    if (data[i] > highestCount)
      highestCount = data[i];
  }

  // calculate rgb values
  char *rgb = (char*)malloc(3 * num);
  for (i = 0; i < num; i++) {
    char val = char (data[i] / highestCount * 255);
    rgb[3 * i] = val;
    rgb[3 * i + 1] = val;
    rgb[3 * i + 2] = val;
  }

  // write bitmap
  write_bmp(filePath, h_detector.N.x, h_detector.N.y, rgb);

  free(rgb);
}

// write the detector data as into a binary file
void write_output(string baseName, string type, double *data[NUM_DETECTOR_CAT + 1]) {
  for (uchar i = 0; i <= NUM_DETECTOR_CAT; i++) {
    string fname = baseName + type + "_" + categories[i];

    FILE *out = fopen((fname + ".bin").c_str(), "wb");
    fwrite(&h_detector.N, sizeof(uint2), 1, out);

    // convert to float
    uint num_pixels = h_detector.N.x * h_detector.N.y;
    float *data_f = (float*)malloc(num_pixels * sizeof(float));
    for (uint j = 0; j < num_pixels; j++)
      data_f[j] = (float)data[i][j];

    // write data output
    fwrite(data_f, sizeof(float), num_pixels, out);
    fclose(out);

    // write bitmap output
    saveBitmap((fname + ".bmp").c_str(), data_f, num_pixels);

    free(data_f);
  }
}

#endif


