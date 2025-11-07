================================================================================
PROGRAM: minisweep-cuda
SOURCE FILES: 4
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/4: kernels.cu
// RELATIVE PATH: minisweep-cuda/kernels.cu
////////////////////////////////////////////////////////////////////////////////

__device__
int Quantities_scalefactor_space_acceldir(int ix_g, int iy_g, int iz_g)
{
  int result = 0;

#ifndef RELAXED_TESTING
  const int im = 134456;
  const int ia = 8121;
  const int ic = 28411;

  result = ( (result+(ix_g+2))*ia + ic ) % im;
  result = ( (result+(iy_g+2))*ia + ic ) % im;
  result = ( (result+(iz_g+2))*ia + ic ) % im;
  result = ( (result+(ix_g+3*iy_g+7*iz_g+2))*ia + ic ) % im;
  result = ix_g+3*iy_g+7*iz_g+2;
  result = result & ( (1<<2) - 1 );
#endif
  result = 1 << result;

  return result;
}

__device__
P Quantities_init_face_acceldir(int ia, int ie, int iu, int scalefactor_space, int octant)
{
  /*--- Quantities_affinefunction_ inline ---*/
  return ( (P) (1 + ia) ) 

    /*--- Quantities_scalefactor_angle_ inline ---*/
    * ( (P) (1 << (ia & ( (1<<3) - 1))) ) 

    /*--- Quantities_scalefactor_space_ inline ---*/
    * ( (P) scalefactor_space)

    /*--- Quantities_scalefactor_energy_ inline ---*/
    * ( (P) (1 << ((( (ie) * 1366 + 150889) % 714025) & ( (1<<2) - 1))) )

    /*--- Quantities_scalefactor_unknown_ inline ---*/
    * ( (P) (1 << ((( (iu) * 741 + 60037) % 312500) & ( (1<<2) - 1))) )

    /*--- Quantities_scalefactor_octant_ ---*/
    * ( (P) 1 + octant);
}

__device__
void Quantities_solve_acceldir(P* vs_local, Dimensions dims, P* facexy, P* facexz, P* faceyz,
                             int ix, int iy, int iz,
                             int ix_g, int iy_g, int iz_g,
                             int ie, int ia,
                             int octant, int octant_in_block, int noctant_per_block)
{
  const int dir_x = Dir_x( octant );
  const int dir_y = Dir_y( octant );
  const int dir_z = Dir_z( octant );

  int iu = 0;

  /*---Average the face values and accumulate---*/

  /*---The state value and incoming face values are first adjusted to
    normalized values by removing the spatial scaling.
    They are then combined using a weighted average chosen in a special
    way to give just the expected result.
    Finally, spatial scaling is applied to the result which is then
    stored.
    ---*/

  /*--- Quantities_scalefactor_octant_ inline ---*/
  const P scalefactor_octant = 1 + octant;
  const P scalefactor_octant_r = ((P)1) / scalefactor_octant;

  /*---Quantities_scalefactor_space_ inline ---*/
  const P scalefactor_space = (P)Quantities_scalefactor_space_acceldir(ix_g, iy_g, iz_g);
  const P scalefactor_space_r = ((P)1) / scalefactor_space;
  const P scalefactor_space_x_r = ((P)1) /
    Quantities_scalefactor_space_acceldir( ix_g - dir_x, iy_g, iz_g );
  const P scalefactor_space_y_r = ((P)1) /
    Quantities_scalefactor_space_acceldir( ix_g, iy_g - dir_y, iz_g );
  const P scalefactor_space_z_r = ((P)1) /
    Quantities_scalefactor_space_acceldir( ix_g, iy_g, iz_g - dir_z );

#ifdef USE_OPENMP_TARGET
// no equivalent
#elif defined(USE_ACC)
#pragma acc loop seq
#endif
  for( iu=0; iu<NU; ++iu )
    {

      int vs_local_index = ia + dims.na * (
                           iu + NU  * (
                           ie + dims.ne * (
                           ix + dims.ncell_x * (
                           iy + dims.ncell_y * (
                           octant + NOCTANT * (
                           0))))));

      const P result = ( vs_local[vs_local_index] * scalefactor_space_r + 
               (
                /*--- ref_facexy inline ---*/
                facexy[ia + dims.na      * (
                        iu + NU           * (
                        ie + dims.ne      * (
                        ix + dims.ncell_x * (
                        iy + dims.ncell_y * (
                        octant + NOCTANT * (
                        0 )))))) ]

               /*--- Quantities_xfluxweight_ inline ---*/
               * (P) ( 1 / (P) 2 )

               * scalefactor_space_z_r

               /*--- ref_facexz inline ---*/
               + facexz[ia + dims.na      * (
                        iu + NU           * (
                        ie + dims.ne      * (
                        ix + dims.ncell_x * (
                        iz + dims.ncell_z * (
                        octant + NOCTANT * (
                        0 )))))) ]

               /*--- Quantities_yfluxweight_ inline ---*/
               * (P) ( 1 / (P) 4 )

               * scalefactor_space_y_r

               /*--- ref_faceyz inline ---*/
               + faceyz[ia + dims.na      * (
                        iu + NU           * (
                        ie + dims.ne      * (
                        iy + dims.ncell_y * (
                        iz + dims.ncell_z * (
                        octant + NOCTANT * (
                        0 )))))) ]

                        /*--- Quantities_zfluxweight_ inline ---*/
                        * (P) ( 1 / (P) 4 - 1 / (P) (1 << ( ia & ( (1<<3) - 1 ) )) )

               * scalefactor_space_x_r
               ) 
               * scalefactor_octant_r ) * scalefactor_space;

      vs_local[vs_local_index] = result;

      const P result_scaled = result * scalefactor_octant;
      /*--- ref_facexy inline ---*/
      facexy[ia + dims.na      * (
             iu + NU           * (
             ie + dims.ne      * (
             ix + dims.ncell_x * (
             iy + dims.ncell_y * (
             octant + NOCTANT * (
             0 )))))) ] = result_scaled;

      /*--- ref_facexz inline ---*/
      facexz[ia + dims.na      * (
             iu + NU           * (
             ie + dims.ne      * (
             ix + dims.ncell_x * (
             iz + dims.ncell_z * (
             octant + NOCTANT * (
             0 )))))) ] = result_scaled;

      /*--- ref_faceyz inline ---*/
      faceyz[ia + dims.na      * (
             iu + NU           * (
             ie + dims.ne      * (
             iy + dims.ncell_y * (
             iz + dims.ncell_z * (
             octant + NOCTANT * (
             0 )))))) ] = result_scaled;

    } /*---for---*/
}

__device__
void Sweeper_sweep_cell_acceldir( const Dimensions &dims,
                                  int wavefront,
                                  int octant,
                                  int ix, int iy,
                                  int ix_g, int iy_g, int iz_g,
                                  int dir_x, int dir_y, int dir_z,
                                  P* __restrict__ facexy,
                                  P* __restrict__ facexz,
                                  P* __restrict__ faceyz,
                                  const P* __restrict__ a_from_m,
                                  const P* __restrict__ m_from_a,
                                  const P* __restrict__ vi,
                                  P* __restrict__ vo,
                                  P* __restrict__ vs_local,
                                  int octant_in_block,
                                  int noctant_per_block,
                                  int ie)
{
  /*---Declarations---*/
//  int iz = 0;
//  int ie = 0;
  int im = 0;
  int ia = 0;
  int iu = 0;
  /* int octant = 0; */

  /*--- Dimensions ---*/
  int dims_ncell_x = dims.ncell_x;
  int dims_ncell_y = dims.ncell_y;
  int dims_ncell_z = dims.ncell_z;
  int dims_ne = dims.ne;
  int dims_na = dims.na;
  int dims_nm = dims.nm;

  /*--- Solve for Z dimension, and check bounds.
    The sum of the dimensions should equal the wavefront number.
    If z < 0 or z > wavefront number, we are out of bounds.
    Z also shouldn't exceed the spacial bound for the z dimension.

    The calculation is adjusted for the direction of each axis
    in a given octant.
  ---*/

  const int ixwav = dir_x==DIR_UP ? ix : (dims_ncell_x-1) - ix;
  const int iywav = dir_y==DIR_UP ? iy : (dims_ncell_y-1) - iy;
  const int izwav = wavefront - ixwav - iywav;
  const int iz = dir_z==DIR_UP ? izwav : (dims_ncell_z-1) - izwav;

//  int ixwav, iywav, izwav;
//  if (dir_x==DIR_UP) { ixwav = ix; } else { ixwav = (dims_ncell_x-1) - ix; }
//  if (dir_y==DIR_UP) { iywav = iy; } else { iywav = (dims_ncell_y-1) - iy; }
  
//  if (dir_z==DIR_UP) {
//    iz = wavefront - (ixwav + iywav); } 
//  else { 
//    iz = (dims_ncell_z-1) - (wavefront - (ixwav + iywav));
//  }

  /*--- Bounds check ---*/
  if ((iz >= 0 && iz < dims_ncell_z) )// &&
    /* ((dir_z==DIR_UP && iz <= wavefront) || */
    /*  (dir_z==DIR_DN && (dims_ncell_z-1-iz) <= wavefront))) */
    {

   /*---Loop over energy groups---*/
//      for( ie=0; ie<dims_ne; ++ie )
      {

      /*--------------------*/
      /*---Transform state vector from moments to angles---*/
      /*--------------------*/

      /*---This loads values from the input state vector,
           does the small dense matrix-vector product,
           and stores the result in a relatively small local
           array that is hopefully small enough to fit into
           processor cache.
      ---*/

      for( iu=0; iu<NU; ++iu )
      for( ia=0; ia<dims_na; ++ia )
      { 
        // reset reduction
        P result = (P)0;
        for( im=0; im < dims_nm; ++im )
        {
          /*--- const_ref_a_from_m inline ---*/
          result += a_from_m[ ia     + dims_na * (
                              im     +      NM * (
                              octant + NOCTANT * (
                              0 ))) ] * 

            /*--- const_ref_state inline ---*/
            vi[im + dims.nm      * (
                          iu + NU           * (
                          ix + dims_ncell_x * (
                          iy + dims_ncell_y * (
                          ie + dims_ne      * (
                          iz + dims_ncell_z * ( /*---NOTE: This axis MUST be slowest-varying---*/
                          0 ))))))];
        }

        /*--- ref_vslocal inline ---*/
        vs_local[ ia + dims.na * (
                  iu + NU  * (
                  ie + dims_ne * (
                  ix + dims_ncell_x * (
                  iy + dims_ncell_y * (
                  octant + NOCTANT * (
                                       0)))))) ] = result;
      }
      }

      /*--------------------*/
      /*---Perform solve---*/
      /*--------------------*/

//   /*---Loop over energy groups---*/
      for( ia=0; ia<dims_na; ++ia )
      {
        Quantities_solve_acceldir(vs_local, dims, facexy, facexz, faceyz, 
                             ix, iy, iz,
                             ix_g, iy_g, iz_g,
                             ie, ia,
                             octant, octant_in_block, noctant_per_block);
      }

      /*--------------------*/
      /*---Transform state vector from angles to moments---*/
      /*--------------------*/

      /*---Perform small dense matrix-vector products and store
           the result in the output state vector.
      ---*/

   /*---Loop over energy groups---*/
      for( iu=0; iu<NU; ++iu )
      for( im=0; im<dims_nm; ++im )
      {
        P result = (P)0;
        for( ia=0; ia<dims_na; ++ia )
        {
         /*--- const_ref_m_from_a ---*/
         result += m_from_a[ im     +      NM * (
                             ia     + dims_na * (
                             octant + NOCTANT * (
                             0 ))) ] *

         /*--- const_ref_vslocal ---*/
         vs_local[ ia + dims_na * (
                   iu + NU    * (
                   ie + dims_ne * (
                   ix + dims_ncell_x * (
                   iy + dims_ncell_y * (
                   octant + NOCTANT * (
                   0 )))))) ];
        }

        /*--- ref_state inline ---*/
        atomicAdd(
        &vo[im + dims.nm     * (
           iu + NU           * (
           ix + dims_ncell_x * (
           iy + dims_ncell_y * (
           ie + dims_ne      * (
           iz + dims_ncell_z * ( /*---NOTE: This axis MUST be slowest-varying---*/
           0 ))))))] , result);
      }

//      } /*---ie---*/

    } /*--- iz ---*/
}
__global__ void init_facexy(
    const int ix_base, 
    const int iy_base,
    const int dims_b_ne,
    const int dims_b_na,
    const int dims_b_ncell_x,
    const int dims_b_ncell_y,
    const int dims_b_ncell_z,
    const int dims_ncell_z,
    P* facexy) 
{
  int ix = blockDim.x * blockIdx.x + threadIdx.x; 
  int iy = blockDim.y * blockIdx.y + threadIdx.y; 
  int octant = blockDim.z * blockIdx.z + threadIdx.z; 
  if (ix >= dims_b_ncell_x || iy >= dims_b_ncell_y || octant >= NOCTANT) return;

  for(int ie=0; ie<dims_b_ne; ++ie )
    for(int iu=0; iu<NU; ++iu )
      for(int ia=0; ia<dims_b_na; ++ia )
      {
        const int dir_z = Dir_z( octant );
        const int iz = dir_z == DIR_UP ? -1 : dims_b_ncell_z;

        const int ix_g = ix + ix_base; // dims_b_ncell_x * proc_x;
        const int iy_g = iy + iy_base; // dims_b_ncell_y * proc_y;
        const int iz_g = iz + (dir_z == DIR_UP ? 0 : dims_ncell_z - dims_b_ncell_z);
        //const int iz_g = iz + stepinfoall.stepinfo[octant].block_z * dims_b_ncell_z;

        /*--- Quantities_scalefactor_space_ inline ---*/
        const int scalefactor_space
          = Quantities_scalefactor_space_acceldir(ix_g, iy_g, iz_g);

        /*--- ref_facexy inline ---*/
        facexy[FACEXY_ADDR(dims_b_ncell_x, dims_b_ncell_y)]
          /*--- Quantities_init_face routine ---*/
          = Quantities_init_face_acceldir(ia, ie, iu, scalefactor_space, octant);
        //printf("kernel facexy: %d %d %d %d %d %f\n", 
          //ia, ie, iu, scalefactor_space, octant,
          //Quantities_init_face_acceldir(ia, ie, iu, scalefactor_space, octant));
      } /*---for---*/
}

__global__ void init_facexz(
    const int ix_base, 
    const int iy_base,
    const int dims_b_ne,
    const int dims_b_na,
    const int dims_b_ncell_x,
    const int dims_b_ncell_y,
    const int dims_b_ncell_z,
    const int proc_y_min,
    const int proc_y_max,
    StepInfoAll stepinfoall,
    P* facexz) 
{
  int ix = blockDim.x * blockIdx.x + threadIdx.x; 
  int iz = blockDim.y * blockIdx.y + threadIdx.y; 
  int octant = blockDim.z * blockIdx.z + threadIdx.z; 
  if (ix >= dims_b_ncell_x || iz >= dims_b_ncell_z || octant >= NOCTANT) return;

  for(int ie=0; ie<dims_b_ne; ++ie )
    for(int iu=0; iu<NU; ++iu )
      for(int ia=0; ia<dims_b_na; ++ia )
      {
        const int dir_y = Dir_y( octant );
        const int iy = dir_y == DIR_UP ? -1 : dims_b_ncell_y;

        const int ix_g = ix + ix_base; // dims_b_ncell_x * proc_x;
        const int iy_g = iy + iy_base; // dims_b_ncell_y * proc_y;
        const int iz_g = iz + stepinfoall.stepinfo[octant].block_z * dims_b_ncell_z;

        if ((dir_y == DIR_UP && proc_y_min) || (dir_y == DIR_DN && proc_y_max)) {

          /*--- Quantities_scalefactor_space_ inline ---*/
          const int scalefactor_space
            = Quantities_scalefactor_space_acceldir(ix_g, iy_g, iz_g);

          /*--- ref_facexz inline ---*/
        facexz[FACEXZ_ADDR(dims_b_ncell_x, dims_b_ncell_z)]
            /*--- Quantities_init_face routine ---*/
            = Quantities_init_face_acceldir(ia, ie, iu, scalefactor_space, octant);
        } /*---if---*/
      } /*---for---*/
}

__global__ void init_faceyz(
    const int ix_base, 
    const int iy_base,
    const int dims_b_ne,
    const int dims_b_na,
    const int dims_b_ncell_x,
    const int dims_b_ncell_y,
    const int dims_b_ncell_z,
    const int proc_x_min,
    const int proc_x_max,
    StepInfoAll stepinfoall,
    P* faceyz)
{
  int iy = blockDim.x * blockIdx.x + threadIdx.x; 
  int iz = blockDim.y * blockIdx.y + threadIdx.y; 
  int octant = blockDim.z * blockIdx.z + threadIdx.z; 
  if (iy >= dims_b_ncell_y || iz >= dims_b_ncell_z || octant >= NOCTANT) return;

  for(int ie=0; ie<dims_b_ne; ++ie )
    for(int iu=0; iu<NU; ++iu )
      for(int ia=0; ia<dims_b_na; ++ia )
      {

        const int dir_x = Dir_x( octant );
        const int ix = dir_x == DIR_UP ? -1 : dims_b_ncell_x;

        const int ix_g = ix + ix_base; // dims_b_ncell_x * proc_x;
        const int iy_g = iy + iy_base; // dims_b_ncell_y * proc_y;
        const int iz_g = iz + stepinfoall.stepinfo[octant].block_z * dims_b_ncell_z;

        if ((dir_x == DIR_UP && proc_x_min) || (dir_x == DIR_DN && proc_x_max)) {

          /*--- Quantities_scalefactor_space_ inline ---*/
          const int scalefactor_space
            = Quantities_scalefactor_space_acceldir(ix_g, iy_g, iz_g);

          /*--- ref_faceyz inline ---*/
          faceyz[FACEYZ_ADDR(dims_b_ncell_y, dims_b_ncell_z)]
            /*--- Quantities_init_face routine ---*/
            = Quantities_init_face_acceldir(ia, ie, iu, scalefactor_space, octant);
        } /*---if---*/
      } /*---for---*/
}

__global__ void wavefronts(
    const int num_wavefronts,  
    const int ix_base, 
    const int iy_base,
    const int v_b_size,
    const int noctant_per_block,
    const Dimensions dims_b,
    StepInfoAll stepinfoall,
    P*__restrict__ facexy, 
    P*__restrict__ facexz, 
    P*__restrict__ faceyz, 
    P*__restrict__ a_from_m,
    P*__restrict__ m_from_a,
    P*__restrict__ vi,
    P*__restrict__ vo,
    P*__restrict__ vs_local)
{
  int octant = blockDim.x * blockIdx.x + threadIdx.x; 
  int ie = blockDim.y * blockIdx.y + threadIdx.y; 
  if (ie >= dims_b.ne || octant >= NOCTANT) return;

  const int dims_b_ncell_x = dims_b.ncell_x;
  const int dims_b_ncell_y = dims_b.ncell_y;
  const int dims_b_ncell_z = dims_b.ncell_z;

  /*--- Loop over wavefronts ---*/
  for (int wavefront = 0; wavefront < num_wavefronts; wavefront++)
  {
    for( int iywav=0; iywav<dims_b_ncell_y; ++iywav )
      for( int ixwav=0; ixwav<dims_b_ncell_x; ++ixwav )
      {

        if (stepinfoall.stepinfo[octant].is_active) {

          /*---Decode octant directions from octant number---*/

          const int dir_x = Dir_x( octant );
          const int dir_y = Dir_y( octant );
          const int dir_z = Dir_z( octant );

          const int octant_in_block = octant;

          const int ix = dir_x==DIR_UP ? ixwav : dims_b_ncell_x - 1 - ixwav;
          const int iy = dir_y==DIR_UP ? iywav : dims_b_ncell_y - 1 - iywav;
          const int izwav = wavefront - ixwav - iywav;
          const int iz = dir_z==DIR_UP ? izwav : (dims_b_ncell_z-1) - izwav;

          const int ix_g = ix + ix_base; // dims_b_ncell_x * proc_x;
          const int iy_g = iy + iy_base; // dims_b_ncell_y * proc_y;
          const int iz_g = iz + stepinfoall.stepinfo[octant].block_z * dims_b_ncell_z;

          const int v_offset = stepinfoall.stepinfo[octant].block_z * v_b_size;

          /*--- In-gridcell computations ---*/
          Sweeper_sweep_cell_acceldir( dims_b, wavefront, octant, ix, iy,
              ix_g, iy_g, iz_g,
              dir_x, dir_y, dir_z,
              facexy, facexz, faceyz,
              a_from_m, m_from_a,
              &(vi[v_offset]), &(vo[v_offset]), vs_local,
              octant_in_block, noctant_per_block, ie );

        } /*---if---*/

      } /*---octant/ix/iy---*/

  } /*--- wavefront ---*/
} 



////////////////////////////////////////////////////////////////////////////////
// FILE 2/4: main.cu
// RELATIVE PATH: minisweep-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <sys/time.h>
#include <string.h>
#include <cuda.h>
#include "utils.h"
#include "utils.cu"
#include "kernels.cu"

/*===========================================================================*/
/*---Main---*/

int main( int argc, char** argv )
{
  Arguments args;
  memset( (void*)&args, 0, sizeof(Arguments) );

  args.argc = argc;
  args.argv_unconsumed = (char**) malloc( argc * sizeof( char* ) );
  args.argstring = 0;

  for( int i=0; i<argc; ++i )
  {
    if ( argv[i] == NULL) {
      printf("Null command line argument encountered");
      return -1;
    }
    args.argv_unconsumed[i] = argv[i];
  }

  Dimensions dims_g;       /*---dims for entire problem---*/
  Dimensions dims;         /*---dims for the part on this MPI proc---*/

  Sweeper sweeper ;
  memset( (void*)&sweeper, 0, sizeof(Sweeper) );

  int niterations = 0;

  /*---Define problem specs---*/
  dims_g.ncell_x = Arguments_consume_int_or_default( &args, "--ncell_x",  5 );
  dims_g.ncell_y = Arguments_consume_int_or_default( &args, "--ncell_y",  5 );
  dims_g.ncell_z = Arguments_consume_int_or_default( &args, "--ncell_z",  5 );
  dims_g.ne   = Arguments_consume_int_or_default( &args, "--ne", 30 );
  dims_g.na   = Arguments_consume_int_or_default( &args, "--na", 33 );
  niterations = Arguments_consume_int_or_default( &args, "--niterations", 1 );
  dims_g.nm   = NM;

  if (dims_g.ncell_x <= 0) { printf("Invalid ncell_x supplied."); return -1; }
  if (dims_g.ncell_y <= 0) { printf("Invalid ncell_y supplied."); return -1; }
  if (dims_g.ncell_z <= 0) { printf("Invalid ncell_z supplied."); return -1; }
  if (dims_g.ne <= 0     ) { printf("Invalid ne supplied."); return -1; }
  if (dims_g.nm <= 0     ) { printf("Invalid nm supplied."); return -1; }
  if (dims_g.na <= 0     ) { printf("Invalid na supplied."); return -1; }
  if (niterations < 1    ) { printf("Invalid iteration count supplied."); return -1; }

  /*---Initialize (local) dimensions - no domain decomposition---*/
  dims.ncell_x = dims_g.ncell_x;
  dims.ncell_y = dims_g.ncell_y;
  dims.ncell_z = dims_g.ncell_z;
  dims.ne = dims_g.ne;
  dims.nm = dims_g.nm;
  dims.na = dims_g.na;

  /*---Initialize quantities---*/
  size_t n = dims.nm * dims.na * NOCTANT * sizeof(P);
  P* a_from_m = (P*) malloc (n);
  P* m_from_a = (P*) malloc (n);

  /*---First set to zero---*/
  for( int octant=0; octant<NOCTANT; ++octant )
    for( int im=0;     im<dims.nm;     ++im )
      for( int ia=0;     ia<dims.na;     ++ia )
        a_from_m[A_FROM_M_ADDR(dims.na, im, ia, octant)]  = (P)0;

  for( int octant=0; octant<NOCTANT; ++octant )
    for( int i=0;      i<dims.na;      ++i )
    {
      const int quot = ( i + 1 ) / dims.nm;
      const int rem  = ( i + 1 ) % dims.nm;
      a_from_m[A_FROM_M_ADDR(dims.na, dims.nm-1, i, octant)] += quot;

      if( rem != 0 )
      {
        a_from_m[A_FROM_M_ADDR(dims.na, 0, i, octant)] += (P)-1;
        a_from_m[A_FROM_M_ADDR(dims.na, rem, i, octant)] += (P)1;
      }
    }

  /*---Fill matrix with entries that leave linears unaffected---*/

  /*---This is to create a more dense, nontrivial matrix, with additions
    to the rows that are guaranteed to send affine functions to zero.
    ---*/

  for(int octant=0; octant<NOCTANT; ++octant )
    for(int im=0;     im<dims.nm-2;   ++im )
      for(int ia=0;     ia<dims.na;     ++ia )
      {
        const int randvalue = 21 + ( im + dims.nm * ia ) % 17;
        a_from_m[A_FROM_M_ADDR(dims.na, im, ia, octant)] += -randvalue;
        a_from_m[A_FROM_M_ADDR(dims.na, im+1, ia, octant)] += 2*randvalue;
        a_from_m[A_FROM_M_ADDR(dims.na, im+2, ia, octant)] += -randvalue;
      }
#ifdef DEBUG
  for (int i = 0; i < n/sizeof(P); i++) printf("a_from_m %d %f\n", i, a_from_m[i]);
#endif

  P* d_a_from_m = NULL; 
  cudaMalloc((void**) &d_a_from_m, n);
  cudaMemcpy(d_a_from_m, a_from_m, n, cudaMemcpyHostToDevice); 

  // m from a
  for( int octant=0; octant<NOCTANT; ++octant )
    for( int im=0;     im<dims.nm;     ++im )
      for( int ia=0;     ia<dims.na;     ++ia )
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia, octant)]  = (P)0;

  for( int octant=0; octant<NOCTANT; ++octant )
    for( int i=0;      i<dims.nm;      ++i )
    {
      const int quot = ( i + 1 ) / dims.na;
      const int rem  = ( i + 1 ) % dims.na;
      m_from_a[M_FROM_A_ADDR(dims.na, i, dims.na-1, octant)] += quot;

      if( rem != 0 )
      {
        m_from_a[M_FROM_A_ADDR(dims.na, i, 0, octant)] += (P)-1;
        m_from_a[M_FROM_A_ADDR(dims.na, i, rem, octant)] += (P)1;
      }
    }

  /*---Fill matrix with entries that leave linears unaffected---*/

  /*---This is to create a more dense, nontrivial matrix, with additions
    to the rows that are guaranteed to send affine functions to zero.
    ---*/

  for(int octant=0; octant<NOCTANT; ++octant )
    for(int im=0;     im<dims.nm;   ++im )
      for(int ia=0;     ia<dims.na-2;     ++ia )
      {
        const int randvalue = 37 + ( im + dims.nm * ia ) % 19;
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia, octant)] += -randvalue;
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia+1, octant)] += 2*randvalue;
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia+2, octant)] += -randvalue;
      }
  /*---Scale matrix to compensate for 8 octants and also angle scale factor---*/
  for(int octant=0; octant<NOCTANT; ++octant )
    for(int im=0;     im<dims.nm;     ++im )
      for(int ia=0;     ia<dims.na;     ++ia )
      {
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia, octant)] /= NOCTANT;
        // scale factor angle
        m_from_a[M_FROM_A_ADDR(dims.na, im, ia, octant)] /= 1 << ( ia & ( (1<<3) - 1 ) ); 
      }
#ifdef DEBUG
  for (int i = 0; i < n/sizeof(P); i++) printf("m_from_a %d %f\n", i, m_from_a[i]);
#endif


  P* d_m_from_a = NULL; 
  cudaMalloc((void**) &d_m_from_a, n);
  cudaMemcpy(d_m_from_a, m_from_a, n, cudaMemcpyHostToDevice); 

  n = Dimensions_size_state( dims, NU ) * sizeof(P);
  P* vi = (P*) malloc( n );

  /*---Initialize input state array ---*/
  initialize_input_state( vi, dims, NU );

#ifdef DEBUG
  for (int i = 0; i < n/sizeof(P); i++) printf("vi %d %f\n", i, vi[i]);
#endif

  P* d_vi = NULL;
  cudaMalloc((void**) &d_vi, n);
  cudaMemcpy(d_vi, vi, n, cudaMemcpyHostToDevice); 

  P* vo = (P*) malloc( n );
  P* d_vo = NULL;
  cudaMalloc((void**) &d_vo, n );


  /*---This is not strictly required for the output state array, but might
    have a performance effect from pre-touching pages */
  //for (int i = 0; i < Dimensions_size_state( dims, NU ); i++) vo[i] = (P)0;

  /*---Initialize sweeper---*/
  sweeper.nblock_z = 1; //NOTE: will not work efficiently in parallel.
  sweeper.noctant_per_block = NOCTANT;
  sweeper.nblock_octant     = 1;

  sweeper.dims = dims;
  sweeper.dims_b = dims;
  sweeper.dims_b.ncell_z = dims.ncell_z / sweeper.nblock_z;

  // step scheduler
  sweeper.stepscheduler.nblock_z_          = sweeper.nblock_z;
  sweeper.stepscheduler.nproc_x_           = 1; //Env_nproc_x( env );
  sweeper.stepscheduler.nproc_y_           = 1; //Env_nproc_y( env );
  sweeper.stepscheduler.nblock_octant_     = sweeper.nblock_octant;
  sweeper.stepscheduler.noctant_per_block_ = NOCTANT / sweeper.nblock_octant;
  //sweeper.faces.noctant_per_block_         = sweeper.noctant_per_block;

  const int noctant_per_block = sweeper.noctant_per_block; 

  n = Dimensions_size_facexy( sweeper.dims_b, NU, noctant_per_block ) * sizeof(P);
  P* facexy = (P*) malloc ( n );
  P* d_facexy = NULL;
  cudaMalloc((void**)&d_facexy, n);

  n = Dimensions_size_facexz( sweeper.dims_b, NU, noctant_per_block) * sizeof(P);

  P* facexz = (P*) malloc ( n );
  P* d_facexz = NULL;
  cudaMalloc((void**) &d_facexz, n);

  n = Dimensions_size_faceyz( sweeper.dims_b, NU, noctant_per_block) * sizeof(P);

  P* faceyz = (P*) malloc ( n );
  P* d_faceyz = NULL;
  cudaMalloc((void**) &d_faceyz, n);

  n = dims.na * NU * dims.ne * NOCTANT * dims.ncell_x * dims.ncell_y * sizeof(P);
  P* vslocal = (P*) malloc ( n ); 

  P* d_vslocal = NULL;
  cudaMalloc((void**)&d_vslocal, n );

  // measure host and device execution time
  double ktime = 0.0;
  double k_start, k_end;

  double t1 = get_time();

  for(int iteration=0; iteration<niterations; ++iteration )
  {
    // compute the value of next step
    const int nstep = StepScheduler_nstep( &(sweeper.stepscheduler) );
#ifdef DEBUG
    printf("iteration %d next step = %d\n", iteration, nstep);
#endif

    for (int step = 0; step < nstep; ++step) {

      Dimensions dims = sweeper.dims;
      Dimensions dims_b = sweeper.dims_b;
      int dims_b_ncell_x = dims_b.ncell_x;
      int dims_b_ncell_y = dims_b.ncell_y;
      int dims_b_ncell_z = dims_b.ncell_z;
      int dims_ncell_z = dims.ncell_z;
      int dims_b_ne = dims_b.ne;
      int dims_b_na = dims_b.na;
      //int dims_b_nm = dims_b.nm;

#ifdef DEBUG
      int facexy_size = dims_b.ncell_x * dims_b.ncell_y * dims_b.ne * dims_b.na * NU * NOCTANT;
      int facexz_size = dims_b.ncell_x * dims_b.ncell_z * dims_b.ne * dims_b.na * NU * NOCTANT;
      int faceyz_size = dims_b.ncell_y * dims_b.ncell_z * dims_b.ne * dims_b.na * NU * NOCTANT;
#endif

      int v_size = sizeof(P) * dims.ncell_x * dims.ncell_y * dims.ncell_z * dims.ne * dims.nm * NU;
      //int a_from_m_size = sizeof(P) * dims_b.nm * dims_b.na * NOCTANT;
      //int m_from_a_size = sizeof(P) * dims_b.nm * dims_b.na * NOCTANT;
      //int vs_local_size = sizeof(P) * dims_b.na * NU * dims_b.ne * NOCTANT * dims_b.ncell_x * dims_b.ncell_y;

      int v_b_size = dims_b.ncell_x * dims_b.ncell_y * dims_b.ncell_z * dims_b.ne * dims_b.nm * NU;

      StepInfoAll stepinfoall;  /*---But only use noctant_per_block values---*/

      for(int octant_in_block=0; octant_in_block<noctant_per_block; ++octant_in_block )
      {
        stepinfoall.stepinfo[octant_in_block] = StepScheduler_stepinfo(
            &(sweeper.stepscheduler), step, octant_in_block, 
            0, //proc_x, 
            0  //proc_y 
            );
      }

      const int ix_base = 0;
      const int iy_base = 0;

      const int num_wavefronts = dims_b_ncell_z + dims_b_ncell_y + dims_b_ncell_x - 2;

      const int is_first_step = 0 == step;
      const int is_last_step = nstep - 1 == step;

      dim3 xy_grid((dims_b_ncell_x+7)/8, (dims_b_ncell_y+7)/8, (NOCTANT+3)/4);
      dim3 xy_block(8, 8, 4);

      dim3 xz_grid((dims_b_ncell_x+7)/8, (dims_b_ncell_z+7)/8, (NOCTANT+3)/4);
      dim3 xz_block(8, 8, 4);

      dim3 yz_grid((dims_b_ncell_y+7)/8, (dims_b_ncell_z+7)/8, (NOCTANT+3)/4);
      dim3 yz_block(8, 8, 4);

      dim3 wave_grid((NOCTANT+3)/4, (dims_b_ne+63)/64);
      dim3 wave_block(4, 64);

      if (is_first_step) {
        
        k_start = get_time();

        cudaMemset(d_vo, 0, v_size);  // must reset output for each iteration

        init_facexy<<<xy_grid, xy_block>>>( 
          ix_base, iy_base, dims_b_ne, dims_b_na, dims_b_ncell_x, 
          dims_b_ncell_y, dims_b_ncell_z, dims_ncell_z, d_facexy);

#ifdef DEBUG
      cudaMemcpy(facexy, d_facexy, facexy_size * sizeof(P), cudaMemcpyDeviceToHost);
      for (int i = 0; i < facexy_size; i++)
        printf("facexy: %d %f\n", i, facexy[i]);
#endif
      }

      init_facexz<<<xz_grid, xz_block>>>(
          ix_base, iy_base, dims_b_ne, dims_b_na, 
          dims_b_ncell_x, dims_b_ncell_y, dims_ncell_z, 
          1, //proc_x_min, 
          1, //proc_x_max, 
          stepinfoall, d_facexz);

#ifdef DEBUG
      cudaMemcpy(facexz, d_facexz, facexz_size * sizeof(P), cudaMemcpyDeviceToHost);
      for (int i = 0; i < facexz_size; i++)
        printf("facexz: %d %f\n", i, facexz[i]);
#endif

      init_faceyz<<<yz_grid, yz_block>>>(
          ix_base, iy_base, dims_b_ne, dims_b_na, 
          dims_b_ncell_x, dims_b_ncell_y, dims_ncell_z, 
          1, //proc_y_min, 
          1, //proc_y_max, 
          stepinfoall, d_faceyz);

#ifdef DEBUG
      cudaMemcpy(faceyz, d_faceyz, faceyz_size * sizeof(P), cudaMemcpyDeviceToHost);
      for (int i = 0; i < faceyz_size; i++)
        printf("faceyz: %d %f\n", i, faceyz[i]);
#endif

      wavefronts<<<wave_grid, wave_block>>>(
          num_wavefronts,  
          ix_base, iy_base, 
          v_b_size,
          noctant_per_block,
          dims_b,
          stepinfoall,
          d_facexy, 
          d_facexz, 
          d_faceyz, 
          d_a_from_m,
          d_m_from_a,
          d_vi,
          d_vo,
          d_vslocal);

      if (is_last_step) { 

        cudaDeviceSynchronize();
        k_end = get_time();
        ktime += k_end - k_start;

        cudaMemcpy(vo, d_vo, v_size, cudaMemcpyDeviceToHost);
#ifdef DEBUG
        for (int i = 0; i < v_size/sizeof(P); i++) printf("vo %d %f\n", i, vo[i]);
#endif
      }
    } // step

    P* tmp = vo;
    vo = vi;
    vi = tmp;
  }
  double t2 = get_time();
  double time = t2 - t1;

  // Verification (input and output vectors are equal) 
  P normsq = (P)0;
  P normsqdiff = (P)0;
  for (size_t i = 0; i < Dimensions_size_state( dims, NU ); i++) {
    normsq += vo[i] * vo[i];
    normsqdiff += (vi[i] - vo[i]) * (vi[i] - vo[i]);
  }
  double flops = niterations *
    ( Dimensions_size_state( dims, NU ) * NOCTANT * 2. * dims.na
      + Dimensions_size_state_angles( dims, NU )
      * Quantities_flops_per_solve( dims )
      + Dimensions_size_state( dims, NU ) * NOCTANT * 2. * dims.na );

  double floprate_h = (time <= 0) ?  0 : flops / (time * 1e-6) / 1e9;
  double floprate_d = (ktime <= 0) ?  0 : flops / (ktime * 1e-6) / 1e9;

  printf( "Normsq result: %.8e  diff: %.3e  verify: %s  host time: %.3f (s) kernel time: %.3f (s)\n",
          normsq,
          normsqdiff,
          normsqdiff== (P)0 ? "PASS" : "FAIL",
          time * 1e-6, ktime * 1e-6);

  printf( "GF/s (host): %.3f\nGF/s (device): %.3f\n", floprate_h, floprate_d );

  /*---Deallocations---*/

  Arguments_destroy( &args );

  cudaFree(d_vo);
  cudaFree(d_vi);
  cudaFree(d_a_from_m);
  cudaFree(d_m_from_a);
  cudaFree(d_facexy);
  cudaFree(d_facexz);
  cudaFree(d_faceyz);
  cudaFree(d_vslocal);

  free(vi);
  free(vo);
  free(m_from_a);
  free(a_from_m);
  free(facexy);
  free(facexz);
  free(faceyz);
  free(vslocal);

  return 0;
} /*---main---*/



////////////////////////////////////////////////////////////////////////////////
// FILE 3/4: utils.cu
// RELATIVE PATH: minisweep-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

#include "utils.h"

// "* 1" removes the warning:
// enumeral mismatch in conditional expression: ‘<anonymous enum>’ vs ‘<anonymous enum>’
__host__ __device__
inline int Dir_x( int octant ) { return octant & (1<<0) ? DIR_DN * 1: DIR_UP * 1; }
__host__ __device__
inline int Dir_y( int octant ) { return octant & (1<<1) ? DIR_DN * 1: DIR_UP * 1; }
__host__ __device__
inline int Dir_z( int octant ) { return octant & (1<<2) ? DIR_DN * 1 : DIR_UP * 1; }


int Arguments_exists( const Arguments*  args, const char* arg_name )
{
  int result = 0;
  int i = 0;

  for( i=0; i<args->argc; ++i )
  {
    if( args->argv_unconsumed[i] == NULL )
    {
      continue;
    }
    result = result || strcmp( args->argv_unconsumed[i], arg_name ) == 0;
  }

  return result;
}

/*===========================================================================*/
/* Process an argument of type int, remove from list---*/

int Arguments_consume_int_( Arguments*  args,
                            const char* arg_name )
{
  int result = 0;
  int found = 0;
  if( found ) {} /*---Remove unused var warning---*/
  int i = 0;

  for( i=0; i<args->argc; ++i )
  {
    if( args->argv_unconsumed[i] == NULL )
    {
      continue;
    }
    if( strcmp( args->argv_unconsumed[i], arg_name ) == 0 )
    {
      found = 1;
      args->argv_unconsumed[i] = NULL;
      ++i;
      assert( i<args->argc );
      result = atoi( args->argv_unconsumed[i] );
      args->argv_unconsumed[i] = NULL;
    }
  }
  return result;
}

/*===========================================================================*/
/* Consume an argument of type int, if not present then set to a default---*/

int Arguments_consume_int_or_default( Arguments*  args,
                                      const char* arg_name,
                                      int         default_value )
{
  assert( args != NULL );
  assert( arg_name != NULL );

  return Arguments_exists( args, arg_name ) ?
                     Arguments_consume_int_( args, arg_name ) : default_value;
}

/*===========================================================================*/
/* Pseudo-destructor for Arguments struct---*/
void Arguments_destroy( Arguments* args )
{
  assert( args != NULL );

  free( (void*) args->argv_unconsumed );
  if( args->argstring )
  {
    free( (void*) args->argstring );
  }
} /*---Arguments_destroy---*/

static inline int Quantities_scalefactor_space_( int ix_g, int iy_g, int iz_g )
{
  int result = 0;

#ifndef RELAXED_TESTING
  const int im = 134456;
  const int ia = 8121;
  const int ic = 28411;

  result = ( (result+(ix_g+2))*ia + ic ) % im;
  result = ( (result+(iy_g+2))*ia + ic ) % im;
  result = ( (result+(iz_g+2))*ia + ic ) % im;
  result = ( (result+(ix_g+3*iy_g+7*iz_g+2))*ia + ic ) % im;
  result = ix_g+3*iy_g+7*iz_g+2;
  result = result & ( (1<<2) - 1 );
#endif
  result = 1 << result;

  return result;
}

static inline int Quantities_scalefactor_energy_( int ie, Dimensions dims )
{
  /*---Random power-of-two multiplier for each energy group,
       to help catch errors regarding indexing of energy groups.
  ---*/
  assert( ie >= 0 && ie < dims.ne );

  const int im = 714025;
  const int ia = 1366;
  const int ic = 150889;

  int result = ( (ie)*ia + ic ) % im;
  result = result & ( (1<<2) - 1 );
  result = 1 << result;

  return result;
}

static inline int Quantities_scalefactor_unknown_( int iu )
{
  /*---Random power-of-two multiplier for each cell unknown,
       to help catch errors regarding indexing of cell unknowns.
  ---*/
  assert( iu >= 0 && iu < NU );

  const int im = 312500;
  const int ia = 741;
  const int ic = 66037;

  int result = ( (iu)*ia + ic ) % im;
  result = result & ( (1<<2) - 1 );
  result = 1 << result;

  return result;
}

void initialize_input_state( P* const __restrict__   v,
                       const Dimensions        dims,
                       const int               nu)
{
  for( int iz=0; iz<dims.ncell_z; ++iz )
  for( int iy=0; iy<dims.ncell_y; ++iy )
  for( int ix=0; ix<dims.ncell_x; ++ix )
  for( int ie=0; ie<dims.ne; ++ie )
  for( int im=0; im<dims.nm; ++im )
  for( int iu=0; iu<nu; ++iu )
  {

    v[im + dims.nm      * (
      iu + nu           * (
      ix + dims.ncell_x * (
      iy + dims.ncell_y * (
      ie + dims.ne      * (
      iz + dims.ncell_z * ( /*---NOTE: This axis MUST be slowest-varying---*/
      0 ))))))] = 
             ( (P) (1 + im ) )
           * ( (P) Quantities_scalefactor_space_(ix, iy, iz) )
           * ( (P) Quantities_scalefactor_energy_( ie, dims ) )
           * ( (P) Quantities_scalefactor_unknown_( iu ) );
  }
}

size_t Dimensions_size_state( const Dimensions dims, int nu )
{
  return ( (size_t)dims.ncell_x )
       * ( (size_t)dims.ncell_y )
       * ( (size_t)dims.ncell_z )
       * ( (size_t)dims.ne )
       * ( (size_t)dims.nm )
       * ( (size_t)nu );
}

size_t Dimensions_size_facexy( const Dimensions dims, 
                               int nu, 
                               int num_face_octants_allocated )
{
  return ( (size_t)dims.ncell_x )
       * ( (size_t)dims.ncell_y )
       * ( (size_t)dims.ne )
       * ( (size_t)dims.na )
       * ( (size_t)nu )
       * ( (size_t)num_face_octants_allocated );
}

size_t Dimensions_size_facexz( const Dimensions dims, 
                               int nu, 
                               int num_face_octants_allocated )
{
  return ( (size_t)dims.ncell_x )
       * ( (size_t)dims.ncell_z )
       * ( (size_t)dims.ne )
       * ( (size_t)dims.na )
       * ( (size_t)nu )
       * ( (size_t)num_face_octants_allocated );
}

/*---------------------------------------------------------------------------*/

size_t Dimensions_size_faceyz( const Dimensions dims, 
                               int nu, 
                               int num_face_octants_allocated )
{
  return ( (size_t)dims.ncell_y )
       * ( (size_t)dims.ncell_z )
       * ( (size_t)dims.ne )
       * ( (size_t)dims.na )
       * ( (size_t)nu )
       * ( (size_t)num_face_octants_allocated );
}

int StepScheduler_nblock( const StepScheduler* stepscheduler )
{
  return stepscheduler->nblock_z_;
}

int StepScheduler_nstep( const StepScheduler* stepscheduler )
{
  int result = 0;  // no step on error

  switch( stepscheduler->nblock_octant_ )
  {
    case 8:
      result = 8 * StepScheduler_nblock( stepscheduler )
                                        + 2 * ( stepscheduler->nproc_x_ - 1 )
                                        + 3 * ( stepscheduler->nproc_y_ - 1 );
      break;

    case 4:
      result = 4 * StepScheduler_nblock( stepscheduler )
                                        + 1 * ( stepscheduler->nproc_x_ - 1 )
                                        + 2 * ( stepscheduler->nproc_y_ - 1 );
      break;

    case 2:
      result = 2 * StepScheduler_nblock( stepscheduler )
                                        + 1 * ( stepscheduler->nproc_x_ - 1 )
                                        + 1 * ( stepscheduler->nproc_y_ - 1 );
      break;

    case 1:
      result = 1 * StepScheduler_nblock( stepscheduler )
                                        + 1 * ( stepscheduler->nproc_x_ - 1 )
                                        + 1 * ( stepscheduler->nproc_y_ - 1 );
      break;

    default:
      printf("Error: unknown nblock octant %d. ", stepscheduler->nblock_octant_);
      printf("The value of next step is 0\n");
      break;
  }

  return result;
}

StepInfo StepScheduler_stepinfo( const StepScheduler* stepscheduler,  
                                 const int            step,
                                 const int            octant_in_block,
                                 const int            proc_x,
                                 const int            proc_y )
{
  assert( octant_in_block>=0 &&
          octant_in_block * stepscheduler->nblock_octant_ < NOCTANT );

  /*
  const int nblock_octant     = stepscheduler->nblock_octant_;
  */
  const int nproc_x           = stepscheduler->nproc_x_;
  const int nproc_y           = stepscheduler->nproc_y_;
  const int nblock            = StepScheduler_nblock( stepscheduler );
  const int nstep             = StepScheduler_nstep( stepscheduler );
  const int noctant_per_block = stepscheduler->noctant_per_block_;

  int octant_key    = 0;
  int wave          = 0;
  int step_base     = 0;
  int block         = 0;
  int octant        = 0;
  int dir_x         = 0;
  int dir_y         = 0;
  int dir_z         = 0;
  int start_x       = 0;
  int start_y       = 0;
  int start_z       = 0;
  int folded_octant = 0;
  int folded_block  = 0;

  StepInfo stepinfo;

  const int octant_selector[NOCTANT] = { 0, 4, 2, 6, 3, 7, 1, 5 };

  const int is_folded_x = noctant_per_block >= 2;
  const int is_folded_y = noctant_per_block >= 4;
  const int is_folded_z = noctant_per_block >= 8;

  const int folded_proc_x = ( is_folded_x && ( octant_in_block & (1<<0) ) )
                          ?  ( nproc_x - 1 - proc_x )
                          :                  proc_x;

  const int folded_proc_y = ( is_folded_y && ( octant_in_block & (1<<1) ) )
                          ?  ( nproc_y - 1 - proc_y )
                          :                  proc_y;

  /*===========================================================================
    For a given step and octant_in_block, the following computes the
    octant block (i.e., octant step), from which the octant can be
    computed, and the wavefront number, starting from the relevant begin
    corner of the selected octant.
    For the nblock_octant==8 case, the 8 octants are processed in sequence,
    in the order xyz = +++, ++-, -++, -+-, --+, ---, +-+, +--.
    This order is chosen to "pack" the wavefronts to minimize
    the KBA wavefront startup latency.
    For nblock_octant=k for some smaller k, this sequence is divided into
    subsequences of length k, and each subsequence defines the schedule
    for a given octant_in_block.
    The code below is essentially a search into the first subsequence
    to determine where the requested step is located.  Locations in
    the other subsequences can be derived from this.
    NOTE: the following does not address possibility that for a single
    step, two or more octants could update the same block.
  ===========================================================================*/

  wave = step - ( step_base );
  octant_key = 0;

  step_base += nblock;
  if ( step >= ( step_base + folded_proc_x
                           + folded_proc_y ) && ! is_folded_z )
  {
    wave = step - ( step_base );
    octant_key = 1;
  }
  step_base += nblock;
  if ( step >= ( step_base +            folded_proc_x
                           +            folded_proc_y ) && ! is_folded_y )
  {
    wave = step - ( step_base + (nproc_y-1) );
    octant_key = 2;
  }
  step_base += nblock + (nproc_y-1);
  if ( step >= ( step_base + (nproc_y-1-folded_proc_y)
                           +            folded_proc_x ) && ! is_folded_y )
  {
    wave = step - ( step_base );
    octant_key = 3;
  }
  step_base += nblock;
  if ( step >= ( step_base + (nproc_y-1-folded_proc_y)
                           +            folded_proc_x ) && ! is_folded_x )
  {
    wave = step - ( step_base + (nproc_x-1) );
    octant_key = 4;
  }
  step_base += nblock + (nproc_x-1);
  if ( step >= ( step_base + (nproc_y-1-folded_proc_y)
                           + (nproc_x-1-folded_proc_x) ) && ! is_folded_x )
  {
    wave = step - ( step_base );
    octant_key = 5;
  }
  step_base += nblock;
  if ( step >= ( step_base + (nproc_y-1-folded_proc_y)
                           + (nproc_x-1-folded_proc_x) ) && ! is_folded_x )
  {
    wave = step - ( step_base + (nproc_y-1) );
    octant_key = 6;
  }
  step_base += nblock + (nproc_y-1);
  if ( step >= ( step_base +            folded_proc_y
                           + (nproc_x-1-folded_proc_x) ) && ! is_folded_x )
  {
    wave = step - ( step_base );
    octant_key = 7;
  }

  folded_octant = octant_selector[ octant_key ];

  octant = folded_octant + octant_in_block;

  /*---Next convert the wavefront number to a block number based on
       location in the domain.  Use the equation that defines the plane.
  ---*/

  dir_x  = Dir_x( folded_octant );
  dir_y  = Dir_y( folded_octant );
  dir_z  = Dir_z( folded_octant );

  /*---Get coordinates of the starting corner block of the wavefront---*/
  start_x = dir_x==DIR_UP ? 0 : ( nproc_x - 1 );
  start_y = dir_y==DIR_UP ? 0 : ( nproc_y - 1 );
  start_z = dir_z==DIR_UP ? 0 : ( nblock  - 1 );

  /*---Get coordinate of block on this processor to be processed---*/
  folded_block = ( wave - ( start_x + folded_proc_x * dir_x )
                        - ( start_y + folded_proc_y * dir_y )
                        - ( start_z ) ) / dir_z;

  block = ( is_folded_z && ( octant_in_block & (1<<2) ) )
                          ? ( nblock - 1 - folded_block )
                          : folded_block;

  /*---Now determine whether the block calculation is active based on whether
       the block in question falls within the physical domain.
  ---*/

  stepinfo.is_active = block  >= 0 && block  < nblock &&
                       step   >= 0 && step   < nstep &&
                       proc_x >= 0 && proc_x < nproc_x &&
                       proc_y >= 0 && proc_y < nproc_y;

  /*---Set remaining values---*/

  stepinfo.block_z = stepinfo.is_active ? block : 0;
  stepinfo.octant  = octant;

  return stepinfo;
}

double get_time()
{
  struct timeval tv;
  int i = gettimeofday( &tv, NULL );
  double result = ( (double) tv.tv_sec * 1.e6 + (double) tv.tv_usec ); 
  return result;
}

double Quantities_flops_per_solve( const Dimensions dims )
{
  return 3. + 3. * NDIM;
}

/*---Size of state vector in angles space---*/

size_t Dimensions_size_state_angles( const Dimensions dims, int nu )
{
  return ( (size_t)dims.ncell_x )
       * ( (size_t)dims.ncell_y )
       * ( (size_t)dims.ncell_z )
       * ( (size_t)dims.ne )
       * ( (size_t)dims.na )
       * ( (size_t)nu )
       * ( (size_t)NOCTANT );
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/4: utils.h
// RELATIVE PATH: minisweep-cuda/utils.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _UTILS
#define _UTILS

#define P double

/*---Number of physical dimensions---*/
enum{ NDIM = 3 };
enum{ DIM_X = 0 };
enum{ DIM_Y = 1 };
enum{ DIM_Z = 2 };

/*---Number of octant directions---*/
enum{ NOCTANT = 8 };

/*---Enums, functions to manipulate sweep directions---*/
enum{ DIR_UP = +1 }; /*---up or down---*/
enum{ DIR_DN = -1 };

enum{ DIR_HI = +1 }; /*---high side or low side---*/
enum{ DIR_LO = -1 };


typedef struct
{
  int    argc;
  char** argv_unconsumed; /*---Working copy of argument list---*/
  char*  argstring;
} Arguments;

typedef struct
{
  int nblock_z_;
  int nproc_x_;
  int nproc_y_;
  int nblock_octant_;
  int noctant_per_block_;
} StepScheduler;

/*---Number of unknowns per gridcell, moment, energy group---*/
#ifdef NU_VALUE
enum{ NU = NU_VALUE };
#else
enum{ NU = 4 }; /*---DEFAULT---*/
#endif

/*---Number of moments---*/
#ifdef NM_VALUE
enum{ NM = NM_VALUE };
#else
enum{ NM = 4 }; /*---DEFAULT---*/
#endif

/*===========================================================================*/
/*---Struct to hold problem dimensions---*/

typedef struct
{
  /*---Grid spatial dimensions---*/
  int ncell_x;
  int ncell_y;
  int ncell_z;

  /*---Number of energy groups---*/
  int ne;

  /*----Number of moments---*/
  int nm;

  /*---Number of angles---*/
  int na;
} Dimensions;


typedef struct
{
  //P* __restrict__  facexy;
  //P* __restrict__  facexz;
  //P* __restrict__  faceyz;
  P* __restrict__  vslocal_host_;

  int              nblock_z;
  int              nblock_octant;
  int              noctant_per_block;

  Dimensions       dims;
  Dimensions       dims_b;

  StepScheduler    stepscheduler;

  //Faces            faces;
} Sweeper;

/*===========================================================================*/
/*---Struct with info describing a sweep step---*/

typedef struct
{
  int     block_z;
  int     octant;
  int     is_active;
} StepInfo;

/*===========================================================================*/
/*---8 copies of the same---*/

typedef struct
{
  StepInfo stepinfo[NOCTANT];
} StepInfoAll;


#define A_FROM_M_ADDR(dims_na, im, ia, octant) \
  (ia) + (dims_na) * ((im) + NM * octant)

#define M_FROM_A_ADDR(dims_na, im, ia, octant) \
  (im) + NM * ((ia) + (dims_na)  * octant)

#define FACEXY_ADDR(x, y) \
  ia + dims_b_na * (iu + NU * ( ie + dims_b_ne * (ix + x * (iy + y * octant))))

#define FACEXZ_ADDR(x, z) \
  ia + dims_b_na * (iu + NU * ( ie + dims_b_ne * (ix + x * (iz + z * octant))))

#define FACEYZ_ADDR(y, z) \
  ia + dims_b_na * (iu + NU * ( ie + dims_b_ne * (iy + y * (iz + z * octant))))

#endif 


