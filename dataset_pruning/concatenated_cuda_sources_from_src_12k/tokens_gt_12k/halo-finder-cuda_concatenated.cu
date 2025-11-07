================================================================================
PROGRAM: halo-finder-cuda
SOURCE FILES: 41
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/41: BGQCM.c
// RELATIVE PATH: halo-finder-cuda/BGQCM.c
////////////////////////////////////////////////////////////////////////////////

/*
BG/Q tuned version of HACC: 69.2% of peak performance on 96 racks of Sequoia
Argonne Leadership Computing Facility, Argonne, IL 60439
Vitali Morozov (morozov@anl.gov)
*/

//#undef __bgq__

#ifdef __bgq__

//#include </soft/compilers/ibmcmp-feb2012/vacpp/bg/12.1/include/builtins.h>
#include IBMCMP_BUILTINS

int isAligned(void *in);

void cm( int count, float *xx, float *yy, float *zz, float *mass, float *xmin, float *xmax, float *xc)
{
  // xmin/xmax are currently set to the whole bounding box, but this is too conservative, so we'll
  // set them based on the actual particle content.

  double x, y, z, m, w;
  double xa, ya, za, ma;
  int i, j, k;

  float x1, x2, y1, y2, z1, z2;

  vector4double xv, yv, zv, wv, dv0, dv1, dv2, dv3, dv4, dv5;
  vector4double xi0, xi1, yi0, yi1, zi0, zi1;
  vector4double xs, ys, zs, ms;

  int ALXX, ALYY, ALZZ, ALMM;

  ALXX = isAligned( (void *)xx );
  //ALYY = isAligned( (void *)yy );
  //ALZZ = isAligned( (void *)zz );
  //ALMM = isAligned( (void *)mass );


  i = 0; j = 0; k = 0;

  if ( ( ALXX == 4 ) && ( isAligned( (void *)&xx[1]) == 8  ) ) i = 3;
  if ( ( ALXX == 4 ) && ( isAligned( (void *)&xx[1]) >= 16 ) ) i = 1;
  if ( ( ALXX == 8 ) ) i = 2;

  ma = 0.; xa = 0.; ya = 0.; za = 0.;
  
  x1 = xx[0]; x2 = xx[0]; 
  y1 = yy[0]; y2 = yy[0];
  z1 = zz[0]; z2 = zz[0];

  for ( k = 0; k < i; k++ )
  {
    if ( x1 > xx[k] ) x1 = xx[k]; 
    if ( x2 < xx[k] ) x2 = xx[k]; 
    if ( y1 > yy[k] ) y1 = yy[k]; 
    if ( y2 < yy[k] ) y2 = yy[k]; 
    if ( z1 > zz[k] ) z1 = zz[k]; 
    if ( z2 < zz[k] ) z2 = zz[k]; 
    
    w = mass[k];
    xa = xa + w * xx[k];
    ya = ya + w * yy[k];
    za = za + w * zz[k];
    ma = ma + w;
  } 
  
  xi0 = vec_splats( (double)x1 );
  xi1 = vec_splats( (double)x2 );
  yi0 = vec_splats( (double)y1 );
  yi1 = vec_splats( (double)y2 );
  zi0 = vec_splats( (double)z1 );
  zi1 = vec_splats( (double)z2 );
  
  xs = vec_splats( 0. );
  ys = vec_splats( 0. );
  zs = vec_splats( 0. );
  ms = vec_splats( 0. );

  for ( i = k, j = k * 4; i < count-3; i = i + 4, j = j + 16 )
  {
    xv = vec_lda( j, xx );
    yv = vec_lda( j, yy );
    zv = vec_lda( j, zz );
    wv = vec_lda( j, mass );
    
    dv0 = vec_cmpgt( xi0, xv );
    dv1 = vec_cmplt( xi1, xv );
    dv2 = vec_cmpgt( yi0, yv );
    dv3 = vec_cmplt( yi1, yv );
    dv4 = vec_cmpgt( zi0, zv );
    dv5 = vec_cmplt( zi1, zv );
    
    xi0 = vec_sel( xi0, xv, dv0 );
    xi1 = vec_sel( xi1, xv, dv1 );
    yi0 = vec_sel( yi0, yv, dv2 );
    yi1 = vec_sel( yi1, yv, dv3 );
    zi0 = vec_sel( zi0, zv, dv4 );
    zi1 = vec_sel( zi1, zv, dv5 );
    
    xs = vec_madd( wv, xv, xs );
    ys = vec_madd( wv, yv, ys );
    zs = vec_madd( wv, zv, zs );
    ms = vec_add( ms, wv );
  }
  
  if ( i > 0 ) 
  {
      if ( x1 > xi0[0] ) x1 = xi0[0];
      if ( x1 > xi0[1] ) x1 = xi0[1];
      if ( x1 > xi0[2] ) x1 = xi0[2];
      if ( x1 > xi0[3] ) x1 = xi0[3];
    
      if ( x2 < xi1[0] ) x2 = xi1[0];
      if ( x2 < xi1[1] ) x2 = xi1[1];
      if ( x2 < xi1[2] ) x2 = xi1[2];
      if ( x2 < xi1[3] ) x2 = xi1[3];
    
      if ( y1 > yi0[0] ) y1 = yi0[0];
      if ( y1 > yi0[1] ) y1 = yi0[1];
      if ( y1 > yi0[2] ) y1 = yi0[2];
      if ( y1 > yi0[3] ) y1 = yi0[3];
    
      if ( y2 < yi1[0] ) y2 = yi1[0];
      if ( y2 < yi1[1] ) y2 = yi1[1];
      if ( y2 < yi1[2] ) y2 = yi1[2];
      if ( y2 < yi1[3] ) y2 = yi1[3];
    
      if ( z1 > zi0[0] ) z1 = zi0[0];
      if ( z1 > zi0[1] ) z1 = zi0[1];
      if ( z1 > zi0[2] ) z1 = zi0[2];
      if ( z1 > zi0[3] ) z1 = zi0[3];
    
      if ( z2 < zi1[0] ) z2 = zi1[0];
      if ( z2 < zi1[1] ) z2 = zi1[1];
      if ( z2 < zi1[2] ) z2 = zi1[2];
      if ( z2 < zi1[3] ) z2 = zi1[3];

      xa = xa + ( xs[0] + xs[1] + xs[2] + xs[3] );
      ya = ya + ( ys[0] + ys[1] + ys[2] + ys[3] );
      za = za + ( zs[0] + zs[1] + zs[2] + zs[3] );
      ma = ma + ( ms[0] + ms[1] + ms[2] + ms[3] );
  }    
  
  for ( k = i; k < count; k++ )
  {
    if ( x1 > xx[k] ) x1 = xx[k]; 
    if ( x2 < xx[k] ) x2 = xx[k]; 
    if ( y1 > yy[k] ) y1 = yy[k]; 
    if ( y2 < yy[k] ) y2 = yy[k]; 
    if ( z1 > zz[k] ) z1 = zz[k]; 
    if ( z2 < zz[k] ) z2 = zz[k]; 
    
    w = mass[k];
    xa = xa + w * xx[k];
    ya = ya + w * yy[k];
    za = za + w * zz[k];
    ma = ma + w;
  } 
  
  xmin[0] = x1; xmax[0] = x2;
  xmin[1] = y1; xmax[1] = y2;
  xmin[2] = z1; xmax[2] = z2;
  
  xc[0] = (float) ( xa / ma);
  xc[1] = (float) ( ya / ma);
  xc[2] = (float) ( za / ma);

  return;
}

#else

#include <math.h>

/*
static inline void cm(ID_T count, const POSVEL_T* __restrict xx, const POSVEL_T* __restrict yy,
                      const POSVEL_T* __restrict zz, const POSVEL_T* __restrict mass,
                      POSVEL_T* __restrict xmin, POSVEL_T* __restrict xmax, POSVEL_T* __restrict xc) 
*/

void cm( int count, float *xx, float *yy, float *zz, float *mass, float *xmin, float *xmax, float *xc)
{
  // xmin/xmax are currently set to the whole bounding box, but this is too conservative, so we'll
  // set them based on the actual particle content.

  double x = 0, y = 0, z = 0, m = 0;

  for (int i = 0; i < count; ++i) {
    if (i == 0) {
      xmin[0] = xmax[0] = xx[0];
      xmin[1] = xmax[1] = yy[0];
      xmin[2] = xmax[2] = zz[0];
    } else {
      xmin[0] = fminf(xmin[0], xx[i]);
      xmax[0] = fmaxf(xmax[0], xx[i]);
      xmin[1] = fminf(xmin[1], yy[i]);
      xmax[1] = fmaxf(xmax[1], yy[i]);
      xmin[2] = fminf(xmin[2], zz[i]);
      xmax[2] = fmaxf(xmax[2], zz[i]);
    }

    float w = mass[i];
    x += w*xx[i];
    y += w*yy[i];
    z += w*zz[i];
    m += w;
  }

  xc[0] = (float) (x/m);
  xc[1] = (float) (y/m);
  xc[2] = (float) (z/m);
}

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 2/41: BGQStep16.c
// RELATIVE PATH: halo-finder-cuda/BGQStep16.c
////////////////////////////////////////////////////////////////////////////////

/*
BG/Q tuned version of short force evaluation kernel: 81% of peak performance
Argonne Leadership Computing Facility, Argonne, IL 60439
Vitali Morozov (morozov@anl.gov)
*/


#include <assert.h>
#include <math.h>
#include <stdlib.h>
//#include <spi/include/l1p/sprefetch.h>
//#include </opt/ibmcmp/vacpp/bg/12.1/include/builtins.h>
//#include </soft/compilers/ibmcmp-may2012/vacpp/bg/12.1/include/builtins.h>

//#undef __bgq__

#ifdef __bgq__

#include IBMCMP_BUILTINS

int isAligned( void *in );

void Step16_int( int count1, float xxi, float yyi, float zzi, float fsrrmax2, float mp_rsm2, float *xx1, float *yy1, float *zz1, float *mass1, float *ax, float *ay, float *az )
{
    int i = 0, j, k;
    const int offset = 32; 
    
    vector4double b0, b1, b2, b3, b4, b5, b6;
    vector4double c0, c1, c2, c3, c4, c5, c6;
    vector4double a0 = (vector4double){ 0.5, 0.5, 0.5, 0.5 };
    vector4double a1 = (vector4double){ (double)xxi, (double)xxi, (double)xxi, (double)xxi };
    vector4double a2 = (vector4double){ (double)yyi, (double)yyi, (double)yyi, (double)yyi };
    vector4double a3 = (vector4double){ (double)zzi, (double)zzi, (double)zzi, (double)zzi };
    vector4double a4 = (vector4double){ (double)fsrrmax2, (double)fsrrmax2, (double)fsrrmax2, (double)fsrrmax2 };
    vector4double a5 = (vector4double){ (double)mp_rsm2, (double)mp_rsm2, (double)mp_rsm2, (double)mp_rsm2 };
    vector4double a6 = (vector4double){ 0., 0., 0., 0. };
    vector4double a7 = (vector4double){ 0., 0., 0., 0. };
    vector4double a8 = (vector4double){ 0., 0., 0., 0. };
    vector4double a9 = (vector4double){ 0., 0., 0., 0. };
    vector4double a10 = (vector4double){ 0.269327, 0.269327, 0.269327, 0.269327 };
    vector4double a11 = (vector4double){ -0.0750978, -0.0750978, -0.0750978, -0.0750978 };
    vector4double a12 = (vector4double){ 0.0114808, 0.0114808, 0.0114808, 0.0114808 };
    vector4double a13 = (vector4double){ -0.00109313, -0.00109313, -0.00109313, -0.00109313 };
    vector4double a14 = (vector4double){ 0.0000605491, 0.0000605491, 0.0000605491, 0.0000605491 };
    vector4double a15 = (vector4double){ -0.00000147177, -0.00000147177, -0.00000147177, -0.00000147177 };

    /*
    int32_t depth = 3;
    L1P_SetStreamPolicy( L1P_stream_confirmed );
    L1P_SetStreamDepth(depth);
    */

    for ( i = 0, j = 0; i < count1-7; i = i + 8, j = j + 32 ) 
    { 
    
        __dcbt( (void *)&xx1  [i+offset] );
        __dcbt( (void *)&yy1  [i+offset] );
        __dcbt( (void *)&zz1  [i+offset] );
        __dcbt( (void *)&mass1[i+offset] );
    

        b0 = vec_ld( j   , xx1 );
        c0 = vec_ld( j+16, xx1 );
        
        b1 = vec_ld( j   , yy1 );
        c1 = vec_ld( j+16, yy1 );

        b2 = vec_ld( j   , zz1 );
        c2 = vec_ld( j+16, zz1 );

        b3 = vec_sub( b0, a1 );
        c3 = vec_sub( c0, a1 );

        b4 = vec_sub( b1, a2 );
        c4 = vec_sub( c1, a2 );

        b5 = vec_sub( b2, a3 );
        c5 = vec_sub( c2, a3 );

        b0 = vec_madd( b3, b3, a6 );
        c0 = vec_madd( c3, c3, a6 );

        b0 = vec_madd( b4, b4, b0 );
        c0 = vec_madd( c4, c4, c0 );

        b6 = vec_madd( b5, b5, b0 );
        c6 = vec_madd( c5, c5, c0 );
        
        b0 = vec_madd( b5, b5, b0 );
        c0 = vec_madd( c5, c5, c0 );
        
        b0 = vec_add( b0, a5 );
        c0 = vec_add( c0, a5 );
        
        b1 = vec_madd( b0, b0, a6 );
        c1 = vec_madd( c0, c0, a6 );
        
        b0 = vec_madd( b1, b0, a6 );
        c0 = vec_madd( c1, c0, a6 );
        
        b1 = vec_rsqrte( b0 );
        c1 = vec_rsqrte( c0 );
        
        b2 = vec_madd( b1, b1, a6 );
        c2 = vec_madd( c1, c1, a6 );
        
        b0 = vec_madd( b0, b2, a6 );
        c0 = vec_madd( c0, c2, a6 );
        
        b0 = vec_nmsub( a0, b0, a0 );
        c0 = vec_nmsub( a0, c0, a0 );
        
        b0 = vec_madd( b1, b0, b1 );
        c0 = vec_madd( c1, c0, c1 );
        
        b1 = vec_madd( b6, a15, a14 );
        c1 = vec_madd( c6, a15, a14 );
        
        b1 = vec_madd( b6, b1, a13 );
        c1 = vec_madd( c6, c1, a13 );
        
        b1 = vec_madd( b6, b1, a12 );
        c1 = vec_madd( c6, c1, a12 );
        
        b1 = vec_madd( b6, b1, a11 );
        c1 = vec_madd( c6, c1, a11 );
        
        b1 = vec_madd( b6, b1, a10 );
        c1 = vec_madd( c6, c1, a10 );
        
        b0 = vec_sub( b0, b1 );
        c0 = vec_sub( c0, c1 );
        
        b1 = vec_ld( j   , mass1 );
        c1 = vec_ld( j+16, mass1 );
        
        b2 = vec_sub( b6, a4 );
        c2 = vec_sub( c6, a4 );
        
        b1 = vec_sel( b1, a6, b2 );
        c1 = vec_sel( c1, a6, c2 );
        
        b1 = vec_madd( b1, b0, a6 );
        c1 = vec_madd( c1, c0, a6 );
        
        b2 = vec_sub( a6, b6 );
        c2 = vec_sub( a6, c6 );
        
        b0 = vec_sel( b1, a6, b2 );
        c0 = vec_sel( c1, a6, c2 );
        
        a7 = vec_madd( b0, b3, a7 );
        a7 = vec_madd( c0, c3, a7 );
        
        a8 = vec_madd( b0, b4, a8 );
        a8 = vec_madd( c0, c4, a8 );
        
        a9 = vec_madd( b0, b5, a9 );
        a9 = vec_madd( c0, c5, a9 );
    }

    *ax = ( a7[0] + a7[1] + a7[2] + a7[3] );
    *ay = ( a8[0] + a8[1] + a8[2] + a8[3] );
    *az = ( a9[0] + a9[1] + a9[2] + a9[3] );

    
    const float ma0 = 0.269327, ma1 = -0.0750978, ma2 = 0.0114808, ma3 = -0.00109313, ma4 = 0.0000605491, ma5 = -0.00000147177;
    float dxc, dyc, dzc, m, r2, f;

    for ( k = i; k < count1; k++ ) 
    {
        dxc = xx1[k] - xxi;
        dyc = yy1[k] - yyi;
        dzc = zz1[k] - zzi;
  
        r2 = dxc * dxc + dyc * dyc + dzc * dzc;
       
        m = ( r2 < fsrrmax2 ) ? mass1[k] : 0.0f;

        f =  pow( r2 + mp_rsm2, -1.5 ) - ( ma0 + r2*(ma1 + r2*(ma2 + r2*(ma3 + r2*(ma4 + r2*ma5)))));
        
        f = ( r2 > 0.0f ) ? m * f : 0.0f;

        *ax = *ax + f * dxc;
        *ay = *ay + f * dyc;
        *az = *az + f * dzc;
    }

}

int isAligned(void *in){
  const int mask_04 = 0xFFFFFFFC;
  const int mask_08 = 0xFFFFFFF8;
  const int mask_16 = 0xFFFFFFF0;
  const int mask_32 = 0xFFFFFFE0;


  if((int)in == ((int)in & mask_32))
    return 32;
  if((int)in == ((int)in & mask_16))
    return 16;
  if((int)in == ((int)in & mask_08))
    return 8;
  if((int)in == ((int)in & mask_04))
    return 4;

  return -1;
}

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 3/41: BHForceTree.h
// RELATIVE PATH: halo-finder-cuda/BHForceTree.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME BHForceTree - Create a Barnes Hut tree from the given particles
//
// .SECTION Description
// BHTree takes particle locations and distributes them recursively in
// a Barnes Hut tree.  The tree is an octree, dividing on the physical
// location such that one particle or one node appears within a child
// so that it is essentially AMR for particles.
//
// After the tree is created it is walked using depth first recursion and
// the nodes are threaded together so that the tree becomes iterative.
// By stringing nodes together rather than maintaining indices into children
// summary information for each node can replace the 8 integer slots that
// were taken up by the children.  Now each node can maintain the mass
// below, the length of the physical box it represents and the center of
// mass of particles within the node.
//
// Each particle and each node maintains an index for the next node and
// also the parent, so that it is possible to represent the recursive tree
// by paying attention to parents.
//

#ifndef BHForceTree_h
#define BHForceTree_h

#include "BasicDefinition.h"
#include "bigchunk.h"

#include <string>
#include <vector>
#include <algorithm>

#include "ForceLaw.h"

using namespace std;

/////////////////////////////////////////////////////////////////////////
//
// Force Particles
//
/////////////////////////////////////////////////////////////////////////

class FParticle {
public:
  FParticle();

  ID_T      sibling;		// Next on same level, ending in -1
  ID_T      nextNode;		// Next node in iteration, particle or node
  ID_T      parent;		// Parent FNode
  POSVEL_T  force;
};

/////////////////////////////////////////////////////////////////////////
//
// Force Nodes
//
// Barnes Hut octree structure for N-body is represented by vector
// of FNodes which divide space into octants which are filled with one
// particle or one branching node.  As the tree is built the child[8]
// array is used.  Afterwards the tree is walked linking the nodes and
// replacing the child structure with data about the tree.  When building
// the tree child information is an integer which is the index of the
// halo particle which was put into a vector of FParticle, or the index
// of the FNode offset by the number of particles
//
/////////////////////////////////////////////////////////////////////////

class FNode {
public:
  FNode(POSVEL_T* minLoc, POSVEL_T* maxLoc);
  FNode(FNode* parent, int child);

  POSVEL_T geoSide[DIMENSION];		// Length of octant on each side
  POSVEL_T geoCenter[DIMENSION];	// Physical center of octant

  union {
    ID_T  child[NUM_CHILDREN];		// Index of particle or node
    struct NodeInfo {
      POSVEL_T partCenter[DIMENSION];
      POSVEL_T partMass;
      POSVEL_T partRadius;
      ID_T     sibling;
      ID_T     nextNode;
      ID_T     parent;
    } n;
  } u;
};

/////////////////////////////////////////////////////////////////////////
//
// Barnes Hut octree of FParticles and FNodes threaded
//
/////////////////////////////////////////////////////////////////////////

class BHForceTree {
public:
  BHForceTree(
	      POSVEL_T* minLoc,       // Bounding box of halo
	      POSVEL_T* maxLoc,       // Bounding box of halo
	      ID_T count,             // Number of particles in halo
	      POSVEL_T* xLoc,         // Locations of every particle
	      POSVEL_T* yLoc,
	      POSVEL_T* zLoc,
	      POSVEL_T* xVel,         // Velocities of every particle
	      POSVEL_T* yVel,
	      POSVEL_T* zVel,
	      POSVEL_T* mass,	      // Mass of each particle
	      POSVEL_T avgMass);      // Average mass for estimation

  BHForceTree(
	      POSVEL_T* minLoc,       // Bounding box of halo
	      POSVEL_T* maxLoc,       // Bounding box of halo
	      ID_T count,             // Number of particles in halo
	      POSVEL_T* xLoc,         // Locations of every particle
	      POSVEL_T* yLoc,
	      POSVEL_T* zLoc,
	      POSVEL_T* xVel,         // Velocities of every particle
	      POSVEL_T* yVel,
	      POSVEL_T* zVel,
	      POSVEL_T* mass,	      // Mass of each particle
	      POSVEL_T avgMass,       // Average mass for estimation
	      ForceLaw *fl,
	      float fcoeff);

  ~BHForceTree();

  ////////////////////////////////////////////////////////////////////////////
  //
  // Create the BH tree recursively by placing particles in empty octants
  //
  void createBHForceTree();

  ////////////////////////////////////////////////////////////////////////////
  //
  // Walk tree to thead so that it can be accessed iteratively or recursively
  //
  void threadBHForceTree(
	ID_T curIndx,           // Current node/particle
	ID_T sibling,           // Sibling of current
	ID_T parent,            // Parent of current
	ID_T* lastIndx,	        // Last node/particle
	POSVEL_T* radius);      // Needed to pass up particle radius of child

  POSVEL_T distanceToCenterOfMass(
	POSVEL_T xLoc,		// Distance from point to node particle center
	POSVEL_T yLoc,
	POSVEL_T zLoc,
	FNode* node);

  POSVEL_T distanceToNearCorner(
	POSVEL_T xLoc,		// Distance from point to node nearest corner
	POSVEL_T yLoc,
	POSVEL_T zLoc,
	FNode* node);

  POSVEL_T distanceToFarCorner(
	POSVEL_T xLoc,		// Distance from point to node furthest corner
	POSVEL_T yLoc,
	POSVEL_T zLoc,
	FNode* node);

  POSVEL_T distanceToNearestPoint(
	POSVEL_T xLoc,		// Distance from point to node closest point
	POSVEL_T yLoc,
	POSVEL_T zLoc,
	FNode* node);

  ////////////////////////////////////////////////////////////////////////////
  //
  // Calculate force using N^2 method
  //
  void treeForceN2(
	POSVEL_T critRadius);       // Criteria for ignoring a node

  ////////////////////////////////////////////////////////////////////////////
  //
  // Short range force calculation on all particles of the tree
  // Recurse through levels saving information for reuse
  // Based on Barnes treecode
  //
  void treeForceBarnesAdjust(
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  // Walk tree using opening angle and critical radius
  void walkTreeBarnesAdjust(
	vector<ID_T>* active,	    // List of nodes which must be acted on
	vector<ID_T>* partInteract,  // Particles which act on object
	vector<ID_T>* nodeInteract,  // Nodes which act on object
	ID_T curId,                 // Id of current particle or node
	POSVEL_T bhAngle,           // Opening angle squared
	POSVEL_T critRadius);       // Critical radius squared

  // Barnes tree walk will accept nodes that should be opened because of
  // comparison between two nodes higher in the recursion.  Adust this
  // when calculating for a particular particle.
  void adjustInteraction(
	ID_T p0,
	vector<ID_T>* partInteract,
	vector<ID_T>* nodeInteract,
	vector<ID_T>* adjPartInteract,
	vector<ID_T>* adjNodeInteract,
	POSVEL_T bhAngle,
	POSVEL_T critRadius);

  // Recursive part of interaction adjustment
  void adjustNodeInteract(
	ID_T p0,
	FNode* curNode,
	vector<ID_T>* adjPartInteract,
	vector<ID_T>* adjNodeInteract,
	POSVEL_T bhAngle,
	POSVEL_T critRadius);

  ////////////////////////////////////////////////////////////////////////////
  //
  // Short range force calculation on all particles of the tree
  // Recurse through levels saving information for reuse
  // Based on Barnes treecode with quick scan where nodes are accepted
  // if they touch the target node.
  //
  void treeForceBarnesQuick(
	POSVEL_T openAngle,         // Criteria fo opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  // Walk tree opening only nodes that physically touch target node
  void walkTreeBarnesQuick(
	vector<ID_T>* active,	    // List of nodes which must be acted on
	vector<ID_T>* partInteract,  // Particles which act on object
	vector<ID_T>* nodeInteract,  // Nodes which act on object
	ID_T curId,                 // Id of current particle or node
	POSVEL_T bhAngle,           // Opening angle squared
	POSVEL_T critRadius);       // Critical radius squared

  ////////////////////////////////////////////////////////////////////////////
  //
  // Calculate force on individual particles using tree walks
  // Short range force on one particle starting from root walking down
  //
  void treeForceGadgetTopDown(
	ID_T p,                     // Index of particle for calculation
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  void treeForceGadgetTopDownFast(
	ID_T p,                     // Index of particle for calculation
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  void treeForceGadgetTopDownFast2(
	ID_T p,                     // Index of particle for calculation
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius,        // Criteria for ignoring a node
	vector<POSVEL_T>* xInteract,
	vector<POSVEL_T>* yInteract,
	vector<POSVEL_T>* zInteract,
	vector<POSVEL_T>* mInteract,
	double *timeWalk,
	double *timeEval);

  ////////////////////////////////////////////////////////////////////////////
  //
  // Calculate force on individual particles using tree walks
  // Short range force on one particle starting with particle walking up
  //
  void treeForceGadgetBottomUp(
	ID_T p,                     // Index of particle for calculation
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  void recurseOpenNode(
	FNode* curNode,
	POSVEL_T pos_x,
	POSVEL_T pos_y,
	POSVEL_T pos_z,
	POSVEL_T bhAngle,           // Open node to examine children
	POSVEL_T critRadius,        // Accept or ignore node not opened
	vector<ID_T>* partInteract,
	vector<ID_T>* nodeInteract);

  ////////////////////////////////////////////////////////////////////////////
  //
  // Calculate force on groups particles in a cell
  //
  void treeForceGroup(
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius,        // Criteria for ignoring a node
	int minGroup,               // Minimum particles in one group
	int maxGroup);              // Maximum particles in one group

  // Short range force on one particle starting with particle walking up
  void walkTreeGroup(
	ID_T curId,                 // Index of particle or node
	POSVEL_T minMass,           // Group of particles more than this mass
	POSVEL_T maxMass,           // Group of particles less than this mass
	POSVEL_T openAngle,         // Criteria for opening a node
	POSVEL_T critRadius);       // Criteria for ignoring a node

  // Create the interaction list for a particle starting from root
  void createParticleInteractList(
	ID_T p,
	POSVEL_T bhAngle,
	POSVEL_T critRadius,
	vector<ID_T>* partInteract,
	vector<ID_T>* nodeInteract);

  // Create the interaction list for a node starting from root
  void createNodeInteractList(
	ID_T node,
	POSVEL_T bhAngle,
	POSVEL_T critRadius,
	vector<ID_T>* partInteract,
	vector<ID_T>* nodeInteract);

  // Force calculation for a group of particles
  void forceCalculationGroup(
	ID_T node,
	POSVEL_T bhAngle,
	POSVEL_T critRadius,
	vector<ID_T>* partInteract,
	vector<ID_T>* nodeInteract);

  // Like forceCalculation but with extra exclusion test since particles
  // are grouped and not all particles and nodes will apply to each
  POSVEL_T forceCalculationParticle(
	ID_T p0,                    // Index of target particle
	POSVEL_T critRadius,
	vector<ID_T>* partInteract,  // Particles which act on object
	vector<ID_T>* nodeInteract); // Nodes which act on object

  // Collect the particles within the group
  void collectParticles(
	ID_T curId,
	vector<ID_T>* particles);

  ////////////////////////////////////////////////////////////////////////////
  //
  // Force calculations
  //
  POSVEL_T forceCalculation(
	ID_T p0,                    // Index of target particle
	vector<ID_T>* partInteract,  // Particles which act on object
	vector<ID_T>* nodeInteract); // Nodes which act on object

  POSVEL_T forceCalculationFast(
	ID_T p0,                    // Index of target particle
	vector<POSVEL_T>* xInteract,
	vector<POSVEL_T>* yInteract,
	vector<POSVEL_T>* zInteract,
	vector<POSVEL_T>* mInteract);

  // Choose the correct octant for placing a node in the tree
  int getChildIndex(
	FNode* node,
	ID_T pindx);

  // Print BH tree depth first
  void printBHForceTree();

  // Print force values
  void printForceValues();
	
private:
  int    myProc;                // My processor number
  int    numProc;               // Total number of processors

  POSVEL_T boxSize;             // Physical box size of the data set
  POSVEL_T openingAngle;	// Criteria for opening node to lower level

  ID_T   particleCount;         // Total particles
  ID_T   nodeCount;             // Total nodes
  ID_T   nodeOffset;		// Index of first node is after last particle
  POSVEL_T particleMass;	// Average particle mass

  POSVEL_T* xx;                 // X location for particles on this processor
  POSVEL_T* yy;                 // Y location for particles on this processor
  POSVEL_T* zz;                 // Z location for particles on this processor
  POSVEL_T* vx;                 // X velocity for particles on this processor
  POSVEL_T* vy;                 // Y velocity for particles on this processor
  POSVEL_T* vz;                 // Z velocity for particles on this processor
  POSVEL_T* mass;               // Mass for particles on this processor

  POSVEL_T minRange[DIMENSION]; // Physical range of data
  POSVEL_T maxRange[DIMENSION]; // Physical range of data

  vector<FParticle, bigchunk_allocator<FParticle> >  fParticle;	// Leaf particles in tree
  vector<FNode, bigchunk_allocator<FNode> >          fNode;	// Internal nodes of tree

  ForceLaw *m_fl;
  float m_fcoeff;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 4/41: BasicDefinition.h
// RELATIVE PATH: halo-finder-cuda/BasicDefinition.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

#ifndef BasicDefinition_h
#define BasicDefinition_h

#ifdef USE_VTK_COSMO
#include "vtkType.h"
#else
#include <stdint.h>
#endif

///////////////////////////////////////////////////////////////////////////
//

#ifdef USE_VTK_COSMO
#ifdef ID_64
   typedef      vtkTypeInt64 ID_T;           // Particle and halo ids
#else
   typedef      vtkTypeInt32 ID_T;           // Particle and halo ids
#endif
#else
#ifdef ID_64
   typedef      int64_t ID_T;           // Particle and halo ids
#else
   typedef      int32_t ID_T;           // Particle and halo ids
#endif
#endif

#ifdef POSVEL_64
   typedef      double  POSVEL_T;       // Position,velocity
   typedef      double  POTENTIAL_T;    // Potential
#else
   typedef      float   POSVEL_T;       // Position,velocity
   typedef      float   POTENTIAL_T;    // Potential
#endif

#ifdef GRID_64
   typedef      double  GRID_T;         // Grid types
#else
   typedef      float   GRID_T;         // Grid types
#endif

#ifdef USE_VTK_COSMO
typedef vtkTypeInt32    STATUS_T; // Dead (which neighbor) or alive particles
typedef vtkTypeUInt16   MASK_T;   // Other particle information
#else
typedef int32_t         STATUS_T; // Dead (which neighbor) or alive particles
typedef uint16_t        MASK_T;   // Other particle information
#endif

///////////////////////////////////////////////////////////////////////////

const float MAX_FLOAT   = 1.0e15;
const float MIN_FLOAT   = -1.0e15;

const int   RECORD      = 0;    // Input data is by particle record
const int   BLOCK       = 1;    // Input data is blocked by variable

const int   DIMENSION   = 3;
const int   BUF_SZ      = 512;  // Character buffer

// Constants for Spherical Over Dense calculation
const double CHAIN_SIZE         = 2.0;           // Size for bucket mesh
const double RHO_C              = 2.77536627e11; // Critical density
                                                 // in (M_sun/h) / (Mpc/h)^3
const double RHO_RATIO          = 200.0;         // density/critical density
const double SOD_MASS           = 1.0e14;        // for initial SOD radius
                                                 // in (M_sun/h)
const double MIN_RADIUS_FACTOR  = 0.5;           // Factor of initial SOD radius
const double MAX_RADIUS_FACTOR  = 2.0;           // Factor of initial SOD radius
const int    MIN_SOD_SIZE       = 1000;          // Min FOF halo for SOD
const float  MIN_SOD_MASS       = 5.0e12;        // Min FOF mass for SOD
const int    NUM_SOD_BINS       = 20;            // Log bins for SOD halo

// Constants for subhalo finding
const int    NUM_CHILDREN	= 8;             // Barnes Hut octree
const double GRAVITY_C          = 43.015e-10;
                                // Gravitional constant for potential energy
const double ALPHA_SUBHALO	= 1.0;
                                // Controls cut/grow of subhalo
                                // 1.0 / alphaFactor is the number of times 
                                // larger a candidate must be in order for the 
                                // smaller to be cut rather than allowed to grow
                                // Set to 1.0 means always cut as in SUBFIND
                                // Set to 0.2 main halo always wins cut/grow
                                // Set to 0.01 small structures grow
const double BETA_SUBHALO	= 0.0;
                                // Controls the Poisson noise significance test
                                // If average density of particles in a group
                                // is greater than (1 + beta) * density of
                                // saddlepoint particle, group is considered
                                // significant and stands on its own
                                // Set to 0.0 means always significant
                                // Set to 0.25 helps small scale connectivity 

const int    NUM_SPH_DENSITY	= 64;
				// Number of neigbor particles used in
                                // calculating SPH smoothing length and density
const int    NUM_SUBHALO_NEIGHBOR = 20;
                                // Number of closest neighbors looked at
                                // in placing particle in a subgroup
const int    MIN_SUBHALO_SIZE	= 20;
                                // Smallest allowed subhalo
const int    MIN_FOF_SUBHALO	= 2000;
                                // Smallest FOF halo which will have
                                // subhalo finding run on it

// Constants for speeding up unbind calculation on very large subhalos
const int    MAX_UNBIND_1	= 100;
                                // When unbinding reaches less than this
                                // number of particles in subgroup remove
                                // only one particle before running unbind again
const int    MAX_UNBIND_2	= 2000;
                                // When unbinding reaches less than this
                                // number of particles in subgroup remove
                                // remove (1 / FACTOR_UNBIND_1) total positive
                                // energy particles before running unbind again
const int    MAX_UNBIND_3	= 40000;
                                // When unbinding reaches less than this
                                // number of particles in subgroup remove
                                // remove (1 / FACTOR_UNBIND_2) total positive
                                // energy particles before running unbind again
                                // Also maximum subhalo candidate for unbinding
                                // Used for development because that stage
                                // takes so long and normally this is only
                                // the main subhalo and all particles unbound
                                // would go to fuzz
const int    FACTOR_UNBIND_1	= 4;
				// Between MAX_UNBIND_1 and MAX_UNBIND_2
                                // remove 25% of the positive total energy
                                // particles
const int    FACTOR_UNBIND_2	= 2;
				// Betweend MAX_UNBIND_2 and MAX_UNBIND_3
                                // remove 50% of the positive total energy
                                // particles
const int    MAX_UNBIND_DELETE	= 20;
                                // To speed up unbinding when large candidate
                                // reaches this number of particles with
                                // positive total energy just quit
                                                 

// Cosmology record data in .cosmo format
const int   COSMO_FLOAT = 7;    // x,y,z location and velocity plus mass
const int   COSMO_INT   = 1;    // Particle id
const int   RECORD_SIZE = sizeof(POSVEL_T) * COSMO_FLOAT + 
                          sizeof(ID_T) * COSMO_INT;

const bool  ENFORCE_MAX_READ = false;
const int   MAX_READ    = 8000000;
                                // Maximum number of particles to read at a time
                                // Multipled by COSMO_FLOAT floats
                                // makes the largest MPI allowed buffer

const float DEAD_FACTOR = 1.20f; // Number of dead allocated is % more than max

const int   ALIVE       = -1;   // Particle belongs to this processor
const int   MIXED       = ALIVE - 1;
                                // For a trick to quickly know what
                                // particles should be output

const int   UNMARKED    = -1;   // Mixed halo needs MASTER to arbitrate
const int   INVALID     = 0;    // Mixed halo is not recorded on processor
const int   VALID       = 1;    // Mixed halo is recorded on processor

const int   MASTER      = 0;    // Processor to do merge step

const int   MERGE_COUNT = 20;   // Number of tags to merge on in mixed

// Parameters for center finding
const int   MBP_THRESHOLD = 5000; // Threshold between n^2 and AStar methods
const int   MCP_THRESHOLD = 8000;// Threshold between n^2 and Chain methods
const int   MCP_CHAIN_FACTOR = 5; // Subdivide bb for building chaining mesh

//
// Neighbors are enumerated so that particles can be attached to the correct
// neighbor, but these pairs must be preserved for the ParticleExchange.
// Every processor should be able to send and receive on every iteration of
// the exchange, so if everyone sends RIGHT and receives LEFT it works
//
// Do not change this pairing order.
//
enum NEIGHBOR
{
  X0,                   // Left face
  X1,                   // Right face

  Y0,                   // Bottom face
  Y1,                   // Top face

  Z0,                   // Front face
  Z1,                   // Back face

  X0_Y0,                // Left   bottom edge
  X1_Y1,                // Right  top    edge

  X0_Y1,                // Left   top    edge
  X1_Y0,                // Right  bottom edge

  Y0_Z0,                // Bottom front  edge
  Y1_Z1,                // Top    back   edge

  Y0_Z1,                // Bottom back   edge
  Y1_Z0,                // Top    front  edge

  Z0_X0,                // Front  left   edge
  Z1_X1,                // Back   right  edge

  Z0_X1,                // Front  right  edge
  Z1_X0,                // Back   left   edge

  X0_Y0_Z0,             // Left  bottom front corner
  X1_Y1_Z1,             // Right top    back  corner

  X0_Y0_Z1,             // Left  bottom back  corner
  X1_Y1_Z0,             // Right top    front corner

  X0_Y1_Z0,             // Left  top    front corner
  X1_Y0_Z1,             // Right bottom back  corner

  X0_Y1_Z1,             // Left  top    back  corner
  X1_Y0_Z0              // Right bottom front corner
};

const int NUM_OF_NEIGHBORS      = 26;

// Header for Gadget input files
const int GADGET_GAS            = 0;
const int GADGET_HALO           = 1;
const int GADGET_DISK           = 2;
const int GADGET_BULGE          = 3;
const int GADGET_STARS          = 4;
const int GADGET_BOUND          = 5;
const int NUM_GADGET_TYPES      = 6;    // Types of gadget particles

const int GADGET_HEADER_SIZE    = 256;  // Size when the endian matches
const int GADGET_HEADER_SIZE_SWP= 65536;// Size when the endian doesn't match
const int GADGET_FILL           = 60;   // Current fill to HEADER SIZE
const int GADGET_SKIP           = 4;    // Bytes the indicate block size
const int GADGET_2_SKIP         = 16;   // Extra bytes in gadget-2

const int GADGET_1              = 1;
const int GADGET_2              = 2;

struct GadgetHeader {
  int      npart[NUM_GADGET_TYPES];
  double   mass[NUM_GADGET_TYPES];
  double   time;
  double   redshift;
  int      flag_sfr;
  int      flag_feedback;
  int      npartTotal[NUM_GADGET_TYPES];
  int      flag_cooling;
  int      num_files;
  double   BoxSize;
  double   Omega0;
  double   OmegaLambda;
  double   HubbleParam;
  int      flag_stellarage;
  int      flag_metals;
  int      HighWord[NUM_GADGET_TYPES];
  int      flag_entropy;
  char     fill[GADGET_FILL];
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 5/41: CosmoHalo.h
// RELATIVE PATH: halo-finder-cuda/CosmoHalo.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

#ifndef CosmoHalo_h
#define CosmoHalo_h

#ifdef USE_VTK_COSMO
#include "CosmoDefinition.h"
#else
#include "Definition.h"
#endif

#include <string>
#include <vector>
#include <set>
#include <algorithm>

using namespace std;

////////////////////////////////////////////////////////////////////////////
//
// CosmoHalo functions as a container for mixed halos received from the serial
// halo finder where the particle vector contains the index of the particle
// on a particular processor and the tag of that particle for the problem.
//
// It also functions as a merge container for MASTER processor where it
// contains the mixed halos crossing more than one boundary.
//
////////////////////////////////////////////////////////////////////////////

#ifdef USE_VTK_COSMO
class COSMO_EXPORT CosmoHalo {
#else
class CosmoHalo {
#endif
public:
  CosmoHalo(ID_T id, int alive, int dead)
                {
                  this->numberOfAlive = alive;
                  this->numberOfDead = dead;
                  this->haloID = id;
                  this->valid = VALID;
                  this->particles = new vector<ID_T>;
                  this->tags = new vector<ID_T>;
                  this->neighbors = new set<int>;
                  this->partners = new set<int>;
                }
  ~CosmoHalo()
                {
                  delete this->particles;
                  delete this->tags;
                  delete this->neighbors;
                  delete this->partners;
                }

  // Add a particle index for this halo on this processor
  // Add to the neighbor zones to know how many processors share this halo
  void addParticle(ID_T indx, ID_T tag, int neighbor)
                {
                  this->particles->push_back(indx);
                  this->tags->push_back(tag);
                  if (neighbor != ALIVE)
                    this->neighbors->insert(neighbor);
                }

  // Add a mixed particle
  void addParticle(ID_T tag)
                {
                  this->tags->push_back(tag);
                }

  // Add a matching mixed halo index indicating same halo
  void addPartner(int index)
                {
                  this->partners->insert(index);
                }

  // Sort the members to help identify the same halo on multiple processors
  void sortParticleTags()
                {
                  sort(this->tags->begin(), this->tags->end());
                }

  void         setAliveCount(int c)     { this->numberOfAlive = c; }
  void         setDeadCount(int c)      { this->numberOfDead = c; }
  void         setRankID(int rank)      { this->rankID = rank; }
  void         setValid(int v)          { this->valid = v; }

  ID_T         getHaloID()              { return this->haloID; }
  int          getRankID()              { return this->rankID; }
  int          getAliveCount()          { return this->numberOfAlive; }
  int          getDeadCount()           { return this->numberOfDead; }
  int          getValid()               { return this->valid; }

  vector<ID_T>* getParticles()          { return this->particles; }
  vector<ID_T>* getTags()               { return this->tags; }
  set<int>*    getNeighbors()           { return this->neighbors; }
  set<int>*    getPartners()            { return this->partners; }


private:
  ID_T haloID;                  // Halo id is smallest particle index/tag
  int rankID;                   // Processor which owns this halo

  vector<ID_T>* particles;      // Index of halo particle on this processor
  vector<ID_T>* tags;           // Tag of halo particle
  set<int>* neighbors;          // Zones with dead particles from this halo
  set<int>* partners;           // Index of matching mixed halo

  int numberOfAlive;            // Number of alive particles in halo
  int numberOfDead;             // Number of dead particles in halo

  int valid;                    // Mixed halo to be used or not
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/41: Definition.h
// RELATIVE PATH: halo-finder-cuda/Definition.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

#ifndef Definition_h
#define Definition_h

#ifndef USE_SERIAL_COSMO
#ifdef USE_VTK_COSMO
#include "vtkMPI.h"
#else
#include <rru_mpi.h>
#endif
#endif

#include "BasicDefinition.h"

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 7/41: ForceLaw.h
// RELATIVE PATH: halo-finder-cuda/ForceLaw.h
////////////////////////////////////////////////////////////////////////////////

#ifndef FORCELAW_H
#define FORCELAW_H

#include <stdlib.h>
#include <math.h>
#include <assert.h>

using namespace std;

class FGrid {
public:
    FGrid();
    ~FGrid(){
  };

  float fgor(float r);
  void fgor_r2_interp(int nInterp, float **r2, float **f);
  float rmax(){return m_rmax;};

 protected:
  float m_b, m_c, m_d, m_e, m_f, m_g, m_h, m_l, m_rmax;
};



class FGridEval
{
  public:
    FGridEval() {};
    virtual ~FGridEval() {};
    virtual float eval(float)  = 0;
    virtual float r2min() = 0;
    virtual float r2max() = 0;
};



class FGridEvalFit : public FGridEval
{
  public:
    FGridEvalFit(FGrid *fg);
    ~FGridEvalFit() {};
    float eval(float);
    float r2min(){return 0.0;};
    float r2max(){return m_fg->rmax()*m_fg->rmax();};

  protected:
    FGrid *m_fg;
};



class FGridEvalPoly : public FGridEval
{
public:
    FGridEvalPoly(FGrid *fg);
    ~FGridEvalPoly() {
  };
    float eval(float);
    float r2min(){return 0.0;};
    float r2max(){return m_fg->rmax()*m_fg->rmax();};

 protected:
  FGrid *m_fg;
  float m_r2min, m_r2max;
  //float m_a0, m_a1, m_a2, m_a3, m_a4, m_a5, m_a6;
  float m_a[7];
};



class FGridEvalInterp : public FGridEval
{
  public:
    FGridEvalInterp(FGrid *fg, int nInterp);
    ~FGridEvalInterp();
    float eval(float);
    float r2min(){return m_r2min;}
    float r2max(){return m_r2max;}

    int nInterp() {return m_nInterp;}
    float* r2() {return m_r2;}
    float* f() {return m_f;}

  protected:
    float *m_r2;
    float *m_f;
    float m_r2min;
    float m_r2max;
    float m_dr2;
    float m_oodr2;
    int m_nInterp;  
};



class ForceLaw
{
 public:
    ForceLaw(){};
  virtual   ~ForceLaw(){};
  virtual   float f_over_r(float r2) = 0;
};



class ForceLawNewton : public ForceLaw
{
  public:
    ~ForceLawNewton() {
    };
    float f_over_r(float r2){return 1.0/r2/sqrt(r2);}

};



class ForceLawSR : public ForceLaw
{
 public:
    ForceLawSR(FGridEval *fgore, float rsm);
    ~ForceLawSR() {
  };
    float f_over_r(float r2);

 protected:
  float m_rsm;
  float m_rsm2;
  float m_r2min;
  float m_r2max;
  FGridEval *m_fgore;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/41: ForceTree.h
// RELATIVE PATH: halo-finder-cuda/ForceTree.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME ForceTree - calculate particle force in tree
//

#ifndef ForceTree_h
#define ForceTree_h

#include "Definition.h"
#include "BHForceTree.h"
#include <string>
#include <vector>
#include <set>
#include <algorithm>

using namespace std;

/////////////////////////////////////////////////////////////////////////
//
// ForceTree takes the particle information, builds
// a Barnes Hut octree from the particles, calculates force
//
/////////////////////////////////////////////////////////////////////////

class ForceTree {
public:
  ForceTree();
  ~ForceTree();

  // Set parameters
  void setParameters(
	POSVEL_T* minLoc,
	POSVEL_T* maxLoc,
	POSVEL_T openAngle,
	POSVEL_T critRadius,
	int minGroup,
	int maxGroup,
	POSVEL_T pmass);

  // Set alive particle vectors which were created elsewhere
  void setParticles(
        vector<POSVEL_T>* xx,
        vector<POSVEL_T>* yy,
        vector<POSVEL_T>* zz,
        vector<POSVEL_T>* vx,
        vector<POSVEL_T>* vy,
        vector<POSVEL_T>* vz,
        vector<POSVEL_T>* mass,
        vector<POTENTIAL_T>* potential);

  // Build the BH force tree structure
  void buildForceTree();

  // Calculate the particle force
  void forceCalculationBarnesAdjust();
  void forceCalculationBarnesQuick();
  void forceCalculationGadgetTopDown();
  void forceCalculationGadgetBottomUp();
  void forceCalculationGroup();
  void forceCalculationN2();

  // Print values
  void printForceValues()	{ this->bhTree->printForceValues(); }

private:
  int    myProc;                // My processor number
  int    numProc;               // Total number of processors

  ID_T   particleCount;         // Total particles on this processor
  POSVEL_T particleMass;	// Average particle mass
  POSVEL_T openingAngle;	// Open node in BH tree to higher resolution
  POSVEL_T criticalRadius;	// Ignore node in BH tree
  int minimumGroup;             // Number of particles for one interaction list
  int maximumGroup;             // Number of particles for one interaction list

  POSVEL_T minLoc[DIMENSION];	// Lower bound on box
  POSVEL_T maxLoc[DIMENSION];	// Upper bound on box

  POSVEL_T* xx;                 // X location for particles on this processor
  POSVEL_T* yy;                 // Y location for particles on this processor
  POSVEL_T* zz;                 // Z location for particles on this processor
  POSVEL_T* vx;                 // X velocity for particles on this processor
  POSVEL_T* vy;                 // Y velocity for particles on this processor
  POSVEL_T* vz;                 // Z velocity for particles on this processor
  POSVEL_T* mass;		// Mass of particles on this processor
  POSVEL_T* pot;		// Potential of particles on this processor
  ID_T* tag;                    // Id tag for particles on this processor

  // Barnes Hut Tree
  BHForceTree* bhTree;		// Particles organized by location
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 9/41: InitialExchange.h
// RELATIVE PATH: halo-finder-cuda/InitialExchange.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME InitialExchange - Get pointer to alive plus dead particles for this
//                         processor.  Store the alive in supplied vectors
//                         and send the dead to the correct neighbor processor
//                         where they become alive.
//
// .SECTION Description
// InitialExchange takes input from the particle initializer which originally
// contained alive particles on this processor, but after the particles move
// a little they might have moved to a neighbor processor.  Input is in the
// form of arrays, but vectors are supplied which will be filled with the
// alive particles for this processor.  As each particle is examined it is
// placed immediately in the vector if it is alive on this processor and the
// index is placed by neighbor if it is dead on this processor.  After
// categorizing all particles, the dead are exchanged with neighbors where
// they become alive.
//
// After this initial exchange, ParticleExchange is called to place all
// dead particles (which will be the ones sent in this step being returned
// plus the others which were originally placed correctly on the neighbor).

#ifndef InitialExchange_h
#define InitialExchange_h

#include "Definition.h"
#include "Message.h"
#include <string>
#include <vector>

#define INITIAL_EXCHANGE_FUDGE 8.0

using namespace std;

class InitialExchange {
public:
  InitialExchange();
  ~InitialExchange();

  // Set parameters particle distribution
  void setParameters(
	POSVEL_T rL,		// Box size of the physical problem
	POSVEL_T deadSize);	// Dead delta border for each processor

  // Set neighbor processor numbers and calculate dead regions
  void initialize();

  // Calculate physical range of alive particles which must be shared
  void calculateExchangeRegions();

  // Set alive particle arrays from the initializer
  void setParticleArrays(
	long count,
	POSVEL_T* xx,
	POSVEL_T* yy,
	POSVEL_T* zz,
	POSVEL_T* vx,
	POSVEL_T* vy,
	POSVEL_T* vz,
	POTENTIAL_T* potential,
	ID_T* tag,
	MASK_T* mask);

  // Set alive particle vectors which will be filled in
  void setParticleVectors(
	vector<POSVEL_T>* xx,
	vector<POSVEL_T>* yy,
	vector<POSVEL_T>* zz,
	vector<POSVEL_T>* vx,
	vector<POSVEL_T>* vy,
	vector<POSVEL_T>* vz,
	vector<POTENTIAL_T>* potential,
	vector<ID_T>* tag,
	vector<MASK_T>* mask,
	vector<STATUS_T>* status);

  // Identify and exchange alive particles which must be shared with neighbors
  void exchangeParticles();
  void identifyExchangeParticles();
  void exchangeNeighborParticles();
  void exchange(
	int sendTo,		// Neighbor to send particles to
	int recvFrom,		// Neighbor to receive particles from
	Message* sendMessage,
	Message* recvMessage);

  long getNumberOfAliveParticles() const { return numberOfAliveParticles; }

private:
  int    myProc;		// My processor number
  int    numProc;		// Total number of processors

  int    layoutSize[DIMENSION];	// Decomposition of processors
  int    layoutPos[DIMENSION];	// Position of this processor in decomposition

  POSVEL_T boxSize;		// Physical box size (rL)
  POSVEL_T deadSize;		// Border size for dead particles

  long   numberOfAliveParticles;
  long   particleCount;		// Number of particles received from arrays

  POSVEL_T minAlive[DIMENSION];	// Minimum alive particle not exchanged
  POSVEL_T maxAlive[DIMENSION];	// Maximum alive particle not exchanged
  POSVEL_T minDead[DIMENSION];	// Minimum particle sent
  POSVEL_T maxDead[DIMENSION];	// Maximum particle sent

  int    neighbor[NUM_OF_NEIGHBORS];		 // Neighbor processor indices
  POSVEL_T minRange[NUM_OF_NEIGHBORS][DIMENSION]; // Range of dead particles
  POSVEL_T maxRange[NUM_OF_NEIGHBORS][DIMENSION]; // Range of dead particles

  vector<ID_T> neighborParticles[NUM_OF_NEIGHBORS];
				// Particle ids sent to each neighbor as ALIVE

  POSVEL_T* xxInit;		// X location from initializer
  POSVEL_T* yyInit;		// Y location from initializer
  POSVEL_T* zzInit;		// Z location from initializer
  POSVEL_T* vxInit;		// X velocity from initializer
  POSVEL_T* vyInit;		// Y velocity from initializer
  POSVEL_T* vzInit;		// Z velocity from initializer
  POTENTIAL_T* potInit;		// Particle potential
  ID_T* tagInit;		// Tag from initializer
  MASK_T* maskInit;		// Particle information

  vector<POSVEL_T>* xx;		// X location for particles on this processor
  vector<POSVEL_T>* yy;		// Y location for particles on this processor
  vector<POSVEL_T>* zz;		// Z location for particles on this processor
  vector<POSVEL_T>* vx;		// X velocity for particles on this processor
  vector<POSVEL_T>* vy;		// Y velocity for particles on this processor
  vector<POSVEL_T>* vz;		// Z velocity for particles on this processor
  vector<POTENTIAL_T>* pot;	// Particle potential
  vector<ID_T>* tag;		// Id tag for particles on this processor
  vector<MASK_T>* mask;		// Particle information

  vector<STATUS_T>* status;	// Particle is ALIVE when it leaves
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 10/41: Message.h
// RELATIVE PATH: halo-finder-cuda/Message.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME Message - create, send and receive MPI messages
//
// .SECTION Description
// Message class packs and unpacks data into an MPI buffer

#ifndef MESSAGE_H
#define MESSAGE_H

#ifdef USE_VTK_COSMO
#include "CosmoDefinition.h"
#include "vtkstd/queue"

using namespace vtkstd;
#else
#include "Definition.h"
#include <queue>

using namespace std;
#endif


class Message {
public:
  Message(int size = BUF_SZ);

   ~Message();

  // Put values into the MPI buffer
  void putValueAtPosition(int* data, int pos, int count = 1);
  void putValue(int* data, int count = 1);
  void putValue(unsigned short* data, int count = 1);
  void putValue(long int* data, int count = 1);
  void putValue(long long* data, int count = 1);
  void putValue(float* data, int count = 1);
  void putValue(double* data, int count = 1);
  void putValue(char* data, int count = 1);

  // Get values from the MPI buffer
  void getValue(int* data, int count = 1);
  void getValue(unsigned short* data, int count = 1);
  void getValue(long int* data, int count = 1);
  void getValue(long long* data, int count = 1);
  void getValue(float* data, int count = 1);
  void getValue(double* data, int count = 1);
  void getValue(char* data, int count = 1);

  int getBufPos() { return this->bufPos; }

  void manualPackAtPosition(char* data, int pos, int count, size_t size);
  void manualPack(char* data, int count, size_t size);
  void manualUnpack(char* data, int count, size_t size);

  // Send nonblocking
  void send(
        int mach,                       // Where to send message
        int tag = 0                     // Identifying tag
  );

  // Receive blocking
  void receive(
#ifdef USE_SERIAL_COSMO
        int mach = 0,
#else
        int mach = MPI_ANY_SOURCE,      // From where to receive
#endif
        int tag = 0                     // Identifying tag
  );

#ifdef USE_SERIAL_COSMO // message queue hack for serial
  queue<char*> q;
#endif

  // Reset the buffer for another set of data
  void reset();

private:
  char* buffer;         // Buffer to pack
  int   bufSize;        // Size of buffer
  int   bufPos;         // Position in buffer
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/41: ParticleDistribute.h
// RELATIVE PATH: halo-finder-cuda/ParticleDistribute.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================

Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC.
This software was produced under U.S. Government contract DE-AC52-06NA25396
for Los Alamos National Laboratory (LANL), which is operated by
Los Alamos National Security, LLC for the U.S. Department of Energy.
The U.S. Government has rights to use, reproduce, and distribute this software.
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.
If software is modified to produce derivative works, such modified software
should be clearly marked, so as not to confuse it with the version available
from LANL.

Additionally, redistribution and use in source and binary forms, with or
without modification, are permitted provided that the following conditions
are met:
-   Redistributions of source code must retain the above copyright notice,
    this list of conditions and the following disclaimer.
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software
    without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS;
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY,
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

=========================================================================*/

// .NAME ParticleDistribute - distribute particles to processors
//
// .SECTION Description
// ParticleDistribute takes a series of data files containing RECORD style
// .cosmo data or Gadget style BLOCK data
// along with parameters defining the box size for the data and for
// determining halos within the particle data.  It distributes the data
// across processors including a healthy dead zone of particles belonging
// to neighbor processors.  By definition all halos can be determined
// completely for any processor because of this dead zone.  The serial
// halo finder is called on each processor.
//

#ifndef ParticleDistribute_h
#define ParticleDistribute_h

#include "Message.h"

#include <cstdlib>

#ifdef USE_VTK_COSMO
#include "CosmoDefinition.h"
#include "vtkstd/string"
#include "vtkstd/vector"

using namespace vtkstd;
#else
#include "Definition.h"
#include <string>
#include <vector>

using namespace std;
#endif

#ifdef USE_VTK_COSMO
class COSMO_EXPORT ParticleDistribute {
#else
class ParticleDistribute {
#endif
public:
  ParticleDistribute();
  ~ParticleDistribute();

  // Set parameters particle distribution
  void setParameters(
        const string& inName,   // Base file name to read from
        POSVEL_T rL,            // Box size of the physical problem
        string dataType);       // BLOCK or RECORD structured input data

  // Set parameters unit conversion of mass and distance
  void setConvertParameters(
        POSVEL_T massConvertFactor,     // Multiply every mass by this
        POSVEL_T distConvertFactor);    // Multiply every position by this

  // Set neighbor processor numbers and calculate dead regions
  void initialize();

  // Read particle files per processor and share round robin with others
  // extracting only the alive particles
  void readParticlesRoundRobin(int reserveQ=0);
  void partitionInputFiles(bool force1PPF = false);

#ifndef USE_SERIAL_COSMO
  struct CosmoParticle
  {
    float floatData[COSMO_FLOAT];
    int   intData[COSMO_INT];
  };

  // Read particle files per processor and share all-to-all with others
  // extracting only the alive particles
  void readParticlesAllToAll(int reserveQ = 0);
#endif

  // Read one particle file per processor with alive particles
  // and correct topology
  void readParticlesOneToOne(int reserveQ=0);

  // Get particle counts for allocating buffers
  void findFileParticleCount();

  // Round robin version must buffer for MPI sends to other processors
  void readFromRecordFile(
        ifstream* inStream,     // Stream to read from
        int firstParticle,      // First particle index to read in this chunk
        int numberOfParticles,  // Number of particles to read in this chunk
        POSVEL_T* fblock,       // Buffer for read in data
        ID_T* iblock,           // Buffer for read in data
        Message* message);      // Message buffer for distribution

  void readFromBlockFile(
        ifstream* inStream,     // Stream to read from
        int firstParticle,      // First particle index to read in this chunk
        int numberOfParticles,  // Number of particles to read in this chunk
        int totParticles,       // Total particles (used to get offset)
        POSVEL_T* lblock,       // Buffer for read in location data
        POSVEL_T* vblock,       // Buffer for read in velocity data
        ID_T* iblock,           // Buffer for read in data
        Message* message);      // Message buffer for distribution

#ifndef USE_SERIAL_COSMO
  // All-to-all version must buffer for MPI sends to other processors
  void readFromRecordFile(
        ifstream* inStream,     // Stream to read from
        int firstParticle,      // First particle index to read in this chunk
        int numberOfParticles,  // Number of particles to read in this chunk
        POSVEL_T* fblock,       // Buffer for read in data
        ID_T* iblock,           // Buffer for read in data
        std::vector< std::vector<CosmoParticle> > &pByProc);

  void readFromBlockFile(
        ifstream* inStream,     // Stream to read from
        int firstParticle,      // First particle index to read in this chunk
        int numberOfParticles,  // Number of particles to read in this chunk
        int totParticles,       // Total particles (used to get offset)
        POSVEL_T* lblock,       // Buffer for read in location data
        POSVEL_T* vblock,       // Buffer for read in velocity data
        ID_T* iblock,           // Buffer for read in data
        std::vector< std::vector<CosmoParticle> > &pByProc);
#endif // USE_SERIAL_COSMO

  // One to one version of read is simpler with no MPI buffering
  void readFromRecordFile();
  void readFromBlockFile();

  // Reads for Gadget header and for possible byte swapping
  void readGadgetHeader(ifstream* str);
  string readString(ifstream* str, int size);
  void readData(
        bool swap,
        void* data,
        unsigned long size,
        unsigned long count,
        ifstream* inStr);

  // Collect local alive particles from the input buffers
  void distributeParticles(
        Message* message1,      // Double buffering for reads
        Message* message2);     // Double buffering for reads
  void collectLocalParticles(
        Message* message1,      // Read buffer to extract local particles
        Message* message2);     // Remaining particles put here for next send

  // Return data needed by other software
  int     getParticleCount()    { return this->particleCount; }

  void setParticles(vector<POSVEL_T>* xx,
                    vector<POSVEL_T>* yy,
                    vector<POSVEL_T>* zz,
                    vector<POSVEL_T>* vx,
                    vector<POSVEL_T>* vy,
                    vector<POSVEL_T>* vz,
                    vector<POSVEL_T>* mass,
                    vector<ID_T>* tag);

  vector<POSVEL_T>* getXLocation()      { return this->xx; }
  vector<POSVEL_T>* getYLocation()      { return this->yy; }
  vector<POSVEL_T>* getZLocation()      { return this->zz; }
  vector<POSVEL_T>* getXVelocity()      { return this->vx; }
  vector<POSVEL_T>* getYVelocity()      { return this->vy; }
  vector<POSVEL_T>* getZVelocity()      { return this->vz; }
  vector<POSVEL_T>* getMass()           { return this->ms; }
  vector<ID_T>* getTag()                { return this->tag; }

private:
  int    myProc;                // My processor number
  int    numProc;               // Total number of processors

  string baseFile;              // Base name of input particle files
  int    inputType;             // BLOCK or RECORD structure
  int    maxFiles;              // Maximum number of files per processor
  vector<string> inFiles;       // Files read by this processor
  vector<long> fileParticles;   // Number of particles in files on processor

  struct GadgetHeader gadgetHeader;// Gadget file header
  int    gadgetFormat;          // GADGET-1 or GADGET-2
  bool   gadgetSwap;            // Endian swap needed
  long int gadgetParticleCount; // Total particles in the file
  long int gadgetStart[NUM_GADGET_TYPES];
				// Offset into all particles for that type

  long   maxParticles;          // Largest number of particles in any file
  long   maxRead;               // Largest number of particles read at one time
  int    maxReadsPerFile;       // Max number of reads per file

  long   totalParticles;        // Number of particles on all files
  int    headerSize;            // For BLOCK files

  int    nextProc;              // Where to send buffers to be shared
  int    prevProc;              // Where to receive buffers from be shared
  int    numberOfFiles;         // Number of input files total
  int    processorsPerFile;     // Multiple processors read same file
  int    numberOfFileSends;     // Number of round robin sends to share buffers
  int    maxFileSends;          // Max of round robin sends to share buffers

  int    layoutSize[DIMENSION]; // Decomposition of processors
  int    layoutPos[DIMENSION];  // Position of this processor in decomposition

  long   np;                    // Number of particles in the problem
  POSVEL_T boxSize;             // Physical box size (rL)
  POSVEL_T massConvertFactor;   // Multiply every mass read by this
  POSVEL_T distConvertFactor;   // Multiply every position read by this

  long   numberOfAliveParticles;

  long   particleCount;         // Running index used to store data
                                // Ends up as the number of alive plus dead

  POSVEL_T minAlive[DIMENSION]; // Minimum alive particle location on processor
  POSVEL_T maxAlive[DIMENSION]; // Maximum alive particle location on processor

  int    neighbor[NUM_OF_NEIGHBORS];            // Neighbor processor ids

  vector<POSVEL_T>* xx;         // X location for particles on this processor
  vector<POSVEL_T>* yy;         // Y location for particles on this processor
  vector<POSVEL_T>* zz;         // Z location for particles on this processor
  vector<POSVEL_T>* vx;         // X velocity for particles on this processor
  vector<POSVEL_T>* vy;         // Y velocity for particles on this processor
  vector<POSVEL_T>* vz;         // Z velocity for particles on this processor
  vector<POSVEL_T>* ms;         // Mass for particles on this processor
  vector<ID_T>* tag;            // Id tag for particles on this processor
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 12/41: ParticleExchange.h
// RELATIVE PATH: halo-finder-cuda/ParticleExchange.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME ParticleExchange - read or get pointer to alive particles on this
//                          process and exchange dead particles with neighbors
//
// .SECTION Description
// ParticleExchange is initialized with physical size of particle space and
// the margin of dead zone desired for each processor.  It is given the
// physical x,y,z locations for particles on this processor and can get
// the number of each neighbor processor.  Since the desired goal is to
// populate every processor with the alive particles (which it enters this
// class with) and dead particles belonging on the edges of all neighbors,
// each processor categorizes its own particles and arranges to send them
// to the appropriate neighbor, and to receive particles from each neighbor
// which it adds the the location vectors.
//
// Information exchanged are x,y,z locations and vectors and integer unique
// tags per particle.  Also when the data is shared, the particle status is
// filled in with the number of the neighbor that shared the particle.  This
// is to make the halo finder faster because instead of listing a particle
// as just alive or dead, we know where the dead particle is located.
//

#ifndef ParticleExchange_h
#define ParticleExchange_h

#include "Message.h"

#ifdef USE_VTK_COSMO 
#include "CosmoDefinition.h"
#include "vtkstd/string"
#include "vtkstd/vector"

using namespace vtkstd;
#else
#include "Definition.h"
#include <string>
#include <vector>

using namespace std;
#endif 

#ifdef USE_VTK_COSMO
class COSMO_EXPORT ParticleExchange {
#else
class ParticleExchange {
#endif
public:
  ParticleExchange();
  ~ParticleExchange();

  // Set parameters particle distribution
  void setParameters(
        POSVEL_T rL,            // Box size of the physical problem
        POSVEL_T deadSize);     // Dead delta border for each processor

  // Calculate the factor to add to locations when doing wraparound shares
  void calculateOffsetFactor();

  // Set neighbor processor numbers and calculate dead regions
  void initialize();

  // Calculate physical range of alive particles which must be shared
  void calculateExchangeRegions();

  // Set alive particle vectors which were created elsewhere
  void setParticles(
        vector<POSVEL_T>* xx,
        vector<POSVEL_T>* yy,
        vector<POSVEL_T>* zz,
        vector<POSVEL_T>* vx,
        vector<POSVEL_T>* vy,
        vector<POSVEL_T>* vz,
        vector<POSVEL_T>* mass,
        vector<POTENTIAL_T>* potential,
        vector<ID_T>* tag,
        vector<MASK_T>* mask,
        vector<STATUS_T>* status);

  // Identify and exchange alive particles which must be shared with neighbors
  void exchangeParticles();
  void identifyExchangeParticles();
  void exchangeNeighborParticles();
  void exchange(
        int sendTo,             // Neighbor to send particles to
        int recvFrom,           // Neighbor to receive particles from
        Message* sendMessage,
        Message* recvMessage);

  // Return data needed by other software
  int getParticleCount()                { return this->particleCount; }

private:
  int    myProc;                // My processor number
  int    numProc;               // Total number of processors

  long   totalParticles;        // Number of particles on all files
  int    headerSize;            // For BLOCK files

  int    layoutSize[DIMENSION]; // Decomposition of processors
  int    layoutPos[DIMENSION];  // Position of this processor in decomposition

  POSVEL_T boxSize;             // Physical box size (rL)
  POSVEL_T deadSize;            // Border size for dead particles

  long   numberOfAliveParticles;
  long   numberOfDeadParticles;
  long   particleCount;         // Running index used to store data
                                // Ends up as the number of alive plus dead

  POSVEL_T minMine[DIMENSION];  // Minimum alive particle not exchanged
  POSVEL_T maxMine[DIMENSION];  // Maximum alive particle not exchanged
  POSVEL_T minShare[DIMENSION]; // Minimum alive particle shared
  POSVEL_T maxShare[DIMENSION]; // Maximum alive particle shared

  int      neighbor[NUM_OF_NEIGHBORS];            // Neighbor processor indices
  POSVEL_T minRange[NUM_OF_NEIGHBORS][DIMENSION]; // Range of dead particles
  POSVEL_T maxRange[NUM_OF_NEIGHBORS][DIMENSION]; // Range of dead particles

  int    overLoadFactor[NUM_OF_NEIGHBORS][DIMENSION];
                                // When sending location factor to multiply
                                // boxSize by for wraparound alteration

  vector<ID_T> neighborParticles[NUM_OF_NEIGHBORS];
                                // Particle ids sent to each neighbor as DEAD

  vector<POSVEL_T>* xx;         // X location for particles on this processor
  vector<POSVEL_T>* yy;         // Y location for particles on this processor
  vector<POSVEL_T>* zz;         // Z location for particles on this processor
  vector<POSVEL_T>* vx;         // X velocity for particles on this processor
  vector<POSVEL_T>* vy;         // Y velocity for particles on this processor
  vector<POSVEL_T>* vz;         // Z velocity for particles on this processor
  vector<POSVEL_T>* ms;         // Mass for particles on this processor
  vector<ID_T>* tag;            // Id tag for particles on this processor
  vector<STATUS_T>* status;     // Particle is ALIVE or labeled with neighbor
                                // processor index where it is ALIVE
  vector<POTENTIAL_T>* pot;     // Id tag for particles on this processor
  vector<MASK_T>* mask;         // Id tag for particles on this processor
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 13/41: Partition.h
// RELATIVE PATH: halo-finder-cuda/Partition.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME Partition - Partition MPI processors into cartesian grid
//
// .SECTION Description
// Partition allows MPI to divide the number of processors it is given and
// to set the position of this processor within the Cartesian grid.  Using
// that information with wraparound, all neighbors of a processor are
// also computed.  This class is static and will be shared by all classes
// within the infrastructure.

#ifndef Partition_h
#define Partition_h


#ifdef USE_VTK_COSMO
#include "CosmoDefinition.h"
#include "vtkstd/string"
#include "vtkstd/vector"

using namespace vtkstd;
#else
#include "Definition.h"
#include <string>
#include <vector>
#include <mpi.h>

using namespace std;
#endif

#ifdef USE_VTK_COSMO
class COSMO_EXPORT Partition {
#else
class Partition {
#endif
public:
  Partition();
  ~Partition();

  // Control MPI and the Cartesian topology
  //static void initialize(int& argc, char** argv);
#ifndef USE_SERIAL_COSMO
  static void initialize(MPI_Comm comm = MPI_COMM_WORLD);
#else
  static void initialize();
#endif
  static void finalize();

  // Set the processor numbers of neighbors in all directions
  static void setNeighbors();

#ifndef USE_SERIAL_COSMO
  static MPI_Comm getComm()       { return cartComm; }
#endif

  static int  getMyProc()               { return myProc; }
  static int  getNumProc()              { return numProc; }

  static void getDecompSize(int size[]);
  static void getMyPosition(int pos[]);
  static void getNeighbors(int neigh[]);

  static int  getNeighbor(int xpos, int ypos, int zpos);

private:
  static int myProc;                    // My processor number
  static int numProc;                   // Total number of processors
  static int initialized;

#ifndef USE_SERIAL_COSMO
  static MPI_Comm cartComm;             // Cartesian communicator
#endif

  static int decompSize[DIMENSION];     // Number of processors in each dim
  static int myPosition[DIMENSION];     // My index in cartesian communicator

  static int neighbor[NUM_OF_NEIGHBORS];// Neighbor processor ids
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 14/41: RCBForceTree.h
// RELATIVE PATH: halo-finder-cuda/RCBForceTree.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

/*=========================================================================

Copyright (c) 2011-2012 Argonne National Laboratory
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

=========================================================================*/

#ifndef RCBForceTree_h
#define RCBForceTree_h

#include "BasicDefinition.h"
#include "ForceLaw.h"
#include "bigchunk.h"

#include <string>
#include <vector>
#include <algorithm>
#include <cuda.h>

// The number of points used for the pseudo-particle t-design.
#define QUADRUPOLE_TDPTS 12 // 14
#define MONOPOLE_TDPTS   1

template <int TDPTS>
class RCBForceTree
{
public:
  RCBForceTree(
              POSVEL_T* minLoc,       // Bounding box of halo
              POSVEL_T* maxLoc,       // Bounding box of halo
              POSVEL_T* minForceLoc,  // Bounding box for force updates
              POSVEL_T* maxForceLoc,  // Bounding box for force updates
              ID_T count,             // Number of particles in halo
              POSVEL_T* xLoc,         // Locations of every particle
              POSVEL_T* yLoc,
              POSVEL_T* zLoc,
              POSVEL_T* xVel,         // Velocities of every particle
              POSVEL_T* yVel,
              POSVEL_T* zVel,
              POSVEL_T* mass,         // Mass of each particle
              POSVEL_T* phiLoc,
              ID_T *idLoc,
              MASK_T *maskLoc,
              POSVEL_T avgMass,       // Average mass for estimation
              POSVEL_T fsm,
              POSVEL_T r,             // rsm
              POSVEL_T oa,
              ID_T nd = 1,            // The number of particles below which
                                      // to do the direct N^2 calculation
              ID_T ds = 1,            // The "safety" factor to add to the
                                      // estimated maximum depth
              ID_T tmin = 128,        // Min. number of particles to build
                                      // using a new task
              ForceLaw *fl = 0,
              float fcoeff = 0.0,
              POSVEL_T ppc = 0.9);

  ~RCBForceTree();

  void printStats(double buildTime);

protected:
  struct TreeNode
  {
    ID_T count;                       // The number of particles in this node
    ID_T offset;                      // The offset into the particle arrays at
                                      // which data for this tree node starts

    ID_T cl, cr;                      // Left and right children

    POSVEL_T ppm[TDPTS];              // The pseudo-particle masses
    POSVEL_T tdr;                     // The radius of the t-design sphere on
                                      // which the pseudo-particles sit

    POSVEL_T xmin[DIMENSION],
             xmax[DIMENSION],
             xc[DIMENSION];           // The bounding box of this node and its
                                      // center position.
  };

protected:
  void createRCBForceSubtree(int d, ID_T tl, ID_T tlcl, ID_T tlcr);
  void createRCBForceTreeInParallel(ID_T tl = 0);
  void createRCBForceTree();

  void calcInternodeForce(ID_T tl, const std::vector<ID_T> &parents);
  void calcInternodeForces();

protected:
  ID_T   particleCount;         // Total particles

  POSVEL_T fsrrmax, rsm;
  POSVEL_T particleMass;        // Average particle mass
  POSVEL_T sinOpeningAngle,     // Criteria for opening node to lower level
           tanOpeningAngle;
  POSVEL_T ppContract;          // The pseudoparticle contraction factor

  POSVEL_T*  xx;      // X location for particles on this processor
  POSVEL_T*  yy;      // Y location for particles on this processor
  POSVEL_T*  zz;      // Z location for particles on this processor
  POSVEL_T*  vx;      // X velocity for particles on this processor
  POSVEL_T*  vy;      // Y velocity for particles on this processor
  POSVEL_T*  vz;      // Z velocity for particles on this processor
  POSVEL_T*  mass;    // Mass for particles on this processor
  POSVEL_T*  nx_v;    // X interaction list for each thread
  POSVEL_T*  ny_v;    // Y interaction list for each thread
  POSVEL_T*  nz_v;    // Z interaction list for each thread
  POSVEL_T*  nm_v;    // Mass interaction list for each thread
  
#ifdef __CUDACC__
  POSVEL_T* d_xx;      // X location for particles on this processor
  POSVEL_T* d_yy;      // Y location for particles on this processor
  POSVEL_T* d_zz;      // Z location for particles on this processor
  POSVEL_T* d_vx;      // X velocity for particles on this processor
  POSVEL_T* d_vy;      // Y velocity for particles on this processor
  POSVEL_T* d_vz;      // Z velocity for particles on this processor
  POSVEL_T* d_mass;    // Mass for particles on this processor
  POSVEL_T* d_nx_v;    // X interaction list for each thread
  POSVEL_T* d_ny_v;    // Y interaction list for each thread
  POSVEL_T* d_nz_v;    // Z interaction list for each thread
  POSVEL_T* d_nm_v;    // Mass interaction list for each thread

  cudaEvent_t* event_v;   // event for synchronization for each thread
  cudaStream_t* stream_v; // stream for each thread
#endif

  POSVEL_T*  phi;
  ID_T*      id;
  MASK_T*    mask;

  POSVEL_T minRange[DIMENSION]; // Physical range of data
  POSVEL_T maxRange[DIMENSION]; // Physical range of data
  POSVEL_T minForceRange[DIMENSION]; // Physical range of data for force updates
  POSVEL_T maxForceRange[DIMENSION]; // Physical range of data for force updates

  int numThreads;

  ID_T nDirect;
  ID_T depthSafety;
  ID_T taskPartMin; // Min number of particles for which to launch a build task

  vector<TreeNode, bigchunk_allocator<TreeNode> > tree; // Internal nodes of tree

  bool m_own_fl;
  ForceLaw *m_fl;
  float m_fcoeff;

  // Interaction lists (one per thread)
  vector<vector<POSVEL_T> > inx, iny, inz, inm;
  vector<vector<ID_T> > iq; // The interaction queue

#ifdef __bgq__BROKEN
  vector<vector<ID_T> > part_idx;
#endif
};

typedef RCBForceTree<QUADRUPOLE_TDPTS> RCBQuadrupoleForceTree;
typedef RCBForceTree<MONOPOLE_TDPTS>   RCBMonopoleForceTree;

#endif // RCBForceTree_h




////////////////////////////////////////////////////////////////////////////////
// FILE 15/41: RCOForceTree.h
// RELATIVE PATH: halo-finder-cuda/RCOForceTree.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

/*=========================================================================

Copyright (c) 2011-2012 Argonne National Laboratory
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:
1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
``AS IS'' AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE FOUNDATION OR CONTRIBUTORS
BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.

=========================================================================*/

#ifndef RCOForceTree_h
#define RCOForceTree_h

#include "BasicDefinition.h"
#include "ForceLaw.h"
#include "bigchunk.h"

#include <string>
#include <vector>
#include <algorithm>


// The number of points used for the pseudo-particle t-design.
#define QUADRUPOLE_TDPTS 12 // 14
#define MONOPOLE_TDPTS   1

template <int TDPTS>
class RCOForceTree
{
public:
  RCOForceTree(
              POSVEL_T* minLoc,       // Bounding box of halo
              POSVEL_T* maxLoc,       // Bounding box of halo
              POSVEL_T* minForceLoc,  // Bounding box for force updates
              POSVEL_T* maxForceLoc,  // Bounding box for force updates
              ID_T count,             // Number of particles in halo
              POSVEL_T* xLoc,         // Locations of every particle
              POSVEL_T* yLoc,
              POSVEL_T* zLoc,
              POSVEL_T* xVel,         // Velocities of every particle
              POSVEL_T* yVel,
              POSVEL_T* zVel,
              POSVEL_T* mass,         // Mass of each particle
              POSVEL_T* phiLoc,
              ID_T *idLoc,
              MASK_T *maskLoc,
              POSVEL_T avgMass,       // Average mass for estimation
              POSVEL_T fsm,
              POSVEL_T oa,
              ID_T nd = 1,            // The number of particles below which
                                      // to do the direct N^2 calculation
              ID_T ds = 1,            // The "safety" factor to add to the
                                      // estimated maximum depth
              ForceLaw *fl = 0,
              float fcoeff = 0.0,
              POSVEL_T ppc = 0.9);

  ~RCOForceTree();

  void printStats();

protected:
  struct TreeNode
  {
    ID_T count;                       // The number of particles in this node
    ID_T offset;                      // The offset into the particle arrays at
                                      // which data for this tree node starts

    ID_T c[NUM_CHILDREN];             // Left and right children

    POSVEL_T ppm[TDPTS];              // The pseudo-particle masses
    POSVEL_T tdr;                     // The radius of the t-design sphere on
                                      // which the pseudo-particles sit

    POSVEL_T xmin[DIMENSION],
             xmax[DIMENSION],
             xc[DIMENSION];           // The bounding box of this node and its
                                      // center position.

    bool leaf() const {
      for (int i = 0; i < NUM_CHILDREN; ++i) {
        if (c[i] > 0) {
          return false;
        }
      }

      return true;
    }
  };

protected:
  void createRCOForceSubtree(ID_T tl, const ID_T *__restrict tlc);
  void createRCOForceTreeInParallel(ID_T tl = 0);
  void createRCOForceTree();

  void calcInternodeForce(ID_T tl, const std::vector<ID_T> &parents);
  void calcInternodeForces();

protected:
  ID_T   particleCount;         // Total particles

  POSVEL_T fsrrmax;
  POSVEL_T particleMass;        // Average particle mass
  POSVEL_T sinOpeningAngle,     // Criteria for opening node to lower level
           tanOpeningAngle;
  POSVEL_T ppContract;          // The pseudoparticle contraction factor

  POSVEL_T* __restrict xx;      // X location for particles on this processor
  POSVEL_T* __restrict yy;      // Y location for particles on this processor
  POSVEL_T* __restrict zz;      // Z location for particles on this processor
  POSVEL_T* __restrict vx;      // X velocity for particles on this processor
  POSVEL_T* __restrict vy;      // Y velocity for particles on this processor
  POSVEL_T* __restrict vz;      // Z velocity for particles on this processor
  POSVEL_T* __restrict mass;    // Mass for particles on this processor

  POSVEL_T* __restrict phi;
  ID_T*     __restrict id;
  MASK_T*   __restrict mask;

  POSVEL_T minRange[DIMENSION]; // Physical range of data
  POSVEL_T maxRange[DIMENSION]; // Physical range of data
  POSVEL_T minForceRange[DIMENSION]; // Physical range of data for force updates
  POSVEL_T maxForceRange[DIMENSION]; // Physical range of data for force updates

  ID_T nDirect;
  ID_T depthSafety;

  vector<TreeNode, bigchunk_allocator<TreeNode> > tree; // Internal nodes of tree

  bool m_own_fl;
  ForceLaw *m_fl;
  float m_fcoeff;

  // Interaction lists (one per thread)
  vector<vector<POSVEL_T> > inx, iny, inz, inm;
  vector<vector<ID_T> > iq; // The interaction queue
};

typedef RCOForceTree<QUADRUPOLE_TDPTS> RCOQuadrupoleForceTree;
typedef RCOForceTree<MONOPOLE_TDPTS>   RCOMonopoleForceTree;

#endif // RCOForceTree_h




////////////////////////////////////////////////////////////////////////////////
// FILE 16/41: Timer.h
// RELATIVE PATH: halo-finder-cuda/Timer.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME Timer - create timer for program execution
//
// .SECTION Description
// The Timer class allows for easy timing of the program.  The timer
// tracks real (clock) time elapsed, user time, and system time.

#ifndef TIMER_H
#define TIMER_H

#ifdef __sgi
// make sure this is defined for BSD time routines
#define _BSD_TYPES
// fix a glitch in ANSI compatibility with SGI headers
#define _STAMP_T
#endif

#include <unistd.h>
#include <sys/types.h>
#include <sys/times.h>
#include <sys/time.h>

#ifdef __sgi
// fix a glitch in ANSI compatibility with SGI headers
#undef _STAMP_T
#endif


class Timer
{
public:
  Timer();			// Constructor
  ~Timer();                     // Destructor
  void clear();			// Set all accumulated times to 0
  void start();			// Start timer
  void stop();			// Stop timer

  double clock_time();		// Report clock time accumulated in seconds
  double user_time();		// Report user time accumlated in seconds
  double system_time();		// Report system time accumulated in seconds
  double cpu_time()
  {
    // Report total cpu_time which is just user_time + system_time
    return ( user_time() + system_time() );
  }		

  double calibration;		// Calibration time: time it takes to
                                // get in and out of timer functions
private:
  short timer_state;		// State of timer, either on or off
  long cpu_speed;		  // CPU speed for times() call

  unsigned long last_secs;	  // Clock seconds value when the
				  // timer was last started
  long last_usecs;		  // Clock useconds value when the
				  // timer was last started
  unsigned long last_user_time;   // User time when timer was last started
  unsigned long last_system_time; // System time when timer was last started

  long current_secs;		// Current accumulated clock seconds
  long current_usecs;		// Current accumulated clock useconds
  long current_user_time;	// Current accumulated user time
  long current_system_time;	// Current accumulated system time

  struct tms tmsbuf;	        //  Values from call to times
  struct timeval tvbuf;	        //  Values from call to gettimeofday
  struct timezone tzbuf;        //  Timezone values from gettimeofday
	  		        //  These values aren't used for anything
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 17/41: Timings.h
// RELATIVE PATH: halo-finder-cuda/Timings.h
////////////////////////////////////////////////////////////////////////////////

/*=========================================================================
                                                                                
Copyright (c) 2007, Los Alamos National Security, LLC

All rights reserved.

Copyright 2007. Los Alamos National Security, LLC. 
This software was produced under U.S. Government contract DE-AC52-06NA25396 
for Los Alamos National Laboratory (LANL), which is operated by 
Los Alamos National Security, LLC for the U.S. Department of Energy. 
The U.S. Government has rights to use, reproduce, and distribute this software. 
NEITHER THE GOVERNMENT NOR LOS ALAMOS NATIONAL SECURITY, LLC MAKES ANY WARRANTY,
EXPRESS OR IMPLIED, OR ASSUMES ANY LIABILITY FOR THE USE OF THIS SOFTWARE.  
If software is modified to produce derivative works, such modified software 
should be clearly marked, so as not to confuse it with the version available 
from LANL.
 
Additionally, redistribution and use in source and binary forms, with or 
without modification, are permitted provided that the following conditions 
are met:
-   Redistributions of source code must retain the above copyright notice, 
    this list of conditions and the following disclaimer. 
-   Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution. 
-   Neither the name of Los Alamos National Security, LLC, Los Alamos National
    Laboratory, LANL, the U.S. Government, nor the names of its contributors
    may be used to endorse or promote products derived from this software 
    without specific prior written permission. 

THIS SOFTWARE IS PROVIDED BY LOS ALAMOS NATIONAL SECURITY, LLC AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, 
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE 
ARE DISCLAIMED. IN NO EVENT SHALL LOS ALAMOS NATIONAL SECURITY, LLC OR 
CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, 
EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, 
PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; 
OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, 
WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR 
OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF 
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
                                                                                
=========================================================================*/

// .NAME Timer - create timer for program execution
//
// .SECTION Description
// The Timer class allows for easy timing of the program.  The timer
// tracks real (clock) time elapsed, user time, and system time.

#ifndef TIMINGS_H
#define TIMINGS_H

/*************************************************************************
 * Timings - a simple singleton class which lets the user create and
 *   timers that can be printed out at the end of the program.
 *
 * General usage
 *  1) create a timer:
 *     Timings::TimerRef val = Timings::getTimer("timer name");
 *  This will either create a new one, or return a ref to an existing one
 *
 *  2) start a timer:
 *     Timings::startTimer(val);
 *  This will start the referenced timer running.  If it is already running,
 *  it will not change anything.
 *
 *  3) stop a timer:
 *     Timings::stopTimer(val);
 *  This will stop the timer, assuming it was running, and add in the
 *  time to the accumulating time for that timer.
 *
 *  4) print out the results:
 *     Timings::print();
 *
 *************************************************************************/

#include "Timer.h"

using namespace std;

//////////////////////////////////////////////////////////////////////
/*
  A simple compliant implementation of auto_ptr.
  This is from Greg Colvin's implementation posted to comp.std.c++.

  Instead of using mutable this casts away const in release.

  We have to do this because we can't build containers of these
  things otherwise.
  */
//////////////////////////////////////////////////////////////////////

template<class X>
class my_auto_ptr
{
  X* px;
public:
  my_auto_ptr() : px(0) {}
  my_auto_ptr(X* p) : px(p) {}
  my_auto_ptr(const my_auto_ptr<X>& r) : px(r.release()) {}
  my_auto_ptr& operator=(const my_auto_ptr<X>& r)
  {
    if (&r != this)
      {
	delete px;
	px = r.release();
      }
    return *this;
  }
  ~my_auto_ptr() { delete px; }
  X& operator*()  const { return *px; }
  X* operator->() const { return px; }
  X* get()        const { return px; }
  X* release()    const { X *p=px; ((my_auto_ptr<X>*)(this))->px=0; return p; }
};

#include <string>
using std::string;
#include <vector>
using std::vector;
#include <map>
using std::map;

// a simple class used to store timer values
class TimerInfo
{
public:
  // typedef for reference to a timer
  typedef int TimerRef;

  // constructor
  TimerInfo() : name(""), cpuTime(0.0), wallTime(0.0), indx(-1) {
    clear();
  }

  // destructor
  ~TimerInfo() { }

  // timer operations
  void start() {
    if (!running) {
      running = true;
      t.stop();
      t.clear();
      t.start();
    }
  }

  void stop() {
    if (running) {
      t.stop();
      running = false;
      cpuTime += t.cpu_time();
      wallTime += t.clock_time();
    }
  }

  void clear() {
    t.stop();
    t.clear();
    running = false;
  }

  // the POOMA timer that this object manages
  Timer t;

  // the name of this timer
  string name;

  // the accumulated time
  double cpuTime;
  double wallTime;

  // is the timer turned on right now?
  bool running;

  // an index value for this timer
  TimerRef indx;
};



class Timings
{
public:
  // typedef for reference to a timer
  typedef int TimerRef;

  // a typedef for the timer information object
  typedef TimerInfo TimerInfo_t;

public:
  // Default constructor
  Timings();

  // Destructor - clear out the existing timers
  ~Timings();

  //
  // timer manipulation methods
  //

  // create a timer, or get one that already exists
  static TimerRef getTimer(const char *);

  // start a timer
  static void startTimer(TimerRef);

  // stop a timer, and accumulate it's values
  static void stopTimer(TimerRef);

  // clear a timer, by turning it off and throwing away its time
  static void clearTimer(TimerRef);

  // return a TimerInfo struct by asking for the name
  static TimerInfo_t *infoTimer(const char *nm) {
    return TimerMap[string(nm)];
  }

  //
  // I/O methods
  //

  // print the results to standard out
  static void print();

private:
  // type of storage for list of TimerInfo
  typedef vector<my_auto_ptr<TimerInfo> > TimerList_t;
  typedef map<string, TimerInfo *> TimerMap_t;

  // a list of timer info structs
  static TimerList_t TimerList;

  // a map of timers, keyed by string
  static TimerMap_t TimerMap;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 18/41: bigchunk.c
// RELATIVE PATH: halo-finder-cuda/bigchunk.c
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (C) 2011 UChicago Argonne, LLC
 * All Rights Reserved
 *
 * Permission to use, reproduce, prepare derivative works, and to redistribute
 * to others this software, derivatives of this software, and future versions
 * of this software as well as its documentation is hereby granted, provided
 * that this notice is retained thereon and on all copies or modifications.
 * This permission is perpetual, world-wide, and provided on a royalty-free
 * basis. UChicago Argonne, LLC and all other contributors make no
 * representations as to the suitability and operability of this software for
 * any purpose. It is provided "as is" without express or implied warranty. 
 *
 * Portions of this software are copyright by UChicago Argonne, LLC. Argonne
 * National Laboratory with facilities in the state of Illinois, is owned by
 * The United States Government, and operated by UChicago Argonne, LLC under
 * provision of a contract with the Department of Energy. 
 *
 * PORTIONS OF THIS SOFTWARE  WERE PREPARED AS AN ACCOUNT OF WORK SPONSORED BY
 * AN AGENCY OF THE UNITED STATES GOVERNMENT. NEITHER THE UNITED STATES
 * GOVERNMENT NOR ANY AGENCY THEREOF, NOR THE UNIVERSITY OF CHICAGO, NOR ANY OF
 * THEIR EMPLOYEES OR OFFICERS, MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR
 * ASSUMES ANY LEGAL LIABILITY OR RESPONSIBILITY FOR THE ACCURACY,
 * COMPLETENESS, OR USEFULNESS OF ANY INFORMATION, APPARATUS, PRODUCT, OR
 * PROCESS DISCLOSED, OR REPRESENTS THAT ITS USE WOULD NOT INFRINGE PRIVATELY
 * OWNED RIGHTS. REFERENCE HEREIN TO ANY SPECIFIC COMMERCIAL PRODUCT, PROCESS,
 * OR SERVICE BY TRADE NAME, TRADEMARK, MANUFACTURER, OR OTHERWISE, DOES NOT
 * NECESSARILY CONSTITUTE OR IMPLY ITS ENDORSEMENT, RECOMMENDATION, OR FAVORING
 * BY THE UNITED STATES GOVERNMENT OR ANY AGENCY THEREOF. THE VIEW AND OPINIONS
 * OF AUTHORS EXPRESSED HEREIN DO NOT NECESSARILY STATE OR REFLECT THOSE OF THE
 * UNITED STATES GOVERNMENT OR ANY AGENCY THEREOF. 
 *
 * Author: Hal Finkel <hfinkel@anl.gov>
 */

#include "bigchunk.h"
#include <stdio.h>

static void *_bigchunk_ptr = (void *) 0;
static size_t _bigchunk_last_alloc = (size_t) -1;
static size_t _bigchunk_sz = 0;
static size_t _bigchunk_used = 0;
static size_t _bigchunk_total = 0;
static const size_t min_alloc = 32; /* for alignment; must be 2^n */

void *bigchunk_malloc(size_t sz)
{
	if (sz < min_alloc)
		sz = min_alloc;
	else {
		size_t e = sz - (sz & ~(min_alloc-1));
		if (e != 0) sz += min_alloc - e;
	}

	if (_bigchunk_sz - _bigchunk_used >= sz) {
		/* this fits in the big chunk */
		void *r = (char *)_bigchunk_ptr + _bigchunk_used;
		_bigchunk_last_alloc = _bigchunk_used;
		_bigchunk_used += sz;
		_bigchunk_total += sz;
		return r;
	} else if (_bigchunk_used == 0 && _bigchunk_sz > 0) {
		/* this is smaller than the big chunk, but nothing
		   is currently using the big chunk, so just make
		   the big chunk bigger.
		*/

		void *new_chuck = realloc(_bigchunk_ptr, sz);
		if (new_chuck) {
			_bigchunk_ptr = new_chuck;
			_bigchunk_last_alloc = 0;
			_bigchunk_sz = sz;
			_bigchunk_used = sz;
			_bigchunk_total += sz;
			return _bigchunk_ptr;
		}
        }

	void *ptr = malloc(sz);
	if (ptr) _bigchunk_total += sz;
	return ptr;
}

void bigchunk_free(void *ptr)
{
	if (ptr < _bigchunk_ptr || ptr >= (char *)_bigchunk_ptr + _bigchunk_sz) {
		free(ptr);
	} else if (_bigchunk_last_alloc != (size_t) -1 &&
                   ptr == (char *)_bigchunk_ptr + _bigchunk_last_alloc) {
		/* this is the last allocation, so we can undo that easily... */
		_bigchunk_used = _bigchunk_last_alloc;
		_bigchunk_last_alloc = (size_t) -1;
	}
}

void bigchunk_reset()
{
	_bigchunk_used = 0;
	_bigchunk_total = 0;
	_bigchunk_last_alloc = (size_t) -1;
}

void bigchunk_init(size_t sz)
{
	_bigchunk_ptr = malloc(sz);
	if (_bigchunk_ptr) {
		_bigchunk_sz = sz;
		_bigchunk_used = 0;
		_bigchunk_last_alloc = (size_t) -1;
	}
}

void bigchunk_cleanup()
{
	free(_bigchunk_ptr);
	_bigchunk_ptr = 0;
	_bigchunk_sz = 0;
	_bigchunk_used = 0;
	_bigchunk_total = 0;
	_bigchunk_last_alloc = (size_t) -1;
}

size_t bigchunk_get_size()
{
	return _bigchunk_sz;
}


size_t bigchunk_get_total()
{
	return _bigchunk_total;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 19/41: bigchunk.h
// RELATIVE PATH: halo-finder-cuda/bigchunk.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (C) 2011 UChicago Argonne, LLC
 * All Rights Reserved
 *
 * Permission to use, reproduce, prepare derivative works, and to redistribute
 * to others this software, derivatives of this software, and future versions
 * of this software as well as its documentation is hereby granted, provided
 * that this notice is retained thereon and on all copies or modifications.
 * This permission is perpetual, world-wide, and provided on a royalty-free
 * basis. UChicago Argonne, LLC and all other contributors make no
 * representations as to the suitability and operability of this software for
 * any purpose. It is provided "as is" without express or implied warranty. 
 *
 * Portions of this software are copyright by UChicago Argonne, LLC. Argonne
 * National Laboratory with facilities in the state of Illinois, is owned by
 * The United States Government, and operated by UChicago Argonne, LLC under
 * provision of a contract with the Department of Energy. 
 *
 * PORTIONS OF THIS SOFTWARE  WERE PREPARED AS AN ACCOUNT OF WORK SPONSORED BY
 * AN AGENCY OF THE UNITED STATES GOVERNMENT. NEITHER THE UNITED STATES
 * GOVERNMENT NOR ANY AGENCY THEREOF, NOR THE UNIVERSITY OF CHICAGO, NOR ANY OF
 * THEIR EMPLOYEES OR OFFICERS, MAKES ANY WARRANTY, EXPRESS OR IMPLIED, OR
 * ASSUMES ANY LEGAL LIABILITY OR RESPONSIBILITY FOR THE ACCURACY,
 * COMPLETENESS, OR USEFULNESS OF ANY INFORMATION, APPARATUS, PRODUCT, OR
 * PROCESS DISCLOSED, OR REPRESENTS THAT ITS USE WOULD NOT INFRINGE PRIVATELY
 * OWNED RIGHTS. REFERENCE HEREIN TO ANY SPECIFIC COMMERCIAL PRODUCT, PROCESS,
 * OR SERVICE BY TRADE NAME, TRADEMARK, MANUFACTURER, OR OTHERWISE, DOES NOT
 * NECESSARILY CONSTITUTE OR IMPLY ITS ENDORSEMENT, RECOMMENDATION, OR FAVORING
 * BY THE UNITED STATES GOVERNMENT OR ANY AGENCY THEREOF. THE VIEW AND OPINIONS
 * OF AUTHORS EXPRESSED HEREIN DO NOT NECESSARILY STATE OR REFLECT THOSE OF THE
 * UNITED STATES GOVERNMENT OR ANY AGENCY THEREOF. 
 *
 * Author: Hal Finkel <hfinkel@anl.gov>
 */

#ifndef BIGCHUNK_H
#define BIGCHUNK_H

#include <stddef.h>
#include <stdlib.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Allocates memory from the big chunck, falling back to the system's allocator.
 */

void *bigchunk_malloc(size_t sz);

/*
 * Frees memory, this does nothing if the memory comes from the big chunk.
 */

void bigchunk_free(void *ptr);

/*
 * Resets the state of the big chunk (marks all memory in the chunk as free).
 */

void bigchunk_reset();

/*
 * Initialize the big chunk (to the specified size).
 */

void bigchunk_init(size_t sz);

/*
 * Free the big chunk (all memory within it should already be free).
 */

void bigchunk_cleanup();

/*
 * Get the size of the big chunk.
 */

size_t bigchunk_get_size();

/*
 * Get the total amount of memory allocated
 * (freed memory is not subtracted, so this measures the total of all allocation
 * requests in between calls to bigchunk_reset().
 */

size_t bigchunk_get_total();

#ifdef __cplusplus
}

template <typename T>
class bigchunk_allocator
{
public:
  typedef T value_type;
  typedef T *pointer;
  typedef T &reference;
  typedef const T *const_pointer;
  typedef const T &const_reference;
  typedef size_t size_type;
  typedef ptrdiff_t difference_type;

  template <typename U>
  struct rebind {
  	typedef bigchunk_allocator<U> other;
  };

public:
  bigchunk_allocator() throw() {};
  bigchunk_allocator(const bigchunk_allocator&) throw() {};

  template <typename U>
  bigchunk_allocator(const bigchunk_allocator<U>&) throw() {};

public:
  ~bigchunk_allocator() throw () {};

public:
  pointer address(reference x) const { return &x; }
  const_pointer address (const_reference x) const { return &x; }

  size_type max_size() const throw() { return size_t(-1) / sizeof(T); }

  void construct(pointer p, const_reference val) { ::new ((void*)p) T(val); }
  void destroy(pointer p) { ((T*)p)->~T(); }

public:
  pointer allocate(size_type n,
                   const void * /*hint*/ = 0)
  {
    return (pointer) ::bigchunk_malloc(n*sizeof(T));
  }

  void deallocate(pointer p, size_type n)
  {
    ::bigchunk_free((void *) p);
  }
};

#endif // __cplusplus
#endif // BIGCHUNK_H




////////////////////////////////////////////////////////////////////////////////
// FILE 20/41: cm_int.c
// RELATIVE PATH: halo-finder-cuda/cm_int.c
////////////////////////////////////////////////////////////////////////////////

#define POSVEL_T float
#define ID_T int

void cm_int(ID_T count, const POSVEL_T* __restrict xx, const POSVEL_T* __restrict yy,
                      const POSVEL_T* __restrict zz, const POSVEL_T* __restrict mass,
                      POSVEL_T* __restrict xmin, POSVEL_T* __restrict xmax, POSVEL_T* __restrict xc)
{
  // xmin/xmax are currently set to the whole bounding box, but this is too conservative, so we'll
  // set them based on the actual particle content.

  double x = 0, y = 0, z = 0, m = 0;

  POSVEL_T w,x1,x2,y1,y2,z1,z2;

  x1 = xx[0]; x2 = xx[0];
  y1 = yy[0]; y2 = yy[0];
  z1 = zz[0]; z2 = zz[0];

  for (int i = 0; i < count; ++i) 
  {
    if ( x1 > xx[i] ) x1 = xx[i]; /* x1 = min( xx[] ) */
    if ( x2 < xx[i] ) x2 = xx[i]; /* x2 = max( xx[] ) */
    if ( y1 > yy[i] ) y1 = yy[i]; /* y1 = min( yy[] ) */
    if ( y2 < yy[i] ) y2 = yy[i]; /* y2 = max( yy[] ) */
    if ( z1 > zz[i] ) z1 = zz[i]; /* z1 = min( zz[] ) */
    if ( z2 < zz[i] ) z2 = zz[i]; /* z2 = max( zz[] ) */

    w = mass[i];
    x = x + w * xx[i];
    y = y + w * yy[i];
    z = z + w * zz[i];
    m = m + w;
  }

  xc[0] = (POSVEL_T) (x/m);
  xc[1] = (POSVEL_T) (y/m);
  xc[2] = (POSVEL_T) (z/m);

  xmin[0] = x1; xmax[0] = x2;
  xmin[1] = y1; xmax[1] = y2;
  xmin[2] = z1; xmax[2] = z2;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 21/41: cudaUtil.h
// RELATIVE PATH: halo-finder-cuda/cudaUtil.h
////////////////////////////////////////////////////////////////////////////////

#include <cuda.h>
#pragma once
#include <stdio.h>

#define cudaCheckError() {                                                       \
 cudaError_t e=cudaGetLastError();                                                \
 if(e!=cudaSuccess) {                                                            \
   printf("CUDA failure %s:%d: '%s'\n",__FILE__,__LINE__,cudaGetErrorString(e));  \
   exit(0);                                                                     \
 }                                                                              \
}

__device__  __forceinline__
void atomicWarpReduceAndUpdate(POSVEL_T *out, POSVEL_T val) {
  //perform shfl reduction
  val+=__shfl_down(val, 16); 
  val+=__shfl_down(val, 8); 
  val+=__shfl_down(val, 4);
  val+=__shfl_down(val, 2); 
  val+=__shfl_down(val, 1);

  if(threadIdx.x%32==0)
    atomicAdd(out,val);  //atomics are unecessary but they are faster than non-atomics due to a single bus transaction
}

class cudaDeviceSelector {
  public:
  cudaDeviceSelector() {
    char* str;
    int local_rank = 0;
    int numDev=1;

    //No MPI at this time so go by enviornment variables. 
    //This may need to be updated to match your MPI flavor
    if((str = getenv("MV2_COMM_WORLD_LOCAL_RANK")) != NULL) {
      local_rank = atoi(str);
    }
    else if((str = getenv("OMPI_COMM_WORLD_LOCAL_RANK")) != NULL) {
      local_rank = atoi(str);
    }
    else if((str = getenv("SLURM_LOCALID")) != NULL) {
      local_rank = atoi(str);
    }

    //get the number of devices to use
    if((str = getenv("HACC_NUM_CUDA_DEV")) != NULL) {
      numDev=atoi(str);
    }

#if 0

#if 0
    //Use MPS,  need to figure out how to set numDev, perhaps and enviornment varaible?
    char var[100];
    sprintf(var,"/tmp/nvidia-mps_%d",local_rank%numDev);
    setenv("CUDA_MPS_PIPE_DIRECTORY",var,1);
#endif
#else 
    int dev;
    //set via local MPI rank 
    dev = local_rank % numDev;
 
    //we must set this for all threads
    cudaSetDevice(dev);
#endif
  }
};



////////////////////////////////////////////////////////////////////////////////
// FILE 22/41: active-schedule.c
// RELATIVE PATH: dfft/active-schedule.c
////////////////////////////////////////////////////////////////////////////////

#include <stdbool.h>

#include "active-schedule.h"

#ifdef DEBUG
static bool debug = true;
#else
static bool debug = false;
#endif

static void print_schedule(active_schedule_t *schedule)
{
    int global_self;
    int self;
    MPI_Aint lb;
    MPI_Aint extent;
    
    MPI_Comm_rank(MPI_COMM_WORLD, &global_self);
    MPI_Comm_rank(schedule->comm, &self);
    MPI_Type_get_extent(schedule->type, &lb, &extent);

    fprintf(stderr,
            "%d: schedule=%p, comm=%p, "
            "type=%p(lb=%ld, extent=%ld), count=%d, %d %s %d\n",
            global_self,
            schedule,
            (void *) schedule->comm,
            (void *) schedule->type,
            (long) lb,
            (long) extent,
            schedule->count,
            self,
            schedule->direction == ACTIVE_SCHEDULE_SEND ? " -> " : " <- ",
            schedule->peer);
}            


active_schedule_t *active_schedule_prepend(active_schedule_t *schedule,
                                           MPI_Comm comm,
                                           int peer,
                                           int direction,
                                           void *addr,
                                           MPI_Datatype type,
                                           int count,
                                           active_function_pointer_t pre_function,
                                           void *pre_data,
                                           active_function_pointer_t post_function,
                                           void *post_data)
{
    active_schedule_t *new_schedule;

    new_schedule = (active_schedule_t *) malloc(sizeof(active_schedule_t));
    if (!new_schedule) {
        perror("out of memory");
    }
    new_schedule->next = schedule;
    new_schedule->comm = comm;
    new_schedule->peer = peer;
    new_schedule->direction = direction;
    new_schedule->addr = addr;
    MPI_Type_dup(type, &new_schedule->type);
    new_schedule->pre_function = pre_function;
    new_schedule->pre_data = pre_data;
    new_schedule->post_function = post_function;
    new_schedule->post_data = post_data;
    new_schedule->count = count;
    new_schedule->req = MPI_REQUEST_NULL;
    return new_schedule;
}


active_schedule_t *active_schedule_append(active_schedule_t *schedule,
                                          MPI_Comm comm,
                                          int peer,
                                          int direction,
                                          void *addr,
                                          MPI_Datatype type,
                                          int count,
                                          active_function_pointer_t pre_function,
                                          void *pre_data,
                                          active_function_pointer_t post_function,
                                          void *post_data)
{
    active_schedule_t *new_schedule;

    new_schedule = (active_schedule_t *) malloc(sizeof(active_schedule_t));
    if (!new_schedule) {
        perror("out of memory");
    }
    new_schedule->next = NULL;
    new_schedule->comm = comm;
    new_schedule->peer = peer;
    new_schedule->direction = direction;
    new_schedule->addr = addr;
    MPI_Type_dup(type, &new_schedule->type);
    new_schedule->pre_function = pre_function;
    new_schedule->pre_data = pre_data;
    new_schedule->post_function = post_function;
    new_schedule->post_data = post_data;
    new_schedule->count = count;
    new_schedule->req = MPI_REQUEST_NULL;

    if (schedule == NULL) {
        schedule = new_schedule;
    } else {
        active_schedule_t *p = schedule;
        while (p->next) {
            p = p->next;
        }
        p->next = new_schedule;
    }

    return schedule;
}


void active_schedule_free(active_schedule_t *schedule)
{
    while (schedule) {
        active_schedule_t *s = schedule->next;
        MPI_Type_free(&schedule->type);
        free(schedule);
        schedule = s;
    }
}


void active_schedule_start(active_schedule_t *schedule)
{
    for (active_schedule_t *s = schedule; s; s = s->next) {
        if (debug) {
            print_schedule(s);
        }
        if (s->pre_function) {
            s->pre_function(s->pre_data);
        }
        if (s->direction == ACTIVE_SCHEDULE_SEND) {
            MPI_Isend(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
        } else if (s->direction == ACTIVE_SCHEDULE_RECV) {
            MPI_Irecv(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
        } else {
            perror("unknown direction in communication schedule");
        }
    }
}


void active_schedule_progress(active_schedule_t *schedule)
{
    for (active_schedule_t *s = schedule; s; s = s->next) {
        int flag;
        MPI_Test(&s->req, &flag, MPI_STATUS_IGNORE);
    }
}


void active_schedule_wait(active_schedule_t *schedule)
{
    for (active_schedule_t *s = schedule; s; s = s->next) {
        MPI_Wait(&s->req, MPI_STATUS_IGNORE);
        if (s->post_function) {
            s->post_function(s->post_data);
        }
    }
}


void active_schedule_execute(active_schedule_t *schedule, int depth)
{

    active_schedule_t *s = schedule;
    active_schedule_t *t = schedule;
    
    while (t) {
        if (s) {
            if (s->pre_function) {
                s->pre_function(s->pre_data);
            }
            if (s->direction == ACTIVE_SCHEDULE_SEND) {
                MPI_Isend(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
            } else if (s->direction == ACTIVE_SCHEDULE_RECV) {
                MPI_Irecv(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
            } else {
                perror("unknown direction in communication schedule");
            }
            s = s->next;
        }

        if (depth == 0) {
            MPI_Wait(&t->req, MPI_STATUS_IGNORE);
            if (t->post_function) {
                t->post_function(t->post_data);
            }
            t = t->next;
        } else {
            --depth;
        }
    }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 23/41: active-schedule.h
// RELATIVE PATH: dfft/active-schedule.h
////////////////////////////////////////////////////////////////////////////////

///
// A communication schedule is a list of sends and recvs to execute.
//
// See test-comm-schedule.c for an example of use.
///

#ifndef ACTIVE_SCHEDULE_H
#define ACTIVE_SCHEDULE_H

#ifdef __cplusplus
#define EXTERN_C_BEGIN extern "C" {
#define EXTERN_C_END }
#else
#define EXTERN_C_BEGIN
#define EXTERN_C_END
#endif

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

EXTERN_C_BEGIN

///
// Function pointer
///
typedef void (*active_function_pointer_t)(void *);

///
// eunumeration of directions (send or recv) in a communication schedule
///
enum { ACTIVE_SCHEDULE_SEND = 1, ACTIVE_SCHEDULE_RECV = 2 };

///
// descriptor for a communication schedule
//   next       descriptor for the next item in the schedule
//   addr       the base address for this item
//   type       MPI datatype for this item
//   comm       MPI communicator for this item
//   peer       the rank of my peer for this item
//   direction  send or recv
//   count      number of MPI datatypes to send for this item
//   pre_func   a function to call before the send/recv is started
//   pre_data   pointer to data for pre_func
//   post_func  a function to call after the send/recv completes
//   post_data  pointer to data for post_func
///
typedef struct active_schedule_t active_schedule_t;
struct active_schedule_t {
    active_schedule_t *next;
    void *addr;
    MPI_Datatype type;
    MPI_Comm comm;
    MPI_Request req;
    int peer;
    int direction;
    int count;
    active_function_pointer_t pre_function;
    void *pre_data;
    active_function_pointer_t post_function;
    void *post_data;
};


///
// append a new item to a communication schedule
///
active_schedule_t *active_schedule_append(active_schedule_t *schedule,
                                          MPI_Comm comm,
                                          int peer,
                                          int direction,
                                          void *addr,
                                          MPI_Datatype type,
                                          int count,
                                          active_function_pointer_t pre_function,
                                          void *pre_data,
                                          active_function_pointer_t post_function,
                                          void *post_data);

///
// prepend a new item to a communication schedule
///
active_schedule_t *active_schedule_prepend(active_schedule_t *schedule,
                                           MPI_Comm comm,
                                           int peer,
                                           int direction,
                                           void *addr,
                                           MPI_Datatype type,
                                           int count,
                                           active_function_pointer_t pre_function,
                                           void *pre_data,
                                           active_function_pointer_t post_function,
                                           void *post_data);

///
// start execution of a communication schedule
///
void active_schedule_start(active_schedule_t *schedule);

///
// progress an already started communication schedule
///
void active_schedule_progress(active_schedule_t *schedule);

///
// wait for completion of a communication schedule
///
void active_schedule_wait(active_schedule_t *schedule);

///
// execute a communication schedule
///
void active_schedule_execute(active_schedule_t *schedule, int depth);

///
// delete a communication schedule
///
void active_schedule_free(active_schedule_t *schedule);

EXTERN_C_END

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 24/41: allocator.hpp
// RELATIVE PATH: dfft/allocator.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef ALLOCATOR_HPP
#define ALLOCATOR_HPP

#ifdef FFTW3
#ifdef ESSL_FFTW
#include <fftw3_essl.h>
#else
#include <fftw3.h>
#endif
#else
#include <fftw.h>
#endif

///
// An allocator class based on fftw_malloc to get SIMD friendly
// alignment.
///
template <class T> class fftw_allocator
{
public:
    typedef T                 value_type;
    typedef value_type*       pointer;
    typedef const value_type* const_pointer;
    typedef value_type&       reference;
    typedef const value_type& const_reference;
    typedef std::size_t       size_type;
    typedef std::ptrdiff_t    difference_type;
  
    template <class U> 
    struct rebind { typedef fftw_allocator<U> other; };

    fftw_allocator() {}
    fftw_allocator(const fftw_allocator&) {}
    template <class U> 
    fftw_allocator(const fftw_allocator<U>&) {}
    ~fftw_allocator() {}
    pointer address(reference x) const { return &x; }
    const_pointer address(const_reference x) const { return x; }

    pointer allocate(size_type n, const_pointer = 0)
        {
            void* p = fftw_malloc(n * sizeof(T));
            if (!p) {
                throw std::bad_alloc();
            }
            return static_cast<pointer>(p);
        }

    void deallocate(pointer p, size_type)
        {
            fftw_free(p);
        }

    size_type max_size() const
        { 
            return static_cast<size_type>(-1) / sizeof(T);
        }

    void construct(pointer p, const value_type& x)
        { 
            new(p) value_type(x); 
        }

    void destroy(pointer p)
        {
            p->~value_type();
        }

private:
    void operator=(const fftw_allocator&);
};


template<> class fftw_allocator<void>
{
    typedef void        value_type;
    typedef void*       pointer;
    typedef const void* const_pointer;

    template <class U> 
    struct rebind { typedef fftw_allocator<U> other; };
};


template <class T>
inline bool operator==(const fftw_allocator<T>&,  const fftw_allocator<T>&)
{
    return true;
}

template <class T>
inline bool operator!=(const fftw_allocator<T>&, 
                       const fftw_allocator<T>&)
{
    return false;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 25/41: comm-schedule.c
// RELATIVE PATH: dfft/comm-schedule.c
////////////////////////////////////////////////////////////////////////////////

#include <stdbool.h>

#include "comm-schedule.h"

#ifdef DEBUG
static bool debug = true;
#else
static bool debug = false;
#endif


static void print_schedule(comm_schedule_t *schedule)
{
    int global_self;
    int self;
    MPI_Aint lb;
    MPI_Aint extent;
    
    MPI_Comm_rank(MPI_COMM_WORLD, &global_self);
    MPI_Comm_rank(schedule->comm, &self);
    MPI_Type_get_extent(schedule->type, &lb, &extent);

    fprintf(stderr,
            "%d: schedule=%p, comm=%p, "
            "type=%p(lb=%ld, extent=%ld), count=%d, %d %s %d\n",
            global_self,
            schedule,
            (void *) schedule->comm,
            (void *) schedule->type,
            (long) lb,
            (long) extent,
            schedule->count,
            self,
            schedule->direction == COMM_SCHEDULE_SEND ? " -> " : " <- ",
            schedule->peer);
}            


comm_schedule_t *comm_schedule_append(comm_schedule_t *schedule,
                                      MPI_Comm comm,
                                      int peer,
                                      int direction,
                                      void *addr,
                                      MPI_Datatype type,
                                      int count)
{
    comm_schedule_t *new_schedule;

    new_schedule = (comm_schedule_t *) malloc(sizeof(comm_schedule_t));
    if (!new_schedule) {
        perror("out of memory");
    }
    new_schedule->next = NULL;
    new_schedule->comm = comm;
    new_schedule->peer = peer;
    new_schedule->direction = direction;
    new_schedule->addr = addr;
    MPI_Type_dup(type, &new_schedule->type);
    new_schedule->count = count;
    new_schedule->req = MPI_REQUEST_NULL;

    if (schedule == NULL) {
        schedule = new_schedule;
    } else {
        comm_schedule_t *p = schedule;
        while (p->next) {
            p = p->next;
        }
        p->next = new_schedule;
    }

    return schedule;
}


comm_schedule_t *comm_schedule_prepend(comm_schedule_t *schedule,
                                       MPI_Comm comm,
                                       int peer,
                                       int direction,
                                       void *addr,
                                       MPI_Datatype type,
                                       int count)
{
    comm_schedule_t *new_schedule;

    new_schedule = (comm_schedule_t *) malloc(sizeof(comm_schedule_t));
    if (!new_schedule) {
        perror("out of memory");
    }
    new_schedule->next = schedule;
    new_schedule->comm = comm;
    new_schedule->peer = peer;
    new_schedule->direction = direction;
    new_schedule->addr = addr;
    MPI_Type_dup(type, &new_schedule->type);
    new_schedule->count = count;
    new_schedule->req = MPI_REQUEST_NULL;
    return new_schedule;
}


void comm_schedule_free(comm_schedule_t *schedule)
{
    while (schedule) {
        comm_schedule_t *s = schedule->next;
        MPI_Type_free(&schedule->type);
        free(schedule);
        schedule = s;
    }
}


void comm_schedule_start(comm_schedule_t *schedule)
{
    for (comm_schedule_t *s = schedule; s; s = s->next) {
        if (debug) {
            print_schedule(s);
        }
        if (s->direction == COMM_SCHEDULE_SEND) {
            MPI_Isend(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
        } else if (s->direction == COMM_SCHEDULE_RECV) {
            MPI_Irecv(s->addr, s->count, s->type, s->peer, 0, s->comm, &s->req);
        } else {
            perror("unknown direction in communication schedule");
        }
    }
}


void comm_schedule_progress(comm_schedule_t *schedule)
{
    for (comm_schedule_t *s = schedule; s; s = s->next) {
        int flag;
        MPI_Test(&s->req, &flag, MPI_STATUS_IGNORE);
    }
}


void comm_schedule_wait(comm_schedule_t *schedule)
{
    MPI_Request array_of_requests[256];
    int i;
    
    i = 0;
    for (comm_schedule_t *s = schedule; s; s = s->next) {
        array_of_requests[i] = s -> req;
        i = i + 1;
    }

    MPI_Waitall( i, array_of_requests, MPI_STATUSES_IGNORE );

    //for (comm_schedule_t *s = schedule; s; s = s->next) {
    //    MPI_Wait(&s->req, MPI_STATUS_IGNORE);
    //}
}


void comm_schedule_execute(comm_schedule_t *schedule)
{
    comm_schedule_start(schedule);
    comm_schedule_wait(schedule);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 26/41: comm-schedule.h
// RELATIVE PATH: dfft/comm-schedule.h
////////////////////////////////////////////////////////////////////////////////

///
// A communication schedule is a list of sends and recvs to execute.
//
// See test-comm-schedule.c for an example of use.
///

#ifndef COMM_SCHEDULE_H
#define COMM_SCHEDULE_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

///
// eunumeration of directions (send or recv) in a communication schedule
///
enum { COMM_SCHEDULE_SEND = 1, COMM_SCHEDULE_RECV = 2 };

///
// descriptor for a communication schedule
//   next       descriptor for the next item in the schedule
//   addr       the base address for this item
//   type       MPI datatype for this item
//   comm       MPI communicator for this item
//   peer       the rank of my peer for this item
//   direction  send or recv
//   count      number of MPI datatypes to send for this item
///
typedef struct comm_schedule_t comm_schedule_t;
struct comm_schedule_t {
    comm_schedule_t *next;
    void *addr;
    MPI_Datatype type;
    MPI_Comm comm;
    MPI_Request req;
    int peer;
    int direction;
    int count;
};

///
// append a new item to a communication schedule
///
comm_schedule_t *comm_schedule_append(comm_schedule_t *schedule,
                                      MPI_Comm comm,
                                      int peer,
                                      int direction,
                                      void *addr,
                                      MPI_Datatype type,
                                      int count);

///
// prepend a new item to a communication schedule
///
comm_schedule_t *comm_schedule_prepend(comm_schedule_t *schedule,
                                       MPI_Comm comm,
                                       int peer,
                                       int direction,
                                       void *addr,
                                       MPI_Datatype type,
                                       int count);

///
// start execution of a communication schedule
///
void comm_schedule_start(comm_schedule_t *schedule);

///
// progress an already started communication schedule
///
void comm_schedule_progress(comm_schedule_t *schedule);

///
// wait for completion of a communication schedule
///
void comm_schedule_wait(comm_schedule_t *schedule);

///
// execute a communication schedule
///
void comm_schedule_execute(comm_schedule_t *schedule);

///
// delete a communication schedule
///
void comm_schedule_free(comm_schedule_t *schedule);

#ifdef __cplusplus
}
#endif

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 27/41: complex-type.h
// RELATIVE PATH: dfft/complex-type.h
////////////////////////////////////////////////////////////////////////////////

// Compatibility file for C99 and C++ complex.  This header
// can be included by either C99 or ANSI C++ programs to
// allow complex arithmetic to be written in a common subset.
// Note that overloads for both the real and complex math
// functions are available after this header has been
// included.

#ifndef COMPLEX_TYPE_H
#define COMPLEX_TYPE_H

#ifdef __cplusplus

#include <cmath>
#include <complex>

typedef std::complex<double> complex_t;

#define I complex_t(0.0, 1.0)

#else

#include <complex.h>
#include <math.h>

typedef double complex complex_t;

#define complex_t(r,i) ((double)(r) + ((double)(i)) * I)

#define real(x) creal(x)
#define imag(x) cimag(x)
#define abs(x) fabs(x)
#define arg(x) carg(x)

#endif  // #ifdef __cplusplus

#endif  // #ifndef COMPLEX_TYPE_H



////////////////////////////////////////////////////////////////////////////////
// FILE 28/41: cross.hpp
// RELATIVE PATH: dfft/cross.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef CROSS_HPP
#define CROSS_HPP

#include "complex-type.h"

#ifdef FFTW3
#include <fftw3-mpi.h>
#else
#include <fftw_mpi.h>
#endif

#include <algorithm>
#include <vector>

#include "allocator.hpp"
#include "distribution.hpp"
#include "solver.hpp"

#include <string.h>

// pgCC doesn't yet play well with C99 constructs, so...
#ifdef __PGI__
extern "C" long int lrint(double x);
#endif

#define FFTW_ADDR(X) reinterpret_cast<fftw_complex*>(&(X)[0])

class CrossBase : public Distribution {

public:

  // methods



  CrossBase()
  {
  }



  CrossBase(MPI_Comm comm, int ng)
    : Distribution(comm, ng)
  {
    std::vector<int> n;
    n.assign(3, ng);
    initialize(comm, n);
  }



  CrossBase(MPI_Comm comm, std::vector<int> const & n)
    : Distribution(comm, n)
  {
    initialize(comm, n);
  }


  
  virtual ~CrossBase()
  {
#ifdef FFTW3
    fftw_destroy_plan(m_plan_f);
    fftw_destroy_plan(m_plan_b);
#else
    fftwnd_mpi_destroy_plan(m_plan_f);
    fftwnd_mpi_destroy_plan(m_plan_b);
#endif
  }
  


  // solve interfaces



  //NOT SURE I DID THIS CORRECTLY FOR FFTW2 -- ADRIAN
  void forward(complex_t const *rho1, complex_t const *rho2)
  {

    //forward rho1
#ifdef FFTW3
    distribution_3_to_1(rho1, &m_buf1[0], &m_d);            // rho1 --> buf1
    fftw_execute(m_plan_f);                                 // buf1 --> buf2
#else
    distribution_3_to_1(rho1, &m_buf2[0], &m_d);            // rho1 --> buf2
    fftwnd_mpi(m_plan_f, 1,   FFTW_ADDR(m_buf2), FFTW_ADDR(m_buf3),
	       FFTW_NORMAL_ORDER);                          // buf2 --> buf3
#endif

    //copy transformed rho1 (in buf2) to a safe place (buf3)
    memcpy( &m_buf3[0], &m_buf2[0], local_size()*sizeof(complex_t) );

    //forward rho2
#ifdef FFTW3
    distribution_3_to_1(rho2, &m_buf1[0], &m_d);            // rho2 --> buf1
    fftw_execute(m_plan_f);                                 // buf1 --> buf2
#else
    distribution_3_to_1(rho2, &m_buf2[0], &m_d);            // rho2 --> buf2
    fftwnd_mpi(m_plan_f, 1,   FFTW_ADDR(m_buf2), FFTW_ADDR(m_buf3),
                       FFTW_NORMAL_ORDER);                  // buf2 --> buf3
#endif
  }



  void backward_xi(complex_t *phi) 
  {
    //now, transformed rho1 in buf3, transformed rho2 in buf2
    //need intermediate result in buf1
    for(int i=0; i<local_size(); i++) {
      m_buf1[i] = m_buf2[i] * conj(m_buf3[i]);
    }

    //it would be nice to set (0,0,0) mode to 0
    int index = 0;
    for (int local_k0 = 0; local_k0 < local_ng_1d(0); ++local_k0) {
      int k0 = local_k0 + self_1d(0) * local_ng_1d(0);
      for (int k1 = 0; k1 < local_ng_1d(1); ++k1) {
	for (int k2 = 0; k2 < local_ng_1d(2); ++k2) {
	  if(k0 == 0 && k1==0 && k2==0) {
	    m_buf1[index] *= 0.0;
	  }
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }

#ifdef FFTW3
    fftw_execute(m_plan_b);                                 // buf1 --> buf3
    distribution_1_to_3(&m_buf3[0], phi, &m_d);             // buf3 --> phi
#else
    fftwnd_mpi(m_plan_b, 1,
	       (fftw_complex *) &m_buf1[0],
	       (fftw_complex *) &m_buf3[0],
	       FFTW_NORMAL_ORDER);                           // buf1 -->buf1
    distribution_1_to_3(&m_buf1[0], phi, &m_d);              // buf3 --> phi
#endif
  }


  
  // interfaces for std::vector


  
  void forward(std::vector<complex_t> const & rho1,
	       std::vector<complex_t> const & rho2)
  {
    forward(&rho1[0], &rho2[0]);
  }



  void backward_xi(std::vector<complex_t> & phi)
  {
    backward_xi(&phi[0]);
  }



  // analysis interfaces
    ///
  // calculate the k-space power spectrum
  //   P(modk) = Sum { |rho(k)|^2 : |k| = modk, k <- [0, ng / 2)^3, periodically extended }
  ///
  void power_spectrum(std::vector<double> & power)
  {
    std::vector<complex_t, fftw_allocator<complex_t> > const & rho1 = m_buf3;
    std::vector<complex_t, fftw_allocator<complex_t> > const & rho2 = m_buf2;
    std::vector<int> ksq;
    std::vector<double> weight;
    int ng = m_d.n[0];
    double volume = 1.0 * ng * ng * ng; 
    
    // cache periodic ksq
    ksq.resize(ng);
    double ksq_max = 0;
    for (int k = 0; k < ng / 2; ++k) {
      ksq[k] = k * k;
      ksq_max = max(ksq_max, ksq[k]);
      ksq[k + ng / 2] = (k - ng / 2) * (k - ng / 2);
      ksq_max = max(ksq_max, ksq[k + ng / 2]);
    }
    long modk_max = lrint(sqrt(3 * ksq_max)); // round to nearest integer
    
    // calculate power spectrum
    power.resize(modk_max + 1);
    power.assign(modk_max + 1, 0.0);
    weight.resize(modk_max + 1);
    weight.assign(modk_max + 1, 0.0);
    int index = 0;
    for (int local_k0 = 0; local_k0 < local_ng_1d(0); ++local_k0) {
      int k0 = local_k0 + self_1d(0) * local_ng_1d(0);
      double ksq0 = ksq[k0];
      for (int k1 = 0; k1 < local_ng_1d(1); ++k1) {
	double ksq1 = ksq[k1];
	for (int k2 = 0; k2 < local_ng_1d(2); ++k2) {
	  double ksq2 = ksq[k2];
	  // round to nearest integer
	  long modk = lrint(sqrt(ksq0 + ksq1 + ksq2));
	  power[modk] += real(rho1[index] * conj(rho2[index]));
	  weight[modk] += volume;
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
    
    // accumulate across processors
    MPI_Allreduce(MPI_IN_PLACE, &power[0], power.size(), MPI_DOUBLE, MPI_SUM, cart_1d());
    MPI_Allreduce(MPI_IN_PLACE, &weight[0], weight.size(), MPI_DOUBLE, MPI_SUM, cart_1d());
    
    //make sure we don't divide by zero
    for(int i = 0; i < weight.size(); ++i) {
      weight[i] += 1.0 * (weight[i] < 1.0);
    }
    
    // scale power by weight
    std::transform(power.begin(), power.end(), weight.begin(), power.begin(), std::divides<double>());
  }
  


  ///
  // General initialization
  ///
  void initialize(MPI_Comm comm, std::vector<int> n, bool transposed_order = false)
  {
    int flags_f;
    int flags_b;
    
    distribution_init(comm, &n[0], &n[0], &m_d, false);
    distribution_assert_commensurate(&m_d);
#ifdef FFTW3
    fftw_mpi_init();
#endif
    m_buf1.resize(local_size());
    m_buf2.resize(local_size());
    m_buf3.resize(local_size());
    
    // create plan for forward and backward DFT's
    flags_f = flags_b = FFTW_ESTIMATE;
#ifdef FFTW3
    if (transposed_order) {
      flags_f |= FFTW_MPI_TRANSPOSED_OUT;
      flags_b |= FFTW_MPI_TRANSPOSED_IN;
    }
    m_plan_f = fftw_mpi_plan_dft_3d(n[0], n[1], n[2],
				    FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf2),
				    comm, FFTW_FORWARD, flags_f);
    m_plan_b = fftw_mpi_plan_dft_3d(n[0], n[1], n[2],
				    FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf3),
				    comm, FFTW_BACKWARD, flags_b);
#else
    m_plan_f = fftw3d_mpi_create_plan(comm, n[0], n[1], n[2], FFTW_FORWARD, flags_f);
    m_plan_b = fftw3d_mpi_create_plan(comm, n[0], n[1], n[2], FFTW_BACKWARD, flags_b);
#endif
  }



protected:
    double max(double a, double b) { return a > b ? a : b; }
    std::vector<complex_t, fftw_allocator<complex_t> > m_buf1;
    std::vector<complex_t, fftw_allocator<complex_t> > m_buf2;
    std::vector<complex_t, fftw_allocator<complex_t> > m_buf3;
#ifdef FFTW3
    fftw_plan m_plan_f;
    fftw_plan m_plan_b;
#else
    fftwnd_mpi_plan m_plan_f;
    fftwnd_mpi_plan m_plan_b;
#endif
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 29/41: cycle.h
// RELATIVE PATH: dfft/cycle.h
////////////////////////////////////////////////////////////////////////////////

/*
 * Copyright (c) 2003, 2007-8 Matteo Frigo
 * Copyright (c) 2003, 2007-8 Massachusetts Institute of Technology
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND
 * NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 */


/* machine-dependent cycle counters code. Needs to be inlined. */

/***************************************************************************/
/* To use the cycle counters in your code, simply #include "cycle.h" (this
   file), and then use the functions/macros:

                 ticks getticks(void);

   ticks is an opaque typedef defined below, representing the current time.
   You extract the elapsed time between two calls to gettick() via:

                 double elapsed(ticks t1, ticks t0);

   which returns a double-precision variable in arbitrary units.  You
   are not expected to convert this into human units like seconds; it
   is intended only for *comparisons* of time intervals.

   (In order to use some of the OS-dependent timer routines like
   Solaris' gethrtime, you need to paste the autoconf snippet below
   into your configure.ac file and #include "config.h" before cycle.h,
   or define the relevant macros manually if you are not using autoconf.)
*/

/***************************************************************************/
/* This file uses macros like HAVE_GETHRTIME that are assumed to be
   defined according to whether the corresponding function/type/header
   is available on your system.  The necessary macros are most
   conveniently defined if you are using GNU autoconf, via the tests:
   
   dnl ---------------------------------------------------------------------

   AC_C_INLINE
   AC_HEADER_TIME
   AC_CHECK_HEADERS([sys/time.h c_asm.h intrinsics.h mach/mach_time.h])

   AC_CHECK_TYPE([hrtime_t],[AC_DEFINE(HAVE_HRTIME_T, 1, [Define to 1 if hrtime_t is defined in <sys/time.h>])],,[#if HAVE_SYS_TIME_H
#include <sys/time.h>
#endif])

   AC_CHECK_FUNCS([gethrtime read_real_time time_base_to_time clock_gettime mach_absolute_time])

   dnl Cray UNICOS _rtc() (real-time clock) intrinsic
   AC_MSG_CHECKING([for _rtc intrinsic])
   rtc_ok=yes
   AC_TRY_LINK([#ifdef HAVE_INTRINSICS_H
#include <intrinsics.h>
#endif], [_rtc()], [AC_DEFINE(HAVE__RTC,1,[Define if you have the UNICOS _rtc() intrinsic.])], [rtc_ok=no])
   AC_MSG_RESULT($rtc_ok)

   dnl ---------------------------------------------------------------------
*/

/***************************************************************************/

#if TIME_WITH_SYS_TIME
# include <sys/time.h>
# include <time.h>
#else
# if HAVE_SYS_TIME_H
#  include <sys/time.h>
# else
#  include <time.h>
# endif
#endif

#define INLINE_ELAPSED(INL) static INL double elapsed(ticks t1, ticks t0) \
{									  \
     return (double)t1 - (double)t0;					  \
}

/*----------------------------------------------------------------*/
/* Solaris */
#if defined(HAVE_GETHRTIME) && defined(HAVE_HRTIME_T) && !defined(HAVE_TICK_COUNTER)
typedef hrtime_t ticks;

#define getticks gethrtime

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/* AIX v. 4+ routines to read the real-time clock or time-base register */
#if defined(HAVE_READ_REAL_TIME) && defined(HAVE_TIME_BASE_TO_TIME) && !defined(HAVE_TICK_COUNTER)
typedef timebasestruct_t ticks;

static __inline ticks getticks(void)
{
     ticks t;
     read_real_time(&t, TIMEBASE_SZ);
     return t;
}

static __inline double elapsed(ticks t1, ticks t0) /* time in nanoseconds */
{
     time_base_to_time(&t1, TIMEBASE_SZ);
     time_base_to_time(&t0, TIMEBASE_SZ);
     return (((double)t1.tb_high - (double)t0.tb_high) * 1.0e9 + 
	     ((double)t1.tb_low - (double)t0.tb_low));
}

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/*
 * PowerPC ``cycle'' counter using the time base register.
 */
#if ((((defined(__GNUC__) && (defined(__powerpc__) || defined(__ppc__))) || (defined(__MWERKS__) && defined(macintosh)))) || (defined(__IBM_GCC_ASM) && (defined(__powerpc__) || defined(__ppc__))))  && !defined(HAVE_TICK_COUNTER)
typedef unsigned long long ticks;

static __inline__ ticks getticks(void)
{
     unsigned int tbl, tbu0, tbu1;

     do {
	  __asm__ __volatile__ ("mftbu %0" : "=r"(tbu0));
	  __asm__ __volatile__ ("mftb %0" : "=r"(tbl));
	  __asm__ __volatile__ ("mftbu %0" : "=r"(tbu1));
     } while (tbu0 != tbu1);

     return (((unsigned long long)tbu0) << 32) | tbl;
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif

/* MacOS/Mach (Darwin) time-base register interface (unlike UpTime,
   from Carbon, requires no additional libraries to be linked). */
#if defined(HAVE_MACH_ABSOLUTE_TIME) && defined(HAVE_MACH_MACH_TIME_H) && !defined(HAVE_TICK_COUNTER)
#include <mach/mach_time.h>
typedef uint64_t ticks;
#define getticks mach_absolute_time
INLINE_ELAPSED(__inline__)
#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/*
 * Pentium cycle counter 
 */
#if (defined(__GNUC__) || defined(__ICC)) && defined(__i386__)  && !defined(HAVE_TICK_COUNTER)
typedef unsigned long long ticks;

static __inline__ ticks getticks(void)
{
     ticks ret;

     __asm__ __volatile__("rdtsc": "=A" (ret));
     /* no input, nothing else clobbered */
     return ret;
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#define TIME_MIN 5000.0   /* unreliable pentium IV cycle counter */
#endif

/* Visual C++ -- thanks to Morten Nissov for his help with this */
#if _MSC_VER >= 1200 && _M_IX86 >= 500 && !defined(HAVE_TICK_COUNTER)
#include <windows.h>
typedef LARGE_INTEGER ticks;
#define RDTSC __asm __emit 0fh __asm __emit 031h /* hack for VC++ 5.0 */

static __inline ticks getticks(void)
{
     ticks retval;

     __asm {
	  RDTSC
	  mov retval.HighPart, edx
	  mov retval.LowPart, eax
     }
     return retval;
}

static __inline double elapsed(ticks t1, ticks t0)
{  
     return (double)t1.QuadPart - (double)t0.QuadPart;
}  

#define HAVE_TICK_COUNTER
#define TIME_MIN 5000.0   /* unreliable pentium IV cycle counter */
#endif

/*----------------------------------------------------------------*/
/*
 * X86-64 cycle counter
 */
#if (defined(__GNUC__) || defined(__ICC) || defined(__SUNPRO_C)) && defined(__x86_64__)  && !defined(HAVE_TICK_COUNTER)
typedef unsigned long long ticks;

static __inline__ ticks getticks(void)
{
     unsigned a, d; 
     asm volatile("rdtsc" : "=a" (a), "=d" (d)); 
     return ((ticks)a) | (((ticks)d) << 32); 
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif

/* PGI compiler, courtesy Cristiano Calonaci, Andrea Tarsi, & Roberto Gori.
   NOTE: this code will fail to link unless you use the -Masmkeyword compiler
   option (grrr). */
#if defined(__PGI) && defined(__x86_64__) && !defined(HAVE_TICK_COUNTER) 
typedef unsigned long long ticks;
static ticks getticks(void)
{
    asm(" rdtsc; shl    $0x20,%rdx; mov    %eax,%eax; or     %rdx,%rax;    ");
}
INLINE_ELAPSED(__inline__)
#define HAVE_TICK_COUNTER
#endif

/* Visual C++, courtesy of Dirk Michaelis */
#if _MSC_VER >= 1400 && (defined(_M_AMD64) || defined(_M_X64)) && !defined(HAVE_TICK_COUNTER)

#include <intrin.h>
#pragma intrinsic(__rdtsc)
typedef unsigned __int64 ticks;
#define getticks __rdtsc
INLINE_ELAPSED(__inline)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/*
 * IA64 cycle counter
 */

/* intel's icc/ecc compiler */
#if (defined(__EDG_VERSION) || defined(__ECC)) && defined(__ia64__) && !defined(HAVE_TICK_COUNTER)
typedef unsigned long ticks;
#include <ia64intrin.h>

static __inline__ ticks getticks(void)
{
     return __getReg(_IA64_REG_AR_ITC);
}
 
INLINE_ELAPSED(__inline__)
 
#define HAVE_TICK_COUNTER
#endif

/* gcc */
#if defined(__GNUC__) && defined(__ia64__) && !defined(HAVE_TICK_COUNTER)
typedef unsigned long ticks;

static __inline__ ticks getticks(void)
{
     ticks ret;

     __asm__ __volatile__ ("mov %0=ar.itc" : "=r"(ret));
     return ret;
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif

/* HP/UX IA64 compiler, courtesy Teresa L. Johnson: */
#if defined(__hpux) && defined(__ia64) && !defined(HAVE_TICK_COUNTER)
#include <machine/sys/inline.h>
typedef unsigned long ticks;

static inline ticks getticks(void)
{
     ticks ret;

     ret = _Asm_mov_from_ar (_AREG_ITC);
     return ret;
}

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif

/* Microsoft Visual C++ */
#if defined(_MSC_VER) && defined(_M_IA64) && !defined(HAVE_TICK_COUNTER)
typedef unsigned __int64 ticks;

#  ifdef __cplusplus
extern "C"
#  endif
ticks __getReg(int whichReg);
#pragma intrinsic(__getReg)

static __inline ticks getticks(void)
{
     volatile ticks temp;
     temp = __getReg(3116);
     return temp;
}

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/*
 * PA-RISC cycle counter 
 */
#if defined(__hppa__) || defined(__hppa) && !defined(HAVE_TICK_COUNTER)
typedef unsigned long ticks;

#  ifdef __GNUC__
static __inline__ ticks getticks(void)
{
     ticks ret;

     __asm__ __volatile__("mfctl 16, %0": "=r" (ret));
     /* no input, nothing else clobbered */
     return ret;
}
#  else
#  include <machine/inline.h>
static inline unsigned long getticks(void)
{
     register ticks ret;
     _MFCTL(16, ret);
     return ret;
}
#  endif

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/* S390, courtesy of James Treacy */
#if defined(__GNUC__) && defined(__s390__) && !defined(HAVE_TICK_COUNTER)
typedef unsigned long long ticks;

static __inline__ ticks getticks(void)
{
     ticks cycles;
     __asm__("stck 0(%0)" : : "a" (&(cycles)) : "memory", "cc");
     return cycles;
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif
/*----------------------------------------------------------------*/
#if defined(__GNUC__) && defined(__alpha__) && !defined(HAVE_TICK_COUNTER)
/*
 * The 32-bit cycle counter on alpha overflows pretty quickly, 
 * unfortunately.  A 1GHz machine overflows in 4 seconds.
 */
typedef unsigned int ticks;

static __inline__ ticks getticks(void)
{
     unsigned long cc;
     __asm__ __volatile__ ("rpcc %0" : "=r"(cc));
     return (cc & 0xFFFFFFFF);
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
#if defined(__GNUC__) && defined(__sparc_v9__) && !defined(HAVE_TICK_COUNTER)
typedef unsigned long ticks;

static __inline__ ticks getticks(void)
{
     ticks ret;
     __asm__ __volatile__("rd %%tick, %0" : "=r" (ret));
     return ret;
}

INLINE_ELAPSED(__inline__)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
#if (defined(__DECC) || defined(__DECCXX)) && defined(__alpha) && defined(HAVE_C_ASM_H) && !defined(HAVE_TICK_COUNTER)
#  include <c_asm.h>
typedef unsigned int ticks;

static __inline ticks getticks(void)
{
     unsigned long cc;
     cc = asm("rpcc %v0");
     return (cc & 0xFFFFFFFF);
}

INLINE_ELAPSED(__inline)

#define HAVE_TICK_COUNTER
#endif
/*----------------------------------------------------------------*/
/* SGI/Irix */
#if defined(HAVE_CLOCK_GETTIME) && defined(CLOCK_SGI_CYCLE) && !defined(HAVE_TICK_COUNTER)
typedef struct timespec ticks;

static inline ticks getticks(void)
{
     struct timespec t;
     clock_gettime(CLOCK_SGI_CYCLE, &t);
     return t;
}

static inline double elapsed(ticks t1, ticks t0)
{
     return ((double)t1.tv_sec - (double)t0.tv_sec) * 1.0E9 +
	  ((double)t1.tv_nsec - (double)t0.tv_nsec);
}
#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/* Cray UNICOS _rtc() intrinsic function */
#if defined(HAVE__RTC) && !defined(HAVE_TICK_COUNTER)
#ifdef HAVE_INTRINSICS_H
#  include <intrinsics.h>
#endif

typedef long long ticks;

#define getticks _rtc

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif

/*----------------------------------------------------------------*/
/* MIPS ZBus */
#if HAVE_MIPS_ZBUS_TIMER
#if defined(__mips__) && !defined(HAVE_TICK_COUNTER)
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>

typedef uint64_t ticks;

static inline ticks getticks(void)
{
  static uint64_t* addr = 0;

  if (addr == 0)
  {
    uint32_t rq_addr = 0x10030000;
    int fd;
    int pgsize;

    pgsize = getpagesize();
    fd = open ("/dev/mem", O_RDONLY | O_SYNC, 0);
    if (fd < 0) {
      perror("open");
      return NULL;
    }
    addr = mmap(0, pgsize, PROT_READ, MAP_SHARED, fd, rq_addr);
    close(fd);
    if (addr == (uint64_t *)-1) {
      perror("mmap");
      return NULL;
    }
  }

  return *addr;
}

INLINE_ELAPSED(inline)

#define HAVE_TICK_COUNTER
#endif
#endif /* HAVE_MIPS_ZBUS_TIMER */




////////////////////////////////////////////////////////////////////////////////
// FILE 30/41: dfft.hpp
// RELATIVE PATH: dfft/dfft.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef DFFT_HPP
#define DFFT_HPP

///
// Distributed FFT
//
// This is a high-level interface providing FFT's on 3-d data
// distribution.  The same data distribution (partition) is assumed in
// both x and k space and is determined by the underlying Distribution
// class.
///

#include <vector>

#include "complex-type.h"

#ifdef FFTW3
#include <fftw3-mpi.h>
#else
#include <fftw_mpi.h>
#endif

#include "allocator.hpp"
#include "distribution.hpp"

#define FFTW_ADDR(X) reinterpret_cast<fftw_complex *>(&(X)[0])

class Dfft : public Distribution {

public:
    
    Dfft()
        : Distribution()
        {
        }

    Dfft(MPI_Comm comm, int ng, bool transposed_order = false)
        : Distribution(comm, ng)
        {
            std::vector<int> n;
            n.assign(3, ng);
            initialize(comm, &n[0], transposed_order);
        }

    Dfft(MPI_Comm comm, std::vector<int> const & n, bool transposed_order = false)
        : Distribution(comm, n)
        {
            initialize(comm, &n[0], transposed_order);
        }

    Dfft(MPI_Comm comm, int const n[], bool transposed_order = false)
        : Distribution(comm, n)
        {
            initialize(comm, n, transposed_order);
        }

    ~Dfft()
        {
#ifdef FFTW3
            fftw_destroy_plan(m_plan_f);
            fftw_destroy_plan(m_plan_b);
#else
            fftwnd_mpi_destroy_plan(m_plan_f);
            fftwnd_mpi_destroy_plan(m_plan_b);
#endif
        }

    void initialize(MPI_Comm comm, int const n[], bool transposed_order)
        {
            int padding[3] = { 0, 0, 0 };
            int flags_f;
            int flags_b;

#ifdef FFTW3
            fftw_mpi_init();
#endif
            distribution_init(comm, n, padding, &m_d, false);
            distribution_assert_commensurate(&m_d);

            m_buf1.resize(local_size());
            m_buf2.resize(local_size());

            // create plan for forward and backward DFT's
            flags_f = flags_b = FFTW_ESTIMATE;
#ifdef FFTW3
            if (transposed_order) {
                flags_f |= FFTW_MPI_TRANSPOSED_OUT;
                flags_b |= FFTW_MPI_TRANSPOSED_IN;
            }
            m_plan_f = fftw_mpi_plan_dft_3d(n[0], n[1], n[2], FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf2),
                                            comm, FFTW_FORWARD, flags_f);
            m_plan_b = fftw_mpi_plan_dft_3d(n[0], n[1], n[2], FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf2),
                                            comm, FFTW_BACKWARD, flags_b);
#else
            m_plan_f = fftw3d_mpi_create_plan(comm, n[0], n[1], n[2], FFTW_FORWARD, flags_f);
            m_plan_b = fftw3d_mpi_create_plan(comm, n[0], n[1], n[2], FFTW_BACKWARD, flags_b);
#endif
        }

    ///
    // Forward transform
    ///
    void forward(double const *in, complex_t *out)
        {
            complexify(in, &m_buf2[0], m_buf2.size());              // in   --> buf2
            distribution_3_to_1(&m_buf2[0], &m_buf1[0], &m_d);      // buf2 --> buf1
#ifdef FFTW3
            fftw_execute(m_plan_f);                                 // buf1 --> buf2
            distribution_1_to_3(&m_buf2[0], out, &m_d);             // buf2 --> out
#else
            fftwnd_mpi(m_plan_f, 1,
                       (fftw_complex *) &m_buf1[0],
                       (fftw_complex *) &m_buf2[0],
                       FFTW_NORMAL_ORDER);                          // buf1 -->buf1
            distribution_1_to_3(&m_buf1[0], out, &m_d);             // buf1 --> out
#endif
        }

    void forward(complex_t const *in, complex_t *out)
        {
            distribution_3_to_1(in, &m_buf1[0], &m_d);              // in --> buf1
#ifdef FFTW3
            fftw_execute(m_plan_f);                                 // buf1 --> buf2
            distribution_1_to_3(&m_buf2[0], out, &m_d);             // buf2 --> out
#else
            fftwnd_mpi(m_plan_f, 1,
                       (fftw_complex *) &m_buf1[0],
                       (fftw_complex *) &m_buf2[0],
                       FFTW_NORMAL_ORDER);                          // buf1 -->buf1
            distribution_1_to_3(&m_buf1[0], out, &m_d);             // buf1 --> out
#endif
        }

    void forward(std::vector<double> const & in, std::vector<complex_t> & out)
        {
            forward(&in[0], &out[0]);
        }

    void forward(std::vector<complex_t> const & in, std::vector<complex_t> & out)
        {
            forward(&in[0], &out[0]);
        }

    ///
    // Backward transform
    ///
    void backward(complex_t const *in, double *out)
        {
#ifdef FFTW3
            distribution_3_to_1(in, &m_buf1[0], &m_d);              // in --> buf1
            fftw_execute(m_plan_f);                                 // buf1 --> buf2
#else
            distribution_3_to_1(in, &m_buf1[0], &m_d);              // in --> buf2
            fftwnd_mpi(m_plan_f, 1,
                       (fftw_complex *) &m_buf2[0],
                       (fftw_complex *) &m_buf1[0],
                       FFTW_NORMAL_ORDER);                          // buf2 -->buf2
#endif
            distribution_1_to_3(&m_buf2[0], &m_buf1[0], &m_d);      // buf2 --> buf1
            decomplexify(&m_buf1[0], out, m_buf1.size());           // buf1 --> out
        }

    void backward(complex_t const *in, complex_t *out)
        {
#ifdef FFTW3
            distribution_3_to_1(in, &m_buf1[0], &m_d);              // in --> buf1
            fftw_execute(m_plan_f);                                 // buf1 --> buf2
#else
            distribution_3_to_1(in, &m_buf1[0], &m_d);              // in --> buf2
            fftwnd_mpi(m_plan_f, 1,
                       (fftw_complex *) &m_buf2[0],
                       (fftw_complex *) &m_buf1[0],
                       FFTW_NORMAL_ORDER);                          // buf2 -->buf2
#endif
            distribution_1_to_3(&m_buf2[0], out, &m_d);             // buf2 --> out
        }

    void backward(std::vector<complex_t> const & in, std::vector<double> & out)
        {
            backward(&in[0], &out[0]);
        }

    void backward(std::vector<complex_t> const & in, std::vector<complex_t> & out)
        {
            backward(&in[0], &out[0]);
        }

private:

    void complexify(double const *r, complex_t *z, size_t size)
        {
            for (size_t i = 0; i < size; ++i) {
                z[i] = r[i];
            }
        }

    void decomplexify(complex_t const *z, double *r, size_t size)
        {
            for (size_t i = 0; i < size; ++i) {
                r[i] = real(z[i]);
            }
        }

    std::vector<complex_t, fftw_allocator<complex_t> > m_buf1;
    std::vector<complex_t, fftw_allocator<complex_t> > m_buf2;
#ifdef FFTW3
    fftw_plan m_plan_f;
    fftw_plan m_plan_b;
#else
    fftwnd_mpi_plan m_plan_f;
    fftwnd_mpi_plan m_plan_b;
#endif
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 31/41: dims.c
// RELATIVE PATH: dfft/dims.c
////////////////////////////////////////////////////////////////////////////////

#include "dims.h"
#include <assert.h>

#define DIMENSION 3

static int dims_init=0;
static int dims_dims[DIMENSION] = {0,0,0};

int MY_Dims_init_3D(int nnodes, int ndim, int *dims) {
  int i, tmp_nnodes=1;

  assert(ndim == DIMENSION);

  tmp_nnodes = 1;
  for(i=0; i<ndim; i++) {
    dims_dims[i] = dims[i];
    tmp_nnodes *= dims[i];
  }

  assert(tmp_nnodes = nnodes);

  dims_init = 1;

  return 0;
}

int MY_Dims_create_3D(int nnodes, int ndim, int *dims) {
  int i, ret=0;

  assert(ndim == DIMENSION);
  assert(dims[0] == 0);
  assert(dims[1] == 0);
  assert(dims[2] == 0);

  if(dims_init == 0)
#ifndef USE_SERIAL_COSMO
    ret = MPI_Dims_create(nnodes, ndim, dims);
#else
    ret = -1;
#endif
  else {
    for(i=0; i<ndim; i++)
      dims[i] = dims_dims[i];
  }

  return ret;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 32/41: dims.h
// RELATIVE PATH: dfft/dims.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DIMS_H
#define DIMS_H

#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

int MY_Dims_init_3D(int nnodes, int ndim, int *dims);
int MY_Dims_create_3D(int nnodes, int ndim, int *dims);

#ifdef __cplusplus
}
#endif

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 33/41: distribution.c
// RELATIVE PATH: dfft/distribution.c
////////////////////////////////////////////////////////////////////////////////

#include <assert.h>
#include <mpi.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

#include "comm-schedule.h"
#include "complex-type.h"
#include "distribution.h"
#include "bigchunk.h"
#include "dims.h"

#ifndef USE_SLAB_WORKAROUND
#define USE_SLAB_WORKAROUND 0
#endif

enum {
  REDISTRIBUTE_1_TO_3,
  REDISTRIBUTE_3_TO_1,
  REDISTRIBUTE_2_TO_3,
  REDISTRIBUTE_3_TO_2
};

//#define DEBUG_CONDITION (self == 0 || self == 1)
#define DEBUG_CONDITION false

// return comma or period depending on position in a list
static inline char separator(int i, int n)
{
  return i == (n - 1) ? '.' : ',';
}


//Go from rank of processor to its cartesian coords, and vica versa. 
//Assumes the ranks increment in the z dimension then y then x.
void Coord_cube(int myrank, 
		int coord[], 
		distribution_t *d)
{
  coord[0]=myrank/(d->process_topology_3.nproc[1]*d->process_topology_3.nproc[2]);
  coord[1]=(myrank%(d->process_topology_3.nproc[1]*d->process_topology_3.nproc[2]))/(d->process_topology_3.nproc[2]);
  coord[2]=(myrank%(d->process_topology_3.nproc[1]*d->process_topology_3.nproc[2]))%(d->process_topology_3.nproc[2]);
  return;
}

void Rank_cube(int * myrank, 
	       int coord[], 
	       distribution_t *d)
{
  *myrank = coord[2] + (d->process_topology_3.nproc[2])*(coord[1] + d->process_topology_3.nproc[1]*coord[0]);
  return;
}


/*
  The subsequent member functions are used to look up and ranks of x,y, and z 
  pencils from their coordinates, and vica versa.
  The ordering of the ranks is such that pencils will be going through cubes 
  with the same rank sequencially. (since the cubes ranks are already 
  determined and can not be changed, these routines figure out which ranks 
  the pencils should be assigned so that there is no communication hangs.)
*/
void Coord_x_pencils(int myrank, 
		     int coord[], 
		     distribution_t *d)
{
  // asserts only one processor in x_direction
  assert(d->process_topology_2_x.nproc[0] == 1);
  //since x_pencils only have one processor in the x_direction.
  coord[0]=0;
  int num_pen_in_cube_col=d->process_topology_2_x.nproc[1]/d->process_topology_3.nproc[1];
  int num_pen_in_cube_row=d->process_topology_2_x.nproc[2]/d->process_topology_3.nproc[2];
  int num_cubes=(d->process_topology_3.nproc[2]*d->process_topology_3.nproc[1]);
  
/*
  the x_pencil ranks increment in each cube sequencially, after reaching the 
  last cube the second slot in the first cube is the next rank, and then the 
  process repeats. num_repeats, is the number of times this repetition had to 
  have occured to increment to the current rank.
*/
  int num_repeats=myrank/(num_cubes);
  
  //now subtract the difference of how many repetitions, to find the lowest 
  //rank in the cube it resides. 
  int low_rank=myrank-num_repeats*num_cubes;
  
  //find the y and z coords of the low_rank, then adjust coords for ranks 
  //that repeated around the cube.
  coord[1] = (low_rank/d->process_topology_3.nproc[2])*num_pen_in_cube_col 
    + num_repeats%num_pen_in_cube_col;
  coord[2] = (low_rank%d->process_topology_3.nproc[2])*num_pen_in_cube_row + num_repeats/num_pen_in_cube_col;
    
  return;
}

void Rank_x_pencils(int * myrank, 
		    int coord[], 
		    distribution_t *d)
{
  int num_pen_in_cube_col=d->process_topology_2_x.nproc[1]/d->process_topology_3.nproc[1];
  int num_pen_in_cube_row=d->process_topology_2_x.nproc[2]/d->process_topology_3.nproc[2];
  if(num_pen_in_cube_col == 0)
    fprintf(stderr,"num_cube_col%d ", 
	    d->process_topology_2_x.nproc[1]/d->process_topology_3.nproc[1]);
  if(num_pen_in_cube_row ==0)
    fprintf(stderr,"num_cube_row%d ", d->process_topology_3.nproc[2]);
  assert(num_pen_in_cube_col !=0 && num_pen_in_cube_row !=0);
  int alpha = coord[1]%num_pen_in_cube_col;
  int num_cubes = (d->process_topology_3.nproc[2]*d->process_topology_3.nproc[1]);
  int beta = coord[2]%num_pen_in_cube_row;
  *myrank = (alpha*num_cubes) 
    + ((coord[1]/num_pen_in_cube_col)*d->process_topology_3.nproc[2]) 
    + (beta*(num_cubes)*num_pen_in_cube_col) + coord[2]/num_pen_in_cube_row;
  return;
}

void Coord_y_pencils(int myrank, 
		     int coord[], 
		     distribution_t *d)
{
  // asserts only one processor in y_direction
  assert(d->process_topology_2_y.nproc[1] == 1);
  //since y_pencils only have one processor in the y_direction.
  coord[1] = 0;
  int num_pen_in_cube_row = d->process_topology_2_y.nproc[2]/d->process_topology_3.nproc[2];
  int alpha = myrank%(d->process_topology_2_y.nproc[2]);
  coord[0] = myrank/d->process_topology_2_y.nproc[2];
  
  coord[2] = (alpha/d->process_topology_3.nproc[2]) 
    + (alpha%d->process_topology_3.nproc[2])*num_pen_in_cube_row;
  
  return;
}

void Rank_y_pencils(int * myrank, 
		    int coord[], 
		    distribution_t *d)
{
  int num_pen_in_cube_col = d->process_topology_2_y.nproc[0]/d->process_topology_3.nproc[0];
  int num_pen_in_cube_row = d->process_topology_2_y.nproc[2]/d->process_topology_3.nproc[2];
  //WHY ARE THESE COMMENTED OUT?
  //if(num_pen_in_cube_col ==0)fprintf(stderr,"num_cube_col%d ", d->process_topology_2_y.nproc[1]/d->process_topology_3.nproc[1]);
  //if(num_pen_in_cube_row ==0)fprintf(stderr,"num_cube_row%d ", d->process_topology_3.nproc[2]);
  assert(num_pen_in_cube_col !=0 && num_pen_in_cube_row !=0);
  int beta = coord[2]%num_pen_in_cube_row;
  *myrank = coord[0]*d->process_topology_2_y.nproc[2] 
    + beta*d->process_topology_3.nproc[2] 
    + coord[2]/num_pen_in_cube_row;
  return;
}

void Coord_z_pencils(int myrank, 
		     int coord[], 
		     distribution_t *d)
{
  // asserts only one processor in z_direction
  assert(d->process_topology_2_z.nproc[2] == 1);
  //since z_pencils only have one processor in the z_direction.
  coord[2] = 0;
  int num_pen_in_cube_col = d->process_topology_2_z.nproc[1]/d->process_topology_3.nproc[1];
  int num_pen_in_cube_row = d->process_topology_2_z.nproc[0]/d->process_topology_3.nproc[0];
  int num_pen_in_cube = d->process_topology_3.nproc[2];
  int alpha = myrank/(d->process_topology_2_z.nproc[1]*num_pen_in_cube_row);
  coord[0] = alpha*num_pen_in_cube_row + (myrank%num_pen_in_cube)/num_pen_in_cube_col;
  coord[1] = ((myrank%(d->process_topology_2_z.nproc[1]*num_pen_in_cube_row))/num_pen_in_cube)*num_pen_in_cube_col + myrank%num_pen_in_cube_col;
  
  return;
}

void Rank_z_pencils(int * myrank, 
		    int coord[], 
		    distribution_t *d)
{
  int num_pen_in_cube_col = d->process_topology_2_z.nproc[1]/d->process_topology_3.nproc[1];
  int num_pen_in_cube_row = d->process_topology_2_z.nproc[0]/d->process_topology_3.nproc[0];
  int num_pen_in_cube = d->process_topology_3.nproc[2];
  if(num_pen_in_cube_col == 0)
    fprintf(stderr,"num_cube_col%d ", 
	    d->process_topology_2_z.nproc[1]/d->process_topology_3.nproc[1]);
  if(num_pen_in_cube_row == 0)
    fprintf(stderr,"num_cube_row%d ", d->process_topology_3.nproc[2]);
  assert(num_pen_in_cube_col !=0 && num_pen_in_cube_row !=0);
  int alpha = coord[1]%num_pen_in_cube_col;
  int beta = coord[0]%num_pen_in_cube_row;
  *myrank = alpha 
    + ((coord[1]/num_pen_in_cube_col)*num_pen_in_cube) 
    + (beta*num_pen_in_cube_col) 
    + (coord[0]/num_pen_in_cube_row)*d->process_topology_2_z.nproc[1]*num_pen_in_cube_row;
  return;
}


// create 1-, 2- and 3-d cartesian data distributions comm MPI Communicator
void distribution_init(MPI_Comm comm, 
		       const int n[], 
		       const int n_padded[], 
		       distribution_t *d, bool debug)
{
/* 
   As of 09/06/2011 The MPI function MPI_Dims_create is used to come up with 
   the most evenly distributed number of processors for the 3d distribution. 
   Since this can actually vary between machines, we should later write our own
   prime factorization function that does that for us. For the 2d distribution 
   pencils, Dims_create is also used, but the code then checks if the pencils 
   it outputs fits inside the 3d cuboids that were created. If it does not, it 
   tries swapping the dimensions of the pencils, and if they still do not fit, 
   it takes the 3d cubes dimensions of processors (np1,np2,np3) and (for 
   Z-pencils for example) makes pencils of the form (np1*np3,np2,1), or 
   (np1,np2*np3,1) which fit inside the cubes. However, even then, it is not 
   ensured that this will work since for example, if np1*np3 is bigger then 
   the number of points in one dimension (Ng) then there are not enough points 
   for each processor to have at least one point in that dimension. So the code
   checks this and asserts three variables check_x_dims check_y_dims, and 
   check_z_dims, which will assert if these kinda errors happen (as well as 
   checking errors coming from picking the total number of processors and Ng 
   in a way where the cubes will not fit for any orientation (like 100 procs 
   and Ng=101!)). Curretly the fix to these errors is to pick better values 
   for Ng and the total number of processors that work, however when we do 
   have our own prime factorization method, then that method could also make 
   pencils that fit inside the proper distribution (and we would not need so 
   many checks). In the mean time, to pick these "better" values for Ng, the 
   user should pick values such that: Ng % np1, Ng % np2, and Ng % np3 all 
   equal zero, and that np1*np2, np2*np3, and np3*np1 are all less then Ng.
   (in other words, the cubes created fit inside the number of grid points, 
   and the number of pencils created is not more then the number of points 
   in a dimension (Ng)).
*/
  int nproc;//num_processors
  int self; //rank
  int ndim = 3;
  int period[3];

  MPI_Comm_rank(comm, &self);
  MPI_Comm_size(comm, &nproc);

  if (!self) 
    printf("Initializing redistribution using a %s layout on %d ranks.\n",
#ifdef PENCIL
"pencil"
#else
"slab"
#endif
	   ,nproc);

  d->debug = debug;
  for (int i = 0; i < 3; ++i) {
    d->n[i] = n[i];
    d->padding[i] = n_padded[i] - n[i];
  }



  // set up process grid with 1d decomposition (SLABs)
  d->process_topology_1.nproc[0] = 0;
  d->process_topology_1.nproc[1] = 1; // don't distribute outer dimensions
  d->process_topology_1.nproc[2] = 1; // don't distribute outer dimensions
  period[0] = period[1] = period[2] = 1;
  //process_topology_1.nproc is filled with number of processors in each dim
  MPI_Dims_create(nproc, ndim, d->process_topology_1.nproc); 

  if(self == 0) {
    printf("distribution 1D: [%d:%d:%d]\n",
	   d->process_topology_1.nproc[0],
	   d->process_topology_1.nproc[1],
	   d->process_topology_1.nproc[2]);
    fflush(stdout);
  }

  if (d->debug && 0 == self) {
    fprintf(stderr, "Process grids:\n");
    fprintf(stderr, "  1d: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", 
	      d->process_topology_1.nproc[i], 
	      separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  //creates the new communicator
  MPI_Cart_create(comm, ndim, d->process_topology_1.nproc, period, 0, 
		  &d->process_topology_1.cart);
  //gets .self (is coordinate)
  MPI_Cart_get(d->process_topology_1.cart, ndim, d->process_topology_1.nproc, 
	       d->process_topology_1.period, d->process_topology_1.self);
  //calculates the local dimensions (number of points in each dimension)
  d->process_topology_1.n[0] = n[0] / d->process_topology_1.nproc[0];
  d->process_topology_1.n[1] = n[1] / d->process_topology_1.nproc[1];
  d->process_topology_1.n[2] = n[2] / d->process_topology_1.nproc[2];
  


  // set up process grid with 3d decomposition (CUBE)
  d->process_topology_3.nproc[0] = 0;
  d->process_topology_3.nproc[1] = 0;
  d->process_topology_3.nproc[2] = 0;
  period[0] = period[1] = period[2] = 1;
  //MPI_Dims_create(nproc, ndim, d->process_topology_3.nproc);
  MY_Dims_create_3D(nproc, ndim, d->process_topology_3.nproc);

  if(self == 0) {
    printf("distribution 3D: [%d:%d:%d]\n",
	   d->process_topology_3.nproc[0],
	   d->process_topology_3.nproc[1],
	   d->process_topology_3.nproc[2]);
    fflush(stdout);
  }
  
  if (d->debug && 0 == self) {
    fprintf(stderr, "  3d: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", 
	      d->process_topology_3.nproc[i], 
	      separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }

  MPI_Cart_create(comm, ndim, d->process_topology_3.nproc, period, 0, 
		  &d->process_topology_3.cart);
  //finds cartesian coordinate of this current rank
  Coord_cube(self,d->process_topology_3.self,d);

  if(debug){
/*
  this debug statment checks to see if the way coordinates found by 
  calculation matchs MPI's coord system (MPI might differ between machines 
  so this is why the code calculates the coord system itself, however with 
  debug on, can check if it matches MPI(even tho it is not enforced to match 
  it.)).
*/
    int prev_coord[3];
    prev_coord[0]=d->process_topology_3.self[0];
    prev_coord[1]=d->process_topology_3.self[1];
    prev_coord[2]=d->process_topology_3.self[2];
    MPI_Cart_get(d->process_topology_3.cart, ndim, 
		 d->process_topology_3.nproc, 
		 d->process_topology_3.period, 
		 d->process_topology_3.self);
    for(int i=0; i < 3; i++)
      if(prev_coord[i] != d->process_topology_3.self[i])
	abort();
  }
  assert(n[0]%d->process_topology_3.nproc[0] == 0);
  assert(n[0]%d->process_topology_3.nproc[1] == 0);
  assert(n[0]%d->process_topology_3.nproc[2] == 0);
  
  //set local dimensions
  d->process_topology_3.n[0] = n[0] / d->process_topology_3.nproc[0];
  d->process_topology_3.n[1] = n[1] / d->process_topology_3.nproc[1];
  d->process_topology_3.n[2] = n[2] / d->process_topology_3.nproc[2];



  // set up process grid with 2d decomposition (z_PENCILs )
  d->process_topology_2_z.nproc[0] = 0;
  d->process_topology_2_z.nproc[1] = 0;
  d->process_topology_2_z.nproc[2] = 1; // don't distribute outer dimension 
  period[0] = period[1] = period[2] = 1;
  MPI_Dims_create(nproc, ndim, d->process_topology_2_z.nproc);
  d->process_topology_2_z.n[0] = n[0] / d->process_topology_2_z.nproc[0];
  d->process_topology_2_z.n[1] = n[1] / d->process_topology_2_z.nproc[1];
  d->process_topology_2_z.n[2] = n[2] / d->process_topology_2_z.nproc[2];
  //variable used to ensure that pencils created fit inside the cuboids, 
  //if not the code will assert out.
  bool check_z_dims=false; 
  if(d->process_topology_2_z.n[0] != 0 
     && d->process_topology_2_z.n[1] != 0 
     && d->process_topology_2_z.n[2] != 0)
  {// protects from dividing by zero.
    check_z_dims = ((d->process_topology_3.n[0]) % (d->process_topology_2_z.n[0]) == 0) 
      && ((d->process_topology_3.n[1]) % (d->process_topology_2_z.n[1]) == 0) 
      && (n[0] % (d->process_topology_2_z.nproc[0]) == 0) 
      && (n[0] % (d->process_topology_2_z.nproc[1]) == 0);
    
    if(self==0 && debug && !check_z_dims)
      fprintf(stderr,"Need to fix Z PENCILS z_procs(%d,%d,%d) 3d.ns(%d,%d,%d) 2d_z.ns(%d,%d,%d).... \n", 
	      d->process_topology_2_z.nproc[0],
	      d->process_topology_2_z.nproc[1],
	      d->process_topology_2_z.nproc[2],
	      d->process_topology_3.n[0],
	      d->process_topology_3.n[1],
	      d->process_topology_3.n[2],
	      d->process_topology_2_z.n[0],
	      d->process_topology_2_z.n[1],
	      d->process_topology_2_z.n[2]);
   
    //try swaping pencil dimensions if current setup pencil dimensions dont 
    //fit inside the cubes.
    if(!(check_z_dims) 
       && ((d->process_topology_3.n[0]) % (d->process_topology_2_z.n[1]) == 0) 
       && ((d->process_topology_3.n[1]) % (d->process_topology_2_z.n[0]) == 0))
    {

      if(self==0 && debug)
	fprintf(stderr,"Swaping Z pencils in initialization  (%d,%d,%d).... \n", 
		d->process_topology_2_z.nproc[0],
		d->process_topology_2_z.nproc[1],
		d->process_topology_2_z.nproc[2]);
      int temp=d->process_topology_2_z.nproc[0];
      d->process_topology_2_z.nproc[0] = d->process_topology_2_z.nproc[1];
      d->process_topology_2_z.nproc[1] = temp;
      d->process_topology_2_z.nproc[2] = d->process_topology_2_z.nproc[2];
      
      d->process_topology_2_z.n[0] = n[0] / d->process_topology_2_z.nproc[0];
      d->process_topology_2_z.n[1] = n[1] / d->process_topology_2_z.nproc[1];
      d->process_topology_2_z.n[2] = n[2] / d->process_topology_2_z.nproc[2];
      check_z_dims = ((d->process_topology_3.n[0]) % (d->process_topology_2_z.n[0]) == 0) 
	&& ((d->process_topology_3.n[1]) % (d->process_topology_2_z.n[1]) == 0)
	&& (n[0] % (d->process_topology_2_z.nproc[0]) == 0) 
	&& (n[0] % (d->process_topology_2_z.nproc[1]) == 0);
    }
  } else {
    check_z_dims=false;
  }
  /*
    if that did not work, make a pencil that does if inside the 3d cuboids by 
    taking the cuboids dimensions (np1,np2,np3) and making pencils 
    (np1,np2*np3,1), or (np1*np3,np2,1) on the most evenly distributed 
    dimensions
  */
  if(!check_z_dims){
    if(self==0 && debug)
      fprintf(stderr,"MAKING Z PENCILS FIT zprocs(%d,%d,%d) z.ns(%d,%d,%d).... \n", 
	      d->process_topology_2_z.nproc[0],
	      d->process_topology_2_z.nproc[1],
	      d->process_topology_2_z.nproc[2],
	      d->process_topology_2_z.n[0],
	      d->process_topology_2_z.n[1],
	      d->process_topology_2_z.n[2]);
    
    d->process_topology_2_z.nproc[2]=1;
    if(d->process_topology_3.n[0]>d->process_topology_3.n[1])
    {
      d->process_topology_2_z.nproc[1]=d->process_topology_3.nproc[1]*d->process_topology_3.nproc[2];
      d->process_topology_2_z.nproc[0]=d->process_topology_3.nproc[0];
      if((n[0] % (d->process_topology_2_z.nproc[0]) != 0) 
	 || (n[0] % (d->process_topology_2_z.nproc[1]) != 0))
      {
	d->process_topology_2_z.nproc[0]=d->process_topology_3.nproc[0]*d->process_topology_3.nproc[2];
	d->process_topology_2_z.nproc[1]=d->process_topology_3.nproc[1];
      }
    } else {
      d->process_topology_2_z.nproc[0]=d->process_topology_3.nproc[0]*d->process_topology_3.nproc[2];
      d->process_topology_2_z.nproc[1]=d->process_topology_3.nproc[1];
      if((n[0] % (d->process_topology_2_z.nproc[0]) != 0) 
	 || (n[0] % (d->process_topology_2_z.nproc[1]) != 0))
      {
	d->process_topology_2_z.nproc[1]=d->process_topology_3.nproc[1]*d->process_topology_3.nproc[2];
	d->process_topology_2_z.nproc[0]=d->process_topology_3.nproc[0];
      }
    }
    d->process_topology_2_z.n[0] = n[0] / d->process_topology_2_z.nproc[0];
    d->process_topology_2_z.n[1] = n[1] / d->process_topology_2_z.nproc[1];
    d->process_topology_2_z.n[2] = n[2] / d->process_topology_2_z.nproc[2];
    if(self==0 && debug)
      fprintf(stderr,"MAKING Z PENCILS FIT AFTER zprocs(%d,%d,%d) z.ns(%d,%d,%d)...\n", 
	      d->process_topology_2_z.nproc[0],
	      d->process_topology_2_z.nproc[1],
	      d->process_topology_2_z.nproc[2],
	      d->process_topology_2_z.n[0],
	      d->process_topology_2_z.n[1],
	      d->process_topology_2_z.n[2]);
    if(d->process_topology_2_z.n[0] != 0 
       && d->process_topology_2_z.n[1] != 0 
       && d->process_topology_2_z.n[2] != 0)
    {// protects from dividing by zero.
      check_z_dims=((d->process_topology_3.n[0]) % (d->process_topology_2_z.n[0]) == 0) 
	&& ((d->process_topology_3.n[1]) % (d->process_topology_2_z.n[1]) == 0)
	&& (n[0] % (d->process_topology_2_z.nproc[0]) == 0) 
	&& (n[0] % (d->process_topology_2_z.nproc[1]) == 0);
    } else {
      check_z_dims=false;
    }
  }
    
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_z: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", 
	      d->process_topology_2_z.nproc[i], 
	      separator(i, ndim));
    }
    fprintf(stderr, "\n");
  } 
  if(!check_z_dims && debug && (self==0)){
    FILE * outfile;
    outfile= fopen("error.data","a");
    fprintf(outfile,"Z DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",
	    d->process_topology_2_z.nproc[0],
	    d->process_topology_2_z.nproc[1],
	    d->process_topology_2_z.nproc[2], 
	    d->process_topology_3.nproc[0],
	    d->process_topology_3.nproc[1],
	    d->process_topology_3.nproc[2]);
  }
  assert(check_z_dims);
/*
  if this happends, it is because the dimensions were chosen incorrectly. 
  Either to many processors for the number of points in one dimenison (could 
  not do at least 1 point per processor), or the methods above could 
  not make a distribution of pencils that fit in the cubiods, which would 
  happen if the user gave numbers that wouldent work (we require the number 
  of processors in each dimension of the cuboid must be modulo the number of 
  points in that dimension, otherwise, this error will happen).
*/
  MPI_Cart_create(comm, 
		  ndim, 
		  d->process_topology_2_z.nproc, 
		  period, 
		  0, 
		  &d->process_topology_2_z.cart);
  //find the cartesian coord of the current rank (for the z_pencil)
  Coord_z_pencils(self,d->process_topology_2_z.self,d);

  if(self == 0) {
    printf("distribution 2z: [%d:%d:%d]\n",
	   d->process_topology_2_z.nproc[0],
	   d->process_topology_2_z.nproc[1],
	   d->process_topology_2_z.nproc[2]);
    fflush(stdout);
  }



  // set up process grid with 2d decomposition (x_PENCILs)
  d->process_topology_2_x.nproc[0] = 1; // don't distribute outer dimension
  d->process_topology_2_x.nproc[1] = 0;
  d->process_topology_2_x.nproc[2] = 0;
  period[0] = period[1] = period[2] = 1;
  MPI_Dims_create(nproc, ndim, d->process_topology_2_x.nproc);
  d->process_topology_2_x.n[0] = n[0] / d->process_topology_2_x.nproc[0];
  d->process_topology_2_x.n[1] = n[1] / d->process_topology_2_x.nproc[1];
  d->process_topology_2_x.n[2] = n[2] / d->process_topology_2_x.nproc[2];
  //variable used to ensure that pencils created fit inside the cuboids, 
  //if not the code will assert out.
  bool check_x_dims = false;
  if(d->process_topology_2_x.n[0] != 0 
     && d->process_topology_2_x.n[1] != 0 
     && d->process_topology_2_x.n[2] != 0)
  {// protects from dividing by zero.
    check_x_dims = ((d->process_topology_3.n[2]) % (d->process_topology_2_x.n[2]) == 0) 
      && ((d->process_topology_3.n[1]) % (d->process_topology_2_x.n[1]) == 0) 
      && (n[0] % (d->process_topology_2_x.nproc[2]) == 0) 
      && (n[0] % (d->process_topology_2_x.nproc[0]) == 0);
    if(self==0 && debug && !check_x_dims)
      fprintf(stderr,"Need to fix X PENCILS x_procs(%d,%d,%d) 3d.ns(%d,%d,%d) 2d_x.ns(%d,%d,%d)...\n", 
	      d->process_topology_2_x.nproc[0],
	      d->process_topology_2_x.nproc[1],
	      d->process_topology_2_x.nproc[2],
	      d->process_topology_3.n[0],
	      d->process_topology_3.n[1],
	      d->process_topology_3.n[2],
	      d->process_topology_2_x.n[0],
	      d->process_topology_2_x.n[1],
	      d->process_topology_2_x.n[2]);

    //try swaping pencil dimensions if current setup does not have pencils 
    //that fit inside cubes.
    if(!(check_x_dims) 
       && ((d->process_topology_3.n[2]) % (d->process_topology_2_x.n[1]) == 0) 
       && ((d->process_topology_3.n[1]) % (d->process_topology_2_x.n[2]) == 0))
    {
      if(self==0 && debug)
	fprintf(stderr,"Swaping X pencils in initialization .... \n");
      d->process_topology_2_x.nproc[0] = d->process_topology_2_x.nproc[0];
      int temp = d->process_topology_2_x.nproc[1];
      d->process_topology_2_x.nproc[1] = d->process_topology_2_x.nproc[2];
      d->process_topology_2_x.nproc[2] = temp;
   
      d->process_topology_2_x.n[0] = n[0] / d->process_topology_2_x.nproc[0];
      d->process_topology_2_x.n[1] = n[1] / d->process_topology_2_x.nproc[1];
      d->process_topology_2_x.n[2] = n[2] / d->process_topology_2_x.nproc[2];
      check_x_dims = ((d->process_topology_3.n[2]) % (d->process_topology_2_x.n[2]) == 0) 
	&& ((d->process_topology_3.n[1]) % (d->process_topology_2_x.n[1]) == 0)
	&& (n[0] % (d->process_topology_2_x.nproc[2]) == 0) 
	&& (n[0] % (d->process_topology_2_x.nproc[0]) == 0);
    } 
  } else{
    check_x_dims=false;
  }
  /*
    if that did not work, make a pencil that does by taking the cuboid 
    (np1,np2,np3) and making pencils of the form (1,np2*np1,np3) or 
    (1,np2*np1,np3) depending on the most even distribution it can.
  */
  if(!check_x_dims){
    if(self==0 && debug)
      fprintf(stderr,"MAKING X PENCILS FIT xprocs(%d,%d,%d) x.ns(%d,%d,%d)...\n",
	      d->process_topology_2_x.nproc[0],
	      d->process_topology_2_x.nproc[1],
	      d->process_topology_2_x.nproc[2],
	      d->process_topology_2_x.n[0],
	      d->process_topology_2_x.n[1],
	      d->process_topology_2_x.n[2]);

    d->process_topology_2_x.nproc[0] = 1;
    if(d->process_topology_3.nproc[2] > d->process_topology_3.nproc[1])
    {
      d->process_topology_2_x.nproc[1] = d->process_topology_3.nproc[1]*d->process_topology_3.nproc[0];
      d->process_topology_2_x.nproc[2] = d->process_topology_3.nproc[2];
      if((n[0] % (d->process_topology_2_x.nproc[2]) != 0) 
	 || (n[0] % (d->process_topology_2_x.nproc[0]) != 0))
      {
	d->process_topology_2_x.nproc[2]=d->process_topology_3.nproc[2]*d->process_topology_3.nproc[0];
	d->process_topology_2_x.nproc[1]=d->process_topology_3.nproc[1];
      }

    } else {
      d->process_topology_2_x.nproc[2] = d->process_topology_3.nproc[2]*d->process_topology_3.nproc[0];
      d->process_topology_2_x.nproc[1] = d->process_topology_3.nproc[1];
      if((n[0] % (d->process_topology_2_x.nproc[2]) != 0) 
	 || (n[0] % (d->process_topology_2_x.nproc[0]) != 0))
      {
	d->process_topology_2_x.nproc[1]=d->process_topology_3.nproc[1]*d->process_topology_3.nproc[0];
	d->process_topology_2_x.nproc[2]=d->process_topology_3.nproc[2];
      }
    }
    d->process_topology_2_x.n[0] = n[0] / d->process_topology_2_x.nproc[0];
    d->process_topology_2_x.n[1] = n[1] / d->process_topology_2_x.nproc[1];
    d->process_topology_2_x.n[2] = n[2] / d->process_topology_2_x.nproc[2];
    if(self==0 && debug)
      fprintf(stderr,"MAKING X PENCILS FIT AFTER xprocs(%d,%d,%d) x.ns(%d,%d,%d)...\n",
	      d->process_topology_2_x.nproc[0],
	      d->process_topology_2_x.nproc[1],
	      d->process_topology_2_x.nproc[2],
	      d->process_topology_2_x.n[0],
	      d->process_topology_2_x.n[1],
	      d->process_topology_2_x.n[2]);
    if(d->process_topology_2_x.n[0] != 0 
       && d->process_topology_2_x.n[1] != 0 
       && d->process_topology_2_x.n[2] != 0)
    {// protects from dividing by zero.
      check_x_dims = ((d->process_topology_3.n[2]) % (d->process_topology_2_x.n[2]) == 0) 
	&& ((d->process_topology_3.n[1]) % (d->process_topology_2_x.n[1]) == 0)
	&& (n[0] % (d->process_topology_2_x.nproc[2]) == 0) 
	&& (n[0] % (d->process_topology_2_x.nproc[0]) == 0);
    } else {
      check_x_dims=false;
    }  
  }
   
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_x: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", 
	      d->process_topology_2_x.nproc[i], 
	      separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  if(!check_x_dims && debug && (self==0)){
    FILE * outfile;
    outfile= fopen("error.data","a");
    fprintf(outfile,"X DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",
	    d->process_topology_2_x.nproc[0],
	    d->process_topology_2_x.nproc[1],
	    d->process_topology_2_x.nproc[2], 
	    d->process_topology_3.nproc[0],
	    d->process_topology_3.nproc[1],
	    d->process_topology_3.nproc[2]);
  }
  assert(check_x_dims);
/*
  if this happends, it is because the dimensions were chosen incorrectly. 
  Either to many processors for the number of points in one dimenison (could 
  not do at least 1 point per processor), or the methods above could not make 
  a distribution of pencils that fit in the cubiods, which would happen if the 
  user gave numbers that wouldent work (we require the number of processors in 
  each dimension of the cuboid must be modulo the number of points in that 
  dimension, otherwise, this error will happen).
*/
  MPI_Cart_create(comm, 
		  ndim, 
		  d->process_topology_2_x.nproc, 
		  period, 
		  0, 
		  &d->process_topology_2_x.cart);
  Coord_x_pencils(self, d->process_topology_2_x.self, d);

  if(self == 0) {
    printf("distribution 2x: [%d:%d:%d]\n",
	   d->process_topology_2_x.nproc[0],
	   d->process_topology_2_x.nproc[1],
	   d->process_topology_2_x.nproc[2]);
    fflush(stdout);
  }
  


  // set up process grid with 2d decomposition (y_PENCILs)
  d->process_topology_2_y.nproc[0] = 0;
  d->process_topology_2_y.nproc[1] = 1; // don't distribute outer dimension
  d->process_topology_2_y.nproc[2] = 0;
  period[0] = period[1] = period[2] = 1;
  MPI_Dims_create(nproc, ndim, d->process_topology_2_y.nproc);
  d->process_topology_2_y.n[0] = n[0] / d->process_topology_2_y.nproc[0];
  d->process_topology_2_y.n[1] = n[1] / d->process_topology_2_y.nproc[1];
  d->process_topology_2_y.n[2] = n[2] / d->process_topology_2_y.nproc[2];
  //variable used to ensure that pencils created fit inside the cuboids, 
  //if not the code will assert out.
  bool check_y_dims=false;
  if(d->process_topology_2_y.n[0] != 0 
     && d->process_topology_2_y.n[1] != 0 
     && d->process_topology_2_y.n[2] != 0)
  {// protects from dividing by zero.
    check_y_dims = (((d->process_topology_3.n[2]) % (d->process_topology_2_y.n[2]) == 0) 
		    && ((d->process_topology_3.n[0]) % (d->process_topology_2_y.n[0]) == 0) 
		    && (n[0] % (d->process_topology_2_y.nproc[2]) == 0) 
		    && (n[0] % (d->process_topology_2_y.nproc[0]) == 0));
    if(self==0 && debug && !check_y_dims)
      fprintf(stderr,"Need to fix Y PENCILS y_procs(%d,%d,%d) 3d.ns(%d,%d,%d) 2d_y.ns(%d,%d,%d)...\n",
	      d->process_topology_2_y.nproc[0],
	      d->process_topology_2_y.nproc[1],
	      d->process_topology_2_y.nproc[2],
	      d->process_topology_3.n[0],
	      d->process_topology_3.n[1],
	      d->process_topology_3.n[2],
	      d->process_topology_2_y.n[0],
	      d->process_topology_2_y.n[1],
	      d->process_topology_2_y.n[2]);
    //try swaping pencil dimensions if the current dimension of the pencils 
    //does not fit inside the cubes.
    if(!(check_y_dims) 
       && ((d->process_topology_3.n[2]) % (d->process_topology_2_y.n[0]) == 0) 
       && ((d->process_topology_3.n[0]) % (d->process_topology_2_y.n[2]) == 0))
    {
      if(self==0 && debug)
	fprintf(stderr,"Swaping Y pencils in initialization .... \n");
      
      int temp = d->process_topology_2_y.nproc[0];
      d->process_topology_2_y.nproc[0] = d->process_topology_2_y.nproc[2];
      d->process_topology_2_y.nproc[2] = temp;
      d->process_topology_2_y.nproc[1] = d->process_topology_2_y.nproc[1];
      
      d->process_topology_2_y.n[0] = n[0] / d->process_topology_2_y.nproc[0];
      d->process_topology_2_y.n[1] = n[1] / d->process_topology_2_y.nproc[1];
      d->process_topology_2_y.n[2] = n[2] / d->process_topology_2_y.nproc[2];
      check_y_dims = (((d->process_topology_3.n[2]) % (d->process_topology_2_y.n[2]) == 0) 
		      && ((d->process_topology_3.n[0]) % (d->process_topology_2_y.n[0]) == 0) 
		      && (n[0] % (d->process_topology_2_y.nproc[2]) == 0) 
		      && (n[0] % (d->process_topology_2_y.nproc[0]) == 0));
    }
  } else {
    check_y_dims = false;
  }
/*
  if that did not work, make a pencil that does by taking the cuboid 
  (np1,np2,np3) and making pencils of the form (np1,1,np3*np2) or 
  (np1*np2,1,np3) depending on the most even distribution it can.
*/
  if(!check_y_dims){
    if(self==0 && debug)
      fprintf(stderr,"MAKING Y PENCILS FIT yprocs(%d,%d,%d) y.ns(%d,%d,%d)...\n", 
	      d->process_topology_2_y.nproc[0],
	      d->process_topology_2_y.nproc[1],
	      d->process_topology_2_y.nproc[2],
	      d->process_topology_2_y.n[0],
	      d->process_topology_2_y.n[1],
	      d->process_topology_2_y.n[2]);
    
    d->process_topology_2_y.nproc[1]=1;
    if(d->process_topology_3.nproc[2] > d->process_topology_3.nproc[0])
    {
      d->process_topology_2_y.nproc[0] = d->process_topology_3.nproc[0]*d->process_topology_3.nproc[1];
      d->process_topology_2_y.nproc[2] = d->process_topology_3.nproc[2];
      if((n[0] % (d->process_topology_2_y.nproc[2]) != 0) 
	 || (n[0] % (d->process_topology_2_y.nproc[0]) != 0))
      {
	d->process_topology_2_y.nproc[2] = d->process_topology_3.nproc[2]*d->process_topology_3.nproc[1];
	d->process_topology_2_y.nproc[0] = d->process_topology_3.nproc[0];
      }
    } else {
      d->process_topology_2_y.nproc[2] = d->process_topology_3.nproc[2]*d->process_topology_3.nproc[1];
      d->process_topology_2_y.nproc[0] = d->process_topology_3.nproc[0];
      if((n[0] % (d->process_topology_2_y.nproc[2]) != 0) 
	 || (n[0] % (d->process_topology_2_y.nproc[0]) != 0))
      {
	d->process_topology_2_y.nproc[0] = d->process_topology_3.nproc[0]*d->process_topology_3.nproc[1];
	d->process_topology_2_y.nproc[2] = d->process_topology_3.nproc[2];
      }
    }
    
    d->process_topology_2_y.n[0] = n[0] / d->process_topology_2_y.nproc[0];
    d->process_topology_2_y.n[1] = n[1] / d->process_topology_2_y.nproc[1];
    d->process_topology_2_y.n[2] = n[2] / d->process_topology_2_y.nproc[2];
    if(self==0 && debug)
      fprintf(stderr,"MAKING Y PENCILS FIT AFTER yprocs(%d,%d,%d) y.ns(%d,%d,%d)...\n",
	      d->process_topology_2_y.nproc[0],
	      d->process_topology_2_y.nproc[1],
	      d->process_topology_2_y.nproc[2],
	      d->process_topology_2_y.n[0],
	      d->process_topology_2_y.n[1],
	      d->process_topology_2_y.n[2]);
    if(d->process_topology_2_y.n[0] != 0 && d->process_topology_2_y.n[1] != 0 
       && d->process_topology_2_y.n[2] != 0)
    {// protects from dividing by zero.
      check_y_dims = (((d->process_topology_3.n[2]) % (d->process_topology_2_y.n[2]) == 0) 
		      && ((d->process_topology_3.n[0]) % (d->process_topology_2_y.n[0]) == 0) 
		      && (n[0] % (d->process_topology_2_y.nproc[2]) == 0) 
		      && (n[0] % (d->process_topology_2_y.nproc[0]) == 0));
    } else {
      check_y_dims=false;
    }
  }
   
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_y: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", 
	      d->process_topology_2_y.nproc[i], 
	      separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  if(!check_y_dims && debug && (self==0)){
    FILE * outfile;
    outfile = fopen("error.data","a");
    fprintf(outfile,"Y DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",
	    d->process_topology_2_y.nproc[0],
	    d->process_topology_2_y.nproc[1],
	    d->process_topology_2_y.nproc[2], 
	    d->process_topology_3.nproc[0],
	    d->process_topology_3.nproc[1],
	    d->process_topology_3.nproc[2]);
  }
  assert(check_y_dims);
/*
  if this happends, it is because the dimensions were chosen incorrectly. 
  Either to many processors for the number of points in one dimenison (could 
  not do at least 1 point per processor), or the methods above could 
  not make a distribution of pencils that fit in the cubiods, which would 
  happen if the user gave numbers that wouldent work (we require the number of 
  processors in each dimension of the cuboid must be modulo the number of 
  points in that dimension, otherwise, this error will happen).
*/
  MPI_Cart_create(comm, 
		  ndim, 
		  d->process_topology_2_y.nproc, 
		  period, 
		  0, 
		  &d->process_topology_2_y.cart);
  //find the cartesian coord of the current rank (for the y_pencil)
  Coord_y_pencils(self,d->process_topology_2_y.self,d);

  if(self == 0) {
    printf("distribution 2y: [%d:%d:%d]\n",
	   d->process_topology_2_y.nproc[0],
	   d->process_topology_2_y.nproc[1],
	   d->process_topology_2_y.nproc[2]);
    fflush(stdout);
  }


  
  if (d->debug) {
    int myrank_cube;
    Rank_cube(&myrank_cube,d->process_topology_3.self,d);
    int myrank_x;
    Rank_x_pencils(&myrank_x,d->process_topology_2_x.self,d);
    int myrank_y;
    Rank_y_pencils(&myrank_y,d->process_topology_2_y.self,d);
    int myrank_z;
    Rank_z_pencils(&myrank_z,d->process_topology_2_z.self,d);
    if(myrank_z != self 
       || myrank_y != self 
       || myrank_x != self 
       || myrank_cube != self)
      abort(); //means ranks were calculated wrong.
    if (0 == self) {
      fprintf(stderr, "Process map:\n");
    }
    for (int p = 0; p < nproc; ++p) {
      MPI_Barrier(comm);
      if (p == self) {
	fprintf(stderr, "  %d: 1d = (%d, %d, %d), 2d_x = (%d, %d, %d) rank is= %d,2d_y = (%d, %d, %d) rank is= %d,2d_z = (%d, %d, %d) rank is= %d, 3d = (%d, %d, %d). rank is= %d\n",
		self,
		d->process_topology_1.self[0], 
		d->process_topology_1.self[1], 
		d->process_topology_1.self[2],
		d->process_topology_2_x.self[0], 
		d->process_topology_2_x.self[1], 
		d->process_topology_2_x.self[2],
		myrank_x,
		d->process_topology_2_y.self[0], 
		d->process_topology_2_y.self[1], 
		d->process_topology_2_y.self[2],
		myrank_y,
		d->process_topology_2_z.self[0], 
		d->process_topology_2_z.self[1], 
		d->process_topology_2_z.self[2],
		myrank_z,
		d->process_topology_3.self[0], 
		d->process_topology_3.self[1], 
		d->process_topology_3.self[2],
		myrank_cube);
      }
    }
  }

  //allocate size of buffers used to hold pencil chunks of data in the 
  //distribution routines for 3d to 1d and vica versa.
  int buff_z_chunk = d->process_topology_2_z.n[0]*d->process_topology_2_z.n[1]*d->process_topology_3.n[2];
  int buff_y_chunk = d->process_topology_2_y.n[0]*d->process_topology_2_y.n[2]*d->process_topology_3.n[1];
  int buff_x_chunk = d->process_topology_2_x.n[1]*d->process_topology_2_x.n[2]*d->process_topology_3.n[0];
  int buff_size = 0;
  if(buff_z_chunk > buff_y_chunk){
    buff_size=buff_z_chunk;
  } else {
    buff_size=buff_y_chunk;
  }
  if(buff_x_chunk > buff_size)
    buff_size = buff_x_chunk;
  
  d->d2_chunk=(complex_t *) bigchunk_malloc(sizeof(complex_t)*buff_size);
  d->d3_chunk=(complex_t *) bigchunk_malloc(sizeof(complex_t)*buff_size);
}



// create 1-, 2- and 3-d cartesian data distributions with explicitly
// provided dimension lists
void distribution_init_explicit(MPI_Comm comm, 
				const int n[], 
				const int n_padded[],
                                int nproc_1d[],
                                int nproc_2d_x[],
                                int nproc_2d_y[],
                                int nproc_2d_z[],
                                int nproc_3d[],
                                distribution_t *d, 
				bool debug)
{
  int nproc;
  int self;
  int ndim = 3;
  int period[3];
  
  MPI_Comm_rank(comm, &self);
  MPI_Comm_size(comm, &nproc);
  
  if (!self) printf("Initializing redistribution using a %s layout on %d ranks.\n",
#ifdef PENCIL
		    "pencil"
#else
		    "slab"
#endif
		    ,nproc);
  
  d->debug = debug;
  for (int i = 0; i < 3; ++i) {
    d->n[i] = n[i];
    d->padding[i] = n_padded[i] - n[i];
  }
  
  // check supplied dimension lists are valid
  assert(nproc_1d[0] == nproc);
  assert(nproc_1d[1] == 1);
  assert(nproc_1d[2] == 1);
  
  assert(nproc_2d_x[1] * nproc_2d_x[2] == nproc);
  assert(nproc_2d_x[0] == 1);
  
  assert(nproc_2d_y[0] * nproc_2d_y[2] == nproc);
  assert(nproc_2d_y[1] == 1);
  
  assert(nproc_2d_z[0] * nproc_2d_z[1] == nproc);
  assert(nproc_2d_z[2] == 1);
  
  assert(nproc_3d[0] * nproc_3d[1] * nproc_3d[2]== nproc);
  
  // set up process grid with 1d decomposition (SLABs)
  period[0] = period[1] = period[2] = 1;
  MPI_Cart_create(comm, ndim, nproc_1d, period, 0, &d->process_topology_1.cart);
  MPI_Cart_get(d->process_topology_1.cart, ndim, d->process_topology_1.nproc, d->process_topology_1.period, d->process_topology_1.self);
  d->process_topology_1.n[0] = n[0] / d->process_topology_1.nproc[0];
  d->process_topology_1.n[1] = n[1] / d->process_topology_1.nproc[1];
  d->process_topology_1.n[2] = n[2] / d->process_topology_1.nproc[2];
  if (d->debug && 0 == self) {
    fprintf(stderr, "Process grids:\n");
    fprintf(stderr, "  1d: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", d->process_topology_1.nproc[i], separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  
  // set up process grid with 3d decomposition (CUBE)
  period[0] = period[1] = period[2] = 1;
  MPI_Cart_create(comm, ndim, nproc_3d, period, 0, &d->process_topology_3.cart);
  Coord_cube(self,d->process_topology_3.self,d);
  if (d->debug && 0 == self) {
    fprintf(stderr, "  3d: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", d->process_topology_3.nproc[i], separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  if(debug){
    int prev_coord[3];
    prev_coord[0]=d->process_topology_3.self[0];
    prev_coord[1]=d->process_topology_3.self[1];
    prev_coord[2]=d->process_topology_3.self[2];
    MPI_Cart_get(d->process_topology_3.cart, ndim, d->process_topology_3.nproc, d->process_topology_3.period, d->process_topology_3.self);
    for(int i=0; i < 3; i++){
      if(prev_coord[i] != d->process_topology_3.self[i])abort();//Cube coordinates calculated wrong!
    }
  }
  d->process_topology_3.n[0] = n[0] / d->process_topology_3.nproc[0];
  d->process_topology_3.n[1] = n[1] / d->process_topology_3.nproc[1];
  d->process_topology_3.n[2] = n[2] / d->process_topology_3.nproc[2];
  
  // set up process grid with 2d_x decomposition (X dim Pencils)
  period[0] = period[1] = period[2] = 1;
  MPI_Cart_create(comm, ndim, nproc_2d_x, period, 0, &d->process_topology_2_x.cart);
  d->process_topology_2_x.nproc[0]=nproc_2d_x[0];
  d->process_topology_2_x.nproc[1]=nproc_2d_x[1];
  d->process_topology_2_x.nproc[2]=nproc_2d_x[2];
  d->process_topology_2_x.n[0] = n[0] / d->process_topology_2_x.nproc[0];
  d->process_topology_2_x.n[1] = n[1] / d->process_topology_2_x.nproc[1];
  d->process_topology_2_x.n[2] = n[2] / d->process_topology_2_x.nproc[2];
  
  bool check_x_dims=((d->process_topology_3.n[2]) % (d->process_topology_2_x.n[2]) == 0) && ((d->process_topology_3.n[1]) % (d->process_topology_2_x.n[1]) == 0) && (n[0] % (d->process_topology_2_x.nproc[2]) == 0) && (n[0] % (d->process_topology_2_x.nproc[0]) == 0);
  if(!check_x_dims && debug && (self==0)){
    FILE * outfile;
    outfile= fopen("error.data","a");
    fprintf(outfile,"X DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",d->process_topology_2_x.nproc[0],d->process_topology_2_x.nproc[1],d->process_topology_2_x.nproc[2], d->process_topology_3.nproc[0],d->process_topology_3.nproc[1],d->process_topology_3.nproc[2]);
  }
  assert(check_x_dims);//if this happends, it is because the dimensions were chosen incorrectly. Either to many processors for the number of points in one dimenison (could not do at least 1 point per processor), or the methods above could 
  //not make a distribution of pencils that fit in the cubiods, which would happen if the user gave numbers that wouldent work (we require the number of processors in each dimension of the cuboid must be modulo the number of points 
  //in that dimension, otherwise, this error will happen).
  Coord_x_pencils(self,d->process_topology_2_x.self,d);
  
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_x: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", d->process_topology_2_x.nproc[i], separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  
  // set up process grid with 2d_y decomposition (Y dim Pencils)
  period[0] = period[1] = period[2] = 1;
  MPI_Cart_create(comm, ndim, nproc_2d_y, period, 0, &d->process_topology_2_y.cart);
  d->process_topology_2_y.nproc[0]=nproc_2d_y[0];
  d->process_topology_2_y.nproc[1]=nproc_2d_y[1];
  d->process_topology_2_y.nproc[2]=nproc_2d_y[2];
  d->process_topology_2_y.n[0] = n[0] / d->process_topology_2_y.nproc[0];
  d->process_topology_2_y.n[1] = n[1] / d->process_topology_2_y.nproc[1];
  d->process_topology_2_y.n[2] = n[2] / d->process_topology_2_y.nproc[2];
  
  
  bool check_y_dims=(((d->process_topology_3.n[2]) % (d->process_topology_2_y.n[2]) == 0) && ((d->process_topology_3.n[0]) % (d->process_topology_2_y.n[0]) == 0) && (n[0] % (d->process_topology_2_y.nproc[2]) == 0) && (n[0] % (d->process_topology_2_y.nproc[0]) == 0));
  if(!check_y_dims && debug && (self==0)){
    FILE * outfile;
    outfile= fopen("error.data","a");
    fprintf(outfile,"Y DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",d->process_topology_2_y.nproc[0],d->process_topology_2_y.nproc[1],d->process_topology_2_y.nproc[2], d->process_topology_3.nproc[0],d->process_topology_3.nproc[1],d->process_topology_3.nproc[2]);
  }
  assert(check_y_dims);//if this happends, it is because the dimensions were chosen incorrectly. Either to many processors for the number of points in one dimenison (could not do at least 1 point per processor), or the methods above could 
  //not make a distribution of pencils that fit in the cubiods, which would happen if the user gave numbers that wouldent work (we require the number of processors in each dimension of the cuboid must be modulo the number of points 
  //in that dimension, otherwise, this error will happen).
  Coord_y_pencils(self,d->process_topology_2_y.self,d);
  
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_y: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", d->process_topology_2_y.nproc[i], separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  
  // set up process grid with 2d_z decomposition (Z dim pencils)
  period[0] = period[1] = period[2] = 1;
  MPI_Cart_create(comm, ndim, nproc_2d_z, period, 0, &d->process_topology_2_z.cart);
  d->process_topology_2_z.nproc[0]=nproc_2d_z[0];
  d->process_topology_2_z.nproc[1]=nproc_2d_z[1];
  d->process_topology_2_z.nproc[2]=nproc_2d_z[2];
  d->process_topology_2_z.n[0] = n[0] / d->process_topology_2_z.nproc[0];
  d->process_topology_2_z.n[1] = n[1] / d->process_topology_2_z.nproc[1];
  d->process_topology_2_z.n[2] = n[2] / d->process_topology_2_z.nproc[2];
  
  
  bool check_z_dims=((d->process_topology_3.n[0]) % (d->process_topology_2_z.n[0]) == 0) && ((d->process_topology_3.n[1]) % (d->process_topology_2_z.n[1]) == 0) && (n[0] % (d->process_topology_2_z.nproc[0]) == 0) && (n[0] % (d->process_topology_2_z.nproc[1]) == 0);
  if(!check_z_dims && debug && (self==0)){
    FILE * outfile;
    outfile= fopen("error.data","a");
    fprintf(outfile,"Z DIMS FAILS:(%d,%d,%d) (%d,%d,%d) \n",d->process_topology_2_z.nproc[0],d->process_topology_2_z.nproc[1],d->process_topology_2_z.nproc[2], d->process_topology_3.nproc[0],d->process_topology_3.nproc[1],d->process_topology_3.nproc[2]);
  }
  assert(check_z_dims);//if this happends, it is because the dimensions were chosen incorrectly. Either to many processors for the number of points in one dimenison (could not do at least 1 point per processor), or the methods above could 
  //not make a distribution of pencils that fit in the cubiods, which would happen if the user gave numbers that wouldent work (we require the number of processors in each dimension of the cuboid must be modulo the number of points 
  //in that dimension, otherwise, this error will happen).
  Coord_z_pencils(self,d->process_topology_2_z.self,d);
  
  if (d->debug && 0 == self) {
    fprintf(stderr, "  2d_z: ");
    for (int i = 0; i < ndim; ++i) {
      fprintf(stderr, "%d%c", d->process_topology_2_z.nproc[i], separator(i, ndim));
    }
    fprintf(stderr, "\n");
  }
  //assert that all pencils fit in the cuboid.
  
  if (d->debug) {
    int myrank_cube;
    Rank_cube(&myrank_cube,d->process_topology_3.self,d);
    int myrank_z;
    Rank_z_pencils(&myrank_z,d->process_topology_2_z.self,d);
    int myrank_y;
    Rank_y_pencils(&myrank_y,d->process_topology_2_y.self,d);
    int myrank_x;
    Rank_x_pencils(&myrank_x,d->process_topology_2_x.self,d);
    if(myrank_z != self || myrank_y != self || myrank_x != self || myrank_cube != self)abort(); //means ranks were calculated wrong.
    if (0 == self) {
      fprintf(stderr, "Process map:\n");
    }
    for (int p = 0; p < nproc; ++p) {
      MPI_Barrier(comm);
      if (p == self) {
	fprintf(stderr,
		"  %d: 1d = (%d, %d, %d), 2d_x = (%d, %d, %d) rank (%d), 2d_y = (%d, %d, %d) rank (%d), 2d_z = (%d, %d, %d) rank (%d), 3d = (%d, %d, %d) rank (%d).\n",
		self,
		d->process_topology_1.self[0], d->process_topology_1.self[1], d->process_topology_1.self[2],
		d->process_topology_2_x.self[0], d->process_topology_2_x.self[1], d->process_topology_2_x.self[2],myrank_x,
		d->process_topology_2_y.self[0], d->process_topology_2_y.self[1], d->process_topology_2_y.self[2],myrank_y,
		d->process_topology_2_z.self[0], d->process_topology_2_z.self[1], d->process_topology_2_z.self[2],myrank_z,
		d->process_topology_3.self[0], d->process_topology_3.self[1], d->process_topology_3.self[2],myrank_cube);
      }
    }
  }
}




///
// clean up the data distribution
//   d    distribution descriptor
///
void distribution_fini(distribution_t *d)
{
  MPI_Comm_free(&d->process_topology_1.cart);
  MPI_Comm_free(&d->process_topology_2_x.cart);
  MPI_Comm_free(&d->process_topology_2_y.cart);
  MPI_Comm_free(&d->process_topology_2_z.cart);
  MPI_Comm_free(&d->process_topology_3.cart);
  bigchunk_free(d->d2_chunk);
  bigchunk_free(d->d3_chunk);
}


///
// check that the dimensions, n, of an array are commensurate with the
// process grids of this distribution
//   n    (global) grid dimensions
//   d    distribution descriptor
///
void distribution_assert_commensurate(distribution_t *d)
{
  for (int i = 0; i < 3; ++i) {
#if defined(PENCIL)
    assert(0 == (d->n[i] % d->process_topology_2_x.nproc[i]));
    assert(0 == (d->n[i] % d->process_topology_2_y.nproc[i]));
    assert(0 == (d->n[i] % d->process_topology_2_z.nproc[i]));
#else
    assert(0 == (d->n[i] % d->process_topology_1.nproc[i]));
#endif
    assert(0 == (d->n[i] % d->process_topology_3.nproc[i]));
  }
}


// forward declarations
static void redistribute(const complex_t *, complex_t *, distribution_t *, int);
static void redistribute_2_and_3(const complex_t *, complex_t *, distribution_t *, int, int);
static void redistribute_slab(const complex_t *, complex_t *, distribution_t *, int);


///
// redistribute a 1-d to a 3-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_1_to_3(const complex_t *a,
                         complex_t *b,
                         distribution_t *d)
{
  if (USE_SLAB_WORKAROUND) {
    redistribute_slab(a, b, d, REDISTRIBUTE_1_TO_3);
  } else {
    redistribute(a, b, d, REDISTRIBUTE_1_TO_3);
  }
}


///
// redistribute a 3-d to a 1-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_3_to_1(const complex_t *a,
                         complex_t *b,
                         distribution_t *d)
{
  if (USE_SLAB_WORKAROUND) {
    redistribute_slab(a, b, d, REDISTRIBUTE_3_TO_1);
  } else {
    redistribute(a, b, d, REDISTRIBUTE_3_TO_1);
  }
}


///
// redistribute between 1- and 3-d distributions.
//   a    input
//   b    ouput
//   d    distribution descriptor
//   dir  direction of redistribution
//
// This actually does the work.
///
static void redistribute(const complex_t *a,
                         complex_t *b,
                         distribution_t *d,
                         int direction)
{
  int remaining_dim[3];
  MPI_Comm subgrid_cart;
  int subgrid_self;
  int subgrid_nproc;
  
  // exchange data with processes in a 2-d slab of 3-d subdomains
  
  remaining_dim[0] = 0;
  remaining_dim[1] = 1;
  remaining_dim[2] = 1;
  MPI_Cart_sub(d->process_topology_3.cart, remaining_dim, &subgrid_cart);
  MPI_Comm_rank(subgrid_cart, &subgrid_self);
  MPI_Comm_size(subgrid_cart, &subgrid_nproc);
  
  for (int p = 0; p < subgrid_nproc; ++p) {
    int d1_peer = (subgrid_self + p) % subgrid_nproc;
    int d3_peer = (subgrid_self - p + subgrid_nproc) % subgrid_nproc;
    int coord[2];
    int sizes[3];
    int subsizes[3];
    int starts[3];
    MPI_Datatype d1_type;
    MPI_Datatype d3_type;
    
    MPI_Cart_coords(subgrid_cart, d1_peer, 2, coord);
    if (0) {
      int self;
      MPI_Comm_rank(MPI_COMM_WORLD, &self);
      fprintf(stderr, "%d: d1_peer, d1_coord, d3_peer = %d, (%d, %d), %d\n",
	      self, d1_peer, coord[0], coord[1], d3_peer);
    }
    
    // create dataypes representing a subarray in the 1- and 3-d distributions
    
    sizes[0] = d->process_topology_1.n[0];
    sizes[1] = d->process_topology_1.n[1];
    sizes[2] = d->process_topology_1.n[2];
    subsizes[0] = d->process_topology_1.n[0];
    subsizes[1] = d->process_topology_3.n[1];
    subsizes[2] = d->process_topology_3.n[2];
    starts[0] = 0;
    starts[1] = coord[0] * d->process_topology_3.n[1];
    starts[2] = coord[1] * d->process_topology_3.n[2];
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE_COMPLEX, &d1_type);
    MPI_Type_commit(&d1_type);
    
    sizes[0] = d->process_topology_3.n[0];
    sizes[1] = d->process_topology_3.n[1];
    sizes[2] = d->process_topology_3.n[2];
    subsizes[0] = d->process_topology_1.n[0];
    subsizes[1] = d->process_topology_3.n[1];
    subsizes[2] = d->process_topology_3.n[2];
    starts[0] = d3_peer * d->process_topology_1.n[0];
    starts[1] = 0;
    starts[2] = 0;
    MPI_Type_create_subarray(3, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE_COMPLEX, &d3_type);
    MPI_Type_commit(&d3_type);
    
    // exchange data
    
    if (direction == REDISTRIBUTE_3_TO_1) {
      MPI_Sendrecv((char *) a, 1, d3_type, d3_peer, 0,
		   (char *) b, 1, d1_type, d1_peer, 0,
		   subgrid_cart, MPI_STATUS_IGNORE);
    } else if (direction == REDISTRIBUTE_1_TO_3) {
      MPI_Sendrecv((char *) a, 1, d1_type, d1_peer, 0,
		   (char *) b, 1, d3_type, d3_peer, 0,
		   subgrid_cart, MPI_STATUS_IGNORE);
    } else {
      abort();
    }
    
    // free datatypes
    
    MPI_Type_free(&d1_type);
    MPI_Type_free(&d3_type);
  }
  
  MPI_Comm_free(&subgrid_cart);
}


///
// redistribute between 1- and 3-d distributions.
//   a    input
//   b    ouput
//   d    distribution descriptor
//   dir  direction of redistribution
//
// This actually does the work, using slabs of subarrays to work
// around an issue in Open MPI with large non-contiguous datatypes.
///
static void redistribute_slab(const complex_t *a,
                              complex_t *b,
                              distribution_t *d,
                              int direction)
{
  int remaining_dim[3];
  MPI_Comm subgrid_cart;
  int subgrid_self;
  int subgrid_nproc;
  ptrdiff_t d1_slice = d->process_topology_1.n[1] * d->process_topology_1.n[2] * sizeof(complex_t);
  ptrdiff_t d3_slice = d->process_topology_3.n[1] * d->process_topology_3.n[2] * sizeof(complex_t);
  
  // exchange data with processes in a 2-d slab of 3-d subdomains
  
  remaining_dim[0] = 0;
  remaining_dim[1] = 1;
  remaining_dim[2] = 1;
  MPI_Cart_sub(d->process_topology_3.cart, remaining_dim, &subgrid_cart);
  MPI_Comm_rank(subgrid_cart, &subgrid_self);
  MPI_Comm_size(subgrid_cart, &subgrid_nproc);
  
  for (int p = 0; p < subgrid_nproc; ++p) {
    int coord[2];
    int d1_peer = (subgrid_self + p) % subgrid_nproc;
    int d3_peer = (subgrid_self - p + subgrid_nproc) % subgrid_nproc;
    
    MPI_Cart_coords(subgrid_cart, d1_peer, 2, coord);
    if (0) {
      int self;
      MPI_Comm_rank(MPI_COMM_WORLD, &self);
      fprintf(stderr, "%d: d1_peer, d1_coord, d3_peer = %d, (%d, %d), %d\n",
	      self, d1_peer, coord[0], coord[1], d3_peer);
    }
    
    for (int slice = 0; slice < d->process_topology_1.n[0]; ++slice) {
      int sizes[2];
      int subsizes[2];
      int starts[2];
      MPI_Datatype d1_type;
      MPI_Datatype d3_type;
      ptrdiff_t d1_offset = slice * d1_slice;
      ptrdiff_t d3_offset = (slice + d3_peer * d->process_topology_1.n[0]) * d3_slice;
      
      // create subarray dataypes representing the slice subarray in the 1- and 3-d distributions
      
      sizes[0] = d->process_topology_1.n[1];
      sizes[1] = d->process_topology_1.n[2];
      subsizes[0] = d->process_topology_3.n[1];
      subsizes[1] = d->process_topology_3.n[2];
      starts[0] = coord[0] * d->process_topology_3.n[1];
      starts[1] = coord[1] * d->process_topology_3.n[2];
      MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_C, MPI_DOUBLE_COMPLEX, &d1_type);
      MPI_Type_commit(&d1_type);
      
      MPI_Type_contiguous(d->process_topology_3.n[1] * d->process_topology_3.n[2],
			  MPI_DOUBLE_COMPLEX,
			  &d3_type);
      MPI_Type_commit(&d3_type);
      
      // exchange data
      
      if (direction == REDISTRIBUTE_3_TO_1) {
	MPI_Sendrecv((char *) a + d3_offset, 1, d3_type, d3_peer, 0,
		     (char *) b + d1_offset, 1, d1_type, d1_peer, 0,
		     subgrid_cart, MPI_STATUS_IGNORE);
      } else if (direction == REDISTRIBUTE_1_TO_3) {
	MPI_Sendrecv((char *) a + d1_offset, 1, d1_type, d1_peer, 0,
		     (char *) b + d3_offset, 1, d3_type, d3_peer, 0,
		     subgrid_cart, MPI_STATUS_IGNORE);
      } else {
	abort();
      }
      
      // free datatypes
      
      MPI_Type_free(&d1_type);
      MPI_Type_free(&d3_type);
    }
  }
  
  MPI_Comm_free(&subgrid_cart);
}


///
// redistribute a 2-d to a 3-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_2_to_3(const complex_t *a,
                         complex_t *b,
                         distribution_t *d, int z_dim)
{
  redistribute_2_and_3(a, b, d, REDISTRIBUTE_2_TO_3, z_dim);
}


///
// redistribute a 3-d to a 2-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_3_to_2(const complex_t *a,
                         complex_t *b,
                         distribution_t *d, int z_dim)
{
  redistribute_2_and_3(a, b, d, REDISTRIBUTE_3_TO_2, z_dim);
}


///
// redistribute between 2- and 3-d distributions.
//   a    input
//   b    ouput
//   d    distribution descriptor
//   dir  direction of redistribution
//
// This actually does the work.
///
static void redistribute_2_and_3(const complex_t *a,
                                 complex_t *b,
                                 distribution_t *d,
                                 int direction,
				 int z_dim)
{
  int self = d->process_topology_1.self[0];
  int npeers;
  int me=0;//determines which processor to print
  bool print_me=false; //prints info on proccessor whose rank = me.
  bool print_mess=false;//prints communication sends and recieves without actually doing the comms(intended to debug comm hangs).
  bool print_result=false /*true*/;//prints a line in a file called "passed.data" which happends if the code runs completly.
  assert(z_dim==0||z_dim==1||z_dim==2);
  int x_dim=0,y_dim=0;
  //x_dim, y_dim and z_dim are the dimensions of the x,y,z axis of the pencil with respect to the original axis(where index 2 is into the grid, 1 is vertical translation and 0 is horizontal).
  switch(z_dim){
    case 0: x_dim=1; y_dim=2; 
      if((self == me) && print_me)fprintf(stderr, "DOING X PENCILS!...\n"); break;
    case 1: x_dim=2; y_dim=0;
      if((self == me && print_me))fprintf(stderr, "DOING Y PENCILS!...\n"); break;
    case 2: x_dim=0; y_dim=1;
      if((self == me && print_me))fprintf(stderr, "DOING Z PENCILS!...\n"); break;
    default: assert("incorrect inputed dimension");
  }
  
  // assuming dimensions are all commensurate, then the number of
  // peers to exchange with is the number of processes in the z_dimension
  // direction in the 3d distribution
  npeers = d->process_topology_3.nproc[z_dim]; //picked last direction (lets say into the grid)
  
  // book-keeping for the processor translation in the x-y plane
  int p0 = 0;
  int p1 = 0;
  int p1max = 0;
  
  MPI_Request req1=MPI_REQUEST_NULL;
  MPI_Request req2=MPI_REQUEST_NULL;
  
  int pencil_sizes[3];
  int cube_sizes[3];
  int subsizes[3];
  
  
  cube_sizes[x_dim] = d->process_topology_3.n[x_dim];
  cube_sizes[y_dim] = d->process_topology_3.n[y_dim]; 
  cube_sizes[z_dim] = d->process_topology_3.n[z_dim];
  
  //set varibles used to calculate the subarrays of each pencil and cube.
  switch(z_dim){
    case 0: 
      p1max = d->process_topology_2_x.nproc[x_dim] / d->process_topology_3.nproc[x_dim] - 1; 
      //find out the size of the chunk you need to use (stored in subsizes), and set sizes to the local size of the pencil.
      //The x and y dimensions of the subchunck will be the dimensions of the pencil (since the code asserts at the beginning that all pencils fit inside the 3d cuboid.)
      //The z dimension will be the dimension of the cuboid, since this will always be <= to the z_dim of the pencil.
      pencil_sizes[x_dim] = d->process_topology_2_x.n[x_dim];
      pencil_sizes[y_dim] = d->process_topology_2_x.n[y_dim];  
      pencil_sizes[z_dim] = d->process_topology_2_x.n[z_dim]; 
      subsizes[x_dim] = d->process_topology_2_x.n[x_dim];
      subsizes[y_dim] = d->process_topology_2_x.n[y_dim];   
      break;
    case 1: 
      p1max = d->process_topology_2_y.nproc[x_dim] / d->process_topology_3.nproc[x_dim] - 1; 
      pencil_sizes[x_dim] = d->process_topology_2_y.n[x_dim];
      pencil_sizes[y_dim] = d->process_topology_2_y.n[y_dim];  
      pencil_sizes[z_dim] = d->process_topology_2_y.n[z_dim]; 
      subsizes[x_dim] = d->process_topology_2_y.n[x_dim];
      subsizes[y_dim] = d->process_topology_2_y.n[y_dim];   
      break;
    case 2: 
      p1max = d->process_topology_2_z.nproc[y_dim] / d->process_topology_3.nproc[y_dim] - 1; 
      pencil_sizes[x_dim] = d->process_topology_2_z.n[x_dim];
      pencil_sizes[y_dim] = d->process_topology_2_z.n[y_dim];  
      pencil_sizes[z_dim] = d->process_topology_2_z.n[z_dim]; 
      subsizes[x_dim] = d->process_topology_2_z.n[x_dim];
      subsizes[y_dim] = d->process_topology_2_z.n[y_dim];   
      break;
  }
  subsizes[z_dim] = d->process_topology_3.n[z_dim];
  int chunk_size=subsizes[0]*subsizes[1]*subsizes[2];//size of data chunks that will be communicated between pencil and cube distributions.
  
  //set variables that will be used to find pencils chunks
  int pencil_dims[3]={0,0,0};// size of entire pencil in its local coord system 
  int local_sizes[3]={0,0,0}; //size of chunck in its local coord system.
  if(z_dim==2){
    local_sizes[0]=subsizes[0];
    local_sizes[1]=subsizes[1];
    local_sizes[2]=subsizes[2];
    pencil_dims[0]=d->process_topology_2_z.n[0];//pencil dims in grid coord system (where index 2 is the z direction).
    pencil_dims[1]=d->process_topology_2_z.n[1];
    pencil_dims[2]=d->process_topology_2_z.n[2];
  }
  else if(z_dim==1){
    
    local_sizes[0]=subsizes[0];
    local_sizes[1]=subsizes[2];
    local_sizes[2]=subsizes[1];
    pencil_dims[0]=d->process_topology_2_y.n[0];
    pencil_dims[1]=d->process_topology_2_y.n[2];
    pencil_dims[2]=d->process_topology_2_y.n[1];
  }
  else if(z_dim==0){
    local_sizes[0]=subsizes[2];
    local_sizes[1]=subsizes[1];
    local_sizes[2]=subsizes[0];
    pencil_dims[0]=d->process_topology_2_x.n[2];
    pencil_dims[1]=d->process_topology_2_x.n[1];
    pencil_dims[2]=d->process_topology_2_x.n[0];
  }
  
  if((self == me) && print_me)fprintf(stderr, "%d, %d, %d, %d Dimensions!...\n", x_dim,y_dim,z_dim, p1max);
  
  // communicate with our peers
  for (int p = 0; p < npeers; ++p) {
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d Made it beg-for!...\n", self,p, npeers);
    
    int d2_coord[3];
    int d2_peer;
    int d2_peer_coord[3];
    int d3_coord[3];
    int d3_peer;
    int d3_peer_coord[3];
    int recv_peer;
    int send_peer;
    int d2_array_start[3];
    int d3_array_start[3];
    //turn the processor coordinate into one specified by the number of data points in each dimension.
    for (int i = 0; i < 3; ++i) {
      switch(z_dim){
	case 0: d2_coord[i]  = d->process_topology_2_x.self[i] * d->process_topology_2_x.n[i]; break;
	case 1: d2_coord[i]  = d->process_topology_2_y.self[i] * d->process_topology_2_y.n[i]; break;
	case 2: d2_coord[i]  = d->process_topology_2_z.self[i] * d->process_topology_2_z.n[i]; break;
      }
    }
    //over every iteration of the loop, transverse down the pencil (since it will be divided in chunks whose coordinates will only differ in the z_dimension.
    d2_coord[z_dim] += p * d->process_topology_3.n[z_dim]; 
    
    
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d Coord!...\n", d2_coord[0],d2_coord[1],d2_coord[2]);
    
    
    //d2_array_start is the starting index of the chunk in the pencils local coordinates.
    d2_array_start[0] = d2_coord[x_dim] % pencil_sizes[x_dim]; 
    d2_array_start[1] = d2_coord[y_dim] % pencil_sizes[y_dim]; 
    d2_array_start[2] = d2_coord[z_dim] % pencil_sizes[z_dim]; 
    
    if (DEBUG_CONDITION || ((self== me) && print_me)) {
      fprintf(stderr,
	      "%d: pencil_sizes=(%d,%d,%d), cube_sizes=(%d,%d,%d), subsizes=(%d,%d,%d),d2_coord=(%d,%d,%d), d2_array_start=(%d,%d,%d) \n",
	      self,
	      pencil_sizes[0], pencil_sizes[1], pencil_sizes[2],
	      cube_sizes[0], cube_sizes[1], cube_sizes[2],
	      subsizes[0], subsizes[1], subsizes[2],
	      d2_coord[0], d2_coord[1], d2_coord[2],
	      d2_array_start[0],d2_array_start[1],d2_array_start[2]);
    }
    
    
    //if making cuboids from pencils, right here we need to fill the d2_chunk array with the data that later needs to be sent to a cuboid.
        //The array is a chunk of the pencil and is why we needed to calculate the starting index for the array in the local coordinates.
    if(direction == REDISTRIBUTE_2_TO_3){	
      int64_t ch_indx=0;
      int dims_size=pencil_dims[0]*pencil_dims[1]*pencil_dims[2];
      for(int i0=d2_array_start[0];i0<d2_array_start[0]+local_sizes[0];i0++){
	for(int i1=d2_array_start[1];i1<d2_array_start[1]+local_sizes[1];i1++){
	  for(int i2=d2_array_start[2];i2<d2_array_start[2]+local_sizes[2];i2++){
	    int64_t local_indx=pencil_dims[2]*(pencil_dims[1]*i0+i1) + i2;
	    assert(local_indx < dims_size);
	    assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
	    d->d2_chunk[ch_indx]=a[local_indx];
	    ch_indx++;
	  }
	}
      }
      
      if((self == me) && print_me)fprintf(stderr, "%d, %d, %d, pencil_dims!...\n", pencil_dims[0],pencil_dims[1],pencil_dims[2]);
    }
    
    // what peer in the 3d distribution owns this subarray? 
    for (int i = 0; i < 3; ++i) {
      d3_peer_coord[i] = d2_coord[i] / d->process_topology_3.n[i];
    }
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d Cube that hits pencil coord!...\n",d3_peer_coord[0],d3_peer_coord[1],d3_peer_coord[2]);
    //find the rank of this peer.
    switch(z_dim){
      case 0: MPI_Cart_rank(d->process_topology_3.cart, d3_peer_coord, &d3_peer); break;
      case 1: MPI_Cart_rank(d->process_topology_3.cart, d3_peer_coord, &d3_peer); break;
      case 2: MPI_Cart_rank(d->process_topology_3.cart, d3_peer_coord, &d3_peer); break;
    }
    if((self == me) && print_me)fprintf(stderr, "%d, %d, Made it half way!...\n", self,p);
    if((self == me) && print_me)fprintf(stderr, "%d, %d, PEER!...\n", self,d3_peer);
    
    //By here in the for loop, we have broken the pencil into a chunk and found which cuboid it resides; over every iteration, the for-loop will break up the pencil in the z_dimension.
    //From here on we do the opposite. We divide the cuboid into chunks (that are the same size as the ones in the pencil), and determine which pencils own these chunks.
    
    
    // what is the coordinate of my pth subarray in the 3d distribution?
    for (int i = 0; i < 3; ++i) {
      switch(z_dim){
	case 0: d3_coord[i]  = d->process_topology_3.self[i] * d->process_topology_3.n[i]; break;
	case 1: d3_coord[i]  = d->process_topology_3.self[i] * d->process_topology_3.n[i]; break;
	case 2: d3_coord[i]  = d->process_topology_3.self[i] * d->process_topology_3.n[i]; break;
      }
    }
    
    //now unlike above, we dont need to iterate in the z_dim, because for each processor its subarrays inward dimension is already set by the cubes z_dim.
    //Instead, each iteration of the for-loop will look at different subarrays whose locations in the cuboid differ by local x and y coords.
    
    switch(z_dim){
      //p1 is a place holder for the first translation . The outside for-loop will increment the coord in that direction, say x_dim, 
      //and keep doing so until all of the chunks in that dimension are calculated. Then it will increment p0 in the other dimension (in this example the y) 
      //and repeat until all of the subchunks in the x and y dimensions are calculated.
      //are found. 
      //Note: p0 and p1 will increment different dimensions depending of whether it is using the x y or z pencils, this is because the set up of the coordinate system for each 
      //pencil is different and to ensure that no communications hang up later, the directions coded below are unique for each type of pencil.
      case 0:
	d3_coord[y_dim] += p0 * d->process_topology_2_x.n[y_dim]; 
	d3_coord[x_dim] += p1 * d->process_topology_2_x.n[x_dim]; 
	break;
      case 1:
	d3_coord[y_dim] += p0 * d->process_topology_2_y.n[y_dim]; 
	d3_coord[x_dim] += p1 * d->process_topology_2_y.n[x_dim]; 
	break;
      case 2:
	d3_coord[x_dim] += p0 * d->process_topology_2_z.n[x_dim]; 
	d3_coord[y_dim] += p1 * d->process_topology_2_z.n[y_dim]; 
	break;
    }
    if (p1 == p1max) {
      p0++;
      p1 = 0;
    } else {
      p1++;
    }
    // create a dataype for my pth subrarray in the 3d distribution
    
    
    //d3_array_start holds the starting index of the chunk in the cubes local coordinates(note the cubes local coord system is actually the same as the grids global coord system, by set up)
    
    d3_array_start[x_dim] = d3_coord[x_dim] % cube_sizes[x_dim]; 
    d3_array_start[y_dim] = d3_coord[y_dim] % cube_sizes[y_dim]; 
    d3_array_start[z_dim] = d3_coord[z_dim] % cube_sizes[z_dim]; 
    
    //make starting point so that it coincides with the starting point of the pencil from the pencils coordinate system. (for z_pencils nothing needs to be changed, since it already
    //has the coordinate system of the grid, however, the x and y pencils have different starting points of the subchunk in their coord systems.)
    if(z_dim==0 || z_dim ==1){
      d3_array_start[2]=d3_array_start[2]+subsizes[2]-1;
    }
    if(print_me && (self==me))fprintf(stderr,"D3_array_start is (%d,%d,%d) and subsizes is (%d,%d,%d) \n",d3_array_start[0],d3_array_start[1],d3_array_start[2],subsizes[0],subsizes[1],subsizes[2]);
    
    
    //If sending cube chunks to pencils, need to fill those chunks with data here. The chunks are filled in the order 
    //such that when the pencil recieves the chunk, in its local array indexing, it assumes that the array is already 
    //filled such that it is contiguous. Therefore, complicated for-loops below fill the array in the cubes local indexing to match what the pencil will
    //expect. 
    if(direction == REDISTRIBUTE_3_TO_2){
      int64_t ch_indx=0;
      int dims_size=cube_sizes[0]*cube_sizes[1]*cube_sizes[2];
      if((self == me) && print_me)fprintf(stderr, "%d, %d, MAKE 3D Chunk...\n", self,d3_peer);
      switch(z_dim){
	case 0:
	  for(int i2=d3_array_start[y_dim];i2>d3_array_start[y_dim]-subsizes[y_dim];i2--){//perhaps y_dim
	    for(int i1=d3_array_start[x_dim];i1<d3_array_start[x_dim]+subsizes[x_dim];i1++){//perhaps x_dim
	      for(int i0=d3_array_start[z_dim];i0<d3_array_start[z_dim]+subsizes[z_dim];i0++){//perhaps z_dim
		int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
		assert(local_indx < dims_size);
		assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
		d->d3_chunk[ch_indx]=a[local_indx];
		ch_indx++;
	      }
	    }
	  }
	  break;
	case 1:
	  for(int i0=d3_array_start[y_dim];i0<d3_array_start[y_dim]+subsizes[y_dim];i0++){
	    for(int i2=d3_array_start[x_dim];i2>d3_array_start[x_dim]-subsizes[x_dim];i2--){
	      for(int i1=d3_array_start[z_dim];i1<d3_array_start[z_dim]+subsizes[z_dim];i1++){
		int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
		assert(local_indx < dims_size);
		assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
		d->d3_chunk[ch_indx]=a[local_indx];
		ch_indx++;
	      }
	    }
	  }
	  
	  break;
	case 2:
	  for(int i0=d3_array_start[x_dim];i0<d3_array_start[x_dim]+subsizes[x_dim];i0++){
	    for(int i1=d3_array_start[y_dim];i1<d3_array_start[y_dim]+subsizes[y_dim];i1++){
	      for(int i2=d3_array_start[z_dim];i2<d3_array_start[z_dim]+subsizes[z_dim];i2++){
		int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
		assert(local_indx < dims_size);
		assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
		d->d3_chunk[ch_indx]=a[local_indx];
		ch_indx++;
	      }
	    }
	  }
	  
	  break;
      }
    }
    
    if (DEBUG_CONDITION || ((self == me) && print_me)) {
      fprintf(stderr,
	      "%d: pencil_sizes=(%d,%d,%d), cube_sizes=(%d,%d,%d), subsizes=(%d,%d,%d), d3_coord=(%d,%d,%d), d3_array_start=(%d,%d,%d) \n",
	      self,
	      pencil_sizes[0], pencil_sizes[1], pencil_sizes[2],
	      cube_sizes[0], cube_sizes[1], cube_sizes[2],
	      subsizes[0], subsizes[1], subsizes[2],
	      d3_coord[0], d3_coord[1], d3_coord[2],
	      d3_array_start[0],d3_array_start[1],d3_array_start[2]);
    }
    
    // what peer in the 2d distribution owns this subarray?
    for (int i = 0; i < 3; ++i) {
      switch(z_dim){
	case 0:
	  d2_peer_coord[i] = d3_coord[i] / d->process_topology_2_x.n[i];
	  break;
	case 1:
	  d2_peer_coord[i] = d3_coord[i] / d->process_topology_2_y.n[i];
	  break;
	case 2:
	  d2_peer_coord[i] = d3_coord[i] / d->process_topology_2_z.n[i];
	  break;
      }
    }
    d2_peer_coord[z_dim] = 0;//since these are pencils, there is no two pencils in this direction.
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d PENCIL that hits chunk!...\n",d2_peer_coord[0],d2_peer_coord[1],d2_peer_coord[2]);
    switch(z_dim){
      //find its rank
      case 0:
        Rank_x_pencils(&d2_peer,d2_peer_coord,d);
	break;
      case 1:
        Rank_y_pencils(&d2_peer,d2_peer_coord,d);
	break;
      case 2:
	Rank_z_pencils(&d2_peer,d2_peer_coord,d);
	break;
    }
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d Made it before comm!...\n", self,p, npeers);
    
    // record the communication to be done in a schedule
    if (direction == REDISTRIBUTE_3_TO_2) {
      recv_peer = d3_peer;
      send_peer = d2_peer;
    } else if (direction == REDISTRIBUTE_2_TO_3) {
      recv_peer = d2_peer;
      send_peer = d3_peer;
    } else {
      abort();
    }
    //comunication of the chunks:
    //if print_mess boolean is set to true, then the code runs without sending any messages, and is used to test which messages would be sent in the entire run.
    //(designed to debug comm hangups, if they occur).
    
    if(direction == REDISTRIBUTE_3_TO_2){
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, making request to recieve from %d...\n", self,recv_peer);
      if(!print_mess)MPI_Irecv((void *) d->d2_chunk, chunk_size, MPI_DOUBLE_COMPLEX, recv_peer, 0, d->process_topology_1.cart, &req1);
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, making request to send to %d...\n", self,send_peer);
      if(!print_mess)MPI_Isend((void *) d->d3_chunk, chunk_size, MPI_DOUBLE_COMPLEX, send_peer, 0, d->process_topology_1.cart, &req2);
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, waiting to recieve from %d...\n", self,recv_peer);
      //fprintf(stderr, " I am %d, waiting to recieve from %d...\n", self,recv_peer);
      if(!print_mess)MPI_Wait(&req1,MPI_STATUS_IGNORE);
      
      //if((self == me || self == 1 || self == 2 || self == 3) && print_me)fprintf(stderr, " I am %d, waiting to send to %d...\n", self,send_peer);
      //fprintf(stderr, " I am %d, waiting to send to %d...\n", self,send_peer);
      if(self==me && print_mess)fprintf(stderr, " I am %d, waiting to send to %d...\n", self,send_peer);
      if(!print_mess)MPI_Wait(&req2,MPI_STATUS_IGNORE);
      
      //fill the local array with the received chunk.
      int64_t ch_indx=0;
      int dims_size=pencil_dims[0]*pencil_dims[1]*pencil_dims[2];
      if(self==me && print_me)fprintf(stderr,"REAL SUBSIZES (%d,%d,%d)\n",subsizes[x_dim],subsizes[y_dim],subsizes[z_dim]);
      if(self==me && print_me)fprintf(stderr,"PENCIL DIMENSION VS. local sizes (%d,%d,%d) vs (%d,%d,%d)\n",pencil_dims[0],pencil_dims[1],pencil_dims[2],local_sizes[0],local_sizes[1],local_sizes[2]);
      if(self==me && print_me)fprintf(stderr,"DIM_2_ARRAY_START (%d,%d,%d) \n",d2_array_start[0],d2_array_start[1],d2_array_start[2]);
      for(int i0=d2_array_start[0];i0<d2_array_start[0]+local_sizes[0];i0++){
	for(int i1=d2_array_start[1];i1<d2_array_start[1]+local_sizes[1];i1++){
	  for(int i2=d2_array_start[2];i2<d2_array_start[2]+local_sizes[2];i2++){
	    int64_t local_indx=pencil_dims[2]*(pencil_dims[1]*i0+i1) + i2;
	    //if(self==me)fprintf(stderr,"local_indx = %d ",local_indx);
	    //if(local_indx >= dims_size)fprintf(stderr,"WOW, in third for, dims is (%d), we are %d and my rank is %d",dims_size,local_indx,self);
	    assert(local_indx < dims_size);
	    assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
	    b[local_indx]=d->d2_chunk[ch_indx];
	    //if((p==0 || p==1 || p==2 || p==3 || p==4 || p==5) && self==me)fprintf(stderr,"(%f,%f) ",real(d->d2_chunk[ch_indx]),imag(d->d2_chunk[ch_indx]));
	    ch_indx++;
	  }
                        	}
      }
      //     if((p==0 ||p==1 || p==2 || p==3 || p==4 || p==5) && self==me)fprintf(stderr,"P is %d \n",p);
      
    } 
    else if (direction == REDISTRIBUTE_2_TO_3) {
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, making request to recieve from %d...\n", self,recv_peer);
      if(!print_mess)MPI_Irecv((void *) d->d3_chunk, chunk_size, MPI_DOUBLE_COMPLEX, recv_peer, 0, d->process_topology_1.cart, &req1);
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, making request to send to %d...\n", self,send_peer);
      if(!print_mess)MPI_Isend((void *) d->d2_chunk, chunk_size, MPI_DOUBLE_COMPLEX, send_peer, 0, d->process_topology_1.cart, &req2);
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, waiting to recieve from %d...\n", self,recv_peer);
      if(!print_mess)MPI_Wait(&req1,MPI_STATUS_IGNORE);
      
      if((self == me) && print_mess)fprintf(stderr, " I am %d, waiting to send to %d...\n", self,send_peer);
      if(!print_mess)MPI_Wait(&req2,MPI_STATUS_IGNORE);
      int64_t ch_indx=0;
      int dims_size=(d->process_topology_3.n[2])*(d->process_topology_3.n[1])*(d->process_topology_3.n[0]);
      if(z_dim==0){
	//fill the local array with the received chunk.
	
	for(int i2=d3_array_start[y_dim];i2>d3_array_start[y_dim]-subsizes[y_dim];i2--){
	  for(int i1=d3_array_start[x_dim];i1<d3_array_start[x_dim]+subsizes[x_dim];i1++){
	    for(int i0=d3_array_start[z_dim];i0<d3_array_start[z_dim]+subsizes[z_dim];i0++){
	      int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
	      //if(local_indx >= dims_size)fprintf(stderr,"WOW, in fourth for, dims is (%d), we are %d and my rank is %d",dims_size,local_indx,self);
	      assert(local_indx < dims_size);
	      assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
	      b[local_indx]=d->d3_chunk[ch_indx];
	      //                         if(p==3 && self==me)fprintf(stderr,"(%f,%f) ",real(d->d3_chunk[ch_indx]),imag(d->d3_chunk[ch_indx]));
	      ch_indx++;
	    }
	  }
	}
      }
      else if(z_dim==1){
	for(int i0=d3_array_start[y_dim];i0<d3_array_start[y_dim]+subsizes[y_dim];i0++){
	  for(int i2=d3_array_start[x_dim];i2>d3_array_start[x_dim]-subsizes[x_dim];i2--){
	    for(int i1=d3_array_start[z_dim];i1<d3_array_start[z_dim]+subsizes[z_dim];i1++){
	      int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
	      //if(local_indx >= dims_size)fprintf(stderr,"WOW, in fourth for, dims is (%d), we are %d and my rank is %d",dims_size,local_indx,self);
	      assert(local_indx < dims_size);
	      assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
	      b[local_indx]=d->d3_chunk[ch_indx];
	      //                             if(p==0 && self==me)fprintf(stderr,"(%f,%f) ",real(d->d3_chunk[ch_indx]),imag(d->d3_chunk[ch_indx]));
	      ch_indx++;
	    }
	  }
	}
	
      }
      else if(z_dim==2){
	for(int i0=d3_array_start[x_dim];i0<d3_array_start[x_dim]+subsizes[x_dim];i0++){
	  for(int i1=d3_array_start[y_dim];i1<d3_array_start[y_dim]+subsizes[y_dim];i1++){
	    for(int i2=d3_array_start[z_dim];i2<d3_array_start[z_dim]+subsizes[z_dim];i2++){
	      int64_t local_indx=d->process_topology_3.n[2]*(d->process_topology_3.n[1]*i0+i1) + i2;
	      assert(local_indx < dims_size);
	      assert(ch_indx <chunk_size && ch_indx >= 0 && local_indx>=0 && local_indx < dims_size);
	      b[local_indx]=d->d3_chunk[ch_indx];
	      //                   if(p==1 && self==me)fprintf(stderr,"(%f,%f) ",real(d->d3_chunk[ch_indx]),imag(d->d3_chunk[ch_indx]));
	      ch_indx++;
	    }
	  }
	}
	
      }
      else{
	abort();
      }
    }
    
    if (DEBUG_CONDITION) {
      fprintf(stderr,
	      "%d: npeers,p,p0,p1,p1max=(%d,%d,%d,%d,%d), "
	      "d3_coord=(%d,%d,%d), d2_peer_coord=(%d,%d,%d), "
	      "d2_coord=(%d,%d,%d), d3_peer_coord=(%d,%d,%d), "
	      "recv_peer=%d, send_peer=%d\n",
	      self,
	      npeers, p, p0, p1, p1max,
	      d3_coord[0], d3_coord[1], d3_coord[2],
	      d2_peer_coord[0], d2_peer_coord[1], d2_peer_coord[2],
	      d2_coord[0], d2_coord[1], d2_coord[2],
	      d3_peer_coord[0], d3_peer_coord[1], d3_peer_coord[2],
	      recv_peer, send_peer);
    }
    
    if((self == me) && print_me)fprintf(stderr, "%d, %d, %d Made it end-for!...\n", self,p, npeers);
  }
  
  //if((self == me) && print_me)fprintf(outfile, "   Made it all the way! for z_dim =(%d) and num_proc = (%d)...\n", z_dim, d->process_topology_1.nproc[0]);
  if((self == me) && print_result){
    FILE * outfile;
    outfile= fopen("passed.data","a");
    if (outfile) fprintf(outfile, "   Made it all the way! for z_dim =(%d) and num_proc = (%d)...\n", z_dim, d->process_topology_1.nproc[0]);
    if (outfile) fclose(outfile);
  }
//    fprintf(stderr, "%d, Made it all the way!...\n", self);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 34/41: distribution.h
// RELATIVE PATH: dfft/distribution.h
////////////////////////////////////////////////////////////////////////////////

#ifndef DISTRIBUTION_H
#define DISTRIBUTION_H

#include "complex-type.h"
#include <mpi.h>

#ifdef __cplusplus
extern "C" {
#endif

///
// descriptor for a process grid
//   cart     Cartesian MPI communicator
//   nproc[]  dimensions of process grid
//   period[] periods of process grid
//   self[]   coordinate of this process in the process grid
//   n[]      local grid dimensions
///
typedef struct {
    MPI_Comm cart;
    int nproc[3];
    int period[3];
    int self[3];
    int n[3];
} process_topology_t;


///
// descriptor for data distribution
//   debug               toggle debug output
//   n[3]                (global) grid dimensions
//   padding[3]          padding applied to (local) arrays
//   process_topology_1  1-d process topology
//   process_topology_2  2-d process topology
//   process_topology_3  3-d process topology
///
typedef struct {
    bool debug;
    int n[3];
    int padding[3];
    process_topology_t process_topology_1;
    process_topology_t process_topology_2_z;
    process_topology_t process_topology_2_y;
    process_topology_t process_topology_2_x;
    process_topology_t process_topology_3;
    complex_t *d2_chunk;
    complex_t *d3_chunk;
} distribution_t;


///
// create 1-, 2- and 3-d cartesian data distributions
//   comm   MPI Communicator
//   d      distribution descriptor
//   n      (global) grid dimensions (3 element array)
//   debug  debugging output
///
void distribution_init(MPI_Comm comm, const int n[], const int n_padded[], distribution_t *d, bool debug);


///
// create 1-, 2- and 3-d cartesian data distributions with explicitly
// provided dimension lists
//   comm       MPI Communicator
//   n          (global) grid dimensions (3 element array)
//   n_padded   padded grid dimensions (3 element array)
//   nproc_1d   1d process grid (3 element array: x, 1, 1)
//   nproc_2d   1d process grid (3 element array: x, y, 1)
//   nproc_3d   3d process grid (3 element array: x, y, z)
//   d          distribution descriptor
//   debug      debugging output
///
void distribution_init_explicit(MPI_Comm comm,
                                const int n[],
                                const int n_padded[],
                                int nproc_1d[],
                                int nproc_2d_x[],
                                int nproc_2d_y[],
                                int nproc_2d_z[],
                                int nproc_3d[],
                                distribution_t *d,
                                bool debug);

///
// clean up the data distribution
//   d    distribution descriptor
///
void distribution_fini(distribution_t *d);


///
// assert that the data and processor grids are commensurate
//   d    distribution descriptor
///
void distribution_assert_commensurate(distribution_t *d);


///
// redistribute a 1-d to a 3-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_1_to_3(const complex_t *a,
                         complex_t *b,
                         distribution_t *d);

///
// redistribute a 3-d to a 1-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_3_to_1(const complex_t *a,
                         complex_t *b,
                         distribution_t *d);

///
// redistribute a 2-d to a 3-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_2_to_3(const complex_t *a,
                         complex_t *b,
                         distribution_t *d, int dim_z);

///
// redistribute a 3-d to a 2-d data distribution
//   a    input
//   b    ouput
//   d    distribution descriptor
///
void distribution_3_to_2(const complex_t *a,
                         complex_t *b,
                         distribution_t *d, int dim_z);


///
// Some accessor functions
///
static inline int distribution_get_nproc_1d(distribution_t *d, int direction)
{
    return d->process_topology_1.nproc[direction];
}

static inline int distribution_get_nproc_2d_x(distribution_t *d, int direction)
{
    return d->process_topology_2_x.nproc[direction];
}
static inline int distribution_get_nproc_2d_y(distribution_t *d, int direction)
{
    return d->process_topology_2_y.nproc[direction];
}
static inline int distribution_get_nproc_2d_z(distribution_t *d, int direction)
{
    return d->process_topology_2_z.nproc[direction];
}

static inline int distribution_get_nproc_3d(distribution_t *d, int direction)
{
    return d->process_topology_3.nproc[direction];
}

static inline int distribution_get_self_1d(distribution_t *d, int direction)
{
    return d->process_topology_1.self[direction];
}

static inline int distribution_get_self_2d_x(distribution_t *d, int direction)
{
    return d->process_topology_2_x.self[direction];
}
static inline int distribution_get_self_2d_y(distribution_t *d, int direction)
{
    return d->process_topology_2_y.self[direction];
}
static inline int distribution_get_self_2d_z(distribution_t *d, int direction)
{
    return d->process_topology_2_z.self[direction];
}
static inline int distribution_get_self_3d(distribution_t *d, int direction)
{
    return d->process_topology_3.self[direction];
}

void Coord_x_pencils(int myrank, int coord[], distribution_t *d);
void Rank_x_pencils(int * myrank, int coord[], distribution_t *d);
void Coord_y_pencils(int myrank, int coord[], distribution_t *d);
void Rank_y_pencils(int * myrank, int coord[], distribution_t *d);
void Coord_z_pencils(int myrank, int coord[], distribution_t *d);
void Rank_z_pencils(int * myrank, int coord[], distribution_t *d);

#ifdef __cplusplus
}
#endif

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 35/41: distribution.hpp
// RELATIVE PATH: dfft/distribution.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef DISTRIBUTION_HPP
#define DISTRIBUTION_HPP

#include <vector>

///
// Distribution / partition / decomposition of data
//
// A C++ wrapper around distribution.h
///

#include "complex-type.h"
#include "distribution.h"

class Distribution {

public:
    Distribution()
        {
        }

    Distribution(MPI_Comm comm, int const n[], int n_padded[], bool debug = false)
        : m_debug(debug)
        {
            initialize(comm, n, n_padded);
        }

    Distribution(MPI_Comm comm, int const n[], bool debug = false)
        : m_debug(debug)
        {
            initialize(comm, n, n);
        }

    Distribution(MPI_Comm comm, std::vector<int> const & n, bool debug = false)
        : m_debug(debug)
        {
            initialize(comm, &n[0], &n[0]);
        }

    Distribution(MPI_Comm comm, int ng, bool debug = false)
        : m_debug(debug)
        {
            int n[3] = { ng, ng, ng };
            initialize(comm, n, n);
        }

    virtual ~Distribution()
        {
            distribution_fini(&m_d);
        }

    void initialize(MPI_Comm comm, int const n[], int const n_padded[])
        {
            int flag;
            MPI_Initialized(&flag);
            if (flag == 0) {
                MPI_Init(0, 0);
            }
            distribution_init(comm, n, n_padded, &m_d, m_debug);
        }

    void redistribute_1_to_3(const complex_t *a, complex_t *b)
        {
            distribution_1_to_3(a, b, &m_d);
        }

    void redistribute_1_to_3(std::vector<complex_t> const & a,
                             std::vector<complex_t> & b)
        {
            distribution_1_to_3(&a[0], &b[0], &m_d);
        }

    void redistribute_3_to_1(const complex_t *a, complex_t *b)
        {
            distribution_3_to_1(a, b, &m_d);
        }

    void redistribute_3_to_1(std::vector<complex_t> const & a,
                             std::vector<complex_t> & b)
        {
            distribution_3_to_1(&a[0], &b[0], &m_d);
        }

    void redistribute_2_to_3(const complex_t *a, complex_t *b, int axis)
        {
            distribution_2_to_3(a, b, &m_d, axis);
        }

    void redistribute_2_to_3(std::vector<complex_t> const & a,
                             std::vector<complex_t> & b, int axis)
        {
            distribution_2_to_3(&a[0], &b[0], &m_d, axis);
        }

    void redistribute_3_to_2(const complex_t *a, complex_t *b, int axis)
        {
            distribution_3_to_2(a, b, &m_d, axis);
        }

    void redistribute_3_to_2(std::vector<complex_t> const & a,
                             std::vector<complex_t> & b, int axis)
        {
            distribution_3_to_2(&a[0], &b[0], &m_d, axis);
        }

    size_t local_size() const
        {
            size_t size = 1;
            for (int i = 0; i < 3; ++i) {
                size *= (m_d.n[i] / m_d.process_topology_3.nproc[i]);
            }
            return size;
        }

    size_t global_size() const
        {
            size_t size = 1;
            for (int i = 0; i < 3; ++i) {
                size *= m_d.n[i];
            }
            return size;
        }

    int global_ng(int i) const
        {
            return m_d.n[i];
        }

    int local_ng_1d(int i) const
        {
            return m_d.process_topology_1.n[i];
        }

    int local_ng_2d_x(int i) const
        {
            return m_d.process_topology_2_x.n[i];
        }

    int local_ng_2d_y(int i) const
        {
            return m_d.process_topology_2_y.n[i];
        }

    int local_ng_2d_z(int i) const
        {
            return m_d.process_topology_2_z.n[i];
        }

    int local_ng_3d(int i) const
        {
            return m_d.process_topology_3.n[i];
        }

    int nproc() const
        {
            return m_d.process_topology_1.nproc[0];
        }

    int const (& nproc_1d() const)[3]
        {
            return m_d.process_topology_1.nproc;
        }

    int const (& nproc_2d_x() const)[3]
        {
            return m_d.process_topology_2_x.nproc;
        }

    int const (& nproc_2d_y() const)[3]
        {
            return m_d.process_topology_2_y.nproc;
        }

    int const (& nproc_2d_z() const)[3]
        {
            return m_d.process_topology_2_z.nproc;
        }

    int const (& nproc_3d() const)[3]
        {
            return m_d.process_topology_3.nproc;
        }

    int nproc_1d(int i) const
        {
            return m_d.process_topology_1.nproc[i];
        }

    int nproc_2d_x(int i) const
        {
            return m_d.process_topology_2_x.nproc[i];
        }

    int nproc_2d_y(int i) const
        {
            return m_d.process_topology_2_y.nproc[i];
        }

    int nproc_2d_z(int i) const
        {
            return m_d.process_topology_2_z.nproc[i];
        }

    int nproc_3d(int i) const
        {
            return m_d.process_topology_3.nproc[i];
        }

    int self() const
        {
            return m_d.process_topology_1.self[0];
        }

    int const (& self_1d() const)[3]
        {
            return m_d.process_topology_1.self;
        }

    int const (& self_2d_x() const)[3]
        {
            return m_d.process_topology_2_x.self;
        }

    int const (& self_2d_y() const)[3]
        {
            return m_d.process_topology_2_y.self;
        }

    int const (& self_2d_z() const)[3]
        {
            return m_d.process_topology_2_z.self;
        }

    int const (& self_3d() const)[3]
        {
            return m_d.process_topology_3.self;
        }

    int self_1d(int i) const
        {
            return m_d.process_topology_1.self[i];
        }

    int self_2d_x(int i) const
        {
            return m_d.process_topology_2_x.self[i];
        }

    int self_2d_y(int i) const
        {
            return m_d.process_topology_2_y.self[i];
        }

    int self_2d_z(int i) const
        {
            return m_d.process_topology_2_z.self[i];
        }

    int self_3d(int i) const
        {
            return m_d.process_topology_3.self[i];
        }

    MPI_Comm cart_1d() const
        {
            return m_d.process_topology_1.cart;
        }

    MPI_Comm cart_2d_x() const
        {
            return m_d.process_topology_2_x.cart;
        }

    MPI_Comm cart_2d_y() const
        {
            return m_d.process_topology_2_y.cart;
        }

    MPI_Comm cart_2d_z() const
        {
            return m_d.process_topology_2_z.cart;
        }

    MPI_Comm cart_3d() const
        {
            return m_d.process_topology_3.cart;
        }

    int rank_2d_x(int c[])
        {
            int r;

            Rank_x_pencils(&r, c, &m_d);
            return r;
        }

    int rank_2d_y(int c[])
        {
            int r;

            Rank_y_pencils(&r, c, &m_d);
            return r;
        }

    int rank_2d_z(int c[])
        {
            int r;

            Rank_z_pencils(&r, c, &m_d);
            return r;
        }

     void coords_2d_x(int r, int c[])
        {
            Coord_x_pencils(r, c, &m_d);
        }

     void coords_2d_y(int r, int c[])
        {
            Coord_y_pencils(r, c, &m_d);
        }

     void coords_2d_z(int r, int c[])
        {
            Coord_z_pencils(r, c, &m_d);
        }

protected:
    distribution_t m_d;
    bool m_debug;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 36/41: fp.h
// RELATIVE PATH: dfft/fp.h
////////////////////////////////////////////////////////////////////////////////

#ifndef FP_H
#define FP_H

#include "complex-type.h"
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static bool fp_enable_check = true;

///
// Print warnings about funny floating point numbers
///

// pgCC doesn't yet play well with C99 constructs, so...
#if defined(__cplusplus) && defined(__PGI_)
static inline void fp_check(double x) { }
#else
static inline void fp_check(double x)
{
#if defined(__cplusplus)
    int type = std::fpclassify(x);
#else
    int type = fpclassify(x);
#endif

    if (type == FP_SUBNORMAL) {
        fprintf(stderr, "Warning: fpclassify: FP_SUBNORMAL\n");
    } else if (type == FP_INFINITE) {
        fprintf(stderr, "Warning: fpclassify: FP_INFINITE\n");
    } else if (type == FP_NAN) {
        fprintf(stderr, "Warning: fpclassify: FP_NAN\n");
    }
}
#endif

///
// Find the number of representable floating point numbers between two
// floating point numbers.  Assumes IEEE 754 and 2's complement
// arithmetic.
//
// A separation of 1 corresponds to a relative difference of 1 part
// in 2^53 ~ 10^-16.
///
static inline uint64_t fp_diff(double a, double b)
{
    int64_t ia = *(int64_t *) &a;
    int64_t ib = *(int64_t *) &b;

    if (ia < 0) {
        ia = 0x8000000000000000LL - ia;
    }
    if (ib < 0) {
        ib = 0x8000000000000000LL - ib;
    }
    if (ia > ib) {
        return (uint64_t) (ia - ib);
    } else {
        return (uint64_t) (ib - ia);
    }
}


///
// Compare floating point numbers based on the number of representable
// floating point numbers between them.
//
// A tolerance of 1 corresponds to a relative difference of 1 part
// in 2^53 ~ 10^-16.
///
static inline bool fp_isclose(double a, double b, uint64_t tolerance)
{
    if (fp_enable_check) {
        fp_check(a);
        fp_check(b);
    }
    return fp_diff(a, b) <= tolerance;
}


///
// Compare floating point numbers based on the number of representable
// floating point numbers between them.
//
// A tolerance of 1 corresponds to a relative difference of 1 part
// in 2^53 ~ 10^-16.
///
static inline bool fp_complex_isclose(complex_t a, complex_t b, uint64_t tolerance)
{
    return (fp_isclose(real(a), real(b), tolerance) &&
            fp_isclose(imag(a), imag(b), tolerance));
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 37/41: solver.hpp
// RELATIVE PATH: dfft/solver.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef SOLVER_HPP
#define SOLVER_HPP

#include "complex-type.h"

#if !defined(FFTW3) && defined(PENCIL)
#error PENCIL FFT REQUIRES FFTW3
#endif

#if defined(FFTW3) && defined(PENCIL)
#ifdef ESSL_FFTW
#include <fftw3_essl.h>
#else
#include <fftw3.h>
#endif
#elif defined(FFTW3)
#include <fftw3-mpi.h>
#else
#include <fftw_mpi.h>
#endif

#include <algorithm>
#include <vector>
#include <cassert>

#include "allocator.hpp"
#include "distribution.hpp"

#include "bigchunk.h"

#define CERRILLOS_SLAB_HACK 1

const double pi = 3.14159265358979323846;

// pgCC doesn't yet play well with C99 constructs, so...
#ifdef __PGI__
extern "C" long int lrint(double x);
#endif

#define FFTW_ADDR(X) reinterpret_cast<fftw_complex*>(&(X)[0])

///
// Abstract base class for Poisson solvers.
//
// Derived classes must provide their own implementation of
// initialize_greens_function(), and, if necessary, override the
// backward_solve() and backward_solve_gradient() methods.
///
class SolverBase : public Distribution {

public:

  // methods
  
  SolverBase()
  {
  }
  
  SolverBase(MPI_Comm comm, int ng)
    : Distribution(comm, ng)
  {
    initialize(comm);
  }
  
  SolverBase(MPI_Comm comm, std::vector<int> const & n)
    : Distribution(comm, n)
  {
    initialize(comm);
  }
  
  virtual ~SolverBase()
  {
#if defined(FFTW3) && defined(PENCIL)
    fftw_destroy_plan(m_plan_f_x);
    fftw_destroy_plan(m_plan_f_y);
    fftw_destroy_plan(m_plan_f_z);
    fftw_destroy_plan(m_plan_b_x);
    fftw_destroy_plan(m_plan_b_y);
    fftw_destroy_plan(m_plan_b_z);
#elif defined(FFTW3)
    fftw_destroy_plan(m_plan_f);
    fftw_destroy_plan(m_plan_b);
#else
    fftwnd_mpi_destroy_plan(m_plan_f);
    fftwnd_mpi_destroy_plan(m_plan_b);
#endif
  }
  
  // solve interfaces
  
  void forward_solve(complex_t const *rho)
  {
#if defined(FFTW3) && defined(PENCIL)

    distribution_3_to_2(rho, &m_buf1[0], &m_d, 0);            // rho  --> buf1
    fftw_execute(m_plan_f_x);                                 // buf1 --> buf2
    distribution_2_to_3(&m_buf2[0], &m_buf1[0], &m_d, 0);     // buf2 --> buf1
    distribution_3_to_2(&m_buf1[0], &m_buf2[0], &m_d, 1);     // buf1 --> buf2
    fftw_execute(m_plan_f_y);                                 // buf2 --> buf1
    distribution_2_to_3(&m_buf1[0], &m_buf2[0], &m_d, 1);     // buf1 --> buf2
    distribution_3_to_2(&m_buf2[0], &m_buf1[0], &m_d, 2);     // buf2 --> buf1
    fftw_execute(m_plan_f_z);                                 // buf1 --> buf2

#elif defined(FFTW3)
    distribution_3_to_1(rho, &m_buf1[0], &m_d);             // rho  --> buf1
    fftw_execute(m_plan_f);                                 // buf1 --> buf2
#else
    distribution_3_to_1(rho, &m_buf2[0], &m_d);             // rho  --> buf2
    fftwnd_mpi(m_plan_f, 1,   
	       FFTW_ADDR(m_buf2), 
	       FFTW_ADDR(m_buf3),
	       FFTW_NORMAL_ORDER);                          // buf2 -->buf2
#endif
  }
  
  void backward_solve(complex_t *phi)
  {
    kspace_solve(&m_buf2[0], &m_buf1[0]);                   // buf2 --> buf1
#if defined(FFTW3) && defined(PENCIL)
    fftw_execute(m_plan_b_z);                               // buf1 --> buf3
    distribution_2_to_3(&m_buf3[0], &m_buf1[0], &m_d, 2);   // buf3 --> buf1
    distribution_3_to_2(&m_buf1[0], &m_buf3[0], &m_d, 1);   // buf1 --> buf3
    fftw_execute(m_plan_b_y);                               // buf3 --> buf1
    distribution_2_to_3(&m_buf1[0], &m_buf3[0], &m_d, 1);   // buf1 --> buf3
    distribution_3_to_2(&m_buf3[0], &m_buf1[0], &m_d, 0);   // buf3 --> buf1
    fftw_execute(m_plan_b_x);                               // buf1 --> buf3
    distribution_2_to_3(&m_buf3[0], phi, &m_d, 0);          // buf3 --> phi
#elif defined(FFTW3)
    fftw_execute(m_plan_b);                                 // buf1 --> buf3
    distribution_1_to_3(&m_buf3[0], phi, &m_d);             // buf3 --> phi
#else
    fftwnd_mpi(m_plan_b, 1,
	       (fftw_complex *) &m_buf1[0],
	       (fftw_complex *) &m_buf3[0],
	       FFTW_NORMAL_ORDER);                           // buf1 -->buf1
    distribution_1_to_3(&m_buf1[0], phi, &m_d);              // buf1 --> phi
#endif
  }
  
  void backward_solve_gradient(int axis, complex_t *grad_phi)
  {
    kspace_solve_gradient(axis, &m_buf2[0], &m_buf1[0]);    // buf2 --> buf1
#if defined(FFTW3) && defined(PENCIL)
    fftw_execute(m_plan_b_z);                               // buf1 --> buf3
    distribution_2_to_3(&m_buf3[0], &m_buf1[0], &m_d, 2);   // buf3 --> buf1
    distribution_3_to_2(&m_buf1[0], &m_buf3[0], &m_d, 1);   // buf1 --> buf3
    fftw_execute(m_plan_b_y);                               // buf3 --> buf1
    distribution_2_to_3(&m_buf1[0], &m_buf3[0], &m_d, 1);   // buf1 --> buf3
    distribution_3_to_2(&m_buf3[0], &m_buf1[0], &m_d, 0);   // buf3 --> buf1
    fftw_execute(m_plan_b_x);                               // buf1 --> buf3
    distribution_2_to_3(&m_buf3[0], grad_phi, &m_d, 0);     // buf3 --> grad_phi
#elif defined(FFTW3)
    fftw_execute(m_plan_b);                                 // buf1 --> buf3
    distribution_1_to_3(&m_buf3[0], grad_phi, &m_d);        // buf3 --> grad_phi
#else
    fftwnd_mpi(m_plan_b, 1,
	       (fftw_complex *) &m_buf1[0],
	       (fftw_complex *) &m_buf3[0],
	       FFTW_NORMAL_ORDER);                           // buf1 -> buf1
    distribution_1_to_3(&m_buf1[0], grad_phi, &m_d);         // buf1 --> grad_phi
#endif
  }
  
  void solve(const complex_t *rho, complex_t *phi)
  {
    forward_solve(rho);
    backward_solve(phi);
  }
  
  void solve_gradient(int axis, const complex_t *rho, complex_t *phi)
  {
    forward_solve(rho);
    backward_solve_gradient(axis, phi);
  }
  
  // interfaces for std::vector
  
  void forward_solve(std::vector<complex_t> const & rho)
  {
    forward_solve(&rho[0]);
  }
  
  void backward_solve(std::vector<complex_t> & phi)
  {
    backward_solve(&phi[0]);
  }
  
  void backward_solve_gradient(int axis, std::vector<complex_t> & phi)
  {
    backward_solve_gradient(axis, &phi[0]);
  }
  
  void solve(std::vector<complex_t> const & rho, std::vector<complex_t> & phi)
  {
    solve(&rho[0], &phi[0]);
  }
  
  void solve_gradient(int axis, std::vector<complex_t> const & rho, std::vector<complex_t> & phi)
  {
    solve_gradient(axis, &rho[0], &phi[0]);
  }
  
  
  // analysis interfaces
  
  ///
  // calculate the k-space power spectrum
  //   P(modk) = Sum { |rho(k)|^2 : |k| = modk, k <- [0, ng / 2)^3, periodically extended }
  ///
  void power_spectrum(std::vector<double> & power)
  {
    //intermediate in m_buf2 for both FFTW2 and FFTW3
    std::vector<complex_t, bigchunk_allocator<complex_t> > const & rho = m_buf2;

    int ng = m_d.n[0];
    double volume = 1.0 * ng * ng * ng; 
    double kk, tpi;

    tpi = 2.0*atan(1.0)*4.0;

    // cache periodic ksq
    m_pk_ksq.resize(ng);
    m_pk_cic.resize(ng);
    double ksq_max = 0;
    for (int k = 0; k < ng / 2; ++k) {

      m_pk_ksq[k] = k * k;
      ksq_max = max(ksq_max, m_pk_ksq[k]);

      m_pk_ksq[k + ng / 2] = (k - ng / 2) * (k - ng / 2);
      ksq_max = max(ksq_max, m_pk_ksq[k + ng / 2]);

      kk = tpi*k/ng;
      m_pk_cic[k] = pow(sin(0.5*kk)/(0.5*kk),-4.0);

      kk = tpi*(k-ng/2)/ng;
      m_pk_cic[k + ng/2] = pow(sin(0.5*kk)/(0.5*kk),-4.0);
    }
    m_pk_cic[0] = 1.0;

    long modk_max = lrint(sqrt(3 * ksq_max)); // round to nearest integer
    
    // calculate power spectrum
    power.resize(modk_max + 1);
    power.assign(modk_max + 1, 0.0);

    m_pk_weight.resize(modk_max + 1);
    m_pk_weight.assign(modk_max + 1, 0.0);
    
    /*
!-----3-D anti-CIC filter for deconvolution

      forall(ii=1:ng)kk(ii)=(ii-1)*tpi/(1.0*ng)

      do ii=1,ng
      if(ii.ge.ng/2+1)kk(ii)=(ii-ng-1)*tpi/(1.0*ng)
      enddo

      mult(1)=1.0
      
      forall(ii=2:ng)mult(ii)=
      #      1.0/(sin(kk(ii)/2.0)/(kk(ii)/2.0))**2
      
      forall(ii=1:ng,jj=1:ng,mm=1:ng)erhotr(ii,jj,mm)=
      #      mult(ii)*mult(jj)*mult(mm)*erhotr(ii,jj,mm)
    */
   
    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    int index = 0;
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      int k0 = local_k0 + self_coord[0] * local_dim[0];
      double ksq0 = m_pk_ksq[k0];

      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
        int k1 = local_k1 + self_coord[1] * local_dim[1];
	double ksq1 = m_pk_ksq[k1];

	for (int local_k2 = 0; local_k2 < local_dim[2]; ++local_k2) {
          int k2 = local_k2 + self_coord[2] * local_dim[2];
	  double ksq2 = m_pk_ksq[k2];
	  long modk = lrint(sqrt(ksq0 + ksq1 + ksq2)); //round to nearest int
	  //power[modk] += real(rho[index] * conj(rho[index]));
	  power[modk] += std::real(rho[index] * conj(rho[index])) * m_pk_cic[k0] * m_pk_cic[k1] * m_pk_cic[k2];
	  m_pk_weight[modk] += volume;
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
    
    // accumulate across processors
    MPI_Allreduce(MPI_IN_PLACE, &power[0], power.size(), 
		  MPI_DOUBLE, MPI_SUM, cart_1d());
    MPI_Allreduce(MPI_IN_PLACE, &m_pk_weight[0], m_pk_weight.size(), 
		  MPI_DOUBLE, MPI_SUM, cart_1d());
    
    //make sure we don't divide by zero
    for(size_t i = 0; i < m_pk_weight.size(); ++i) {
      m_pk_weight[i] += 1.0 * (m_pk_weight[i] < 1.0);
    }
    
    // scale power by weight
    std::transform(power.begin(), power.end(), 
		   m_pk_weight.begin(), power.begin(), 
		   std::divides<double>());
  }

  ///
  // General initialization
  ///
  void initialize(MPI_Comm comm, bool transposed_order = false)
  {
    int flags_f;
    int flags_b;
    
    // distribution_init(comm, &n[0], &n[0], &m_d, false);
    // distribution_assert_commensurate(&m_d);
#if defined(FFTW3) && !defined(PENCIL)
    fftw_mpi_init();
#endif
    m_greens_functions_initialized = false;
    m_buf1.resize(local_size());
    m_buf2.resize(local_size());
    m_buf3.resize(local_size());
    
    // create plan for forward and backward DFT's
    flags_f = flags_b = FFTW_ESTIMATE;
#if defined(FFTW3) && defined(PENCIL)
    m_plan_f_x = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_x.n[0]), // const int *n,
                                    m_d.process_topology_2_x.n[1] * m_d.process_topology_2_x.n[2], // howmany
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_x.n[0], // int idist,
                                    FFTW_ADDR(m_buf2),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_x.n[0], // int odist,
                                    FFTW_FORWARD, // int sign,
                                    0); // unsigned flags
    m_plan_f_y = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_y.n[1]), // const int *n,
                                    m_d.process_topology_2_y.n[0] * m_d.process_topology_2_y.n[2], // howmany
                                    FFTW_ADDR(m_buf2),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_y.n[1], // int idist,
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_y.n[1], // int odist,
                                    FFTW_FORWARD, // int sign,
                                    0); // unsigned flags
    m_plan_f_z = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_z.n[2]), // const int *n,
                                    m_d.process_topology_2_z.n[1] * m_d.process_topology_2_z.n[0], // howmany
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_z.n[2], // int idist,
                                    FFTW_ADDR(m_buf2),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_z.n[2], // int odist,
                                    FFTW_FORWARD, // int sign,
                                    0); // unsigned flags
    m_plan_b_x = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_x.n[0]), // const int *n,
                                    m_d.process_topology_2_x.n[1] * m_d.process_topology_2_x.n[2], // howmany
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_x.n[0], // int idist,
                                    FFTW_ADDR(m_buf3),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_x.n[0], // int odist,
                                    FFTW_BACKWARD, // int sign,
                                    0); // unsigned flags
    m_plan_b_y = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_y.n[1]), // const int *n,
                                    m_d.process_topology_2_y.n[0] * m_d.process_topology_2_y.n[2], // howmany
                                    FFTW_ADDR(m_buf3),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_y.n[1], // int idist,
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_y.n[1], // int odist,
                                    FFTW_BACKWARD, // int sign,
                                    0); // unsigned flags
    m_plan_b_z = fftw_plan_many_dft(1, // rank
                                    &(m_d.process_topology_2_z.n[2]), // const int *n,
                                    m_d.process_topology_2_z.n[1] * m_d.process_topology_2_z.n[0], // howmany
                                    FFTW_ADDR(m_buf1),
                                    NULL, // const int *inembed,
                                    1, // int istride,
                                    m_d.process_topology_2_z.n[2], // int idist,
                                    FFTW_ADDR(m_buf3),
                                    NULL, // const int *onembed,
                                    1, // int ostride,
                                    m_d.process_topology_2_z.n[2], // int odist,
                                    FFTW_BACKWARD, // int sign,
                                    0); // unsigned flags
#elif defined(FFTW3)
    if (transposed_order) {
      flags_f |= FFTW_MPI_TRANSPOSED_OUT;
      flags_b |= FFTW_MPI_TRANSPOSED_IN;
    }

#if CERRILLOS_SLAB_HACK == 1
    //attempt to make mpi fftw 3.3 work on more of cerrillos
    //because of green's function application, 
    //does not require changes to simulation code
    flags_f |= FFTW_DESTROY_INPUT;
    flags_b |= FFTW_DESTROY_INPUT;
#endif

    m_plan_f = fftw_mpi_plan_dft_3d(m_d.n[0], m_d.n[1], m_d.n[2],
				    FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf2),
				    comm, FFTW_FORWARD, flags_f);
    m_plan_b = fftw_mpi_plan_dft_3d(m_d.n[0], m_d.n[1], m_d.n[2],
				    FFTW_ADDR(m_buf1), FFTW_ADDR(m_buf3),
				    comm, FFTW_BACKWARD, flags_b);
#else
    m_plan_f = fftw3d_mpi_create_plan(comm, m_d.n[0], m_d.n[1], m_d.n[2], FFTW_FORWARD, flags_f);
    m_plan_b = fftw3d_mpi_create_plan(comm, m_d.n[0], m_d.n[1], m_d.n[2], FFTW_BACKWARD, flags_b);
#endif

  }
  
  ///
  // Solve for the potential by applying the Green's function to the
  // density (in k-space)
  //   rho           density (input)
  //   phi           potential (output)
  ///
  void kspace_solve(const complex_t *rho, complex_t *phi)
  {
    int k[3];
    int index;
    
    initialize_greens_function();

    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    
    index = 0;
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      k[0] = local_k0 + self_coord[0] * local_dim[0];
      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
          k[1] = local_k1 + self_coord[1] * local_dim[1];
	for (int local_k2 = 0;  local_k2 < local_dim[2]; ++local_k2) {
          k[2] = local_k2 + self_coord[2] * local_dim[2];
	  phi[index] = m_green[index] * rho[index];
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
  }
  
  ///
  // Solve for the gradient of the potential along the given axis by
  // applying the derivative Green's function to the density (in
  // k-space)
  //   axis          the axis along which to take the gradient
  //   rho           density (input)
  //   grad_phi      the gradient of the potential (output)
  ///
  void kspace_solve_gradient(int axis, const complex_t *rho, complex_t *grad_phi)
  {
    int k[3];
    int index;

    initialize_greens_function();

    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    
    index = 0;
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      k[0] = local_k0 + self_coord[0] * local_dim[0];
      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
          k[1] = local_k1 + self_coord[1] * local_dim[1];
	for (int local_k2 = 0;  local_k2 < local_dim[2]; ++local_k2) {
          k[2] = local_k2 + self_coord[2] * local_dim[2];
	  grad_phi[index] = I * (- m_gradient[k[axis]]) * m_green[index] * rho[index];
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
  }
  
  ///
  // Allocate and pre-calculate isotropic Green's function and
  // gradient operator.
  ///
  virtual void initialize_greens_function() = 0;
  
protected:
  double max(double a, double b) { return a > b ? a : b; }
  std::vector<double> m_green; // green's function
  std::vector<double> m_gradient; //imaginary part of the gradient in grid units
  std::vector<double> m_pk_cic;
  std::vector<double> m_pk_weight;
  std::vector<int>    m_pk_ksq;
  std::vector<complex_t, bigchunk_allocator<complex_t> > m_buf1;
  std::vector<complex_t, bigchunk_allocator<complex_t> > m_buf2;
  std::vector<complex_t, bigchunk_allocator<complex_t> > m_buf3;
#if defined(FFTW3) && defined(PENCIL)
  fftw_plan m_plan_f_x;
  fftw_plan m_plan_f_y;
  fftw_plan m_plan_f_z;
  fftw_plan m_plan_b_x;
  fftw_plan m_plan_b_y;
  fftw_plan m_plan_b_z;
#elif defined(FFTW3)
  fftw_plan m_plan_f;
  fftw_plan m_plan_b;
#else
  fftwnd_mpi_plan m_plan_f;
  fftwnd_mpi_plan m_plan_b;
#endif
  bool m_greens_functions_initialized;
};


///
//  Poison solver using a 2nd-order discrete Green's function, and a
//  2nd-order derivative.
//
//  G(k) = 1 / (2 * (Sum_i cos(2 pi k_i / n) - 3))
//  (D_i f)(k) =  ( - i * sin(2 pi k / n) / (2 pi / n) )* f(k)
///
class SolverDiscrete : public SolverBase {

public:

  SolverDiscrete(MPI_Comm comm, int ng)
    : SolverBase(comm, ng)
  {
  }
  
  SolverDiscrete(MPI_Comm comm, std::vector<int> n)
    : SolverBase(comm, n)
  {
  }
  
  ///
  // Allocate and pre-calculate isotropic Green's function (1D
  // distribution) and trigonometric factors:
  //   1 / (2 * (Sum_i cos(2 pi k_i / n) - 3))
  ///
  void initialize_greens_function()
  {
    double kstep;
    int index;
    int k[3];
    std::vector<double> cosine;
    
    if (m_greens_functions_initialized) {
      return;
    }
    
    m_greens_functions_initialized = true;
    
    m_green.resize(local_size());
    m_gradient.resize(m_d.n[0]);
    cosine.resize(m_d.n[0]);
    
    // cache trigonometric factors and imaginary part of gradient
    kstep = 2.0 * pi / (double) m_d.n[0];
    for (int kk = 0; kk < m_d.n[0]; ++kk) {
      cosine[kk] = cos(kk * kstep);
      m_gradient[kk] = sin(kk * kstep); // imaginary part of gradient
    }
    
    // cache isotropic Green's function (1D or 2D distribution)
    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    index = 0;
    double coeff = 0.5 / double(global_size());
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      k[0] = local_k0 + self_coord[0] * local_dim[0];
      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
          k[1] = local_k1 + self_coord[1] * local_dim[1];
	for (int local_k2 = 0;  local_k2 < local_dim[2]; ++local_k2) {
          k[2] = local_k2 + self_coord[2] * local_dim[2];
	  m_green[index] = coeff / (cosine[k[0]] + cosine[k[1]] + cosine[k[2]] - 3.0);
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
    // handle the pole
    if (self() == 0) {
      m_green[0] = 0.0;
    }
  }
};


///
//  Poison solver using a 6th-order discrete Green's function with a
//  Gaussian noise-quieting filter function, and a 4th-order
//  derivative.
//
//    G(k) = W(k) * 45/128 / Sum_i [ cos (2 pi k / n)
//                                 - 5/64 cos(4 pi k / n)
//                                 + 1/1024 cos(8 pi k_i / n)
//                                 - 945/1024 ]
//  or
//    G(k) = W(k) / Sum_i ( a0 + a1 cos (2 pi k / n)
//                             + a2 cos (4 pi k / n)
//                             + a3 cos (8 pi k / n) )
//  where
//     a0 = -21/8
//     a1 =  128/45
//     a2 = -2/9
//     a3 =  1/360
//  satisfying
//     a0 + a1 + a2 + a3 = 0
//     (a1 + 4 a2 + 16 a3) = 2
//  and
//    W(k) = exp( - k^2 sigma^2 / 4) [ sin(k/2) / (k/2)]^n_s
//    sigma = 0.8
//    n_s = 3
//
//  The gradient operator (imaginary part, grid units) is
//    (gradient f)(k) =  b1 sin(2 pi k / n) + b2 sin( 4 pi k / n) f(k)
//  where
//     b1 = 4/3
//     b2 = -1/6
//  satisfying
//     b1 + 2 b2 = 1
//     b1 + 8 b2 = 0
///
class SolverQuiet : public SolverBase {

public:

  SolverQuiet(MPI_Comm comm, int ng)
    : SolverBase(comm, ng)
  {
  }
  
  SolverQuiet(MPI_Comm comm, std::vector<int> n)
    : SolverBase(comm, n)
  {
  }
  
  ///
  // Allocate and pre-calculate isotropic Green's function (1D
  // distribution) and trigonometric factors:
  //   1 / (2 * (Sum_i cos(2 pi k_i / n) - 3))
  ///
  void initialize_greens_function()
  {
    double kstep;
    int index;
    int k[3];
    std::vector<double> c1;
    std::vector<double> c2;
    std::vector<double> c3;
    std::vector<double> filter;
    std::vector<double> kperiodic;
    double const a0 = - 21.0 / 8.0;
    double const a1 =   128.0 / 45.0;
    double const a2 = - 2.0 / 9.0;
    double const a3 =   1.0 / 360.0;
    double const b1 =   4.0 / 3.0;
    double const b2 = - 1.0 / 6.0;
    double const sigma = 0.8;
    double const ns = 3.0;
    int ng = m_d.n[0];
    
    if (m_greens_functions_initialized) {
      return;
    }
    
    // check Taylor series coefficent conditions
    assert(fabs(a0 + a1 + a2 + a3) < 1.0e-12);
    assert(fabs(a1 + 4 * a2 + 16 * a3 - 2.0) < 1.0e-12);
    assert(fabs(b1 + 2 * b2 - 1.0) < 1.0e-12);
    assert(fabs(b1 + 8 * b2) < 1.0e-12);
    
    m_greens_functions_initialized = true;
    
    m_green.resize(local_size());
    m_gradient.resize(ng);
    c1.resize(ng);
    c2.resize(ng);
    c3.resize(ng);
    kperiodic.resize(ng);
    filter.resize(ng);
    
    // cache k array with the correct periodicity
    // cache trigonometric factors and imaginary part of gradient
    kstep = 2.0 * pi / static_cast<double>(ng);
    for (int kk = 0; kk < ng; ++kk) {
      c1[kk] = cos(kk * kstep);
      c2[kk] = cos(2 * kk * kstep);
      c3[kk] = cos(4 * kk * kstep);
      if (kk < ng / 2) {
	kperiodic[kk] = kk * kstep;
	kperiodic[kk + ng / 2] = (kk - ng / 2) * kstep;
      }
    }
    
    // cache Green's function filter, and 4th order k-space gradient operator
    filter[0] = 1.0;
    m_gradient[0] = 1.0;
    for (int kk = 1; kk < ng; ++kk) {
      filter[kk] = exp(- 0.25 * sigma * sigma * kperiodic[kk] * kperiodic[kk])
	* pow(sin(0.5 * kperiodic[kk]) / (0.5 * kperiodic[kk]), ns);
      m_gradient[kk] = (b1 * sin(kperiodic[kk]) + b2 * sin(2 * kperiodic[kk]));
    }
    
    // cache isotropic Green's function (1D or 2D distribution)
    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    index = 0;
    double coeff = 1.0 / double(global_size());
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      k[0] = local_k0 + self_coord[0] * local_dim[0];
      double d0 = a0 + a1 * c1[k[0]] + a2 * c2[k[0]] + a3 * c3[k[0]];
      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
          k[1] = local_k1 + self_coord[1] * local_dim[1];
	  double d1 = a0 + a1 * c1[k[1]] + a2 * c2[k[1]] + a3 * c3[k[1]];
	for (int local_k2 = 0;  local_k2 < local_dim[2]; ++local_k2) {
          k[2] = local_k2 + self_coord[2] * local_dim[2];
	  double filt = coeff * filter[k[0]] * filter[k[1]] * filter[k[2]];
	  double d2 = a0 + a1 * c1[k[2]] + a2 * c2[k[2]] + a3 * c3[k[2]];
	  m_green[index] = filt / (d0 + d1 + d2);
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
    
    // handle the pole
    if (self() == 0) {
      m_green[0] = 0.0;
    }
  }
};


///
//  Poisson solver class using continuum Green's function:
//    - 1 / k^2
///
class SolverContinuum : public SolverBase {

public:

  virtual void this_class_is_not_yet_tested_and_should_not_be_used() = 0;
  
  SolverContinuum(MPI_Comm comm, int ng)
    : SolverBase(comm, ng)
  {
  }
  
  SolverContinuum(MPI_Comm comm, std::vector<int> n)
    : SolverBase(comm, n)
  {
  }
  
  ///
  // Allocate and pre-calculate isotropic Green's function and gradient.
  ///
  void initialize_greens_function()
  {
    double kstep;
    double coeff;
    int index;
    int k[3];
    int ng = m_d.n[0];
    
    if (m_greens_functions_initialized) {
      return;
    }
    
    m_greens_functions_initialized = true;
    
    m_green.resize(local_size());
    m_gradient.resize(ng);
    
    // cache imaginary part of gradient, imposing symmetries by hand
    kstep = 2.0 * pi / (double) ng;
    for (int kk = 0; kk < ng / 2; ++kk) {
      m_gradient[kk] = kk * kstep;
      m_gradient[kk + ng / 2] = (kk - ng / 2) * kstep;
    }
    
    // cache isotropic Green's function (1D or 2D distribution)
    int local_dim[3]; 
    int self_coord[3];
#if defined(FFTW3) && defined(PENCIL)
    self_coord[0]=self_2d_z(0);
    self_coord[1]=self_2d_z(1);
    self_coord[2]=self_2d_z(2);
    local_dim[0]=local_ng_2d_z(0);
    local_dim[1]=local_ng_2d_z(1);
    local_dim[2]=local_ng_2d_z(2);
#else
    self_coord[0]=self_1d(0);
    self_coord[1]=self_1d(1);
    self_coord[2]=self_1d(2);
    local_dim[0]=local_ng_1d(0);
    local_dim[1]=local_ng_1d(1);
    local_dim[2]=local_ng_1d(2);
#endif
    index = 0;
    coeff = -1.0 / double(global_size());
    for (int local_k0 = 0; local_k0 < local_dim[0]; ++local_k0) {
      k[0] = local_k0 + self_coord[0] * local_dim[0];
      double k0sq = m_gradient[k[0]] * m_gradient[k[0]];
      for (int local_k1 = 0; local_k1 < local_dim[1]; ++local_k1) {
          k[1] = local_k1 + self_coord[1] * local_dim[1];
	  double k1sq = m_gradient[k[1]] * m_gradient[k[1]];
	for (int local_k2 = 0;  local_k2 < local_dim[2]; ++local_k2) {
          k[2] = local_k2 + self_coord[2] * local_dim[2];
	  double k2sq = m_gradient[k[2]] * m_gradient[k[2]];
	  m_green[index] = coeff / (k0sq + k1sq + k2sq);
	  index++;
	}
	index += m_d.padding[2];
      }
      index += m_d.padding[1];
    }
    // handle the pole
    if (self() == 0) {
      m_green[0] = 0.0;
    }
  }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 38/41: subarray.c
// RELATIVE PATH: dfft/subarray.c
////////////////////////////////////////////////////////////////////////////////

// This is an implementation of MPI subarray's in terms of MPI struct
// used to work around a potential bug in Open MPI's implementation.

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

int MPI_Type_create_subarray(int ndims,
                             int array_of_sizes[],
                             int array_of_subsizes[],
                             int array_of_starts[],
                             int order,
                             MPI_Datatype oldtype,
                             MPI_Datatype *newtype)
{
    MPI_Datatype *t;
    MPI_Aint lb;
    MPI_Aint extent;

    t = malloc((ndims + 1) * sizeof(MPI_Datatype));
    if (!t) {
        perror("out of memory");
    }
    MPI_Type_get_extent(oldtype, &lb, &extent);
    MPI_Type_dup(oldtype, &t[ndims]);
    for (int i = ndims - 1; i >= 0; --i) {
        int blocklength[3];
        MPI_Aint displacement[3];
        MPI_Datatype type[3];

        blocklength[0] = 1;
        displacement[0] = 0;
        type[0] = MPI_LB;

        blocklength[1] = array_of_subsizes[i];
        displacement[1] = extent * array_of_starts[i];
        type[1] = t[i + 1];

        blocklength[2] = 1;
        displacement[2] = extent * array_of_sizes[i];
        type[2] = MPI_UB;

        MPI_Type_create_struct(3,
                               blocklength,
                               displacement,
                               type,
                               &t[i]);
        extent *= array_of_sizes[i];
    }
    MPI_Type_dup(t[0], newtype);
    MPI_Type_commit(newtype);
    for (int i = 0; i < (ndims + 1); ++i) {
        MPI_Type_free(&t[i]);
    }
    free(t);

    return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 39/41: dims-local.c
// RELATIVE PATH: halo-finder-cuda/dims-local.c
////////////////////////////////////////////////////////////////////////////////

#include "dims.h"
#include <assert.h>

#define DIMENSION 3

static int dims_init=0;
static int dims_dims[DIMENSION] = {0,0,0};

int MY_Dims_init_3D(int nnodes, int ndim, int *dims) {
  int i, tmp_nnodes=1;

  assert(ndim == DIMENSION);

  tmp_nnodes = 1;
  for(i=0; i<ndim; i++) {
    dims_dims[i] = dims[i];
    tmp_nnodes *= dims[i];
  }

  assert(tmp_nnodes = nnodes);

  dims_init = 1;

  return 0;
}

int MY_Dims_create_3D(int nnodes, int ndim, int *dims) {
  int i, ret=0;

  assert(ndim == DIMENSION);
  assert(dims[0] == 0);
  assert(dims[1] == 0);
  assert(dims[2] == 0);

  if(dims_init == 0)
#ifndef USE_SERIAL_COSMO
    ret = MPI_Dims_create(nnodes, ndim, dims);
#else
    ret = -1;
#endif
  else {
    for(i=0; i<ndim; i++)
      dims[i] = dims_dims[i];
  }

  return ret;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 40/41: rru_mpi.h
// RELATIVE PATH: halo-finder-cuda/rru_mpi.h
////////////////////////////////////////////////////////////////////////////////

#ifndef RRU_MPI_H
#define RRU_MPI_H

//#ifndef USE_VTK_COSMO
// Needed for some versions of MPI which define these
//#undef SEEK_SET
//#undef SEEK_CUR
//#undef SEEK_END
//#endif

#ifndef MPICH_IGNORE_CXX_SEEK
#define MPICH_IGNORE_CXX_SEEK
#endif
#include <mpi.h>

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 41/41: winDirent.h
// RELATIVE PATH: halo-finder-cuda/winDirent.h
////////////////////////////////////////////////////////////////////////////////

/*****************************************************************************
 * dirent.h - dirent API for Microsoft Visual Studio
 *
 * Copyright (C) 2006 Toni Ronkko
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * ``Software''), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject to
 * the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED ``AS IS'', WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL TONI RONKKO BE LIABLE FOR ANY CLAIM, DAMAGES OR
 * OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
 * ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR
 * OTHER DEALINGS IN THE SOFTWARE.
 *
 * Dec 15, 2009, John Cunningham
 * Added rewinddir member function
 *
 * Jan 18, 2008, Toni Ronkko
 * Using FindFirstFileA and WIN32_FIND_DATAA to avoid converting string
 * between multi-byte and unicode representations.  This makes the
 * code simpler and also allows the code to be compiled under MingW.  Thanks
 * to Azriel Fasten for the suggestion.
 *
 * Mar 4, 2007, Toni Ronkko
 * Bug fix: due to the strncpy_s() function this file only compiled in
 * Visual Studio 2005.  Using the new string functions only when the
 * compiler version allows.
 *
 * Nov  2, 2006, Toni Ronkko
 * Major update: removed support for Watcom C, MS-DOS and Turbo C to
 * simplify the file, updated the code to compile cleanly on Visual
 * Studio 2005 with both unicode and multi-byte character strings,
 * removed rewinddir() as it had a bug.
 *
 * Aug 20, 2006, Toni Ronkko
 * Removed all remarks about MSVC 1.0, which is antiqued now.  Simplified
 * comments by removing SGML tags.
 *
 * May 14 2002, Toni Ronkko
 * Embedded the function definitions directly to the header so that no
 * source modules need to be included in the Visual Studio project.  Removed
 * all the dependencies to other projects so that this very header can be
 * used independently.
 *
 * May 28 1998, Toni Ronkko
 * First version.
 *****************************************************************************/
#ifndef __WINDOWS_DIRENT_H
#define __WINDOWS_DIRENT_H

#include <windows.h>
#include <string.h>
#include <assert.h>

typedef struct dirent
{
   char d_name[MAX_PATH + 1]; /* current dir entry (multi-byte char string) */
   WIN32_FIND_DATAA data;     /* file attributes */
}  dirent;


typedef struct DIR
{
   dirent current;            /* Current directory entry */
   int    cached;             /* Indicates un-processed entry in memory */
   HANDLE search_handle;      /* File search handle */
   char   patt[MAX_PATH + 3]; /* search pattern (3 = pattern + "\\*\0") */
} DIR;


/* Forward declarations */
static DIR *opendir (const char *dirname);
static struct dirent *readdir (DIR *dirp);
static int closedir (DIR *dirp);

#ifndef USE_VTK_COSMO
static void rewinddir(DIR* dirp);
#endif

/* Use the new safe string functions introduced in Visual Studio 2005 */
#if defined(_MSC_VER) && _MSC_VER >= 1400
# define STRNCPY(dest,src,size) strncpy_s((dest),(size),(src),_TRUNCATE)
#else
# define STRNCPY(dest,src,size) strncpy((dest),(src),(size))
#endif


/*****************************************************************************
 * Open directory stream DIRNAME for read and return a pointer to the
 * internal working area that is used to retrieve individual directory
 * entries.
 */
static DIR *opendir(const char *dirname)
{
   DIR *dirp;
   assert (dirname != NULL);
   assert (strlen (dirname) < MAX_PATH);

   /* construct new DIR structure */
   dirp = (DIR*) malloc (sizeof (struct DIR));
   if (dirp != NULL) {
      char *p;

      /* take directory name... */
      STRNCPY (dirp->patt, dirname, sizeof(dirp->patt));
      dirp->patt[MAX_PATH] = '\0';

      /* ... and append search pattern to it */
      p = strchr (dirp->patt, '\0');
      if (dirp->patt < p  &&  *(p-1) != '\\'  &&  *(p-1) != ':') {
         *p++ = '\\';
      }
      *p++ = '*';
      *p = '\0';

      /* open stream and retrieve first file */
      dirp->search_handle = FindFirstFileA (dirp->patt, &dirp->current.data);
      if (dirp->search_handle == INVALID_HANDLE_VALUE) {
         /* invalid search pattern? */
         free (dirp);
         return NULL;
      }

      /* there is an un-processed directory entry in memory now */
      dirp->cached = 1;
   }

   return dirp;
}


/*****************************************************************************
 * Read a directory entry, and return a pointer to a dirent structure
 * containing the name of the entry in d_name field.  Individual directory
 * entries returned by this very function include regular files,
 * sub-directories, pseudo-directories "." and "..", but also volume labels,
 * hidden files and system files may be returned.
 */
static struct dirent *readdir(DIR *dirp)
{
   assert (dirp != NULL);

   if (dirp->search_handle == INVALID_HANDLE_VALUE) {
      /* directory stream was opened/rewound incorrectly or ended normally */
      return NULL;
   }

   /* get next directory entry */
   if (dirp->cached != 0) {
      /* a valid directory entry already in memory */
      dirp->cached = 0;
   } else {
      /* read next directory entry from disk */
      if (FindNextFileA (dirp->search_handle, &dirp->current.data) == FALSE) {
         /* the very last file has been processed or an error occured */
         FindClose (dirp->search_handle);
         dirp->search_handle = INVALID_HANDLE_VALUE;
         return NULL;
      }
   }

   /* copy as a multibyte character string */
   STRNCPY ( dirp->current.d_name,
             dirp->current.data.cFileName,
             sizeof(dirp->current.d_name) );
   dirp->current.d_name[MAX_PATH] = '\0';

   return &dirp->current;
}

/*****************************************************************************
 * Close directory stream opened by opendir() function.  Close of the
 * directory stream invalidates the DIR structure as well as any previously
 * read directory entry.
 */
static int closedir(DIR *dirp)
{
   assert (dirp != NULL);

   /* release search handle */
   if (dirp->search_handle != INVALID_HANDLE_VALUE) {
      FindClose (dirp->search_handle);
      dirp->search_handle = INVALID_HANDLE_VALUE;
   }

   /* release directory handle */
   free (dirp);
   return 0;
}

#ifndef USE_VTK_COSMO

/*****************************************************************************
 * Resets the position of the directory stream to which dirp refers to the
 * beginning of the directory. It also causes the directory stream to refer
 * to the current state of the corresponding directory, as a call to opendir()
 * would have done. If dirp does not refer to a directory stream, the effect
 * is undefined.
 */
static void rewinddir(DIR* dirp)
{
   /* release search handle */
   if (dirp->search_handle != INVALID_HANDLE_VALUE) {
      FindClose (dirp->search_handle);
      dirp->search_handle = INVALID_HANDLE_VALUE;
   }

   /* open new search handle and retrieve first file */
   dirp->search_handle = FindFirstFileA (dirp->patt, &dirp->current.data);
   if (dirp->search_handle == INVALID_HANDLE_VALUE) {
      /* invalid search pattern? */
      free (dirp);
      return;
   }

   /* there is an un-processed directory entry in memory now */
   dirp->cached = 1;
}

#endif

#endif /*__WINDOWS_DIRENT_H*/


