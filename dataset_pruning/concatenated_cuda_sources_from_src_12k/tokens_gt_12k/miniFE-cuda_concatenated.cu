================================================================================
PROGRAM: miniFE-cuda
SOURCE FILES: 138
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/138: Box.hpp
// RELATIVE PATH: basic/Box.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Box_hpp_
#define _Box_hpp_

/**
  * a 'Box' is 3 pairs of ints, where each pair specifies a lower
  * and upper bound for one of the 3 spatial dimensions.
  *
  * This struct stores the 3 pairs as a simple array of 6 ints,
  * but defines the bracket operator so that it can be referenced
  * using 2-dimensional array notation like this:
  * int xmin = box[0][0]; int xmax = box[0][1];
  * int ymin = box[1][0]; int ymax = box[1][1];
  * int zmin = box[2][0]; int zmax = box[2][1];
 */
struct Box {
  int ranges[6];
  int* operator[](int xyz) { return &ranges[xyz*2]; }
  const int* operator[](int xyz) const { return &ranges[xyz*2]; }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 2/138: BoxIterator.hpp
// RELATIVE PATH: basic/BoxIterator.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _BoxTraverser_hpp_
#define _BoxTraverser_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

namespace miniFE {

/** Class for traversing a 3-dimensional 'box' of indices.

  //One way to traverse a 'box[3][2]' is to use a triply-nested for-loop:
  for(int z=box[2][0]; z<box[2][1]; ++z) {
    for(int y=box[1][0]; y<box[1][1]; ++y) {
      for(int x=box[0][0]; x<box[0][1]; ++x) {
        ...
      }
    }
  }

  //Another way is to use this BoxIterator class, like so:
  //BoxIterator iter = BoxIterator::begin(box);
  //BoxIterator end = BoxIterator::end(box);
  for(; iter != end; ++iter) {
    int x = iter.x;
    int y = iter.y;
    int z = iter.z;
    ...
  }
*/
class BoxIterator {
public:
  ~BoxIterator(){}

  static BoxIterator begin(const Box& box)
  {
    return BoxIterator(box);
  }

  static BoxIterator end(const Box& box)
  {
    return BoxIterator(box, true/*at_end==true*/);
  }

  BoxIterator& operator=(const BoxIterator& src)
  {
    box_[0][0] = src.box_[0][0]; box_[0][1] = src.box_[0][1];
    box_[1][0] = src.box_[1][0]; box_[1][1] = src.box_[1][1];
    box_[2][0] = src.box_[2][0]; box_[2][1] = src.box_[2][1];
    x = src.x;
    y = src.y;
    z = src.z;
    return *this;
  }

  BoxIterator& operator++()
  {
    ++x;
    if (x >= box_[0][1]) {
      x = box_[0][0];
      ++y;
      if (y >= box_[1][1]) {
        y = box_[1][0];
        ++z;
        if (z >= box_[2][1]) {
          z = box_[2][1];
          y = box_[1][1];
          x = box_[0][1];
        }
      }
    }
    return *this;
  }

  BoxIterator operator++(int)
  {
    BoxIterator temp = *this;
    ++(*this);
    return temp;
  }

  bool operator==(const BoxIterator& rhs) const
  {
    return x == rhs.x && y == rhs.y && z == rhs.z;
  }

  bool operator!=(const BoxIterator& rhs) const
  {
    return !(this->operator==(rhs));
  }

  int x;
  int y;
  int z;

private:
  BoxIterator(const Box& box, bool at_end = false)
   : x(box[0][0]),
     y(box[1][0]),
     z(box[2][0]),
     box_()
  {
    box_[0][0] = box[0][0]; box_[0][1] = box[0][1];
    box_[1][0] = box[1][0]; box_[1][1] = box[1][1];
    box_[2][0] = box[2][0]; box_[2][1] = box[2][1];
    if (at_end) {
      x = box[0][1];
      y = box[1][1];
      z = box[2][1];
    }
  }

  Box box_;
};//class BoxTraverser

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 3/138: BoxPartition.cpp
// RELATIVE PATH: basic/BoxPartition.cpp
////////////////////////////////////////////////////////////////////////////////


#include <stdio.h>
#include <stdlib.h>

#include <Box.hpp>
#include <BoxPartition.hpp>

/*--------------------------------------------------------------------*/

static int box_map_local_entry( const Box& box ,
                                const int ghost ,
                                int local_x ,
                                int local_y ,
                                int local_z )
{
  const int nx = 2 * ghost + box[0][1] - box[0][0] ;
  const int ny = 2 * ghost + box[1][1] - box[1][0] ;
  const int nz = 2 * ghost + box[2][1] - box[2][0] ;
  int result = -1 ;

  local_x += ghost ;
  local_y += ghost ;
  local_z += ghost ;

  if ( 0 <= local_x && local_x < nx &&
       0 <= local_y && local_y < ny &&
       0 <= local_z && local_z < nz ) {

    result = local_z * ny * nx + local_y * nx + local_x ;
  }
  return result ;
}

int box_map_local( const Box& box_local,
                   const int ghost ,
                   const int box_local_map[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z )
{
  int result = box_map_local_entry(box_local,ghost,local_x,local_y,local_z);

  if ( 0 <= result ) {
    result = box_local_map[ result ];
  }

  return result ;
}

/*--------------------------------------------------------------------*/
/* Recursively split a box into into (up-ip) sub-boxes */

void box_partition( int ip , int up , int axis ,
                    const Box& box,
                    Box* p_box )
{
  const int np = up - ip ;
  if ( 1 == np ) {
    p_box[ip][0][0] = box[0][0] ; p_box[ip][0][1] = box[0][1] ;
    p_box[ip][1][0] = box[1][0] ; p_box[ip][1][1] = box[1][1] ;
    p_box[ip][2][0] = box[2][0] ; p_box[ip][2][1] = box[2][1] ;
  }
  else {
    const int n = box[ axis ][1] - box[ axis ][0] ;
    const int np_low = np / 2 ;  /* Rounded down */
    const int np_upp = np - np_low ;

    const int n_upp = (int) (((double) n) * ( ((double)np_upp) / ((double)np)));
    const int n_low = n - n_upp ;
    const int next_axis = ( axis + 2 ) % 3 ;

    if ( np_low ) { /* P = [ip,ip+np_low) */
      Box dbox ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      dbox[ axis ][1] = dbox[ axis ][0] + n_low ;

      box_partition( ip, ip + np_low, next_axis, dbox, p_box );
    }

    if ( np_upp ) { /* P = [ip+np_low,ip+np_low+np_upp) */
      Box dbox;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      ip += np_low ;
      dbox[ axis ][0] += n_low ;
      dbox[ axis ][1]  = dbox[ axis ][0] + n_upp ;

      box_partition( ip, ip + np_upp, next_axis, dbox, p_box );
    }
  }
}

/*--------------------------------------------------------------------*/

static int box_disjoint( const Box& a , const Box& b)
{
  return a[0][1] <= b[0][0] || b[0][1] <= a[0][0] ||
         a[1][1] <= b[1][0] || b[1][1] <= a[1][0] ||
         a[2][1] <= b[2][0] || b[2][1] <= a[2][0] ;
}

static void resize_int( int ** a , int * allocLen , int newLen )
{
  int k = 32;
  while ( k < newLen ) { k <<= 1 ; }
  if ( NULL == *a )
    { *a = (int*)malloc( sizeof(int)*(*allocLen = k) ); }
  else if ( *allocLen < k ) 
    { *a = (int*)realloc(*a , sizeof(int)*(*allocLen = k)); }
}

static void box_partition_maps( 
  const int np ,
  const int my_p ,
  const Box* pbox,
  const int ghost ,
  int ** map_local_id ,
  int ** map_recv_pc ,
  int ** map_send_pc ,
  int ** map_send_id )
{
  const Box& my_box = pbox[my_p] ;

  const int my_ix = my_box[0][0] ;
  const int my_iy = my_box[1][0] ;
  const int my_iz = my_box[2][0] ;
  const int my_nx = my_box[0][1] - my_box[0][0] ;
  const int my_ny = my_box[1][1] - my_box[1][0] ;
  const int my_nz = my_box[2][1] - my_box[2][0] ;

  const int my_use_nx = 2 * ghost + my_nx ;
  const int my_use_ny = 2 * ghost + my_ny ;
  const int my_use_nz = 2 * ghost + my_nz ;

  const int id_length = my_use_nx * my_use_ny * my_use_nz ;

  int * local_id  = (int *) malloc( id_length * sizeof(int) );
  int * recv_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );
  int * send_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );

  int * send_id  = NULL ;
  int   send_id_size = 0 ;

  int iLocal , iSend ;
  int i ;

  Box my_use_box;

  my_use_box[0][0] = my_box[0][0] - ghost ;
  my_use_box[0][1] = my_box[0][1] + ghost ;
  my_use_box[1][0] = my_box[1][0] - ghost ;
  my_use_box[1][1] = my_box[1][1] + ghost ;
  my_use_box[2][0] = my_box[2][0] - ghost ;
  my_use_box[2][1] = my_box[2][1] + ghost ;

  for ( i = 0 ; i < id_length ; ++i ) { local_id[i] = -1 ; }

  iSend = 0 ;
  iLocal = 0 ;

  /* The vector space is partitioned by processors */

  for ( i = 0 ; i < np ; ++i ) {
    const int ip = ( i + my_p ) % np ;
    recv_pc[i] = iLocal ;
    send_pc[i] = iSend ;

    if ( ! box_disjoint( my_use_box , pbox[ip] ) ) {
      const int p_ix = pbox[ip][0][0] ;
      const int p_iy = pbox[ip][1][0] ;
      const int p_iz = pbox[ip][2][0] ;
      const int p_ex = pbox[ip][0][1] ;
      const int p_ey = pbox[ip][1][1] ;
      const int p_ez = pbox[ip][2][1] ;

      int local_x , local_y , local_z ;

      /* Run the span of global cells that my processor uses */

      for ( local_z = -ghost ; local_z < my_nz + ghost ; ++local_z ) {
      for ( local_y = -ghost ; local_y < my_ny + ghost ; ++local_y ) {
      for ( local_x = -ghost ; local_x < my_nx + ghost ; ++local_x ) {

        const int global_z = local_z + my_iz ;
        const int global_y = local_y + my_iy ;
        const int global_x = local_x + my_ix ;

        const int entry = 
          box_map_local_entry(my_box,ghost,local_x,local_y,local_z);

        if ( entry < 0 ) { abort(); }

        if ( p_iz <= global_z && global_z < p_ez &&
             p_iy <= global_y && global_y < p_ey &&
             p_ix <= global_x && global_x < p_ex ) {

          /* This ordinal is owned by processor 'ip' */

          local_id[ entry ] = iLocal++ ;

#if defined(DEBUG_PRINT)
if ( my_p != ip ) {
  fprintf(stdout,"  (%d,%d,%d) : P%d recv at local %d from P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }

        /* If in my ownership and used by the other processor */
        if ( my_p != ip &&
             /* In my ownership: */
             ( 0 <= local_z && local_z < my_nz &&
               0 <= local_y && local_y < my_ny &&
               0 <= local_x && local_x < my_nx ) &&
             /* In other processors usage: */
             ( p_iz - ghost <= global_z && global_z < p_ez + ghost &&
               p_iy - ghost <= global_y && global_y < p_ey + ghost &&
               p_ix - ghost <= global_x && global_x < p_ex + ghost ) ) {

          resize_int( & send_id , & send_id_size , (iSend + 1) );
          send_id[ iSend ] = local_id[ entry ] ;
          ++iSend ;

#if defined(DEBUG_PRINT)
{
  fprintf(stdout,"  (%d,%d,%d) : P%d send at local %d to P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }
      }
    }
    }
    }
  }
  recv_pc[np] = iLocal ;
  send_pc[np] = iSend ;

  *map_local_id  = local_id ;
  *map_recv_pc   = recv_pc ;
  *map_send_pc   = send_pc ;
  *map_send_id   = send_id ;
}

void box_partition_rcb( const int np , 
                        const int my_p ,
                        const Box& root_box,
                        const int ghost ,
                        Box** pbox,
                        int ** map_local_id ,
                        int ** map_recv_pc ,
                        int ** map_send_pc ,
                        int ** map_send_id )
{
  *pbox = new Box[ np ];

  box_partition( 0 , np , 2 , root_box , *pbox );

  box_partition_maps( np , my_p , *pbox , ghost ,
                      map_local_id , map_recv_pc , 
                      map_send_pc , map_send_id );
}

/*--------------------------------------------------------------------*/

#ifdef UNIT_TEST

static int box_contain( const Box& a , const Box& b )
{
  return a[0][0] <= b[0][0] && b[0][1] <= a[0][1] &&
         a[1][0] <= b[1][0] && b[1][1] <= a[1][1] &&
         a[2][0] <= b[2][0] && b[2][1] <= a[2][1] ;
}

static void box_print( FILE * fp , const Box& a )
{
  fprintf(fp,"{ [ %d , %d ) , [ %d , %d ) , [ %d , %d ) }",
                a[0][0] , a[0][1] ,  
                a[1][0] , a[1][1] ,  
                a[2][0] , a[2][1] );
}

static void test_box( const Box& box , const int np )
{
  const int ncell_box = box[0][1] * box[1][1] * box[2][1] ;
  int ncell_total = 0 ;
  int ncell_min = ncell_box ;
  int ncell_max = 0 ;
  std::vector<Box> pbox(np);
  int i , j ;

  box_partition( 0 , np , 2 , box , &pbox[0] );

  for ( i = 0 ; i < np ; ++i ) {
    const int ncell = ( pbox[i][0][1] - pbox[i][0][0] ) *
                      ( pbox[i][1][1] - pbox[i][1][0] ) *
                      ( pbox[i][2][1] - pbox[i][2][0] );

    if ( ! box_contain( box , pbox[i] ) ) {
      fprintf(stdout,"  OUT OF BOUNDS pbox[%d/%d] = ",i,np);
      box_print(stdout,pbox[i]);
      fprintf(stdout,"\n");
      abort();
    }

    for ( j = i + 1 ; j < np ; ++j ) {
      if ( ! box_disjoint( pbox[i] , pbox[j] ) ) {
        fprintf(stdout,"  NOT DISJOINT pbox[%d/%d] = ",i,np);
        box_print(stdout, pbox[i]);
        fprintf(stdout,"\n");
        fprintf(stdout,"               pbox[%d/%d] = ",j,np);
        box_print(stdout, pbox[j]);
        fprintf(stdout,"\n");
        abort();
      }
    }
    ncell_total += ncell ;

    if ( ncell_max < ncell ) { ncell_max = ncell ; }
    if ( ncell < ncell_min ) { ncell_min = ncell ; }
  }

  if ( ncell_total != ncell_box ) {
    fprintf(stdout,"  WRONG CELL COUNT NP = %d\n",np);
    abort();
  }
  fprintf(stdout,"NP = %d, total = %d, avg = %d, min = %d, max = %d\n",
          np,ncell_box,ncell_box/np,ncell_min,ncell_max);
}

/*--------------------------------------------------------------------*/

static void test_maps( const Box& root_box , const int np )
{
  const int ghost = 1 ;
  const int nx_global = root_box[0][1] - root_box[0][0] ;
  const int ny_global = root_box[1][1] - root_box[1][0] ;
  int ieq , i , j ;
  std::vector<Box> pbox(np);
  int **local_values ;
  int **map_local_id ;
  int **map_recv_pc ;
  int **map_send_pc ;
  int **map_send_id ;

  box_partition( 0 , np , 2 , root_box , &pbox[0] );

  local_values = (int **) malloc( sizeof(int*) * np );
  map_local_id = (int **) malloc( sizeof(int*) * np );
  map_recv_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_id  = (int **) malloc( sizeof(int*) * np );

  /* Set each local value to the global equation number */

  for ( ieq = i = 0 ; i < np ; ++i ) {
    const Box& mybox = pbox[i] ;
    const int nx = mybox[0][1] - mybox[0][0] ;
    const int ny = mybox[1][1] - mybox[1][0] ;
    const int nz = mybox[2][1] - mybox[2][0] ;
    int ix , iy , iz ;

    /* Generate the partition maps for this rank */
    box_partition_maps( np , i , &pbox[0] , ghost ,
                        & map_local_id[i] , & map_recv_pc[i] , 
                        & map_send_pc[i] , & map_send_id[i] );

    local_values[i] = (int *) malloc( sizeof(int) * map_recv_pc[i][np] );

    for ( iz = -ghost ; iz < nz + ghost ; ++iz ) {
    for ( iy = -ghost ; iy < ny + ghost ; ++iy ) {
    for ( ix = -ghost ; ix < nx + ghost ; ++ix ) {
      const int ieq = box_map_local(mybox,ghost,map_local_id[i],ix,iy,iz);

      if ( 0 <= ieq ) {
        const int ix_global = ix + mybox[0][0] ;
        const int iy_global = iy + mybox[1][0] ;
        const int iz_global = iz + mybox[2][0] ;

        if ( root_box[0][0] <= ix_global && ix_global < root_box[0][1] &&
             root_box[1][0] <= iy_global && iy_global < root_box[1][1] &&
             root_box[2][0] <= iz_global && iz_global < root_box[2][1] ) {

          local_values[i][ ieq ] = ix_global +
                                   iy_global * nx_global +
                                   iz_global * nx_global * ny_global ;
        }
        else {
          local_values[i][ ieq ] = -1 ;
        }
      }
    }
    }
    }
  }

  /* Pair-wise compare the local values */
  /* i  == receiving processor rank */
  /* ip == sending   processor rank */
  /* j  == receiving processor data entry for message from 'ip' */
  /* jp == sending   processor data entry for message to   'i' */

  for ( i = 0 ; i < np ; ++i ) {
    for ( j = 1 ; j < np ; ++j ) {
      const int ip = ( i + j ) % np ;
      const int jp = ( i + np - ip ) % np ;
      const int nrecv = map_recv_pc[i] [j+1]  - map_recv_pc[i] [j] ;
      const int nsend = map_send_pc[ip][jp+1] - map_send_pc[ip][jp] ;
      int k ;
      if ( nrecv != nsend ) {
        fprintf(stderr,"P%d recv %d from P%d\n",i,nrecv,ip);
        fprintf(stderr,"P%d send %d to   P%d\n",ip,nsend,i);
        abort();
      }
      for ( k = 0 ; k < nrecv ; ++k ) {
        const int irecv = map_recv_pc[i][j] + k ;
        const int isend = map_send_pc[ip][jp] + k ;
        const int val_irecv = local_values[i][irecv] ;
        const int val_isend = local_values[ip][ map_send_id[ip][isend] ] ;
        if ( val_irecv != val_isend ) {
          fprintf(stderr,"P%d recv[%d] = %d , from P%d\n",i,k,val_irecv,ip);
          fprintf(stderr,"P%d send[%d] = %d , to   P%d\n",ip,k,val_isend,i);
          abort();
        }
      }
    }
  }

  for ( i = 0 ; i < np ; ++i ) {
    free( map_local_id[i] );
    free( map_recv_pc[i] );
    free( map_send_pc[i] );
    free( map_send_id[i] );
    free( local_values[i] );
  }
  free( map_send_id );
  free( map_send_pc );
  free( map_recv_pc );
  free( map_local_id );
  free( local_values );
}

/*--------------------------------------------------------------------*/

int main( int argc , char * argv[] )
{
  int np_max = 256 ;
  Box box = { 0 , 64 , 0 , 64 , 0 , 64 };
  int np = 0 ;

  switch( argc ) {
  case 3:
    sscanf(argv[1],"%d",&np);
    sscanf(argv[2],"%dx%dx%d",& box[0][1] , & box[1][1] , & box[2][1] );
    if ( 0 < np ) { test_box( box , np ); }
    if ( 0 < np ) { test_maps( box , np ); }
    break ;
  default:
    for ( np = 1 ; np <= np_max ; ++np ) {
      test_box( box , np );
      test_maps( box , np );
    }
    break ;
  }
  return 0 ;
}

#endif





////////////////////////////////////////////////////////////////////////////////
// FILE 4/138: BoxPartition.hpp
// RELATIVE PATH: basic/BoxPartition.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _BoxPartition_hpp_
#define _BoxPartition_hpp_

#include <Box.hpp>

/** \brief Recursively split a box into (up-ip) sub-boxes
 */
void box_partition( int ip , int up , int axis ,
                    const Box& box ,
                    Box* p_box );

/** \brief  Partition a { [ix,jx) X [iy,jy) X [iz,jz) } box.
 *
 *  Use recursive coordinate bisection to partition a box 
 *  into np disjoint sub-boxes.  Allocate (via malloc) and
 *  populate the sub-boxes, mapping the local (x,y,z) to
 *  a local ordinal, and mappings for the send-recv messages
 *  to update the ghost cells.
 *
 *  usage:
 *
 *  my_nx = pbox[my_p][0][1] - pbox[my_p][0][0] ;
 *  my_ny = pbox[my_p][1][1] - pbox[my_p][1][0] ;
 *  my_nz = pbox[my_p][2][1] - pbox[my_p][2][0] ;
 *
 *  for ( x = -ghost ; x < my_nx + ghost ; ++x ) {
 *  for ( y = -ghost ; y < my_ny + ghost ; ++y ) {
 *  for ( z = -ghost ; z < my_nz + ghost ; ++z ) {
 *    const int x_global = x + pbox[my_p][0][0] ;
 *    const int y_global = y + pbox[my_p][1][0] ;
 *    const int z_global = z + pbox[my_p][2][0] ;
 *
 *    const int local_ordinal =
 *      box_map_local( pbox[my_p], ghost, map_local_id, x, y, z );
 *
 *    if ( 0 <= local_ordinal ) {
 *    }
 *  }
 *  
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int recv_processor = ( my_p + i ) % np ;
 *    const int recv_ordinal_begin = map_recv_pc[i];
 *    const int recv_ordinal_end   = map_recv_pc[i+1];
 *  }
 *
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int send_processor = ( my_p + i ) % np ;
 *    const int send_map_begin = map_send_pc[i];
 *    const int send_map_end   = map_send_pc[i+1];
 *    for ( j = send_map_begin ; j < send_map_end ; ++j ) {
 *      send_ordinal = map_send_id[j] ;
 *    }
 *  }
 */
void box_partition_rcb( 
  const int np            /**< [in]  Number of partitions */ ,
  const int my_p          /**< [in]  My partition rank    */ ,
  const Box& root_box     /**< [in]  3D Box to partition  */ ,
  const int ghost         /**< [in]  Ghost cell boundary  */ ,
  Box* pbox               /**< [out] Partition's 3D boxes */ ,
  int ** map_local_id     /**< [out] Map local cells */ ,
  int ** map_recv_pc      /**< [out] Receive spans per processor */ ,
  int ** map_send_pc      /**< [out] Send prefix counts per processor */ ,
  int ** map_send_id      /**< [out] Send message ordinals */ );

/* \brief  Map a local (x,y,z) to a local ordinal.
 */
int box_map_local( const Box& box_local ,
                   const int ghost ,
                   const int map_local_id[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 5/138: CSRMatrix.hpp
// RELATIVE PATH: basic/CSRMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _CSRMatrix_hpp_
#define _CSRMatrix_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <algorithm>
#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal,
         typename ComputeNode>
struct
CSRMatrix {
  CSRMatrix(ComputeNode& comp_node)
   : has_local_indices(false),
     rows(), row_offsets(), row_offsets_external(),
     packed_cols(), packed_coefs(),
     num_cols(0),
     compute_node(comp_node)
#ifdef HAVE_MPI
     ,external_index(), external_local_index(), elements_to_send(),
      neighbors(), recv_length(), send_length(), send_buffer(), request()
#endif
  {
  }

  ~CSRMatrix()
  {}

  typedef Scalar        ScalarType;
  typedef LocalOrdinal  LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;
  typedef ComputeNode   ComputeNodeType;

  bool                       has_local_indices;
  std::vector<GlobalOrdinal> rows;
  std::vector<LocalOrdinal>  row_offsets;
  std::vector<LocalOrdinal>  row_offsets_external;
  std::vector<GlobalOrdinal> packed_cols;
  std::vector<Scalar>        packed_coefs;
  LocalOrdinal               num_cols;
  ComputeNode&               compute_node;

#ifdef HAVE_MPI
  std::vector<GlobalOrdinal> external_index;
  std::vector<GlobalOrdinal>  external_local_index;
  std::vector<GlobalOrdinal> elements_to_send;
  std::vector<int>           neighbors;
  std::vector<LocalOrdinal>  recv_length;
  std::vector<LocalOrdinal>  send_length;
  std::vector<Scalar>        send_buffer;
  std::vector<MPI_Request>   request;
#endif

  size_t num_nonzeros() const
  {
    return row_offsets[row_offsets.size()-1];
  }

  void reserve_space(unsigned nrows, unsigned ncols_per_row)
  {
    rows.resize(nrows);
    row_offsets.resize(nrows+1);
    packed_cols.reserve(nrows * ncols_per_row);
    packed_coefs.reserve(nrows * ncols_per_row);
  }

  void get_row_pointers(GlobalOrdinalType row, size_t& row_length,
                        GlobalOrdinalType*& cols,
                        ScalarType*& coefs)
  {
    ptrdiff_t local_row = -1;
    //first see if we can get the local-row index using fast direct lookup:
    if (rows.size() >= 1) {
      ptrdiff_t idx = row - rows[0];
      if (idx < rows.size() && rows[idx] == row) {
        local_row = idx;
      }
    }
 
    //if we didn't get the local-row index using direct lookup, try a
    //more expensive binary-search:
    if (local_row == -1) {
      typename std::vector<GlobalOrdinal>::iterator row_iter =
          std::lower_bound(rows.begin(), rows.end(), row);
  
      //if we still haven't found row, it's not local so jump out:
      if (row_iter == rows.end() || *row_iter != row) {
        row_length = 0;
        return;
      }
  
      local_row = row_iter - rows.begin();
    }

    LocalOrdinalType offset = row_offsets[local_row];
    row_length = row_offsets[local_row+1] - offset;
    cols = &packed_cols[offset];
    coefs = &packed_coefs[offset];
  }
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 6/138: ComputeNodeType.hpp
// RELATIVE PATH: basic/ComputeNodeType.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _ComputeNodeType_hpp_
#define _ComputeNodeType_hpp_

#if defined(MINIFE_HAVE_TBB)

#include <tbb/task_scheduler_init.h>
#include <TBBNode.hpp>
typedef TBBNode ComputeNodeType;

#elif defined(MINIFE_HAVE_TPI)

#include <TPI.h>
#include <TPINode.hpp>
typedef TPINode ComputeNodeType;

#elif defined(MINIFE_HAVE_CUDA)

#include <CudaNode.hpp>
typedef CUDANode ComputeNodeType;

#else

#include <SerialComputeNode.hpp>
typedef SerialComputeNode ComputeNodeType;

#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 7/138: DotOp.hpp
// RELATIVE PATH: basic/DotOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef DOTOP_HPP_
#define DOTOP_HPP_

template <class Scalar>
struct DotOp {
  typedef Scalar ReductionType;

  const Scalar* x;
  const Scalar* y;

  size_t n;

  ReductionType result;

  inline DotOp() {
    result = identity();
  }

  static inline KERNEL_PREFIX ReductionType identity()
  {
    return 0.0;
  }

  inline KERNEL_PREFIX ReductionType reduce(ReductionType u, ReductionType v) const
  {
    return u+v;
  }

  inline KERNEL_PREFIX Scalar generate(int i) const
  {
    return x[i]*y[i];
  }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 8/138: ELLMatrix.hpp
// RELATIVE PATH: basic/ELLMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _ELLMatrix_hpp_
#define _ELLMatrix_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <algorithm>
#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal,
         typename ComputeNode>
struct
ELLMatrix {
  ELLMatrix(ComputeNode& comp_node)
   : has_local_indices(false),
     rows(),
     cols(), coefs(),
     num_cols(0),
     num_cols_per_row(0),
     compute_node(comp_node)
#ifdef HAVE_MPI
     ,external_index(), external_local_index(), elements_to_send(),
      neighbors(), recv_length(), send_length(), send_buffer(), request()
#endif
  {
  }

  ~ELLMatrix()
  {}

  typedef Scalar        ScalarType;
  typedef LocalOrdinal  LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;
  typedef ComputeNode   ComputeNodeType;

  bool                       has_local_indices;
  std::vector<GlobalOrdinal> rows;
  std::vector<GlobalOrdinal> cols;
  std::vector<Scalar>        coefs;
  LocalOrdinal               num_cols;
  LocalOrdinal               num_cols_per_row;
  ComputeNode&               compute_node;

#ifdef HAVE_MPI
  std::vector<GlobalOrdinal> external_index;
  std::vector<GlobalOrdinal>  external_local_index;
  std::vector<GlobalOrdinal> elements_to_send;
  std::vector<int>           neighbors;
  std::vector<LocalOrdinal>  recv_length;
  std::vector<LocalOrdinal>  send_length;
  std::vector<Scalar>        send_buffer;
  std::vector<MPI_Request>   request;
#endif

  size_t num_nonzeros() const
  {
    return rows.size()*num_cols_per_row;
  }

  void reserve_space(unsigned nrows, unsigned ncols_per_row)
  {
    rows.resize(nrows);
    cols.resize(nrows * ncols_per_row);
    coefs.resize(nrows * ncols_per_row);
    num_cols_per_row = ncols_per_row;
  }

  void get_row_pointers(GlobalOrdinalType row, size_t& row_length,
                        GlobalOrdinalType*& cols_ptr,
                        ScalarType*& coefs_ptr)
  {
    ptrdiff_t local_row = -1;
    //first see if we can get the local-row index using fast direct lookup:
    if (rows.size() >= 1) {
      ptrdiff_t idx = row - rows[0];
      if (idx < rows.size() && rows[idx] == row) {
        local_row = idx;
      }
    }
 
    //if we didn't get the local-row index using direct lookup, try a
    //more expensive binary-search:
    if (local_row == -1) {
      typename std::vector<GlobalOrdinal>::iterator row_iter =
          std::lower_bound(rows.begin(), rows.end(), row);
  
      //if we still haven't found row, it's not local so jump out:
      if (row_iter == rows.end() || *row_iter != row) {
        row_length = 0;
        return;
      }
  
      local_row = row_iter - rows.begin();
    }

    cols_ptr = &cols[local_row*num_cols_per_row];
    coefs_ptr = &coefs[local_row*num_cols_per_row];
    
    int idx = num_cols_per_row-1;
    while(idx>=0) {
      if (cols_ptr[idx] != 0) break;
      --idx;
    }
    row_length = idx+1;
  }
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 9/138: FEComputeElem.hpp
// RELATIVE PATH: basic/FEComputeElem.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef FECOMPUTEELEM_HPP_
#define FECOMPUTEELEM_HPP_

#include <Hex8.hpp>

#ifndef KERNEL_PREFIX 
#define KERNEL_PREFIX
#endif

template<typename GlobalOrdinal,typename Scalar>
struct FEComputeElem {
  Scalar* elem_node_coords;
  Scalar* elem_diffusion_matrix;
  Scalar* elem_source_vector;

inline KERNEL_PREFIX void operator()(int i)
{
  unsigned nnodes = miniFE::Hex8::numNodesPerElem;
  unsigned dim = miniFE::Hex8::spatialDim;
  Scalar* coords = elem_node_coords+i*nnodes*dim;
  Scalar* diffusionMat = elem_diffusion_matrix+i*nnodes*nnodes;
  Scalar* sourceVec = elem_source_vector+i*nnodes;

  miniFE::Hex8::diffusionMatrix(coords, diffusionMat);
  miniFE::Hex8::sourceVector(coords, sourceVec);
}
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 10/138: FusedMatvecDotOp.hpp
// RELATIVE PATH: basic/FusedMatvecDotOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef FUSEDMATVECDOTOP_HPP_
#define FUSEDMATVECDOTOP_HPP_

#ifndef KERNEL_PREFIX
#define KERNEL_PREFIX
#endif

template <typename MatrixType,
          typename VectorType>
struct FusedMatvecDotOp {

  typedef typename VectorType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename VectorType::LocalOrdinalType LocalOrdinalType;
  typedef typename VectorType::ScalarType ScalarType;
  typedef ScalarType ReductionType;

  size_t n;

  const LocalOrdinalType*  Arowoffsets;
  const GlobalOrdinalType* Acols;
  const ScalarType*        Acoefs;

  const ScalarType* x;
        ScalarType* y;
  ScalarType beta;

  ReductionType result;

  inline FusedMatvecDotOp() {
    result = identity();
  }

  static inline KERNEL_PREFIX ReductionType identity()
  {
    return 0.0;
  }

  inline KERNEL_PREFIX ReductionType reduce(ReductionType u, ReductionType v) const
  {
    return u+v;
  }

  inline KERNEL_PREFIX ScalarType generate(int row)
  {
    //we count on the caller (ComputeNode) to pass in 'row'
    //in range 0..n-1
  
    ScalarType sum = beta*y[row];

    for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
      sum += Acoefs[i]*x[Acols[i]];
    }

    y[row] = sum;
    return x[row]*sum;
  }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 11/138: GetNodesCoords.hpp
// RELATIVE PATH: basic/GetNodesCoords.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _GETNODESCOORDS_HPP_
#define _GETNODESCOORDS_HPP_

#include <Hex8_enums.hpp>
#include <simple_mesh_description.hpp>

template<typename GlobalOrdinal,typename Scalar>
struct GetNodesCoords {
  const miniFE::simple_mesh_description<GlobalOrdinal>* mesh;
  GlobalOrdinal* elemIDs;
  GlobalOrdinal* node_ordinals;
  Scalar* elem_node_coords;

inline void operator()(int i)
{
  unsigned nnodes = miniFE::Hex8::numNodesPerElem;
  GlobalOrdinal elemID = elemIDs[i];
  GlobalOrdinal* node_ords = node_ordinals+i*nnodes;
  Scalar* node_coords = elem_node_coords+i*nnodes*miniFE::Hex8::spatialDim;
  get_elem_nodes_and_coords(*mesh, elemID, node_ords, node_coords);
}
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 12/138: Hex8_box_utils.hpp
// RELATIVE PATH: basic/Hex8_box_utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Hex8_box_utils_hpp_
#define _Hex8_box_utils_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <stdexcept>

#include <box_utils.hpp>
#include <ElemData.hpp>
#include <simple_mesh_description.hpp>
#include <Hex8.hpp>

namespace miniFE {


template<typename GlobalOrdinal>
void get_hex8_node_ids(int nx, int ny,
                       GlobalOrdinal node0,
                       GlobalOrdinal* elem_node_ids)
{
//Given box dimensions nx and ny, and a starting node
//(local-node-0 for a hex8), compute the other nodes
//of the hex8 using the exodus ordering convention.
  elem_node_ids[0] = node0;
  elem_node_ids[1] = node0 + 1;
  elem_node_ids[2] = node0 + nx + 1;
  elem_node_ids[3] = node0 + nx;
  elem_node_ids[4] = node0 +     nx*ny;
  elem_node_ids[5] = node0 + 1 + nx*ny;
  elem_node_ids[6] = node0 + nx + nx*ny + 1;
  elem_node_ids[7] = node0 + nx + nx*ny;
}

template<typename Scalar>
void get_hex8_node_coords_3d(Scalar x, Scalar y, Scalar z,
                             Scalar hx, Scalar hy, Scalar hz,
                             Scalar* elem_node_coords)
{
  //Input: x,y,z are the coordinates of local-node 0 for a Hex8.
  //'hx', 'hy', 'hz' are the lengths of the sides of the element
  //in each direction.

  elem_node_coords[0] = x;
  elem_node_coords[1] = y;
  elem_node_coords[2] = z;

  elem_node_coords[3] = x + hx;
  elem_node_coords[4] = y;
  elem_node_coords[5] = z;

  elem_node_coords[6] = x + hx;
  elem_node_coords[7] = y + hy;
  elem_node_coords[8] = z;

  elem_node_coords[9]  = x;
  elem_node_coords[10] = y + hy;
  elem_node_coords[11] = z;

  elem_node_coords[12] = x;
  elem_node_coords[13] = y;
  elem_node_coords[14] = z + hz;

  elem_node_coords[15] = x + hx;
  elem_node_coords[16] = y;
  elem_node_coords[17] = z + hz;

  elem_node_coords[18] = x + hx;
  elem_node_coords[19] = y + hy;
  elem_node_coords[20] = z + hz;

  elem_node_coords[21] = x;
  elem_node_coords[22] = y + hy;
  elem_node_coords[23] = z + hz;
}

template<typename GlobalOrdinal, typename Scalar>
void
get_elem_nodes_and_coords(const simple_mesh_description<GlobalOrdinal>& mesh,
                          GlobalOrdinal elemID,
                          GlobalOrdinal* node_ords, Scalar* node_coords)
{
  int global_nodes_x = mesh.global_box[0][1]+1;
  int global_nodes_y = mesh.global_box[1][1]+1;
  int global_nodes_z = mesh.global_box[2][1]+1;
 
  if (elemID < 0) {
    //I don't think this can happen, but check for the sake of paranoia...
    throw std::runtime_error("get_elem_nodes_and_coords ERROR, negative elemID");
  }

  int elem_int_x, elem_int_y, elem_int_z;
  get_int_coords(elemID, global_nodes_x-1, global_nodes_y-1, global_nodes_z-1,
             elem_int_x, elem_int_y, elem_int_z);
  GlobalOrdinal nodeID = get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z, elem_int_x, elem_int_y, elem_int_z);

#ifdef MINIFE_DEBUG
  std::cout<<"\nelemID: "<<elemID<<", nodeID: "<<nodeID<<std::endl;
#endif
  get_hex8_node_ids(global_nodes_x, global_nodes_y, nodeID, node_ords);

  //Map node-IDs to rows because each processor may have a non-contiguous block of
  //node-ids, but needs a contiguous block of row-numbers:
#ifdef MINIFE_DEBUG
  std::cout<<"elem "<<elemID<<" nodes: ";
#endif
  for(int i=0; i<Hex8::numNodesPerElem; ++i) {
#ifdef MINIFE_DEBUG
    std::cout<<node_ords[i]<<" ";
#endif
    node_ords[i] = mesh.map_id_to_row(node_ords[i]);
  }
#ifdef MINIFE_DEBUG
  std::cout << std::endl;
#endif

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];
 
  Scalar ix,iy,iz;
  get_coords<GlobalOrdinal,Scalar>(nodeID, global_nodes_x,global_nodes_y,global_nodes_z,
                            ix,iy,iz);
  Scalar hx = 1.0/global_elems_x;
  Scalar hy = 1.0/global_elems_y;
  Scalar hz = 1.0/global_elems_z;
  get_hex8_node_coords_3d(ix, iy, iz, hx, hy, hz, node_coords);
#ifdef MINIFE_DEBUG
  int offset = 0;
  for(int i=0; i<Hex8::numNodesPerElem; ++i) {
    std::cout << "("<<node_coords[offset++]<<","<<node_coords[offset++]<<","<<node_coords[offset++]<<")";
  }
  std::cout << std::endl;
#endif
}

template<typename GlobalOrdinal, typename Scalar>
void
get_elem_nodes_and_coords(const simple_mesh_description<GlobalOrdinal>& mesh,
                          GlobalOrdinal elemID,
                          ElemData<GlobalOrdinal,Scalar>& elem_data)
{
  get_elem_nodes_and_coords(mesh, elemID, elem_data.elem_node_ids, elem_data.elem_node_coords);
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 13/138: Lock.hpp
// RELATIVE PATH: basic/Lock.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Lock_hpp_
#define _Lock_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#ifdef MINIFE_HAVE_TBB

#include <iostream>
#include <tbb/atomic.h>

namespace miniFE {

static tbb::atomic<size_t> miniFE_num_matrix_conflicts;
static tbb::atomic<size_t> miniFE_num_vector_conflicts;

//We have two lock classes, LockM and LockV. The only reason for
//this is so that they can separately track the number of conflicts
//for matrix accesses versus vector accesses (by incrementing the
//above counters).
//The LockingMatrix class uses LockM, LockingVector uses LockV.

template<typename T>
class LockM {
public:
   // Constructors/destructors
   LockM(tbb::atomic<T>& row)
       : locked_row_(row)
   {
     if (++locked_row_ != 1) {
       unsigned counter = 0;
       while(locked_row_ != 1) {
         ++counter;
       }
       ++miniFE_num_matrix_conflicts;
     }
   }
   ~LockM()
   { --locked_row_; }

private:
   tbb::atomic<T>& locked_row_;
   LockM(const LockM&);
   LockM& operator=(const LockM&);
};

template<typename T>
class LockV {
public:
   // Constructors/destructors
   LockV(tbb::atomic<T>& row)
       : locked_row_(row)
   {
     if (++locked_row_ != 1) {
       unsigned counter = 0;
       while(locked_row_ != 1) {
         ++counter;
       }
       ++miniFE_num_vector_conflicts;
     }
   }
   ~LockV()
   { --locked_row_; }

private:
   tbb::atomic<T>& locked_row_;
   LockV(const LockV&);
   LockV& operator=(const LockV&);
};

}//namespace miniFE

#else
#error "ERROR, this file shouldn't be compiled if MINIFE_HAVE_TBB isn't defined."
#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 14/138: LockingMatrix.hpp
// RELATIVE PATH: basic/LockingMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _LockingMatrix_hpp_
#define _LockingMatrix_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <vector>

#include <Lock.hpp>

namespace miniFE {

template<typename MatrixType>
class LockingMatrix {
public:
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  LockingMatrix(MatrixType& A) : A_(A), myFirstRow_(0), myLastRow_(0), numMyRows_(0), row_locks_()
  {
    if (A_.rows.size() > 0) {
      myFirstRow_ = A_.rows[0];
      myLastRow_ = A_.rows[A_.rows.size()-1];
    }
    numMyRows_ = myLastRow_-myFirstRow_+1;
    row_locks_.resize(numMyRows_);
  }

  void sum_in(GlobalOrdinal row, size_t row_len, const GlobalOrdinal* col_indices, const Scalar* values)
  {
    int local_row = row - myFirstRow_;
    if (local_row >= 0 && local_row < numMyRows_) {
      LockM<int> lock(row_locks_[local_row]);
      sum_into_row(row, row_len, col_indices, values, A_);
    }
  }

private:
  MatrixType& A_;
  GlobalOrdinal myFirstRow_;
  GlobalOrdinal myLastRow_;
  size_t numMyRows_;
  std::vector<tbb::atomic<int> > row_locks_;
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 15/138: LockingVector.hpp
// RELATIVE PATH: basic/LockingVector.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _LockingVector_hpp_
#define _LockingVector_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <vector>

#include <Lock.hpp>

namespace miniFE {

template<typename VectorType>
class LockingVector {
public:
  typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
  typedef typename VectorType::ScalarType Scalar;

  LockingVector(VectorType& x) : x_(x), myFirstRow_(0), myLastRow_(0), numMyRows_(0), row_locks_()
  {
    if (x_.local_size > 0) {
      myFirstRow_ = x_.startIndex;
      myLastRow_ = myFirstRow_ + x_.local_size - 1;
    }
    numMyRows_ = myLastRow_-myFirstRow_+1;
    row_locks_.resize(numMyRows_);
  }

  void sum_in(size_t num_indices, const GlobalOrdinal* indices, const Scalar* values)
  {
    for(int i=0; i<num_indices; ++i) {
      GlobalOrdinal row = indices[i];
      int local_row = row - myFirstRow_;
      if (local_row >= 0 && local_row < numMyRows_) {
        LockV<int> lock(row_locks_[local_row]);
        sum_into_vector(1, &row, &values[i], x_);
      }
    }
  }

private:
  VectorType& x_;
  GlobalOrdinal myFirstRow_;
  GlobalOrdinal myLastRow_;
  size_t numMyRows_;
  std::vector<tbb::atomic<int> > row_locks_;
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 16/138: MatrixCopyOp.hpp
// RELATIVE PATH: basic/MatrixCopyOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _MatrixCopyOp_hpp_
#define _MatrixCopyOp_hpp_

template<typename MatrixType>
struct MatrixCopyOp {
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::ScalarType ScalarType;

  const GlobalOrdinalType* src_rows;
  const LocalOrdinalType*  src_rowoffsets;
  const GlobalOrdinalType* src_cols;
  const ScalarType*        src_coefs;

  GlobalOrdinalType* dest_rows;
  LocalOrdinalType*  dest_rowoffsets;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;

  inline void operator()(int i)
  {
    dest_rows[i] = src_rows[i];
    dest_rowoffsets[i] = src_rowoffsets[i];
    for(int j=src_rowoffsets[i]; j<src_rowoffsets[i+1]; ++j) {
      dest_cols[j] = src_cols[j];
      dest_coefs[j] = src_coefs[j];
    }
  }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 17/138: MatrixInitOp.hpp
// RELATIVE PATH: basic/MatrixInitOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _MatrixInitOp_hpp_
#define _MatrixInitOp_hpp_

#include <simple_mesh_description.hpp>
#include <box_utils.hpp>
#include <ComputeNodeType.hpp>

#include <CSRMatrix.hpp>
#include <ELLMatrix.hpp>

#include <algorithm>

template<typename GlobalOrdinal>
void sort_if_needed(GlobalOrdinal* list,
                    GlobalOrdinal list_len)
{
  bool need_to_sort = false;
  for(GlobalOrdinal i=list_len-1; i>=1; --i) {
    if (list[i] < list[i-1]) {
      need_to_sort = true;
      break;
    }
  }

  if (need_to_sort) {
    std::sort(list,list+list_len);
  }
}

template<typename MatrixType>
struct MatrixInitOp {
};

template<>
struct MatrixInitOp<miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,ComputeNodeType> > {
  MatrixInitOp(const std::vector<MINIFE_GLOBAL_ORDINAL>& rows_vec,
               const std::vector<MINIFE_LOCAL_ORDINAL>& row_offsets_vec,
               const std::vector<int>& row_coords_vec,
               int global_nx, int global_ny, int global_nz,
               MINIFE_GLOBAL_ORDINAL global_n_rows,
               const miniFE::simple_mesh_description<MINIFE_GLOBAL_ORDINAL>& input_mesh,
               miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,ComputeNodeType>& matrix)
   : rows(&rows_vec[0]),
     row_offsets(&row_offsets_vec[0]),
     row_coords(&row_coords_vec[0]),
     global_nodes_x(global_nx),
     global_nodes_y(global_ny),
     global_nodes_z(global_nz),
     global_nrows(global_n_rows),
     mesh(&input_mesh),
     dest_rows(&matrix.rows[0]),
     dest_rowoffsets(&matrix.row_offsets[0]),
     dest_cols(&matrix.packed_cols[0]),
     dest_coefs(&matrix.packed_coefs[0]),
     n(matrix.rows.size())
  {
    matrix.packed_cols.resize(row_offsets_vec[n]);
    matrix.packed_coefs.resize(row_offsets_vec[n]);
    dest_rowoffsets[n] = row_offsets_vec[n];
  }

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const GlobalOrdinalType* rows;
  const LocalOrdinalType*  row_offsets;
  const int*               row_coords;

  int global_nodes_x;
  int global_nodes_y;
  int global_nodes_z;

  GlobalOrdinalType global_nrows;

  GlobalOrdinalType* dest_rows;
  LocalOrdinalType*  dest_rowoffsets;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;

  const miniFE::simple_mesh_description<GlobalOrdinalType>* mesh;

  inline void operator()(int i)
  {
    dest_rows[i] = rows[i];
    int offset = row_offsets[i];
    dest_rowoffsets[i] = offset;
    int ix = row_coords[i*3];
    int iy = row_coords[i*3+1];
    int iz = row_coords[i*3+2];
    GlobalOrdinalType nnz = 0;
    for(int sz=-1; sz<=1; ++sz)
      for(int sy=-1; sy<=1; ++sy)
        for(int sx=-1; sx<=1; ++sx) {
          GlobalOrdinalType col_id =
              miniFE::get_id<GlobalOrdinalType>(global_nodes_x, global_nodes_y, global_nodes_z,
                                   ix+sx, iy+sy, iz+sz);
          if (col_id >= 0 && col_id < global_nrows) {
            GlobalOrdinalType col = mesh->map_id_to_row(col_id);
            dest_cols[offset+nnz] = col;
            dest_coefs[offset+nnz] = 0;
            ++nnz;
          }
        }

    sort_if_needed(&dest_cols[offset], nnz);
  }
};

template<>
struct MatrixInitOp<miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,ComputeNodeType> > {
  MatrixInitOp(const std::vector<MINIFE_GLOBAL_ORDINAL>& rows_vec,
               const std::vector<MINIFE_LOCAL_ORDINAL>& /*row_offsets_vec*/,
               const std::vector<int>& row_coords_vec,
               int global_nx, int global_ny, int global_nz,
               MINIFE_GLOBAL_ORDINAL global_n_rows,
               const miniFE::simple_mesh_description<MINIFE_GLOBAL_ORDINAL>& input_mesh,
               miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,ComputeNodeType>& matrix)
   : rows(&rows_vec[0]),
     row_coords(&row_coords_vec[0]),
     global_nodes_x(global_nx),
     global_nodes_y(global_ny),
     global_nodes_z(global_nz),
     global_nrows(global_n_rows),
     mesh(&input_mesh),
     dest_rows(&matrix.rows[0]),
     dest_cols(&matrix.cols[0]),
     dest_coefs(&matrix.coefs[0]),
     n(matrix.rows.size()),
     ncols_per_row(matrix.num_cols_per_row)
  {
  }

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const GlobalOrdinalType* rows;
  const int*               row_coords;

  int global_nodes_x;
  int global_nodes_y;
  int global_nodes_z;

  GlobalOrdinalType global_nrows;

  GlobalOrdinalType* dest_rows;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;
  int ncols_per_row;

  const miniFE::simple_mesh_description<GlobalOrdinalType>* mesh;

  inline void operator()(int i)
  {
    dest_rows[i] = rows[i];
    int offset = i*ncols_per_row;
    int ix = row_coords[i*3];
    int iy = row_coords[i*3+1];
    int iz = row_coords[i*3+2];
    GlobalOrdinalType nnz = 0;
    for(int sz=-1; sz<=1; ++sz)
      for(int sy=-1; sy<=1; ++sy)
        for(int sx=-1; sx<=1; ++sx) {
          GlobalOrdinalType col_id =
              miniFE::get_id<GlobalOrdinalType>(global_nodes_x, global_nodes_y, global_nodes_z,
                                   ix+sx, iy+sy, iz+sz);
          if (col_id >= 0 && col_id < global_nrows) {
            GlobalOrdinalType col = mesh->map_id_to_row(col_id);
            dest_cols[offset+nnz] = col;
            dest_coefs[offset+nnz] = 0;
            ++nnz;
          }
        }

    sort_if_needed(&dest_cols[offset], nnz);
  }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 18/138: MatvecOp.hpp
// RELATIVE PATH: basic/MatvecOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _MatvecOp_hpp_
#define _MatvecOp_hpp_

#ifndef KERNEL_PREFIX
#define KERNEL_PREFIX
#endif

#include <CSRMatrix.hpp>
#include <ELLMatrix.hpp>
#include <ComputeNodeType.hpp>

template<typename MatrixType>
struct MatvecOp {
};

template<>
struct MatvecOp<miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL, ComputeNodeType> > {
  MatvecOp(miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL, ComputeNodeType>& A)
  : n(A.rows.size()),
    Arowoffsets(&A.row_offsets[0]),
    Acols(&A.packed_cols[0]),
    Acoefs(&A.packed_coefs[0])
  {
  }

  size_t n;

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const LocalOrdinalType*  Arowoffsets;
  const GlobalOrdinalType* Acols;
  const ScalarType*        Acoefs;

  const ScalarType* x;
        ScalarType* y;
  ScalarType beta;

  inline KERNEL_PREFIX void operator()(int row)
  {
    //we count on the caller (ComputeNode) to pass in 'row'
    //in range 0..n-1
  
    ScalarType sum = beta*y[row];

    for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
      sum += Acoefs[i]*x[Acols[i]];
    }

    y[row] = sum;
  }

};//struct MatvecOp

template<>
struct MatvecOp<miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL, ComputeNodeType> > {
  MatvecOp(miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL, ComputeNodeType>& A)
  : n(A.rows.size()),
    Acols(&A.cols[0]),
    Acoefs(&A.coefs[0]),
    ncols_per_row(A.num_cols_per_row)
  {
  }

  size_t n;

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const GlobalOrdinalType* Acols;
  const ScalarType*        Acoefs;
  int ncols_per_row;

  const ScalarType* x;
        ScalarType* y;
  ScalarType beta;

  inline KERNEL_PREFIX void operator()(int row)
  {
    //we count on the caller (ComputeNode) to pass in 'row'
    //in range 0..n-1
  
    ScalarType sum = beta*y[row];

    for(LocalOrdinalType i=0; i<ncols_per_row; ++i) {
      GlobalOrdinalType col = Acols[row*ncols_per_row + i];
      ScalarType coef      = Acoefs[row*ncols_per_row + i];
      if (coef != 0) sum += coef*x[col];
    }

    y[row] = sum;
  }

};//struct MatvecOp

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 19/138: MemInitOp.hpp
// RELATIVE PATH: basic/MemInitOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef MEMINITOP_HPP_
#define MEMINITOP_HPP_

template <class Scalar>
struct MemInitOp {
  Scalar* ptr;
  size_t n;
  inline void operator()(size_t i)
  {
    ptr[i] = 0;
  }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 20/138: NoOpMemoryModel.hpp
// RELATIVE PATH: basic/NoOpMemoryModel.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _NoOpMemoryModel_hpp_
#define _NoOpMemoryModel_hpp_

class NoOpMemoryModel {
  public:
    NoOpMemoryModel(){}
    virtual ~NoOpMemoryModel(){}

    template<class T>
    T* get_buffer(const T* host_ptr, size_t buf_size)
    { return const_cast<T*>(host_ptr); }

    template<class T>
    void destroy_buffer(T*& device_ptr)
    { }

    template<class T>
    void copy_to_buffer(const T* host_ptr, size_t buf_size, T* device_ptr)
    { }

    template<class T>
    void copy_from_buffer(T* host_ptr, size_t buf_size, const T* device_ptr)
    { }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 21/138: SerialComputeNode.hpp
// RELATIVE PATH: basic/SerialComputeNode.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef SERIALCOMPUTENODE_HPP_
#define SERIALCOMPUTENODE_HPP_

#include <NoOpMemoryModel.hpp>

class SerialComputeNode : public NoOpMemoryModel {
  public:
    template <class WDP>
    void parallel_for(unsigned int length, WDP wd) {
      for(int i=0; i<length; ++i) {
        wd(i);
      }
    }

    template <class WDP>
    void parallel_reduce(unsigned int length, WDP &wd) {
      wd.result = wd.identity();
      for(int i=0; i<length; ++i) {
        wd.result = wd.reduce(wd.result, wd.generate(i));
      }
    }

};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 22/138: SparseMatrix_functions.hpp
// RELATIVE PATH: basic/SparseMatrix_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _SparseMatrix_functions_hpp_
#define _SparseMatrix_functions_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <set>
#include <algorithm>
#include <sstream>
#include <fstream>

#include <Vector.hpp>
#include <Vector_functions.hpp>
#include <ElemData.hpp>
#include <FusedMatvecDotOp.hpp>
#include <MatvecOp.hpp>
#include <MatrixInitOp.hpp>
#include <MatrixCopyOp.hpp>
#include <exchange_externals.hpp>
#include <mytimer.hpp>

#ifdef MINIFE_HAVE_TBB
#include <LockingMatrix.hpp>
#endif

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
void init_matrix(MatrixType& M,
                 const std::vector<typename MatrixType::GlobalOrdinalType>& rows,
                 const std::vector<typename MatrixType::LocalOrdinalType>& row_offsets,
                 const std::vector<int>& row_coords,
                 int global_nodes_x,
                 int global_nodes_y,
                 int global_nodes_z,
                 typename MatrixType::GlobalOrdinalType global_nrows,
                 const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh)
{
  MatrixInitOp<MatrixType> mat_init(rows, row_offsets, row_coords,
                                 global_nodes_x, global_nodes_y, global_nodes_z,
                                 global_nrows, mesh, M);

#ifdef MINIFE_HAVE_CUDA
//if on cuda, don't do this with parallel_for...
  for(size_t i=0; i<mat_init.n; ++i) {
    mat_init(i);
  }
#else
  M.compute_node.parallel_for(mat_init.n, mat_init);
#endif
}

template<typename T,
         typename U>
void sort_with_companions(ptrdiff_t len, T* array, U* companions)
{
  ptrdiff_t i, j, index;
  U companion;

  for (i=1; i < len; i++) {
    index = array[i];
    companion = companions[i];
    j = i;
    while ((j > 0) && (array[j-1] > index))
    {
      array[j] = array[j-1];
      companions[j] = companions[j-1];
      j = j - 1;
    }
    array[j] = index;
    companions[j] = companion;
  }
}

template<typename MatrixType>
void write_matrix(const std::string& filename, 
                  MatrixType& mat)
{
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::ScalarType ScalarType;

  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  std::ostringstream osstr;
  osstr << filename << "." << numprocs << "." << myproc;
  std::string full_name = osstr.str();
  std::ofstream ofs(full_name.c_str());

  size_t nrows = mat.rows.size();
  size_t nnz = mat.num_nonzeros();

  for(int p=0; p<numprocs; ++p) {
    if (p == myproc) {
      if (p == 0) {
        ofs << nrows << " " << nnz << std::endl;
      }
      for(size_t i=0; i<nrows; ++i) {
        size_t row_len = 0;
        GlobalOrdinalType* cols = NULL;
        ScalarType* coefs = NULL;
        mat.get_row_pointers(mat.rows[i], row_len, cols, coefs);

        for(size_t j=0; j<row_len; ++j) {
          ofs << mat.rows[i] << " " << cols[j] << " " << coefs[j] << std::endl;
        }
      }
    }
#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
}

template<typename GlobalOrdinal,typename Scalar>
void
sum_into_row(int row_len,
             GlobalOrdinal* row_indices,
             Scalar* row_coefs,
             int num_inputs,
             const GlobalOrdinal* input_indices,
             const Scalar* input_coefs)
{
  for(size_t i=0; i<num_inputs; ++i) {
    GlobalOrdinal* loc = std::lower_bound(row_indices, row_indices+row_len,
                                          input_indices[i]);
    if (loc-row_indices < row_len && *loc == input_indices[i]) {
//if(flag && *loc==6)
//std::cout<<"  ("<<*loc<<":"<<row_coefs[loc-row_indices]<<" += "<<input_coefs[i]<<")"<<std::endl;
      row_coefs[loc-row_indices] += input_coefs[i];
    }
  }
}

template<typename MatrixType>
void
sum_into_row(typename MatrixType::GlobalOrdinalType row,
             size_t num_indices,
             const typename MatrixType::GlobalOrdinalType* col_inds,
             const typename MatrixType::ScalarType* coefs,
             MatrixType& mat)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t row_len = 0;
  GlobalOrdinal* mat_row_cols = NULL;
  Scalar* mat_row_coefs = NULL;

  mat.get_row_pointers(row, row_len, mat_row_cols, mat_row_coefs);
  if (row_len == 0) return;

  sum_into_row(row_len, mat_row_cols, mat_row_coefs, num_indices, col_inds, coefs);
}

template<typename MatrixType>
void
sum_in_symm_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   MatrixType& mat)
{
  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

//indices is length num (which should be nodes-per-elem)
//coefs is the upper triangle of the element diffusion matrix
//which should be length num*(num+1)/2
//std::cout<<std::endl;

  int row_offset = 0;
  bool flag = false;
  for(size_t i=0; i<num; ++i) {
    GlobalOrdinal row = indices[i];
 
    const Scalar* row_coefs = &coefs[row_offset];
    const GlobalOrdinal* row_col_inds = &indices[i];
    size_t row_len = num - i;
    row_offset += row_len;

    size_t mat_row_len = 0;
    GlobalOrdinal* mat_row_cols = NULL;
    Scalar* mat_row_coefs = NULL;
  
    mat.get_row_pointers(row, mat_row_len, mat_row_cols, mat_row_coefs);
    if (mat_row_len == 0) continue;

    sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
                 row_len, row_col_inds, row_coefs);

    int offset = i;
    for(size_t j=0; j<i; ++j) {
      Scalar coef = coefs[offset];
//std::cout<<"i: "<<i<<", j: "<<j<<", offset: "<<offset<<std::endl;
      sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
                   1, &indices[j], &coef);
      offset += num - (j+1);
    }
  }
}

template<typename MatrixType>
void
sum_in_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   MatrixType& mat)
{
  size_t offset = 0;

  for(size_t i=0; i<num; ++i) {
    sum_into_row(indices[i], num,
                 &indices[0], &coefs[offset], mat);
    offset += num;
  }
}

template<typename GlobalOrdinal, typename Scalar,
         typename MatrixType, typename VectorType>
void
sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
                              MatrixType& A, VectorType& b)
{
  sum_in_symm_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                     elem_data.elem_diffusion_matrix, A);
  sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                  elem_data.elem_source_vector, b);
}

#ifdef MINIFE_HAVE_TBB
template<typename MatrixType>
void
sum_in_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   LockingMatrix<MatrixType>& mat)
{
  size_t offset = 0;

  for(size_t i=0; i<num; ++i) {
    mat.sum_in(indices[i], num, &indices[0], &coefs[offset]);
    offset += num;
  }
}

template<typename GlobalOrdinal, typename Scalar,
         typename MatrixType, typename VectorType>
void
sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
                              LockingMatrix<MatrixType>& A, LockingVector<VectorType>& b)
{
  sum_in_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                     elem_data.elem_diffusion_matrix, A);
  sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                  elem_data.elem_source_vector, b);
}
#endif

template<typename MatrixType>
void
add_to_diagonal(typename MatrixType::ScalarType value, MatrixType& mat)
{
  for(size_t i=0; i<mat.rows.size(); ++i) {
    sum_into_row(mat.rows[i], 1, &mat.rows[i], &value, mat);
  }
}

template<typename MatrixType>
double
parallel_memory_overhead_MB(const MatrixType& A)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  double mem_MB = 0;

#ifdef HAVE_MPI
  double invMB = 1.0/(1024*1024);
  mem_MB = invMB*A.external_index.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.external_local_index.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.elements_to_send.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.neighbors.size()*sizeof(int);
  mem_MB += invMB*A.recv_length.size()*sizeof(LocalOrdinal);
  mem_MB += invMB*A.send_length.size()*sizeof(LocalOrdinal);

  double tmp = mem_MB;
  MPI_Allreduce(&tmp, &mem_MB, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

  return mem_MB;
}

template<typename MatrixType>
void rearrange_matrix_local_external(MatrixType& A)
{
  //This function will rearrange A so that local entries are contiguous at the front
  //of A's memory, and external entries are contiguous at the back of A's memory.
  //
  //A.row_offsets will describe where the local entries occur, and
  //A.row_offsets_external will describe where the external entries occur.

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t nrows = A.rows.size();
  std::vector<LocalOrdinal> tmp_row_offsets(nrows*2);
  std::vector<LocalOrdinal> tmp_row_offsets_external(nrows*2);

  LocalOrdinal num_local_nz = 0;
  LocalOrdinal num_extern_nz = 0;

  //First sort within each row of A, so that local entries come
  //before external entries within each row.
  //tmp_row_offsets describe the locations of the local entries, and
  //tmp_row_offsets_external describe the locations of the external entries.
  //
  for(size_t i=0; i<nrows; ++i) {
    GlobalOrdinal* row_begin = &A.packed_cols[A.row_offsets[i]];
    GlobalOrdinal* row_end = &A.packed_cols[A.row_offsets[i+1]];

    Scalar* coef_row_begin = &A.packed_coefs[A.row_offsets[i]];

    tmp_row_offsets[i*2] = A.row_offsets[i];
    tmp_row_offsets[i*2+1] = A.row_offsets[i+1];
    tmp_row_offsets_external[i*2] = A.row_offsets[i+1];
    tmp_row_offsets_external[i*2+1] = A.row_offsets[i+1];

    ptrdiff_t row_len = row_end - row_begin;

    sort_with_companions(row_len, row_begin, coef_row_begin);

    GlobalOrdinal* row_iter = std::lower_bound(row_begin, row_end, nrows);

    LocalOrdinal offset = A.row_offsets[i] + row_iter-row_begin;
    tmp_row_offsets[i*2+1] = offset;
    tmp_row_offsets_external[i*2] = offset;

    num_local_nz += tmp_row_offsets[i*2+1]-tmp_row_offsets[i*2];
    num_extern_nz += tmp_row_offsets_external[i*2+1]-tmp_row_offsets_external[i*2];
  }

  //Next, copy the external entries into separate arrays.

  std::vector<GlobalOrdinal> ext_cols(num_extern_nz);
  std::vector<Scalar> ext_coefs(num_extern_nz);
  std::vector<LocalOrdinal> ext_offsets(nrows+1);
  LocalOrdinal offset = 0;
  for(size_t i=0; i<nrows; ++i) {
    ext_offsets[i] = offset;
    for(LocalOrdinal j=tmp_row_offsets_external[i*2];
                     j<tmp_row_offsets_external[i*2+1]; ++j) {
      ext_cols[offset] = A.packed_cols[j];
      ext_coefs[offset++] = A.packed_coefs[j];
    }
  }
  ext_offsets[nrows] = offset;

  //Now slide all local entries down to the beginning of A's packed arrays

  A.row_offsets.resize(nrows+1);
  offset = 0;
  for(size_t i=0; i<nrows; ++i) {
    A.row_offsets[i] = offset;
    for(LocalOrdinal j=tmp_row_offsets[i*2]; j<tmp_row_offsets[i*2+1]; ++j) {
      A.packed_cols[offset] = A.packed_cols[j];
      A.packed_coefs[offset++] = A.packed_coefs[j];
    }
  }
  A.row_offsets[nrows] = offset;

  //Finally, copy the external entries back into A.packed_cols and
  //A.packed_coefs, starting at the end of the local entries.

  for(LocalOrdinal i=offset; i<offset+ext_cols.size(); ++i) {
    A.packed_cols[i] = ext_cols[i-offset];
    A.packed_coefs[i] = ext_coefs[i-offset];
  }

  A.row_offsets_external.resize(nrows+1);
  for(size_t i=0; i<=nrows; ++i) A.row_offsets_external[i] = ext_offsets[i] + offset;
}

//------------------------------------------------------------------------
template<typename MatrixType>
void
zero_row_and_put_1_on_diagonal(MatrixType& A, typename MatrixType::GlobalOrdinalType row)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t row_len = 0;
  GlobalOrdinal* cols = NULL;
  Scalar* coefs = NULL;
  A.get_row_pointers(row, row_len, cols, coefs);
  
  for(size_t i=0; i<row_len; ++i) {
    if (cols[i] == row) coefs[i] = 1;
    else coefs[i] = 0;
  }
}

//------------------------------------------------------------------------
template<typename MatrixType,
         typename VectorType>
void
impose_dirichlet(typename MatrixType::ScalarType prescribed_value,
                    MatrixType& A,
                    VectorType& b,
                    int global_nx,
                    int global_ny,
                    int global_nz,
                    const std::set<typename MatrixType::GlobalOrdinalType>& bc_rows)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  GlobalOrdinal first_local_row = A.rows.size()>0 ? A.rows[0] : 0;
  GlobalOrdinal last_local_row  = A.rows.size()>0 ? A.rows[A.rows.size()-1] : -1;

  typename std::set<GlobalOrdinal>::const_iterator
    bc_iter = bc_rows.begin(), bc_end = bc_rows.end();
  for(; bc_iter!=bc_end; ++bc_iter) {
    GlobalOrdinal row = *bc_iter;
    if (row >= first_local_row && row <= last_local_row) {
      size_t local_row = row - first_local_row;
      b.coefs[local_row] = prescribed_value;
      zero_row_and_put_1_on_diagonal(A, row);
    }
  }

  for(size_t i=0; i<A.rows.size(); ++i) {
    GlobalOrdinal row = A.rows[i];

    if (bc_rows.find(row) != bc_rows.end()) continue;

    size_t row_length = 0;
    GlobalOrdinal* cols = NULL;
    Scalar* coefs = NULL;
    A.get_row_pointers(row, row_length, cols, coefs);

    Scalar sum = 0;
    for(size_t j=0; j<row_length; ++j) {
      if (bc_rows.find(cols[j]) != bc_rows.end()) {
        sum += coefs[j];
        coefs[j] = 0;
      }
    }

    b.coefs[i] -= sum*prescribed_value;
  }
}

static timer_type exchtime = 0;

//------------------------------------------------------------------------
//Compute matrix vector product y = A*x and return dot(x,y), where:
//
// A - input matrix
// x - input vector
// y - result vector
//
template<typename MatrixType,
         typename VectorType>
typename TypeTraits<typename VectorType::ScalarType>::magnitude_type
matvec_and_dot(MatrixType& A,
               VectorType& x,
               VectorType& y)
{
  timer_type t0 = mytimer();
  exchange_externals(A, x);
  exchtime += mytimer()-t0;

  typedef typename TypeTraits<typename VectorType::ScalarType>::magnitude_type magnitude;
  typedef typename MatrixType::ScalarType ScalarType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& comp_node = A.compute_node;

  FusedMatvecDotOp<MatrixType,VectorType> mvdotop;

  mvdotop.n = A.rows.size();
  mvdotop.Arowoffsets = comp_node.get_buffer(&A.row_offsets[0], A.row_offsets.size());
  mvdotop.Acols       = comp_node.get_buffer(&A.packed_cols[0], A.packed_cols.size());
  mvdotop.Acoefs      = comp_node.get_buffer(&A.packed_coefs[0], A.packed_coefs.size());
  mvdotop.x = comp_node.get_buffer(&x.coefs[0], x.coefs.size());
  mvdotop.y = comp_node.get_buffer(&y.coefs[0], y.coefs.size());
  mvdotop.beta = 0;

  comp_node.parallel_reduce(mvdotop.n, mvdotop);

#ifdef HAVE_MPI
  magnitude local_dot = mvdotop.result, global_dot = 0;
  MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
  MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);
  return global_dot;
#else
  return mvdotop.result;
#endif
}

//------------------------------------------------------------------------
//Compute matrix vector product y = A*x where:
//
// A - input matrix
// x - input vector
// y - result vector
//
template<typename MatrixType,
         typename VectorType>
struct matvec_std {
void operator()(MatrixType& A,
            VectorType& x,
            VectorType& y)
{
  exchange_externals(A, x);

  typedef typename MatrixType::ScalarType ScalarType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& comp_node = A.compute_node;

  MatvecOp<MatrixType> mvop(A);

  mvop.x = comp_node.get_buffer(&x.coefs[0], x.coefs.size());
  mvop.y = comp_node.get_buffer(&y.coefs[0], y.coefs.size());
  mvop.beta = 0;

  comp_node.parallel_for(mvop.n, mvop);
}
};

template<typename MatrixType,
         typename VectorType>
void matvec(MatrixType& A, VectorType& x, VectorType& y)
{
  matvec_std<MatrixType,VectorType> mv;
  mv(A, x, y);
}

template<typename MatrixType,
         typename VectorType>
struct matvec_overlap {
void operator()(MatrixType& A,
                    VectorType& x,
                    VectorType& y)
{
#ifdef HAVE_MPI
  begin_exchange_externals(A, x);
#endif

  typedef typename MatrixType::ScalarType ScalarType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& comp_node = A.compute_node;

  MatvecOp<MatrixType> mvop(A);

  mvop.x = comp_node.get_buffer(&x.coefs[0], x.coefs.size());
  mvop.y = comp_node.get_buffer(&y.coefs[0], y.coefs.size());
  mvop.beta = 0;

  comp_node.parallel_for(mvop.n, mvop);

#ifdef HAVE_MPI
  finish_exchange_externals(A.neighbors.size());

  mvop.Arowoffsets = comp_node.get_buffer(&A.row_offsets_external[0], A.row_offsets_external.size());
  mvop.beta = 1;

  comp_node.parallel_for(A.rows.size(), mvop);
#endif
}
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 23/138: SumInLinSys.hpp
// RELATIVE PATH: basic/SumInLinSys.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _SUMINLINSYS_HPP_
#define _SUMINLINSYS_HPP_

#include <Hex8_enums.hpp>
#include <LockingMatrix.hpp>
#include <LockingVector.hpp>

template<typename GlobalOrdinal,typename Scalar,
         typename MatrixType, typename VectorType>
struct SumInLinSys {
  GlobalOrdinal* node_ordinals;
  Scalar* elem_diffusion_matrix;
  Scalar* elem_source_vector;
  miniFE::LockingMatrix<MatrixType>* A;
  miniFE::LockingVector<VectorType>* b;

inline void operator()(int i)
{
  size_t nnodes = miniFE::Hex8::numNodesPerElem;
  GlobalOrdinal* node_ords = node_ordinals+i*nnodes;
  Scalar* diffusionMat = elem_diffusion_matrix+i*nnodes*nnodes;
  Scalar* sourceVec = elem_source_vector+i*nnodes;
  for(size_t ii=0; ii<nnodes; ++ii) {
    GlobalOrdinal row = node_ords[ii];
    A->sum_in(row, nnodes, node_ords,
              &(diffusionMat[ii*nnodes]));
    b->sum_in(1, &row, &(sourceVec[ii]));
  }
}

};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 24/138: TBBNode.cpp
// RELATIVE PATH: basic/TBBNode.cpp
////////////////////////////////////////////////////////////////////////////////

#ifdef MINIFE_HAVE_TBB

#include "TBBNode.hpp"

tbb::task_scheduler_init TBBNode::tsi_(tbb::task_scheduler_init::deferred);

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 25/138: TBBNode.hpp
// RELATIVE PATH: basic/TBBNode.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef TBBNODE_HPP_
#define TBBNODE_HPP_

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <tbb/parallel_reduce.h>
#include <tbb/task_scheduler_init.h>
#include <stdlib.h>

#include <NoOpMemoryModel.hpp>

#include <iostream> // debug

template <class WDPin>
struct BlockedRangeWDP {
  mutable WDPin wd;
  BlockedRangeWDP(WDPin &in) : wd(in) {}
  inline void operator()(tbb::blocked_range<int> &rng) const
  {
    for(int i=rng.begin(); i<rng.end(); ++i) {
      wd(i);
    }
  }
};

template <class WDPin>
struct BlockedRangeWDPReducer {
  WDPin wd;
  BlockedRangeWDPReducer(WDPin &in) : wd(in) {}
  BlockedRangeWDPReducer(BlockedRangeWDPReducer &in, tbb::split) : wd(in.wd)
  {
    wd.result = wd.identity();
  }
  void operator()(tbb::blocked_range<int> &rng)
  { 
    for(int i=rng.begin(); i<rng.end(); ++i) {
      wd.result = wd.reduce(wd.result, wd.generate(i));
    }
  }
  inline void join( const BlockedRangeWDPReducer<WDPin> &other ) {
    wd.result = wd.reduce( wd.result, other.wd.result );
  }
};

class TBBNode : public NoOpMemoryModel {
  public:

    TBBNode(int numThreads=0) {
      if (numThreads >= 1) {
        tsi_.initialize(numThreads);
      }
      else {
        tsi_.initialize(tbb::task_scheduler_init::automatic);
      }
    }

    ~TBBNode() {}

    template <class WDP>
    void parallel_for(int length, WDP wd) {
      BlockedRangeWDP<WDP> tbb_wd(wd);
      tbb::parallel_for(tbb::blocked_range<int>(0,length), tbb_wd, tbb::auto_partitioner()); 
    }

    template <class WDP>
    void parallel_reduce(int length, WDP &wd) {
      BlockedRangeWDPReducer<WDP> tbb_wd(wd);
      tbb::parallel_reduce(tbb::blocked_range<int>(0,length), tbb_wd, tbb::auto_partitioner());
      wd.result = tbb_wd.wd.result;  // have to put result from final tbb_wd into orginal wd
    }

  private:
    static tbb::task_scheduler_init tsi_;
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 26/138: TPINode.hpp
// RELATIVE PATH: basic/TPINode.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef TPINODE_HPP_
#define TPINODE_HPP_

#include <TPI.h>

#include <NoOpMemoryModel.hpp>

#include <iostream> // debug

inline
void tpi_work_span(TPI_Work* work, int n,
                   size_t& ibeg, size_t& iend)
{
  const int chunk = ( n + work->count - 1 ) / work->count ;

  iend = chunk * ( work->rank + 1 );
  ibeg = chunk * ( work->rank );

  if ( n < iend ) { iend = n; }
}

template<class WDP>
void tpi_execute(TPI_Work * work)
{
  const WDP* const_wdp = static_cast<const WDP*>(work->info);
  WDP* wdp = const_cast<WDP*>(const_wdp);
  size_t n = wdp->n;
  size_t ibeg = 0, iend = n;
  tpi_work_span(work, n, ibeg, iend);
  for(size_t i=ibeg; i<iend; ++i) {
    (*wdp)(i);
  }
}

template<class WDP>
void tpi_reduction_work(TPI_Work * work)
{
  const WDP* wdp = static_cast<const WDP*>(work->info);
  size_t n = wdp->n;
  size_t ibeg = 0, iend = n;
  tpi_work_span(work, n, ibeg, iend);

  typedef typename WDP::ReductionType ReductionType;
  ReductionType tmpres = wdp->result, tmpi;

  for(size_t i=ibeg; i<iend; ++i) {
    tmpi = wdp->generate(i);
    tmpres = wdp->reduce(tmpres, tmpi);
  }
  *(static_cast<ReductionType*>(work->reduce)) = tmpres;
}

template<class WDP>
void tpi_reduction_join(TPI_Work * work, const void* src)
{
  typedef typename WDP::ReductionType ReductionType;

  const WDP* wdp = static_cast<const WDP*>(work->info);

  ReductionType& work_reduce = *(static_cast<ReductionType*>(work->reduce));

  work_reduce = wdp->reduce(work_reduce, *(static_cast<const ReductionType*>(src)) );
}

template<class WDP>
void tpi_reduction_init(TPI_Work * work)
{
  typedef typename WDP::ReductionType ReductionType;

  const WDP* wdp = static_cast<const WDP*>(work->info);

  *(static_cast<ReductionType*>(work->reduce)) = wdp->identity();
}

class TPINode : public NoOpMemoryModel {
  public:

    TPINode(int numThreads=0)
     : numThreads_(numThreads)
    {
      if (numThreads >= 1) {
        TPI_Init(numThreads);
      }
    }

    ~TPINode()
    {
      if (numThreads_ >= 1) {
        TPI_Finalize();
      }
    }

    template <class WDP>
    void parallel_for(int length, WDP & wd ) {
      TPI_Run_threads(tpi_execute<WDP>, &wd, 0 );
    }

    template <class WDP>
    void parallel_reduce(int length, WDP & wd ) {
      typedef typename WDP::ReductionType ReductionType;
      ReductionType result = 0;
      TPI_Run_threads_reduce(tpi_reduction_work<WDP>, &wd,
                             tpi_reduction_join<WDP>,
                             tpi_reduction_init<WDP>, sizeof(result), &result);
      wd.result = result;
    }

  private:
    int numThreads_;
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 27/138: TypeTraits.hpp
// RELATIVE PATH: basic/TypeTraits.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _TypeTraits_hpp_
#define _TypeTraits_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <complex>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename T> struct TypeTraits {};

template<>
struct TypeTraits<float> {
  typedef float magnitude_type;

  static const char* name() {return "float";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_FLOAT;}
#endif
};

template<>
struct TypeTraits<double> {
  typedef double magnitude_type;

  static const char* name() {return "double";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_DOUBLE;}
#endif
};

template<>
struct TypeTraits<int> {
  typedef int magnitude_type;

  static const char* name() {return "int";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_INT;}
#endif
};

template<>
struct TypeTraits<long int> {
  typedef long int magnitude_type;

  static const char* name() {return "long int";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_LONG;}
#endif
};

#ifndef MINIFE_NO_LONG_LONG

template<>
struct TypeTraits<long long> {
  typedef long long magnitude_type;

  static const char* name() {return "long long";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_LONG_LONG;}
#endif
};

#endif

template<>
struct TypeTraits<unsigned> {
  typedef unsigned magnitude_type;

  static const char* name() {return "unsigned";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_UNSIGNED;}
#endif
};

template<>
struct TypeTraits<std::complex<float> > {
  typedef float magnitude_type;

  static const char* name() {return "std::complex<float>";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_COMPLEX;}
#endif
};

template<>
struct TypeTraits<std::complex<double> > {
  typedef double magnitude_type;

  static const char* name() {return "std::complex<double>";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_DOUBLE_COMPLEX;}
#endif
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 28/138: Vector.hpp
// RELATIVE PATH: basic/Vector.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Vector_hpp_
#define _Vector_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <vector>

#include <MemInitOp.hpp>

namespace miniFE {


template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal,
         typename ComputeNode>
struct Vector {
  typedef ComputeNode ComputeNodeType;
  typedef Scalar ScalarType;
  typedef LocalOrdinal LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;

  Vector(GlobalOrdinal startIdx, LocalOrdinal local_sz, ComputeNode& cn)
   : startIndex(startIdx),
     local_size(local_sz),
     coefs(local_size),
     compute_node(cn)
  {
    MemInitOp<Scalar> mem_init;
    mem_init.ptr = &coefs[0];
    mem_init.n = local_size;
#ifdef MINIFE_HAVE_CUDA
//we don't want to run this mem-init kernel on cuda, we want
//to just run it locally on the host.
    for(size_t i=0; i<mem_init.n; ++i) {
      mem_init(i);
    }
#else
    cn.parallel_for(local_size, mem_init);
#endif
  }

  ~Vector()
  {
  }

  GlobalOrdinal startIndex;
  LocalOrdinal local_size;
  std::vector<Scalar> coefs;
  ComputeNode& compute_node;
};


}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 29/138: Vector_functions.hpp
// RELATIVE PATH: basic/Vector_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Vector_functions_hpp_
#define _Vector_functions_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <vector>
#include <sstream>
#include <fstream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef MINIFE_HAVE_TBB
#include <LockingVector.hpp>
#endif

#include <TypeTraits.hpp>
#include <Vector.hpp>
#include <WaxpbyOp.hpp>
#include <DotOp.hpp>


namespace miniFE {


template<typename VectorType>
void write_vector(const std::string& filename,
                  const VectorType& vec)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  std::ostringstream osstr;
  osstr << filename << "." << numprocs << "." << myproc;
  std::string full_name = osstr.str();
  std::ofstream ofs(full_name.c_str());

  typedef typename VectorType::ScalarType ScalarType;

  const std::vector<ScalarType>& coefs = vec.coefs;
  for(int p=0; p<numprocs; ++p) {
    if (p == myproc) {
      if (p == 0) {
        ofs << vec.local_size << std::endl;
      }
  
      typename VectorType::GlobalOrdinalType first = vec.startIndex;
      for(size_t i=0; i<vec.local_size; ++i) {
        ofs << first+i << " " << coefs[i] << std::endl;
      }
    }
#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
}

template<typename VectorType>
void sum_into_vector(size_t num_indices,
                     const typename VectorType::GlobalOrdinalType* indices,
                     const typename VectorType::ScalarType* coefs,
                     VectorType& vec)
{
  typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
  typedef typename VectorType::ScalarType Scalar;

  GlobalOrdinal first = vec.startIndex;
  GlobalOrdinal last = first + vec.local_size - 1;

  std::vector<Scalar>& vec_coefs = vec.coefs;

  for(size_t i=0; i<num_indices; ++i) {
    if (indices[i] < first || indices[i] > last) continue;
    size_t idx = indices[i] - first;
    vec_coefs[idx] += coefs[i];
  }
}

#ifdef MINIFE_HAVE_TBB
template<typename VectorType>
void sum_into_vector(size_t num_indices,
                     const typename VectorType::GlobalOrdinalType* indices,
                     const typename VectorType::ScalarType* coefs,
                     LockingVector<VectorType>& vec)
{
  vec.sum_in(num_indices, indices, coefs);
}
#endif

//------------------------------------------------------------
//Compute the update of a vector with the sum of two scaled vectors where:
//
// w = alpha*x + beta*y
//
// x,y - input vectors
//
// alpha,beta - scalars applied to x and y respectively
//
// w - output vector
//
template<typename VectorType>
void
  waxpby(typename VectorType::ScalarType alpha, const VectorType& x,
         typename VectorType::ScalarType beta, const VectorType& y,
         VectorType& w)
{
  typedef typename VectorType::ScalarType ScalarType;
  typedef typename VectorType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& compute_node = x.compute_node;

  WaxpbyOp<ScalarType> waxpbyop;

  waxpbyop.w = compute_node.get_buffer(&w.coefs[0], w.coefs.size());
  waxpbyop.x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  waxpbyop.y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());
  waxpbyop.alpha = alpha;
  waxpbyop.beta  = beta;
  waxpbyop.n = x.local_size;

#ifdef MINIFE_DEBUG
  if (y.local_size < x.local_size || w.local_size < x.local_size) {
    std::cerr << "miniFE::waxpby ERROR, y and w must be at least as long as x." << std::endl;
    return;
  }
#endif

  compute_node.parallel_for(waxpbyop.n, waxpbyop);
}

//Like waxpby above, except operates on two sets of arguments.
//In other words, performs two waxpby operations in one loop.
template<typename VectorType>
void
  fused_waxpby(typename VectorType::ScalarType alpha, const VectorType& x,
         typename VectorType::ScalarType beta, const VectorType& y,
         VectorType& w,
         typename VectorType::ScalarType alpha2, const VectorType& x2,
         typename VectorType::ScalarType beta2, const VectorType& y2,
         VectorType& w2)
{
  typedef typename VectorType::ScalarType ScalarType;
  typedef typename VectorType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& compute_node = x.compute_node;

  FusedWaxpbyOp<ScalarType> waxpbyop;

  waxpbyop.w = compute_node.get_buffer(&w.coefs[0], w.coefs.size());
  waxpbyop.x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  waxpbyop.y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());
  waxpbyop.alpha = alpha;
  waxpbyop.beta  = beta;
  waxpbyop.w2 = compute_node.get_buffer(&w2.coefs[0], w2.coefs.size());
  waxpbyop.x2 = compute_node.get_buffer(&x2.coefs[0], x2.coefs.size());
  waxpbyop.y2 = compute_node.get_buffer(&y2.coefs[0], y2.coefs.size());
  waxpbyop.alpha2 = alpha2;
  waxpbyop.beta2  = beta2;
  waxpbyop.n = x.local_size;

#ifdef MINIFE_DEBUG
  if (y.local_size < x.local_size || w.local_size < x.local_size) {
    std::cerr << "miniFE::waxpby ERROR, y and w must be at least as long as x." << std::endl;
    return;
  }
#endif

  compute_node.parallel_for(waxpbyop.n, waxpbyop);
}

//-----------------------------------------------------------
//Compute the dot product of two vectors where:
//
// x,y - input vectors
//
// result - return-value
//
template<typename Vector>
typename TypeTraits<typename Vector::ScalarType>::magnitude_type
  dot(const Vector& x,
      const Vector& y)
{
  size_t n = x.local_size;

#ifdef MINIFE_DEBUG
  if (y.local_size < n) {
    std::cerr << "miniFE::dot ERROR, y must be at least as long as x."<<std::endl;
    n = y.local_size;
  }
#endif

  typedef typename Vector::ScalarType Scalar;
  typedef typename TypeTraits<typename Vector::ScalarType>::magnitude_type magnitude;

  typedef typename Vector::ComputeNodeType ComputeNodeType;

  ComputeNodeType& compute_node = x.compute_node;

  DotOp<Scalar> dotop;
  dotop.x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  dotop.y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());
  dotop.n = x.local_size;

  compute_node.parallel_reduce(n, dotop);

#ifdef HAVE_MPI
  magnitude local_dot = dotop.result, global_dot = 0;
  MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
  MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);
  return global_dot;
#else
  return dotop.result;
#endif
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 30/138: WaxpbyOp.hpp
// RELATIVE PATH: basic/WaxpbyOp.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef WAXPBYOP_HPP_
#define WAXPBYOP_HPP_

#ifndef KERNEL_PREFIX 
#define KERNEL_PREFIX
#endif

template <class Scalar>
struct WaxpbyOp {
      Scalar* w;
  const Scalar* x;
  const Scalar* y;
  Scalar alpha, beta;
  size_t n;
  KERNEL_PREFIX void operator()(size_t i) const
  {
    //here we count on the caller (ComputeNode) to pass in 'i'
    //that is in the range 0..n-1
    w[i] = alpha*x[i] + beta*y[i];
  }
};

template <class Scalar>
struct FusedWaxpbyOp {
      Scalar* w;
  const Scalar* x;
  const Scalar* y;
  Scalar alpha, beta;
      Scalar* w2;
  const Scalar* x2;
  const Scalar* y2;
  Scalar alpha2, beta2;
  size_t n;
  KERNEL_PREFIX void operator()(size_t i) const
  {
    //here we count on the caller (ComputeNode) to pass in 'i'
    //that is in the range 0..n-1
    w[i] = alpha*x[i] + beta*y[i];
    w2[i] = alpha2*x2[i] + beta2*y2[i];
  }
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 31/138: analytic_soln.hpp
// RELATIVE PATH: basic/analytic_soln.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _analytic_soln_hpp_
#define _analytic_soln_hpp_

//@HEADER
// ************************************************************************
//
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov)
//
// ************************************************************************
//@HEADER

#include <cmath>

#ifndef MINIFE_SCALAR
#define MINIFE_SCALAR double;
#endif

namespace miniFE {

typedef MINIFE_SCALAR Scalar;

// The 'soln' function below computes the analytic solution for
// steady state temperature in a brick-shaped domain (formally called
// a rectangular parallelepiped). The inputs to the function are
// the x,y,z coordinates of the point at which temperature is to be
// computed, and the number of terms p,q in the series expansion.
//
// The equations used for the temperature solution are equations 9 and 10
// in section 6.2 of Carslaw & Jaeger, "Conduction of Heat in Solids".
//
// The paralellepiped being used is defined by this domain:
// 0 <= x <= 1.0
// 0 <= y <= 1.0
// 0 <= z <= 1.0
//
// With boundary conditions prescribing the temperature to be 1.0 on
// the x==1.0 face, and 0.0 on all other faces.
//
// Thus, in the equations from Carslaw & Jaeger, the following constants
// are used:
//
// a == b == c == 1.0  (the extents of the domain)
// v1 == 0.0           (temperature at x == 0.0)
// v2 == 1.0           (temperature at x == 1.0)
//

const Scalar PI = 3.141592653589793238462;
const Scalar PI_SQR = PI*PI;
const Scalar term0 = 16.0/(PI_SQR);

inline Scalar fcn_l(int p, int q)
{
  return std::sqrt((2*p+1)*(2*p+1)*PI_SQR + (2*q+1)*(2*q+1)*PI_SQR);
}

inline Scalar fcn(int n, Scalar u)
{
  return (2*n+1)*PI*u;
}

inline Scalar soln(Scalar x, Scalar y, Scalar z, int max_p, int max_q)
{
  Scalar sum = 0;
  for(int p=0; p<=max_p; ++p) {
    const Scalar p21y = fcn(p, y);
    const Scalar sin_py = std::sin(p21y)/(2*p+1);
    for(int q=0; q<=max_q; ++q) {
      const Scalar q21z = fcn(q, z);
      const Scalar sin_qz = std::sin(q21z)/(2*q+1);

      const Scalar l = fcn_l(p, q);

      const Scalar sinh1 = std::sinh(l*x);
      const Scalar sinh2 = std::sinh(l);

      const Scalar tmp = (sinh1*sin_py)*(sin_qz/sinh2);

      //if the scalar l gets too big, sinh(l) becomes inf.
      //if that happens, tmp is a NaN.
      //crude check for NaN:
      //if tmp != tmp, tmp is NaN
      if (tmp == tmp) {
        sum += tmp;
      }
      else {
        //if we got a NaN, break out of this inner loop and go to
        //the next iteration of the outer loop.
        break;
      }
    }
  }
  return term0*sum;
}

}//namespace miniFE

#endif /* _analytic_soln_hpp_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 32/138: assemble_FE_data.hpp
// RELATIVE PATH: basic/assemble_FE_data.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _assemble_FE_data_hpp_
#define _assemble_FE_data_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <box_utils.hpp>
#include <simple_mesh_description.hpp>

#ifdef MINIFE_HAVE_TBB
//#include <perform_element_loop_TBB_pipe.hpp>
#include <perform_element_loop_TBB_pllfor1.hpp>
//#include <perform_element_loop_TBB_pllfor2.hpp>
#else
#include <perform_element_loop.hpp>
#endif

namespace miniFE {

template<typename MatrixType,
         typename VectorType>
void
assemble_FE_data(const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh,
                 MatrixType& A,
                 VectorType& b,
                 Parameters& params)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  Box local_elem_box;
  copy_box(mesh.local_box, local_elem_box);

  if (get_num_ids<GlobalOrdinal>(local_elem_box) < 1) {
    return;
  }

  //
  //We want the element-loop to loop over our (processor-local) domain plus a
  //ghost layer, so we can assemble the complete linear-system without doing
  //any communication.
  //
  int ghost = 1;
  if (local_elem_box[0][0] > 0) local_elem_box[0][0] -= ghost;
  if (local_elem_box[1][0] > 0) local_elem_box[1][0] -= ghost;
  if (local_elem_box[2][0] > 0) local_elem_box[2][0] -= ghost;
  if (local_elem_box[0][1] < global_elems_x) local_elem_box[0][1] += ghost;
  if (local_elem_box[1][1] < global_elems_y) local_elem_box[1][1] += ghost;
  if (local_elem_box[2][1] < global_elems_z) local_elem_box[2][1] += ghost;

  perform_element_loop(mesh, local_elem_box, A, b, params);
}
                      
}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 33/138: box_utils.hpp
// RELATIVE PATH: basic/box_utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _box_utils_hpp_
#define _box_utils_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <vector>
#include <map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <TypeTraits.hpp>
#include <Box.hpp>

namespace miniFE {

inline void copy_box(const Box& from_box, Box& to_box)
{
  for(int i=0; i<3; ++i) {
    to_box[i][0] = from_box[i][0];
    to_box[i][1] = from_box[i][1];
  }
}

template<typename GlobalOrdinal>
void get_int_coords(GlobalOrdinal ID, int nx, int ny, int nz,
                int& x, int& y, int& z)
{
  z = ID/(nx*ny);
  y = (ID%(nx*ny))/nx;
  x = ID%nx;
}

template<typename GlobalOrdinal,typename Scalar>
void get_coords(GlobalOrdinal ID, int nx, int ny, int nz,
                Scalar& x, Scalar& y, Scalar& z)
{
  const int xdiv = nx>1 ? nx-1 : 1;
  const int ydiv = ny>1 ? ny-1 : 1;
  const int zdiv = nz>1 ? nz-1 : 1;

//This code assumes that ID is 0-based.
//
//compute coordinates that lie on (or in) the unit cube.
//that's why we're dividing by nz,ny,nx:
  z = (1.0*(ID/(nx*ny)))/zdiv;
  y = 1.0*((ID%(nx*ny))/nx)/ydiv;
  x = 1.0*(ID%nx)/xdiv;
}

template<typename GlobalOrdinal>
GlobalOrdinal get_num_ids(const Box& box)
{
  int nx = box[0][1] - box[0][0];
  int ny = box[1][1] - box[1][0];
  int nz = box[2][1] - box[2][0];
  GlobalOrdinal tmp = nx*ny;
  tmp *= nz;
  return tmp;
}

template<typename GlobalOrdinal>
GlobalOrdinal get_id(int nx, int ny, int nz,
                     int x, int y, int z)
{
  if (x<0 || y<0 || z<0) return -1;
  if (x>=nx || y>=ny || z>=nz) return -1;

  //form x + nx*y + nx*ny*z:

  GlobalOrdinal tmp = nx*ny;
  tmp *= z;
  tmp = x + nx * y + tmp;
  return tmp;
}

template<typename GlobalOrdinal>
void get_ids(int nx, int ny, int nz,
             const Box& box,
             GlobalOrdinal* ids)
{
  unsigned offset = 0;
  for(int z=box[2][0]; z<box[2][1]; ++z) {
    for(int y=box[1][0]; y<box[1][1]; ++y) {
      for(int x=box[0][0]; x<box[0][1]; ++x) {
        ids[offset++] = get_id<GlobalOrdinal>(nx, ny, nz, x, y, z);
      }
    }
  }
}

template<typename GlobalOrdinal>
void create_map_id_to_row(int global_nx, int global_ny, int global_nz,
                     const Box& box,
                     std::map<GlobalOrdinal,GlobalOrdinal>& id_to_row)
{
  GlobalOrdinal num_my_ids = get_num_ids<GlobalOrdinal>(box);
  GlobalOrdinal my_first_row = 0;

#ifdef HAVE_MPI
  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  typename std::vector<GlobalOrdinal> tmp_buffer(numprocs, 0);
  tmp_buffer[myproc] = num_my_ids;
  typename std::vector<GlobalOrdinal> global_offsets(numprocs);
  MPI_Datatype mpi_dtype = TypeTraits<GlobalOrdinal>::mpi_type();
  MPI_Allreduce(&tmp_buffer[0], &global_offsets[0], numprocs, mpi_dtype,
                MPI_SUM, MPI_COMM_WORLD);
  GlobalOrdinal offset = 0;
  for(int i=0; i<numprocs; ++i) {
    GlobalOrdinal tmp = global_offsets[i];
    global_offsets[i] = offset;
    offset += tmp;
  }

  my_first_row = global_offsets[myproc];
#endif

  typename std::vector<GlobalOrdinal> all_my_ids(num_my_ids);
  get_ids(global_nx, global_ny, global_nz, box, &all_my_ids[0]);

  typename std::vector<GlobalOrdinal> ids;
  typename std::vector<GlobalOrdinal> rows;

  if (all_my_ids.size() > 0) {
    ids.push_back(all_my_ids[0]);
    rows.push_back(my_first_row);
  }

  for(size_t i=1; i<all_my_ids.size(); ++i) {
    if (all_my_ids[i] != all_my_ids[i-1]+1) {
      ids.push_back(all_my_ids[i]);
      rows.push_back(my_first_row+i);
    }
  }

#ifdef HAVE_MPI
  int len = ids.size();
  std::vector<int> lengths(numprocs);
  MPI_Allgather(&len, 1, MPI_INT, &lengths[0], 1, MPI_INT, MPI_COMM_WORLD);

  std::vector<int> displs(lengths);
  int displ = 0;
  for(int i=0; i<numprocs; ++i) {
    int tmp = lengths[i];
    displs[i] = displ;
    displ += tmp;
  }

  typename std::vector<GlobalOrdinal> global_ids(displ);
  typename std::vector<GlobalOrdinal> global_rows(displ);

  MPI_Allgatherv(&ids[0], len, mpi_dtype, &global_ids[0],
                 &lengths[0], &displs[0], mpi_dtype, MPI_COMM_WORLD);
  MPI_Allgatherv(&rows[0], len, mpi_dtype, &global_rows[0],
                 &lengths[0], &displs[0], mpi_dtype, MPI_COMM_WORLD);

  ids = global_ids;
  rows = global_rows;
#endif

  for(size_t i=0; i<ids.size(); ++i) {
    id_to_row.insert(std::make_pair(ids[i], rows[i]));
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 34/138: cg_solve.hpp
// RELATIVE PATH: basic/cg_solve.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _cg_solve_hpp_
#define _cg_solve_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cmath>
#include <limits>

#include <Vector_functions.hpp>
#include <mytimer.hpp>

#include <outstream.hpp>

namespace miniFE {

template<typename Scalar>
void print_vec(const std::vector<Scalar>& vec, const std::string& name)
{
  for(size_t i=0; i<vec.size(); ++i) {
    std::cout << name << "["<<i<<"]: " << vec[i] << std::endl;
  }
}

template<typename VectorType>
bool breakdown(typename VectorType::ScalarType inner,
               const VectorType& v,
               const VectorType& w)
{
  typedef typename VectorType::ScalarType Scalar;
  typedef typename TypeTraits<Scalar>::magnitude_type magnitude;

//This is code that was copied from Aztec, and originally written
//by my hero, Ray Tuminaro.
//
//Assuming that inner = <v,w> (inner product of v and w),
//v and w are considered orthogonal if
//  |inner| < 100 * ||v||_2 * ||w||_2 * epsilon

  magnitude vnorm = std::sqrt(dot(v,v));
  magnitude wnorm = std::sqrt(dot(w,w));
  return std::abs(inner) <= 100*vnorm*wnorm*std::numeric_limits<magnitude>::epsilon();
}

template<typename OperatorType,
         typename VectorType,
         typename Matvec>
void
cg_solve(OperatorType& A,
         const VectorType& b,
         VectorType& x,
         Matvec matvec,
         typename OperatorType::LocalOrdinalType max_iter,
         typename TypeTraits<typename OperatorType::ScalarType>::magnitude_type& tolerance,
         typename OperatorType::LocalOrdinalType& num_iters,
         typename TypeTraits<typename OperatorType::ScalarType>::magnitude_type& normr,
         timer_type* my_cg_times)
{
  typedef typename OperatorType::ScalarType ScalarType;
  typedef typename OperatorType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename OperatorType::LocalOrdinalType LocalOrdinalType;
  typedef typename TypeTraits<ScalarType>::magnitude_type magnitude_type;

  timer_type t0 = 0, tWAXPY = 0, tDOT = 0, tMATVEC = 0, tMATVECDOT = 0;
  timer_type total_time = mytimer();

  int myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (!A.has_local_indices) {
    std::cerr << "miniFE::cg_solve ERROR, A.has_local_indices is false, needs to be true. This probably means "
       << "miniFE::make_local_matrix(A) was not called prior to calling miniFE::cg_solve."
       << std::endl;
    return;
  }

  size_t nrows = A.rows.size();
  LocalOrdinalType ncols = A.num_cols;

  VectorType r(b.startIndex, nrows, b.compute_node);
  VectorType p(0, ncols, b.compute_node);
  VectorType Ap(b.startIndex, nrows, b.compute_node);

  normr = 0;
  magnitude_type rtrans = 0;
  magnitude_type oldrtrans = 0;

  LocalOrdinalType print_freq = max_iter/10;
  if (print_freq>50) print_freq = 50;
  if (print_freq<1)  print_freq = 1;

  ScalarType one = 1.0;
  ScalarType zero = 0.0;

  typedef typename VectorType::ComputeNodeType ComputeNodeType;
  ComputeNodeType& compute_node = x.compute_node;

  //The following lines that create and initialize buffers are no-ops in many
  //cases, but perform actual allocations and copies if an off-cpu device such
  //as a GPU is being used by compute_node.

  //Do any required allocations for buffers that will be needed during CG:
  ScalarType* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  ScalarType* d_p = compute_node.get_buffer(&p.coefs[0], p.coefs.size());
  ScalarType* d_b = compute_node.get_buffer(&b.coefs[0], b.coefs.size());
  ScalarType* d_Ap = compute_node.get_buffer(&Ap.coefs[0], Ap.coefs.size());
  ScalarType* d_r  = compute_node.get_buffer(&r.coefs[0], r.coefs.size());
#ifdef MINIFE_CSR_MATRIX
  LocalOrdinalType* d_Arowoff = compute_node.get_buffer(&A.row_offsets[0], A.row_offsets.size());
  GlobalOrdinalType* d_Acols   = compute_node.get_buffer(&A.packed_cols[0], A.packed_cols.size());
  ScalarType* d_Acoefs  = compute_node.get_buffer(&A.packed_coefs[0], A.packed_coefs.size());
#endif
#ifdef MINIFE_ELL_MATRIX
  GlobalOrdinalType* d_Acols   = compute_node.get_buffer(&A.cols[0], A.cols.size());
  ScalarType* d_Acoefs  = compute_node.get_buffer(&A.coefs[0], A.coefs.size());
#endif

  //Copy data to buffers that need to be initialized from input data:
  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&b.coefs[0], b.coefs.size(), d_b);
#ifdef MINIFE_CSR_MATRIX
  compute_node.copy_to_buffer(&A.row_offsets[0], A.row_offsets.size(), d_Arowoff);
  compute_node.copy_to_buffer(&A.packed_cols[0], A.packed_cols.size(), d_Acols);
  compute_node.copy_to_buffer(&A.packed_coefs[0], A.packed_coefs.size(), d_Acoefs);
#endif
#ifdef MINIFE_ELL_MATRIX
  compute_node.copy_to_buffer(&A.cols[0], A.cols.size(), d_Acols);
  compute_node.copy_to_buffer(&A.coefs[0], A.coefs.size(), d_Acoefs);
#endif

  TICK(); waxpby(one, x, zero, x, p); TOCK(tWAXPY);

  compute_node.copy_from_buffer(&p.coefs[0], p.coefs.size(), d_p);
//  print_vec(p.coefs, "p");

  TICK();
  matvec(A, p, Ap);
  TOCK(tMATVEC);

  TICK(); waxpby(one, b, -one, Ap, r); TOCK(tWAXPY);

//  if (b.coefs.size() == r.coefs.size()) std::cout << "b.size == r.size" << std::endl;
//  else std::cout << "b.size != r.size" << std::endl;
//  if (b.coefs == r.coefs) std::cout << "b == r" << std::endl;
//  else std::cout << "b != r" << std::endl;
//  compute_node.copy_from_buffer(&r.coefs[0], r.coefs.size(), d_r);
//  print_vec(b.coefs, "b");
//  print_vec(r.coefs, "r");

  TICK(); rtrans = dot(r, r); TOCK(tDOT);

//std::cout << "rtrans="<<rtrans<<std::endl;

  normr = std::sqrt(rtrans);

  if (myproc == 0) {
    std::cout << "Initial Residual = "<< normr << std::endl;
  }

  magnitude_type brkdown_tol = std::numeric_limits<magnitude_type>::epsilon();

#ifdef MINIFE_DEBUG
  std::ostream& os = outstream();
  os << "brkdown_tol = " << brkdown_tol << std::endl;
#endif


  for(LocalOrdinalType k=1; k <= max_iter && normr > tolerance; ++k) {
    if (k == 1) {
      TICK(); waxpby(one, r, zero, r, p); TOCK(tWAXPY);
    }
    else {
      oldrtrans = rtrans;
      TICK(); rtrans = dot(r, r); TOCK(tDOT);
      magnitude_type beta = rtrans/oldrtrans;
      TICK(); waxpby(one, r, beta, p, p); TOCK(tWAXPY);
    }

    normr = std::sqrt(rtrans);

    if (myproc == 0 && (k%print_freq==0 || k==max_iter)) {
      std::cout << "Iteration = "<<k<<"   Residual = "<<normr<<std::endl;
    }

    magnitude_type alpha = 0;
    magnitude_type p_ap_dot = 0;

#ifdef MINIFE_FUSED
    TICK();
    p_ap_dot = matvec_and_dot(A, p, Ap);
    TOCK(tMATVECDOT);
#else
    TICK(); matvec(A, p, Ap); TOCK(tMATVEC);

    TICK(); p_ap_dot = dot(Ap, p); TOCK(tDOT);
#endif

#ifdef MINIFE_DEBUG
    os << "iter " << k << ", p_ap_dot = " << p_ap_dot;
    os.flush();
#endif
    if (p_ap_dot < brkdown_tol) {
      if (p_ap_dot < 0 || breakdown(p_ap_dot, Ap, p)) {
        std::cerr << "miniFE::cg_solve ERROR, numerical breakdown!"<<std::endl;
#ifdef MINIFE_DEBUG
        os << "ERROR, numerical breakdown!"<<std::endl;
#endif
        //update the timers before jumping out.
        my_cg_times[WAXPY] = tWAXPY;
        my_cg_times[DOT] = tDOT;
        my_cg_times[MATVEC] = tMATVEC;
        my_cg_times[TOTAL] = mytimer() - total_time;
        return;
      }
      else brkdown_tol = 0.1 * p_ap_dot;
    }
    alpha = rtrans/p_ap_dot;
#ifdef MINIFE_DEBUG
    os << ", rtrans = " << rtrans << ", alpha = " << alpha << std::endl;
#endif

#ifdef MINIFE_FUSED
    TICK();
    fused_waxpby(one, x, alpha, p, x, one, r, -alpha, Ap, r);
    TOCK(tWAXPY);
#else
    TICK(); waxpby(one, x, alpha, p, x);
            waxpby(one, r, -alpha, Ap, r); TOCK(tWAXPY);
#endif

    num_iters = k;
  }

  compute_node.copy_from_buffer(&x.coefs[0], x.coefs.size(), d_x);

  my_cg_times[WAXPY] = tWAXPY;
  my_cg_times[DOT] = tDOT;
  my_cg_times[MATVEC] = tMATVEC;
  my_cg_times[MATVECDOT] = tMATVECDOT;
  my_cg_times[TOTAL] = mytimer() - total_time;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 35/138: compute_matrix_stats.hpp
// RELATIVE PATH: basic/compute_matrix_stats.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _compute_matrix_stats_hpp_
#define _compute_matrix_stats_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <iomanip>

#include <outstream.hpp>
#include <utils.hpp>
#include <YAML_Doc.hpp>

namespace miniFE {

template<typename MatrixType>
size_t
compute_matrix_stats(const MatrixType& A, int myproc, int numprocs, YAML_Doc& ydoc)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
  int min_proc = 0, max_proc = 0;

  GlobalOrdinal local_nrows = A.rows.size();

  get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                     max_nrows, max_proc);

  //Gather stats on global, min/max matrix num-nonzeros:

  double local_nnz = A.num_nonzeros();
  double dglobal_nnz = 0, dmin_nnz = 0, dmax_nnz = 0;

  get_global_min_max(local_nnz, dglobal_nnz, dmin_nnz, min_proc,
                     dmax_nnz, max_proc);

  double avg_nrows = global_nrows;
  avg_nrows /= numprocs;
  double avg_nnz = dglobal_nnz;
  avg_nnz /= numprocs;

  double mem_overhead_MB = parallel_memory_overhead_MB(A);

  size_t global_nnz = static_cast<size_t>(std::ceil(dglobal_nnz));
  size_t min_nnz = static_cast<size_t>(std::ceil(dmin_nnz));
  size_t max_nnz = static_cast<size_t>(std::ceil(dmax_nnz));

  if (myproc == 0) {
    ydoc.add("Matrix attributes","");
    ydoc.get("Matrix attributes")->add("Global Nrows",global_nrows);
    ydoc.get("Matrix attributes")->add("Global NNZ",global_nnz);

    //compute how much memory the matrix occupies:
    //num-bytes = sizeof(GlobalOrdinal)*global_nrows   for A.rows
    //          + sizeof(LocalOrdinal)*global_nrows    for A.rows_offsets
    //          + sizeof(GlobalOrdinal)*global_nnz     for A.packed_cols
    //          + sizeof(Scalar)*global_nnz            for A.packed_coefs

    double invGB = 1.0/(1024*1024*1024);
    double memGB = invGB*global_nrows*sizeof(GlobalOrdinal);
    memGB += invGB*global_nrows*sizeof(LocalOrdinal);
    memGB += invGB*global_nnz*sizeof(GlobalOrdinal);
    memGB += invGB*global_nnz*sizeof(Scalar);
    ydoc.get("Matrix attributes")->add("Global Memory (GB)",memGB);

    ydoc.get("Matrix attributes")->add("Pll Memory Overhead (MB)",mem_overhead_MB);

    ydoc.get("Matrix attributes")->add("Rows per proc MIN",min_nrows);
    ydoc.get("Matrix attributes")->add("Rows per proc MAX",max_nrows);
    ydoc.get("Matrix attributes")->add("Rows per proc AVG",avg_nrows);
    ydoc.get("Matrix attributes")->add("NNZ per proc MIN",min_nnz);
    ydoc.get("Matrix attributes")->add("NNZ per proc MAX",max_nnz);
    ydoc.get("Matrix attributes")->add("NNZ per proc AVG",avg_nnz);
  }

  return global_nnz;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 36/138: driver.hpp
// RELATIVE PATH: basic/driver.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _driver_hpp_
#define _driver_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <iomanip>

#include <box_utils.hpp>
#include <Vector.hpp>

#ifdef MINIFE_CSR_MATRIX
#include <CSRMatrix.hpp>
#elif defined(MINIFE_ELL_MATRIX)
#include <ELLMatrix.hpp>
#else
#include <CSRMatrix.hpp>
#endif

#include <simple_mesh_description.hpp>

#include <SparseMatrix_functions.hpp>

#include <generate_matrix_structure.hpp>
#include <assemble_FE_data.hpp>

#include <verify_solution.hpp>

#include <compute_matrix_stats.hpp>
#include <make_local_matrix.hpp>
#include <imbalance.hpp>
#include <cg_solve.hpp>
#if MINIFE_KERNELS != 0
#include <time_kernels.hpp>
#endif
#include <outstream.hpp>
#include <utils.hpp>
#include <mytimer.hpp>
#include <YAML_Doc.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#define RUN_TIMED_FUNCTION(msg, fn, time_inc, time_total) \
{                                   \
  if (myproc==0) {                  \
    std::cout.width(30);            \
    std::cout << msg;               \
    std::cout.flush();              \
  }                                 \
  timer_type rtf_t0 = mytimer();    \
  fn;                               \
  time_inc = mytimer() - rtf_t0;    \
  time_total += time_inc;           \
  if (myproc==0) {                  \
    std::cout << time_inc << "s, total time: " << time_total << std::endl; \
  }                                 \
}

//This program assembles finite-element matrices into a global matrix and
//vector, then solves the linear-system using Conjugate Gradients.
//Each finite-element is a hexahedron with 8 vertex-nodes.
//
//Notes:
//- In finite-element terms, the box dimensions are in elements, not nodes.
//  In other words, a 2x2x2 box describes 8 elements, each of which has 8 nodes,
//  so it is a 3x3x3 node domain (27 nodes).
//  The assembled linear system will have 1 equation for each finite element node.
//
//- The coordinate origin is at the corner of the global box where x=0,
//  y=0, z=0, and the box extends along the positive x-axis, positive y-axis,
//  and the positive z-axis.
//
//- Some aspects of matrix-structure generation and finite-element assembly
//  are convenient to do using global node identifiers.
//  A global identifier for each node is obtained from coordinates plus
//  global box dimensions. See the function 'get_id' in box_utils.hpp.
//
//- Each node corresponds to a row in the matrix. The RCB partitioning method
//  we use to split the global box among processors results in some
//  processors owning non-contiguous blocks of global node identifiers.
//  Since it is convenient for matrices and vectors to store contiguously-
//  numbered blocks of rows, we map global node identifiers to a separate
//  space of row numbers such that each processor's nodes correspond to a
//  contiguous block of row numbers.
//

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal,
         typename ComputeNodeType>
void
driver(const Box& global_box, Box& my_box, ComputeNodeType& compute_node,
       Parameters& params, YAML_Doc& ydoc)
{
  int global_nx = global_box[0][1];
  int global_ny = global_box[1][1];
  int global_nz = global_box[2][1];

  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (params.load_imbalance > 0) {
    add_imbalance<GlobalOrdinal>(global_box, my_box, params.load_imbalance, ydoc);
  }

  float largest_imbalance = 0, std_dev = 0;
  compute_imbalance<GlobalOrdinal>(global_box, my_box, largest_imbalance,
                                   std_dev, ydoc, true);


  //Create a representation of the mesh:
  //Note that 'simple_mesh_description' is a virtual or conceptual
  //mesh that doesn't actually store mesh data.

  if (myproc==0) {
    std::cout.width(30);
    std::cout << "creating/filling mesh...";
    std::cout.flush();
  }

  timer_type t_start = mytimer();
  timer_type t0 = mytimer();

  simple_mesh_description<GlobalOrdinal> mesh(global_box, my_box);

  timer_type mesh_fill = mytimer() - t0;
  timer_type t_total = mytimer() - t_start;

  if (myproc==0) {
    std::cout << mesh_fill << "s, total time: " << t_total << std::endl;
  }

  //next we will generate the matrix structure.

  //Declare matrix object:

#ifdef MINIFE_CSR_MATRIX
  typedef CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> MatrixType;
#elif defined(MINIFE_ELL_MATRIX)
  typedef ELLMatrix<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> MatrixType;
#else
  typedef CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> MatrixType;
#endif

  MatrixType A(compute_node);

  timer_type gen_structure;
  RUN_TIMED_FUNCTION("generating matrix structure...",
                     generate_matrix_structure(mesh, A),
                     gen_structure, t_total);

  GlobalOrdinal local_nrows = A.rows.size();
  GlobalOrdinal my_first_row = local_nrows > 0 ? A.rows[0] : -1;

  Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> b(my_first_row, local_nrows,compute_node);
  Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(my_first_row, local_nrows,compute_node);

  //Assemble finite-element sub-matrices and sub-vectors into the global
  //linear system:

  timer_type fe_assembly;
  RUN_TIMED_FUNCTION("assembling FE data...",
                     assemble_FE_data(mesh, A, b, params),
                     fe_assembly, t_total);

  if (myproc == 0) {
    ydoc.add("Matrix structure generation","");
    ydoc.get("Matrix structure generation")->add("Mat-struc-gen Time",gen_structure);
    ydoc.add("FE assembly","");
    ydoc.get("FE assembly")->add("FE assembly Time",fe_assembly);
  }

#ifdef MINIFE_DEBUG
  write_matrix("A_prebc.mtx", A);
  write_vector("b_prebc.vec", b);
#endif

  //Now apply dirichlet boundary-conditions
  //(Apply the 0-valued surfaces first, then the 1-valued surface last.)

  timer_type dirbc_time;
  RUN_TIMED_FUNCTION("imposing Dirichlet BC...",
            impose_dirichlet(0.0, A, b, global_nx+1, global_ny+1, global_nz+1, mesh.bc_rows_0), dirbc_time, t_total);
  RUN_TIMED_FUNCTION("imposing Dirichlet BC...",
            impose_dirichlet(1.0, A, b, global_nx+1, global_ny+1, global_nz+1, mesh.bc_rows_1), dirbc_time, t_total);

#ifdef MINIFE_DEBUG
  write_matrix("A.mtx", A);
  write_vector("b.vec", b);
#endif

  //Transform global indices to local, set up communication information:

  timer_type make_local_time;
  RUN_TIMED_FUNCTION("making matrix indices local...",
                     make_local_matrix(A),
                     make_local_time, t_total);

#ifdef MINIFE_DEBUG
  write_matrix("A_local.mtx", A);
  write_vector("b_local.vec", b);
#endif

  size_t global_nnz = compute_matrix_stats(A, myproc, numprocs, ydoc);

  //Prepare to perform conjugate gradient solve:

  LocalOrdinal max_iters = 50;
  LocalOrdinal num_iters = 0;
  typedef typename TypeTraits<Scalar>::magnitude_type magnitude;
  magnitude rnorm = 0;
  magnitude tol = std::numeric_limits<magnitude>::epsilon();

  timer_type cg_times[NUM_TIMERS];

  typedef Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> VectorType;

  t_total = mytimer() - t_start;

  bool matvec_with_comm_overlap = params.mv_overlap_comm_comp==1;

#if MINIFE_KERNELS != 0
  if (myproc==0) {
    std::cout.width(30);
    std::cout << "Starting kernel timing loops ..." << std::endl;
  }

  max_iters = 500;
  x.coefs[0] = 0.9;
  if (matvec_with_comm_overlap) {
    time_kernels(A, b, x, matvec_overlap<MatrixType,VectorType>(), max_iters, rnorm, cg_times);
  }
  else {
    time_kernels(A, b, x, matvec_std<MatrixType,VectorType>(), max_iters, rnorm, cg_times);
  }
  num_iters = max_iters;
  std::string title("Kernel timings");
#else
  if (myproc==0) {
    std::cout << "Starting CG solver ... " << std::endl;
  }

  if (matvec_with_comm_overlap) {
#ifdef MINIFE_CSR_MATRIX
    rearrange_matrix_local_external(A);
    cg_solve(A, b, x, matvec_overlap<MatrixType,VectorType>(), max_iters, tol,
           num_iters, rnorm, cg_times);
#else
    std::cout << "ERROR, matvec with overlapping comm/comp only works with CSR matrix."<<std::endl;
#endif
  }
  else {
    cg_solve(A, b, x, matvec_std<MatrixType,VectorType>(), max_iters, tol,
           num_iters, rnorm, cg_times);
    if (myproc == 0) {
      std::cout << "Final Resid Norm: " << rnorm << std::endl;
    }

#ifdef MINIFE_DEBUG
    if (myproc == 0) {
      std::cout << "verifying solution..." << std::endl;
    }
    verify_solution(mesh, x);
#endif
  }

#ifdef MINIFE_DEBUG
  write_vector("x.vec", x);
#endif
  std::string title("CG solve");
#endif

  if (myproc == 0) {
    ydoc.get("Global Run Parameters")->add("ScalarType",TypeTraits<Scalar>::name());
    ydoc.get("Global Run Parameters")->add("GlobalOrdinalType",TypeTraits<GlobalOrdinal>::name());
    ydoc.get("Global Run Parameters")->add("LocalOrdinalType",TypeTraits<LocalOrdinal>::name());
    ydoc.add(title,"");
    ydoc.get(title)->add("Iterations",num_iters);
    ydoc.get(title)->add("Final Resid Norm",rnorm);

    GlobalOrdinal global_nrows = global_nx;
    global_nrows *= global_ny*global_nz;

    //flops-per-mv, flops-per-dot, flops-per-waxpy:
    double mv_flops = global_nnz*2.0;
    double dot_flops = global_nrows*2.0;
    double waxpy_flops = global_nrows*3.0;

#if MINIFE_KERNELS == 0
//if MINIFE_KERNELS == 0 then we did a CG solve, and in that case
//there were num_iters+1 matvecs, num_iters*2 dots, and num_iters*3+2 waxpys.
    mv_flops *= (num_iters+1);
    dot_flops *= (2*num_iters);
    waxpy_flops *= (3*num_iters+2);
#else
//if MINIFE_KERNELS then we did one of each operation per iteration.
    mv_flops *= num_iters;
    dot_flops *= num_iters;
    waxpy_flops *= num_iters;
#endif

    double total_flops = mv_flops + dot_flops + waxpy_flops;

    double mv_mflops = -1;
    if (cg_times[MATVEC] > 1.e-4)
      mv_mflops = 1.e-6 * (mv_flops/cg_times[MATVEC]);

    double dot_mflops = -1;
    if (cg_times[DOT] > 1.e-4)
      dot_mflops = 1.e-6 * (dot_flops/cg_times[DOT]);

    double waxpy_mflops = -1;
    if (cg_times[WAXPY] > 1.e-4)
      waxpy_mflops = 1.e-6 *  (waxpy_flops/cg_times[WAXPY]);

    double total_mflops = -1;
    if (cg_times[TOTAL] > 1.e-4)
      total_mflops = 1.e-6 * (total_flops/cg_times[TOTAL]);

    ydoc.get(title)->add("WAXPY Time",cg_times[WAXPY]);
    ydoc.get(title)->add("WAXPY Flops",waxpy_flops);
    if (waxpy_mflops >= 0)
      ydoc.get(title)->add("WAXPY Mflops",waxpy_mflops);
    else
      ydoc.get(title)->add("WAXPY Mflops","inf");

    ydoc.get(title)->add("DOT Time",cg_times[DOT]);
    ydoc.get(title)->add("DOT Flops",dot_flops);
    if (dot_mflops >= 0)
      ydoc.get(title)->add("DOT Mflops",dot_mflops);
    else
      ydoc.get(title)->add("DOT Mflops","inf");

    ydoc.get(title)->add("MATVEC Time",cg_times[MATVEC]);
    ydoc.get(title)->add("MATVEC Flops",mv_flops);
    if (mv_mflops >= 0)
      ydoc.get(title)->add("MATVEC Mflops",mv_mflops);
    else
      ydoc.get(title)->add("MATVEC Mflops","inf");

#ifdef MINIFE_FUSED
    ydoc.get(title)->add("MATVECDOT Time",cg_times[MATVECDOT]);
    ydoc.get(title)->add("MATVECDOT Flops",mv_flops);
    if (mv_mflops >= 0)
      ydoc.get(title)->add("MATVECDOT Mflops",mv_mflops);
    else
      ydoc.get(title)->add("MATVECDOT Mflops","inf");
#endif

#if MINIFE_KERNELS == 0
    ydoc.get(title)->add("Total","");
    ydoc.get(title)->get("Total")->add("Total CG Time",cg_times[TOTAL]);
    ydoc.get(title)->get("Total")->add("Total CG Flops",total_flops);
    if (total_mflops >= 0)
      ydoc.get(title)->get("Total")->add("Total CG Mflops",total_mflops);
    else
      ydoc.get(title)->get("Total")->add("Total CG Mflops","inf");
    ydoc.get(title)->add("Time per iteration",cg_times[TOTAL]/num_iters);
#endif
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 37/138: exchange_externals.hpp
// RELATIVE PATH: basic/exchange_externals.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _exchange_externals_hpp_
#define _exchange_externals_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cstdlib>
#include <iostream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <outstream.hpp>

#include <TypeTraits.hpp>

namespace miniFE {

template<typename MatrixType,
         typename VectorType>
void
exchange_externals(MatrixType& A,
                   VectorType& x)
{
#ifdef HAVE_MPI
#ifdef MINIFE_DEBUG
  std::ostream& os = outstream();
  os << "entering exchange_externals\n";
#endif

  int numprocs = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

  if (numprocs < 2) return;

  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  // Extract Matrix pieces

  int local_nrow = A.rows.size();
  int num_neighbors = A.neighbors.size();
  const std::vector<LocalOrdinal>& recv_length = A.recv_length;
  const std::vector<LocalOrdinal>& send_length = A.send_length;
  const std::vector<int>& neighbors = A.neighbors;
  const std::vector<GlobalOrdinal>& elements_to_send = A.elements_to_send;

  std::vector<Scalar>& send_buffer = A.send_buffer;

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //

  int MPI_MY_TAG = 99;

  std::vector<MPI_Request>& request = A.request;

  //
  // Externals are at end of locals
  //

  std::vector<Scalar>& x_coefs = x.coefs;
  Scalar* x_external = &(x_coefs[local_nrow]);

  MPI_Datatype mpi_dtype = TypeTraits<Scalar>::mpi_type();

  // Post receives first
  for(int i=0; i<num_neighbors; ++i) {
    int n_recv = recv_length[i];
    MPI_Irecv(x_external, n_recv, mpi_dtype, neighbors[i], MPI_MY_TAG,
              MPI_COMM_WORLD, &request[i]);
    x_external += n_recv;
  }

#ifdef MINIFE_DEBUG
  os << "launched recvs\n";
#endif

  //
  // Fill up send buffer
  //

  size_t total_to_be_sent = elements_to_send.size();
#ifdef MINIFE_DEBUG
  os << "total_to_be_sent: " << total_to_be_sent << std::endl;
#endif

  for(size_t i=0; i<total_to_be_sent; ++i) {
#ifdef MINIFE_DEBUG
    //expensive index range-check:
    if (elements_to_send[i] < 0 || elements_to_send[i] > x.coefs.size()) {
      os << "error, out-of-range. x.coefs.size()=="<<x.coefs.size()<<", elements_to_send[i]=="<<elements_to_send[i]<<std::endl;
    }
#endif
    send_buffer[i] = x.coefs[elements_to_send[i]];
  }

  //
  // Send to each neighbor
  //

  Scalar* s_buffer = &send_buffer[0];

  for(int i=0; i<num_neighbors; ++i) {
    int n_send = send_length[i];
    MPI_Send(s_buffer, n_send, mpi_dtype, neighbors[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
    s_buffer += n_send;
  }

#ifdef MINIFE_DEBUG
  os << "send to " << num_neighbors << std::endl;
#endif

  //
  // Complete the reads issued above
  //

  MPI_Status status;
  for(int i=0; i<num_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

#ifdef MINIFE_DEBUG
  os << "leaving exchange_externals"<<std::endl;
#endif

//endif HAVE_MPI
#endif
}

#ifdef HAVE_MPI
static std::vector<MPI_Request> exch_ext_requests;
#endif

template<typename MatrixType,
         typename VectorType>
void
begin_exchange_externals(MatrixType& A,
                         VectorType& x)
{
#ifdef HAVE_MPI

  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  if (numprocs < 2) return;

  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  // Extract Matrix pieces

  int local_nrow = A.rows.size();
  int num_neighbors = A.neighbors.size();
  const std::vector<LocalOrdinal>& recv_length = A.recv_length;
  const std::vector<LocalOrdinal>& send_length = A.send_length;
  const std::vector<int>& neighbors = A.neighbors;
  const std::vector<GlobalOrdinal>& elements_to_send = A.elements_to_send;

  std::vector<Scalar> send_buffer(elements_to_send.size(), 0);

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //

  int MPI_MY_TAG = 99;

  exch_ext_requests.resize(num_neighbors);

  //
  // Externals are at end of locals
  //

  std::vector<Scalar>& x_coefs = x.coefs;
  Scalar* x_external = &(x_coefs[local_nrow]);

  MPI_Datatype mpi_dtype = TypeTraits<Scalar>::mpi_type();

  // Post receives first
  for(int i=0; i<num_neighbors; ++i) {
    int n_recv = recv_length[i];
    MPI_Irecv(x_external, n_recv, mpi_dtype, neighbors[i], MPI_MY_TAG,
              MPI_COMM_WORLD, &exch_ext_requests[i]);
    x_external += n_recv;
  }

  //
  // Fill up send buffer
  //

  size_t total_to_be_sent = elements_to_send.size();
  for(size_t i=0; i<total_to_be_sent; ++i) send_buffer[i] = x.coefs[elements_to_send[i]];

  //
  // Send to each neighbor
  //

  Scalar* s_buffer = &send_buffer[0];

  for(int i=0; i<num_neighbors; ++i) {
    int n_send = send_length[i];
    MPI_Send(s_buffer, n_send, mpi_dtype, neighbors[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
    s_buffer += n_send;
  }
#endif
}

inline
void
finish_exchange_externals(int num_neighbors)
{
#ifdef HAVE_MPI
  //
  // Complete the reads issued above
  //

  MPI_Status status;
  for(int i=0; i<num_neighbors; ++i) {
    if (MPI_Wait(&exch_ext_requests[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

//endif HAVE_MPI
#endif
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 38/138: generate_matrix_structure.hpp
// RELATIVE PATH: basic/generate_matrix_structure.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _generate_matrix_structure_hpp_
#define _generate_matrix_structure_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <sstream>
#include <stdexcept>
#include <map>
#include <algorithm>

#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <box_utils.hpp>
#include <utils.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
int
generate_matrix_structure(const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh,
                          MatrixType& A)
{
  int myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  int threw_exc = 0;
  try {

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;

  int global_nodes_x = mesh.global_box[0][1]+1;
  int global_nodes_y = mesh.global_box[1][1]+1;
  int global_nodes_z = mesh.global_box[2][1]+1;
  Box box;
  copy_box(mesh.local_box, box);

  //num-owned-nodes in each dimension is num-elems+1
  //only if num-elems > 0 in that dimension *and*
  //we are at the high end of the global range in that dimension:
  if (box[0][1] > box[0][0] && box[0][1] == mesh.global_box[0][1]) ++box[0][1];
  if (box[1][1] > box[1][0] && box[1][1] == mesh.global_box[1][1]) ++box[1][1];
  if (box[2][1] > box[2][0] && box[2][1] == mesh.global_box[2][1]) ++box[2][1];

  GlobalOrdinal global_nrows = global_nodes_x;
  global_nrows *= global_nodes_y*global_nodes_z;

  GlobalOrdinal nrows = get_num_ids<GlobalOrdinal>(box);
  try {
    A.reserve_space(nrows, 27);
  }
  catch(std::exception& exc) {
    std::ostringstream osstr;
    osstr << "One of A.rows.resize, A.row_offsets.resize, A.packed_cols.reserve or A.packed_coefs.reserve: nrows=" <<nrows<<": ";
    osstr << exc.what();
    std::string str1 = osstr.str();
    throw std::runtime_error(str1);
  }

  std::vector<GlobalOrdinal> rows(nrows);
  std::vector<LocalOrdinal> row_offsets(nrows+1);
  std::vector<int> row_coords(nrows*3);

  unsigned roffset = 0;
  GlobalOrdinal nnz = 0;

  for(int iz=box[2][0]; iz<box[2][1]; ++iz) {
   for(int iy=box[1][0]; iy<box[1][1]; ++iy) {
    for(int ix=box[0][0]; ix<box[0][1]; ++ix) {
      GlobalOrdinal row_id =
          get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
                                ix, iy, iz);
      rows[roffset] = mesh.map_id_to_row(row_id);
      row_coords[roffset*3] = ix;
      row_coords[roffset*3+1] = iy;
      row_coords[roffset*3+2] = iz;
      row_offsets[roffset++] = nnz;

      GlobalOrdinal row_begin_offset = nnz;
      for(int sz=-1; sz<=1; ++sz) {
       for(int sy=-1; sy<=1; ++sy) {
        for(int sx=-1; sx<=1; ++sx) {
          GlobalOrdinal col_id =
              get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
                                   ix+sx, iy+sy, iz+sz);
          if (col_id >= 0 && col_id < global_nrows) {
            ++nnz;
          }
        }
       }
      }
    }
   }
  }
  row_offsets[roffset] = nnz;
  init_matrix(A, rows, row_offsets, row_coords,
              global_nodes_x, global_nodes_y, global_nodes_z, global_nrows, mesh);
  }
  catch(...) {
    std::cout << "proc " << myproc << " threw an exception in generate_matrix_structure, probably due to running out of memory." << std::endl;
    threw_exc = 1;
  }
#ifdef HAVE_MPI
  int global_throw = 0;
  MPI_Allreduce(&threw_exc, &global_throw, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  threw_exc = global_throw;
#endif
  if (threw_exc) {
    return 1;
  }

  return 0;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 39/138: imbalance.hpp
// RELATIVE PATH: basic/imbalance.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _imbalance_hpp_
#define _imbalance_hpp_

#include <cmath>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <box_utils.hpp>
#include <utils.hpp>
#include <YAML_Doc.hpp>

namespace miniFE {

const int X = 0;
const int Y = 1;
const int Z = 2;
const int NONE = 3;

const int LOWER = 0;
const int UPPER = 1;

template<typename GlobalOrdinal>
void
compute_imbalance(const Box& global_box,
                  const Box& local_box,
                  float& largest_imbalance,
                  float& std_dev,
                  YAML_Doc& doc,
                  bool record_in_doc)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  GlobalOrdinal local_nrows = get_num_ids<GlobalOrdinal>(local_box);
  GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
  int min_proc = myproc, max_proc = myproc;
  get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                     max_nrows, max_proc);

  float avg_nrows = global_nrows;
  avg_nrows /= numprocs;

  //largest_imbalance will be the difference between the min (or max)
  //rows-per-processor and avg_nrows, represented as a percentage:
  largest_imbalance = percentage_difference<float>(min_nrows, avg_nrows);

  float tmp = percentage_difference<float>(max_nrows, avg_nrows);
  if (tmp > largest_imbalance) largest_imbalance = tmp;

  std_dev = compute_std_dev_as_percentage<float>(local_nrows, avg_nrows);

  if (myproc == 0 && record_in_doc) {
    doc.add("Rows-per-proc Load Imbalance","");
    doc.get("Rows-per-proc Load Imbalance")->add("Largest (from avg, %)",largest_imbalance);
    doc.get("Rows-per-proc Load Imbalance")->add("Std Dev (%)",std_dev);
  }
}

std::pair<int,int>
decide_how_to_grow(const Box& global_box, const Box& local_box)
{
  std::pair<int,int> result(NONE,UPPER);

  if (local_box[Z][UPPER] < global_box[Z][UPPER]) {
    result.first = Z;
    result.second = UPPER;
    return result;
  }
  if (local_box[Z][LOWER] > global_box[Z][LOWER]) {
    result.first = Z;
    result.second = LOWER;
    return result;
  }
  if (local_box[Y][UPPER] < global_box[Y][UPPER]) {
    result.first = Y;
    result.second = UPPER;
    return result;
  }
  if (local_box[Y][LOWER] > global_box[Y][LOWER]) {
    result.first = Y;
    result.second = LOWER;
    return result;
  }
  if (local_box[X][UPPER] < global_box[X][UPPER]) {
    result.first = X;
    result.second = UPPER;
    return result;
  }
  if (local_box[X][LOWER] > global_box[X][LOWER]) {
    result.first = X;
    result.second = LOWER;
    return result;
  }
  return result;
}

std::pair<int,int>
decide_how_to_shrink(const Box& global_box, const Box& local_box)
{
  std::pair<int,int> result(NONE,UPPER);

  if (local_box[Z][UPPER] < global_box[Z][UPPER] && local_box[Z][UPPER]-local_box[Z][LOWER] > 2) {
    result.first = Z;
    result.second = UPPER;
    return result;
  }
  if (local_box[Z][LOWER] > global_box[Z][LOWER] && local_box[Z][UPPER]-local_box[Z][LOWER] > 2) {
    result.first = Z;
    result.second = LOWER;
    return result;
  }
  if (local_box[Y][UPPER] < global_box[Y][UPPER] && local_box[Y][UPPER]-local_box[Y][LOWER] > 2) {
    result.first = Y;
    result.second = UPPER;
    return result;
  }
  if (local_box[Y][LOWER] > global_box[Y][LOWER] && local_box[Y][UPPER]-local_box[Y][LOWER] > 2) {
    result.first = Y;
    result.second = LOWER;
    return result;
  }
  if (local_box[X][UPPER] < global_box[X][UPPER] && local_box[X][UPPER]-local_box[X][LOWER] > 2) {
    result.first = X;
    result.second = UPPER;
    return result;
  }
  if (local_box[X][LOWER] > global_box[X][LOWER] && local_box[X][UPPER]-local_box[X][LOWER] > 2) {
    result.first = X;
    result.second = LOWER;
    return result;
  }
  return result;
}

template<typename GlobalOrdinal>
void
add_imbalance(const Box& global_box,
              Box& local_box,
              float imbalance,
              YAML_Doc& doc)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs == 1) {
    return;
  }

  float cur_imbalance = 0, cur_std_dev = 0;
  compute_imbalance<GlobalOrdinal>(global_box, local_box,
                                  cur_imbalance, cur_std_dev, doc, false);

  while (cur_imbalance < imbalance) {
    GlobalOrdinal local_nrows = get_num_ids<GlobalOrdinal>(local_box);
    GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
    int min_proc = myproc, max_proc = myproc;
    get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                       max_nrows, max_proc);

    std::pair<int,int> grow(NONE,UPPER);
    int grow_axis_val = -1;
    std::pair<int,int> shrink(NONE,UPPER);
    int shrink_axis_val = -1;

    if (myproc == max_proc) {
      grow = decide_how_to_grow(global_box, local_box);
      if (grow.first != NONE) {
        grow_axis_val = local_box[grow.first][grow.second];
      }
    }
    if (myproc == min_proc) {
      shrink = decide_how_to_shrink(global_box, local_box);
      if (shrink.first != NONE) {
        shrink_axis_val = local_box[shrink.first][shrink.second];
      }
    }

    int grow_info[8] = {grow.first, grow.second,
                        local_box[X][0], local_box[X][1],
                        local_box[Y][0], local_box[Y][1],
                        local_box[Z][0], local_box[Z][1]};

    int shrink_info[8] = {shrink.first, shrink.second,
                        local_box[X][0], local_box[X][1],
                        local_box[Y][0], local_box[Y][1],
                        local_box[Z][0], local_box[Z][1]};
#ifdef HAVE_MPI
    MPI_Bcast(&grow_info[0], 8, MPI_INT, max_proc, MPI_COMM_WORLD);
    MPI_Bcast(&shrink_info[0], 8, MPI_INT, min_proc, MPI_COMM_WORLD);
#endif

    int grow_axis = grow_info[0];
    int grow_end = grow_info[1];
    int shrink_axis = shrink_info[0];
    int shrink_end = shrink_info[1];
    int grow_incr = 1;
    if (grow_end == LOWER) grow_incr = -1;
    int shrink_incr = -1;
    if (shrink_end == LOWER) shrink_incr = 1;
    if (grow_axis != NONE) grow_axis_val = grow_info[2+grow_axis*2+grow_end];
    if (shrink_axis != NONE) shrink_axis_val = shrink_info[2+shrink_axis*2+shrink_end];

    if (grow_axis == NONE && shrink_axis == NONE) break;

    bool grow_status = grow_axis==NONE ? false : true;
    if (grow_axis != NONE) {
      if ((grow_incr ==  1 && local_box[grow_axis][0] == grow_axis_val) ||
          (grow_incr == -1 && local_box[grow_axis][1] == grow_axis_val)) {
        if (local_box[grow_axis][1] - local_box[grow_axis][0] < 2) {
          grow_status = false;
        }
      }
    }

    bool shrink_status = shrink_axis==NONE ? false : true;
    if (shrink_axis != NONE) {
      if ((shrink_incr ==  1 && local_box[shrink_axis][0] == shrink_axis_val) ||
          (shrink_incr == -1 && local_box[shrink_axis][1] == shrink_axis_val)) {
        if (local_box[shrink_axis][1] - local_box[shrink_axis][0] < 2) {
          shrink_status = false;
        }
      }
    }

#ifdef HAVE_MPI
    int statusints[2] = { grow_status ? 0 : 1, shrink_status ? 0 : 1 };
    int globalstatus[2] = { 0, 0 };
    MPI_Allreduce(&statusints, &globalstatus, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    grow_status = globalstatus[0]>0 ? false : true;
    shrink_status = globalstatus[1]>0 ? false : true;
#endif

    if (grow_status == false && shrink_status == false) break;

    if (grow_status && grow_axis != NONE) {
      if (local_box[grow_axis][0] == grow_axis_val) {
        local_box[grow_axis][0] += grow_incr;
      }

      if (local_box[grow_axis][1] == grow_axis_val) {
        local_box[grow_axis][1] += grow_incr;
      }
    }

    if (shrink_status && shrink_axis != NONE) {
      if (local_box[shrink_axis][0] == shrink_axis_val) {
        local_box[shrink_axis][0] += shrink_incr;
      }

      if (local_box[shrink_axis][1] == shrink_axis_val) {
        local_box[shrink_axis][1] += shrink_incr;
      }
    }

    compute_imbalance<GlobalOrdinal>(global_box, local_box,
                                    cur_imbalance, cur_std_dev, doc, false);
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 40/138: main.cpp
// RELATIVE PATH: basic/main.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER
#include <iostream>
#include <ctime>
#include <cstdlib>
#include <vector>

#include <miniFE_version.h>

#include <outstream.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

//--------------------------------------------------------------------
#include <ComputeNodeType.hpp>
//--------------------------------------------------------------------

#include <Box.hpp>
#include <BoxPartition.hpp>
#include <box_utils.hpp>
#include <Parameters.hpp>
#include <utils.hpp>
#include <driver.hpp>
#include <YAML_Doc.hpp>

#if MINIFE_INFO != 0
#include <miniFE_info.hpp>
#else
#include <miniFE_no_info.hpp>
#endif

//The following macros should be specified as compile-macros in the
//makefile. They are defaulted here just in case...
#ifndef MINIFE_SCALAR
#define MINIFE_SCALAR double
#endif
#ifndef MINIFE_LOCAL_ORDINAL
#define MINIFE_LOCAL_ORDINAL int
#endif
#ifndef MINIFE_GLOBAL_ORDINAL
#define MINIFE_GLOBAL_ORDINAL int
#endif

// ************************************************************************

void add_params_to_yaml(YAML_Doc& doc, miniFE::Parameters& params);
void add_configuration_to_yaml(YAML_Doc& doc, int numprocs, int numthreads);
void add_timestring_to_yaml(YAML_Doc& doc);

inline void print_box(int myproc, const char* name, const Box& box,
                      const char* name2, const Box& box2)
{
  std::cout << "proc " << myproc << " "<<name
      <<" ("<<box[0][0]<<","<<box[0][1]<<") "
      <<" ("<<box[1][0]<<","<<box[1][1]<<") "
      <<" ("<<box[2][0]<<","<<box[2][1]<<") "
      <<name2
      <<" ("<<box2[0][0]<<","<<box2[0][1]<<") "
      <<" ("<<box2[1][0]<<","<<box2[1][1]<<") "
      <<" ("<<box2[2][0]<<","<<box2[2][1]<<") "<<std::endl;
}

//
//We will create a 'box' of size nx X ny X nz, partition it among processors,
//then call miniFE::driver which will use the partitioned box as the domain
//from which to assemble finite-element matrices into a global matrix and
//vector, then solve the linear-system using Conjugate Gradients.
//

int main(int argc, char** argv) {
  miniFE::Parameters params;
  miniFE::get_parameters(argc, argv, params);

  int numprocs = 1, myproc = 0;
  miniFE::initialize_mpi(argc, argv, numprocs, myproc);

  miniFE::timer_type start_time = miniFE::mytimer();

#ifdef MINIFE_DEBUG
  outstream(numprocs, myproc);
#endif

  //make sure each processor has the same parameters:
  miniFE::broadcast_parameters(params);


  Box global_box = { 0, params.nx, 0, params.ny, 0, params.nz };
  std::vector<Box> local_boxes(numprocs);

  box_partition(0, numprocs, 2, global_box, &local_boxes[0]);

  Box& my_box = local_boxes[myproc];

//print_box(myproc, "global-box", global_box, "local-box", my_box);

  std::ostringstream osstr;
  osstr << "miniFE." << params.nx << "x" << params.ny << "x" << params.nz;
#ifdef HAVE_MPI
  osstr << ".P"<<numprocs;
#endif
#if defined(MINIFE_HAVE_TPI) || defined(MINIFE_HAVE_TBB)
  osstr << "xT"<<params.numthreads;
#endif
  osstr << ".";
  if (params.name != "") osstr << params.name << ".";

  YAML_Doc doc("miniFE", MINIFE_VERSION, ".", osstr.str());
  if (myproc == 0) {
    add_params_to_yaml(doc, params);
    add_configuration_to_yaml(doc, numprocs, params.numthreads);
    add_timestring_to_yaml(doc);
  }

#if defined(MINIFE_HAVE_TBB)
  TBBNode compute_node(params.numthreads);
#ifdef MINIFE_HAVE_CUDA
  CUDANode::singleton(0,8,512);
#endif
#elif defined(MINIFE_HAVE_TPI)
  TPINode compute_node(params.numthreads);
#elif defined(MINIFE_HAVE_CUDA)
  CUDANode compute_node(0,2,64);
#else
  SerialComputeNode compute_node;
#endif

  //Most of the program is performed in the 'driver' function, which is
  //templated on < Scalar, LocalOrdinal, GlobalOrdinal, NodeType >.
  //To run miniFE with float instead of double, or 'long long' instead of int,
  //etc., change these template-parameters by changing the macro definitions in
  //the makefile or on the make command-line.

  miniFE::driver< MINIFE_SCALAR, MINIFE_LOCAL_ORDINAL, MINIFE_GLOBAL_ORDINAL,
                  ComputeNodeType>(global_box, my_box, compute_node, params, doc);

  miniFE::timer_type total_time = miniFE::mytimer() - start_time;

  if (myproc == 0) {
    doc.add("Total Program Time",total_time);
    std::cout << doc.generateYAML() << std::endl;
  }

  miniFE::finalize_mpi();

  return 0;
}

void add_params_to_yaml(YAML_Doc& doc, miniFE::Parameters& params)
{
  doc.add("Global Run Parameters","");
  doc.get("Global Run Parameters")->add("dimensions","");
  doc.get("Global Run Parameters")->get("dimensions")->add("nx",params.nx);
  doc.get("Global Run Parameters")->get("dimensions")->add("ny",params.ny);
  doc.get("Global Run Parameters")->get("dimensions")->add("nz",params.nz);
  doc.get("Global Run Parameters")->add("load_imbalance", params.load_imbalance);
  if (params.mv_overlap_comm_comp == 1) {
    std::string val("1 (yes)");
    doc.get("Global Run Parameters")->add("mv_overlap_comm_comp", val);
  }
  else {
    std::string val("0 (no)");
    doc.get("Global Run Parameters")->add("mv_overlap_comm_comp", val);
  }
}

void add_configuration_to_yaml(YAML_Doc& doc, int numprocs, int numthreads)
{
  doc.get("Global Run Parameters")->add("number of processors", numprocs);
  std::string threading("none");

#ifdef MINIFE_HAVE_TPI
  threading = "TPI";
#endif
#ifdef MINIFE_HAVE_TBB
  threading = "TBB";
#endif
#ifdef MINIFE_HAVE_CUDA
  threading = "CUDA";
#endif
  if (threading != "none") {
    doc.get("Global Run Parameters")->add("(per proc) numthreads",numthreads);
  }

  doc.add("Platform","");
  doc.get("Platform")->add("hostname",MINIFE_HOSTNAME);
  doc.get("Platform")->add("kernel name",MINIFE_KERNEL_NAME);
  doc.get("Platform")->add("kernel release",MINIFE_KERNEL_RELEASE);
  doc.get("Platform")->add("processor",MINIFE_PROCESSOR);

  doc.add("Build","");
  doc.get("Build")->add("CXX",MINIFE_CXX);
  doc.get("Build")->add("compiler version",MINIFE_CXX_VERSION);
  doc.get("Build")->add("CXXFLAGS",MINIFE_CXXFLAGS);
  std::string using_mpi("no");
#ifdef HAVE_MPI
  using_mpi = "yes";
#endif
  doc.get("Build")->add("using MPI",using_mpi);
  doc.get("Build")->add("Threading",threading.c_str());
}

void add_timestring_to_yaml(YAML_Doc& doc)
{
  std::time_t rawtime;
  struct tm * timeinfo;
  std::time(&rawtime);
  timeinfo = std::localtime(&rawtime);
  std::ostringstream osstr;
  osstr.fill('0');
  osstr << timeinfo->tm_year+1900 << "-";
  osstr.width(2); osstr << timeinfo->tm_mon+1 << "-";
  osstr.width(2); osstr << timeinfo->tm_mday << ", ";
  osstr.width(2); osstr << timeinfo->tm_hour << "-";
  osstr.width(2); osstr << timeinfo->tm_min << "-";
  osstr.width(2); osstr << timeinfo->tm_sec;
  std::string timestring = osstr.str();
  doc.add("Run Date/Time",timestring);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 41/138: make_local_matrix.hpp
// RELATIVE PATH: basic/make_local_matrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _make_local_matrix_hpp_
#define _make_local_matrix_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
void
make_local_matrix(MatrixType& A)
{
#ifdef HAVE_MPI
  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  if (numprocs < 2) {
    A.num_cols = A.rows.size();
    A.has_local_indices = true;
    return;
  }

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  std::map<GlobalOrdinal,GlobalOrdinal> externals;
  LocalOrdinal num_external = 0;

  //Extract Matrix pieces

  size_t local_nrow = A.rows.size();
  GlobalOrdinal start_row = local_nrow>0 ? A.rows[0] : -1;
  GlobalOrdinal stop_row  = local_nrow>0 ? A.rows[local_nrow-1] : -1;

  // We need to convert the index values for the rows on this processor
  // to a local index space. We need to:
  // - Determine if each index reaches to a local value or external value
  // - If local, subtract start_row from index value to get local index
  // - If external, find out if it is already accounted for.
  //   - If so, then do nothing,
  //   - otherwise
  //     - add it to the list of external indices,
  //     - find out which processor owns the value.
  //     - Set up communication for sparse MV operation

  ///////////////////////////////////////////
  // Scan the indices and transform to local
  ///////////////////////////////////////////

  std::vector<GlobalOrdinal>& external_index = A.external_index;

  for(size_t i=0; i<A.rows.size(); ++i) {
    GlobalOrdinal* Acols = NULL;
    Scalar* Acoefs = NULL;
    size_t row_len = 0;
    A.get_row_pointers(A.rows[i], row_len, Acols, Acoefs);

    for(size_t j=0; j<row_len; ++j) {
      GlobalOrdinal cur_ind = Acols[j];
      if (start_row <= cur_ind && cur_ind <= stop_row) {
        Acols[j] -= start_row;
      }
      else { // Must find out if we have already set up this point
        if (externals.find(cur_ind) == externals.end()) {
          externals[cur_ind] = num_external++;
          external_index.push_back(cur_ind);
        }
        // Mark index as external by adding 1 and negating it
        Acols[j] = -(Acols[j] + 1);
      }
    }
  }

  ////////////////////////////////////////////////////////////////////////
  // Go through list of externals to find out which processors must be accessed.
  ////////////////////////////////////////////////////////////////////////

  std::vector<GlobalOrdinal> tmp_buffer(numprocs, 0); // Temp buffer space needed below

  // Build list of global index offset

  std::vector<GlobalOrdinal> global_index_offsets(numprocs, 0);

  tmp_buffer[myproc] = start_row; // This is my start row

  // This call sends the start_row of each ith processor to the ith
  // entry of global_index_offsets on all processors.
  // Thus, each processor knows the range of indices owned by all
  // other processors.
  // Note: There might be a better algorithm for doing this, but this
  //       will work...

  MPI_Datatype mpi_dtype = TypeTraits<GlobalOrdinal>::mpi_type();
  MPI_Allreduce(&tmp_buffer[0], &global_index_offsets[0], numprocs, mpi_dtype,
                MPI_SUM, MPI_COMM_WORLD);

  // Go through list of externals and find the processor that owns each
  std::vector<int> external_processor(num_external);

  for(LocalOrdinal i=0; i<num_external; ++i) {
    GlobalOrdinal cur_ind = external_index[i];
    for(int j=numprocs-1; j>=0; --j) {
      if (global_index_offsets[j] <= cur_ind && global_index_offsets[j] >= 0) {
        external_processor[i] = j;
        break;
      }
    }
  }

  /////////////////////////////////////////////////////////////////////////
  // Sift through the external elements. For each newly encountered external
  // point assign it the next index in the sequence. Then look for other
  // external elements who are updated by the same node and assign them the next
  // set of index numbers in the sequence (ie. elements updated by the same node
  // have consecutive indices).
  /////////////////////////////////////////////////////////////////////////

  size_t count = local_nrow;
  std::vector<GlobalOrdinal>& external_local_index = A.external_local_index;
  external_local_index.assign(num_external, -1);

  for(LocalOrdinal i=0; i<num_external; ++i) {
    if (external_local_index[i] == -1) {
      external_local_index[i] = count++;

      for(LocalOrdinal j=i+1; j<num_external; ++j) {
        if (external_processor[j] == external_processor[i])
          external_local_index[j] = count++;
      }
    }
  }

  for(size_t i=0; i<local_nrow; ++i) {
    GlobalOrdinal* Acols = NULL;
    Scalar* Acoefs = NULL;
    size_t row_len = 0;
    A.get_row_pointers(A.rows[i], row_len, Acols, Acoefs);

    for(size_t j=0; j<row_len; ++j) {
      if (Acols[j] < 0) { // Change index values of externals
        GlobalOrdinal cur_ind = -Acols[j] - 1;
        Acols[j] = external_local_index[externals[cur_ind]];
      }
    }
  }

  std::vector<int> new_external_processor(num_external, 0);

  for(int i=0; i<num_external; ++i) {
    new_external_processor[external_local_index[i]-local_nrow] =
      external_processor[i];
  }

  ////////////////////////////////////////////////////////////////////////
  ///
  // Count the number of neighbors from which we receive information to update
  // our external elements. Additionally, fill the array tmp_neighbors in the
  // following way:
  //      tmp_neighbors[i] = 0   ==>  No external elements are updated by
  //                              processor i.
  //      tmp_neighbors[i] = x   ==>  (x-1)/numprocs elements are updated from
  //                              processor i.
  ///
  ////////////////////////////////////////////////////////////////////////

  std::vector<GlobalOrdinal> tmp_neighbors(numprocs, 0);

  int num_recv_neighbors = 0;
  int length             = 1;

  for(LocalOrdinal i=0; i<num_external; ++i) {
    if (tmp_neighbors[new_external_processor[i]] == 0) {
      ++num_recv_neighbors;
      tmp_neighbors[new_external_processor[i]] = 1;
    }
    tmp_neighbors[new_external_processor[i]] += numprocs;
  }

  /// sum over all processor all the tmp_neighbors arrays ///

  MPI_Allreduce(&tmp_neighbors[0], &tmp_buffer[0], numprocs, mpi_dtype,
                MPI_SUM, MPI_COMM_WORLD);

  // decode the combined 'tmp_neighbors' (stored in tmp_buffer)
  // array from all the processors

  GlobalOrdinal num_send_neighbors = tmp_buffer[myproc] % numprocs;

  /// decode 'tmp_buffer[myproc] to deduce total number of elements
  //  we must send

  GlobalOrdinal total_to_be_sent = (tmp_buffer[myproc] - num_send_neighbors) / numprocs;

  ///////////////////////////////////////////////////////////////////////
  ///
  // Make a list of the neighbors that will send information to update our
  // external elements (in the order that we will receive this information).
  ///
  ///////////////////////////////////////////////////////////////////////

  std::vector<int> recv_list;
  recv_list.push_back(new_external_processor[0]);
  for(LocalOrdinal i=1; i<num_external; ++i) {
    if (new_external_processor[i-1] != new_external_processor[i]) {
      recv_list.push_back(new_external_processor[i]);
    }
  }

  //
  // Send a 0 length message to each of our recv neighbors
  //

  std::vector<int> send_list(num_send_neighbors, 0);

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //
  int MPI_MY_TAG = 99;

  std::vector<MPI_Request> request(num_send_neighbors);
  for(int i=0; i<num_send_neighbors; ++i) {
    MPI_Irecv(&tmp_buffer[i], 1, mpi_dtype, MPI_ANY_SOURCE, MPI_MY_TAG,
              MPI_COMM_WORLD, &request[i]);
  }

  // send messages

  for(int i=0; i<num_recv_neighbors; ++i) {
    MPI_Send(&tmp_buffer[i], 1, mpi_dtype, recv_list[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
  }

  ///
  // Receive message from each send neighbor to construct 'send_list'.
  ///

  MPI_Status status;
  for(int i=0; i<num_send_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
    send_list[i] = status.MPI_SOURCE;
  }

  //////////////////////////////////////////////////////////////////////
  ///
  // Compare the two lists. In most cases they should be the same.
  // However, if they are not then add new entries to the recv list
  // that are in the send list (but not already in the recv list).
  ///
  //////////////////////////////////////////////////////////////////////

  for(int j=0; j<num_send_neighbors; ++j) {
    int found = 0;
    for(int i=0; i<num_recv_neighbors; ++i) {
      if (recv_list[i] == send_list[j]) found = 1;
    }

    if (found == 0) {
      recv_list.push_back(send_list[j]);
      ++num_recv_neighbors;
    }
  }

  num_send_neighbors = num_recv_neighbors;
  request.resize(num_send_neighbors);

  A.elements_to_send.assign(total_to_be_sent, 0);
  A.send_buffer.assign(total_to_be_sent, 0);

  //
  // Create 'new_external' which explicitly put the external elements in the
  // order given by 'external_local_index'
  //

  std::vector<GlobalOrdinal> new_external(num_external);
  for(LocalOrdinal i=0; i<num_external; ++i) {
    new_external[external_local_index[i] - local_nrow] = external_index[i];
  }

  /////////////////////////////////////////////////////////////////////////
  //
  // Send each processor the global index list of the external elements in the
  // order that I will want to receive them when updating my external elements.
  //
  /////////////////////////////////////////////////////////////////////////

  std::vector<int> lengths(num_recv_neighbors);

  ++MPI_MY_TAG;

  // First post receives

  for(int i=0; i<num_recv_neighbors; ++i) {
    int partner = recv_list[i];
    MPI_Irecv(&lengths[i], 1, MPI_INT, partner, MPI_MY_TAG, MPI_COMM_WORLD,
              &request[i]);
  }

  std::vector<int>& neighbors = A.neighbors;
  std::vector<int>& recv_length = A.recv_length;
  std::vector<int>& send_length = A.send_length;

  neighbors.resize(num_recv_neighbors, 0);
  A.request.resize(num_recv_neighbors);
  recv_length.resize(num_recv_neighbors, 0);
  send_length.resize(num_recv_neighbors, 0);

  LocalOrdinal j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    int start = j;
    int newlength = 0;

    //go through list of external elements until updating
    //processor changes

    while((j < num_external) &&
          (new_external_processor[j] == recv_list[i])) {
      ++newlength;
      ++j;
      if (j == num_external) break;
    }

    recv_length[i] = newlength;
    neighbors[i] = recv_list[i];

    length = j - start;
    MPI_Send(&length, 1, MPI_INT, recv_list[i], MPI_MY_TAG, MPI_COMM_WORLD);
  }

  // Complete the receives of the number of externals

  for(int i=0; i<num_recv_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
    send_length[i] = lengths[i];
  }

  ////////////////////////////////////////////////////////////////////////
  // Build "elements_to_send" list. These are the x elements I own
  // that need to be sent to other processors.
  ////////////////////////////////////////////////////////////////////////

  ++MPI_MY_TAG;

  j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    MPI_Irecv(&A.elements_to_send[j], send_length[i], mpi_dtype, neighbors[i],
              MPI_MY_TAG, MPI_COMM_WORLD, &request[i]);
    j += send_length[i];
  }

  j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    LocalOrdinal start = j;
    LocalOrdinal newlength = 0;

    // Go through list of external elements
    // until updating processor changes. This is redundant, but
    // saves us from recording this information.

    while((j < num_external) &&
          (new_external_processor[j] == recv_list[i])) {
      ++newlength;
      ++j;
      if (j == num_external) break;
    }
    MPI_Send(&new_external[start], j-start, mpi_dtype, recv_list[i],
             MPI_MY_TAG, MPI_COMM_WORLD);
  }

  // receive from each neighbor the global index list of external elements

  for(int i=0; i<num_recv_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

  /// replace global indices by local indices ///

  for(GlobalOrdinal i=0; i<total_to_be_sent; ++i) {
    A.elements_to_send[i] -= start_row;
  }

  //////////////////
  // Finish up !!
  //////////////////

  A.num_cols = local_nrow + num_external;

#else
  A.num_cols = A.rows.size();
#endif

  A.has_local_indices = true;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 42/138: ThreadPool_config.h
// RELATIVE PATH: ThreadPool/ThreadPool_config.h
////////////////////////////////////////////////////////////////////////////////

#ifndef HAVE_PTHREAD
#define HAVE_PTHREAD
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 43/138: TPI.c
// RELATIVE PATH: src/TPI.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

/*--------------------------------------------------------------------*/

#include <TPI.h>
#include <stdlib.h>
#include <stdio.h>
#include <ThreadPool_config.h>

/*--------------------------------------------------------------------*/
/*----------- PTHREAD CONFIGURATION (BEGIN) --------------------------*/
/*--------------------------------------------------------------------*/

#if	defined( HAVE_PTHREAD )

#include <errno.h>
#include <pthread.h>
#include <sched.h>

/*--------------------------------------------------------------------*/
/*---------------- COMPILER SPECIFICS (BEGIN) ------------------------*/
/*--------------------------------------------------------------------*/

/*  Performance is heavily impacted by an
 *  atomic decrement of the work counter.
 *  Optimize this if at all possible.
 */

#if	defined( __INTEL_COMPILER )

#define THREADPOOL_CONFIG "PTHREAD SCHED_YIELD"

#elif	defined( __linux__ ) && \
	defined( __GNUC__ ) && ( 4 <= __GNUC__ )

#define THREADPOOL_CONFIG "PTHREAD SCHED_YIELD ATOMIC_SYNC"

#define atomic_fetch_and_decrement( VALUE_PTR )	\
	__sync_fetch_and_sub( VALUE_PTR , 1 )

#else

#define THREADPOOL_CONFIG "PTHREAD SCHED_YIELD"

#endif

#if ! defined( atomic_fetch_and_decrement )

static int atomic_fetch_and_decrement( volatile int * value )
{
  static pthread_mutex_t atomic_lock = PTHREAD_MUTEX_INITIALIZER ;
  int result ;
  while ( EBUSY == pthread_mutex_trylock( & atomic_lock ) );
  result = ( *value )-- ;
  pthread_mutex_unlock( & atomic_lock );
  return result ;
}

#endif

/*--------------------------------------------------------------------*/
/*---------------- COMPILER SPECIFICS (END) --------------------------*/
/*--------------------------------------------------------------------*/

typedef pthread_mutex_t  local_lock_type ;

#else /* ! defined( HAVE_PTHREAD ) */

#define THREADPOOL_CONFIG "NO THREADING"

typedef int  local_lock_type ;

#endif

/*--------------------------------------------------------------------*/
/*----------- PTHREAD CONFIGURATION (END) ----------------------------*/
/*--------------------------------------------------------------------*/

const char * TPI_Version()
{
  static const char version_string[] =
    "TPI Version 1.1 , November 2009 , Configuration = " THREADPOOL_CONFIG ;

  return version_string ;
}

/*--------------------------------------------------------------------*/

enum { THREAD_COUNT_MAX = 256 };
enum { LOCK_COUNT_MAX   = 32 };

struct ThreadPool_Data ;

typedef struct Thread_Data {
  struct Thread_Data * m_thread_fan ; /* Fan-in / fan-out begin */
  void               * m_reduce ;     /* Reduction memory */
  long                 m_rank ;
  long                 m_barrier_wait_max ;
  long                 m_barrier_wait_total ;
  long                 m_barrier_wait_count ;
  volatile long        m_control ;
} Thread ;

typedef struct ThreadPool_Data {
  TPI_work_subprogram   m_work_routine ;
  const void *          m_work_info ;
  TPI_reduce_join       m_reduce_join ;
  TPI_reduce_init       m_reduce_init ;
  unsigned char       * m_reduce_alloc ;
  int                   m_reduce_alloc_size ;
  int                   m_thread_count ;
  int                   m_lock_init ;
  int                   m_lock_count ;
  int                   m_work_thread_count ;
  int                   m_work_count ;
  int                   m_work_count_claim ;

  Thread                m_thread[ THREAD_COUNT_MAX ];
  local_lock_type       m_lock[ LOCK_COUNT_MAX ];
} ThreadPool ;


static ThreadPool thread_pool =
{
  /* m_work_routine        */  NULL ,
  /* m_work_info           */  NULL ,
  /* m_reduce_join         */  NULL ,
  /* m_reduce_init         */  NULL ,
  /* m_reduce_alloc        */  NULL ,
  /* m_reduce_alloc_size   */  0 ,
  /* m_thread_count        */  0 ,
  /* m_lock_init           */  0 ,
  /* m_lock_count          */  0 ,
  /* m_work_thread_count   */  0 ,
  /* m_work_count          */  0 ,
  /* m_work_count_claim    */  0
};

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

#if defined( HAVE_PTHREAD )

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

int TPI_Lock( int i )
{
  int result = i < 0 || thread_pool.m_lock_count <= i ? TPI_ERROR_SIZE : 0 ;

  if ( ! result ) {
    pthread_mutex_t * const lock = thread_pool.m_lock + i ;

    while ( EBUSY == ( result = pthread_mutex_trylock( lock ) ) );

    if ( result ) { result = TPI_ERROR_LOCK ; }
  }
  return result ;
}

int TPI_Unlock( int i )
{
  int result = i < 0 || thread_pool.m_lock_count <= i ? TPI_ERROR_SIZE : 0 ;

  if ( ! result && pthread_mutex_unlock( thread_pool.m_lock + i ) ) {
    result = TPI_ERROR_LOCK ;
  }

  return result ;
}

static int local_set_lock_count( const int lock_count )
{
  int result = lock_count < 0 || LOCK_COUNT_MAX < lock_count
             ? TPI_ERROR_SIZE : 0 ;

  while ( ! result && thread_pool.m_lock_init < lock_count ) {

    pthread_mutex_t * const lock = thread_pool.m_lock +
                                   thread_pool.m_lock_init ;

    if ( pthread_mutex_init( lock , NULL ) ) {
      result = TPI_ERROR_INTERNAL ;
    }
    else {
      ++( thread_pool.m_lock_init );
    }
  }

  return result ;
}

static void local_destroy_locks()
{
  while ( thread_pool.m_lock_init ) {
    --( thread_pool.m_lock_init );
    pthread_mutex_destroy( thread_pool.m_lock + thread_pool.m_lock_init );
  }
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/
/* Run work if any, then wait for child threads to block. */

static void local_run( Thread * const this_thread , void * reduce )
{
  struct TPI_Work_Struct work ;

  work.info       = thread_pool.m_work_info ;
  work.reduce     = reduce ;
  work.count      = thread_pool.m_work_count ;
  work.lock_count = thread_pool.m_lock_count ;

  if ( work.count <= thread_pool.m_work_thread_count ) {

    work.rank = ( thread_pool.m_thread_count - 1 ) - this_thread->m_rank ;

    if ( work.rank < work.count ) {
      (*thread_pool.m_work_routine)( & work );
    }
  }
  else {

    int * const claim = & thread_pool.m_work_count_claim ;

    while ( 0 < ( work.rank = atomic_fetch_and_decrement( claim ))) {

      work.rank = work.count - work.rank ;

      (*thread_pool.m_work_routine)( & work );
    }
  }
}

static int wait_thread( volatile long * const control , const int val )
{
  int count = 0 ;
  while ( val == *control ) {
    sched_yield();
    ++count ;
  }
  return count ;
}

static void local_barrier_wait( Thread * const this_thread ,
                                Thread * const thread )
{
  const long count = wait_thread( & thread->m_control , 1 );

  ++( this_thread->m_barrier_wait_count );

  this_thread->m_barrier_wait_total += count ;

  if ( this_thread->m_barrier_wait_max < count ) {
    this_thread->m_barrier_wait_max = count ;
  }
}

static void local_barrier( Thread * const this_thread )
{
  Thread * const thread_beg = this_thread[0].m_thread_fan ;
  Thread *       thread     = this_thread[1].m_thread_fan ;

  if ( ! thread_pool.m_work_routine ) {
    while ( thread_beg < thread ) {
      --thread ; local_barrier_wait( this_thread , thread );
    }
  }
  else if ( ! thread_pool.m_reduce_join ) {

    local_run( this_thread , NULL );

    while ( thread_beg < thread ) {
      --thread ; local_barrier_wait( this_thread , thread );
    }
  }
  else {

    /* Work data for the reduction initialization and join */

    struct TPI_Work_Struct work ;

    work.info       = thread_pool.m_work_info ;
    work.reduce     = this_thread->m_reduce ;
    work.count      = -1 ;
    work.rank       = -1 ;
    work.lock_count = -1 ;

    /* Initialize reduction value for non-root thread */

    if ( this_thread->m_rank ) { (*thread_pool.m_reduce_init)( & work ); }

    /* Run the work routine with barrier blocking */

    local_run( this_thread , work.reduce );

    /* Reduction of thread's contributions */

    while ( thread_beg < thread ) {
      --thread ; local_barrier_wait( this_thread , thread );
      (*thread_pool.m_reduce_join)( & work , thread->m_reduce );
    }
  }
}
 
/*--------------------------------------------------------------------*/
/*  The driver given to 'pthread_create'.
 *  Run work until told to terminate.
 */
static void * local_driver( void * arg )
{
  Thread * const this_thread = (Thread *) arg ;

  do {
    /* Wait for my subtree of threads to complete */
    local_barrier( this_thread );

    this_thread->m_control = 0 ;

    /*  Spin until I am activated. */
    wait_thread( & this_thread->m_control , 0 );

  } while ( thread_pool.m_work_routine );

  local_barrier( this_thread ); /* Termination barrier */

  this_thread->m_control = 0 ;

  return NULL ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/
 
static void alloc_reduce( int reduce_size )
{
  const int alloc_count = thread_pool.m_thread_count - 1 ;

  if ( thread_pool.m_reduce_alloc_size < alloc_count * reduce_size ) {

    const int grain_shift  = 8 ; /* grain_size = 0x80 */
    const int grain_size   = 1 << grain_shift ; /* Byte grain size */
    const int grain_count  = ( reduce_size + grain_size - 1 ) >> grain_shift ;
    const int reduce_grain = grain_size * grain_count ; 
    const int alloc_size   = alloc_count * reduce_grain ;

    int i ;

    if ( thread_pool.m_reduce_alloc ) {
      thread_pool.m_reduce_alloc =
        (unsigned char *) realloc( thread_pool.m_reduce_alloc , alloc_size );
    }
    else {
      thread_pool.m_reduce_alloc = (unsigned char *) malloc( alloc_size );
    }

    thread_pool.m_reduce_alloc_size = alloc_size ;

    for ( i = 0 ; i < alloc_count ; ++i ) {
      thread_pool.m_thread[i+1].m_reduce =
        thread_pool.m_reduce_alloc + reduce_grain * i ;
    }
  }
}

static int local_start(
  int                   work_thread_count ,
  TPI_work_subprogram   work_subprogram  ,
  const void *          work_info ,
  int                   work_count  ,
  int                   lock_count ,
  TPI_reduce_join       reduce_join ,
  TPI_reduce_init       reduce_init ,
  int                   reduce_size ,
  void *                reduce_data )
{
  const int result = lock_count ? local_set_lock_count( lock_count ) : 0 ;

  if ( ! result ) {

    thread_pool.m_work_routine     = work_subprogram ;
    thread_pool.m_work_info        = work_info ;
    thread_pool.m_work_count       = work_count ;
    thread_pool.m_lock_count       = lock_count ;
    thread_pool.m_thread->m_reduce = reduce_data ;

    if ( 1 < thread_pool.m_thread_count ) {

      if ( reduce_size ) { alloc_reduce( reduce_size ); }

      thread_pool.m_reduce_join       = reduce_join ;
      thread_pool.m_reduce_init       = reduce_init ;
      thread_pool.m_work_thread_count = work_thread_count ;
      thread_pool.m_work_count_claim  = work_count ;

      /* Activate the spinning worker threads */
      {
        Thread * const thread_beg = thread_pool.m_thread + 1 ;
        Thread *       thread     = thread_pool.m_thread +
                                    thread_pool.m_thread_count ;

        while ( thread_beg < thread ) { (--thread)->m_control = 1 ; }
      }
    }
  }

  return result ;
}

static void local_wait()
{
  if ( 1 < thread_pool.m_thread_count ) {

    local_barrier( thread_pool.m_thread );

    thread_pool.m_reduce_join       = NULL ;
    thread_pool.m_reduce_init       = NULL ;
    thread_pool.m_work_thread_count = 0 ;
    thread_pool.m_work_count_claim  = 0 ;
  }
  else {
    struct TPI_Work_Struct w = { NULL , NULL , 0 , 0 , 0 };

    w.info       = thread_pool.m_work_info ;
    w.count      = thread_pool.m_work_count ;
    w.lock_count = thread_pool.m_lock_count ;
    w.reduce     = thread_pool.m_thread->m_reduce ;

    for ( w.rank = 0 ; w.rank < w.count ; ++( w.rank ) ) {
      (* thread_pool.m_work_routine )( & w );
    }
  }

  thread_pool.m_work_routine     = NULL ;
  thread_pool.m_work_info        = NULL ;
  thread_pool.m_work_count       = 0 ;
  thread_pool.m_lock_count       = 0 ;
  thread_pool.m_thread->m_reduce = NULL ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

int TPI_Init( int n )
{
  int result = thread_pool.m_thread_count ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result && ( n < 1 || THREAD_COUNT_MAX + 1 <= n ) ) {
    result = TPI_ERROR_SIZE ;
  }

  if ( ! result ) {
    pthread_attr_t attr ;

    if ( pthread_attr_init( & attr )
         || pthread_attr_setscope(       & attr, PTHREAD_SCOPE_SYSTEM )
         || pthread_attr_setdetachstate( & attr, PTHREAD_CREATE_DETACHED ) ) {
      result = TPI_ERROR_INTERNAL ;
    }

    if ( ! result ) {
      int thread_rank = 0 ;
      int count = 1 ;

      /* Initialize one lock for blocking and unblocking */

      local_set_lock_count( 1 );

      /* Initialize threads with fan-in / fan-out span of threads */

      for ( thread_rank = 0 ; thread_rank <= n ; ++thread_rank ) {
        Thread * const thread = thread_pool.m_thread + thread_rank ;

        thread->m_thread_fan         = thread_pool.m_thread + count ;
        thread->m_reduce             = NULL ;
        thread->m_rank               = thread_rank ;
        thread->m_barrier_wait_max   = 0 ;
        thread->m_barrier_wait_total = 0 ;
        thread->m_barrier_wait_count = 0 ;
        thread->m_control            = 1 ;

        {
          int up = 1 ;
          while ( up <= thread_rank )    { up <<= 1 ; }
          while ( thread_rank + up < n ) { up <<= 1 ; ++count ; }
        }
      }

      thread_pool.m_thread_count = n ;

      /* Create threads last-to-first for start up fan-in barrier */

      for ( thread_rank = n ; ! result && 1 < thread_rank ; ) {
        Thread * const thread = thread_pool.m_thread + --thread_rank ;

        pthread_t pt ;

        if ( pthread_create( & pt, & attr, & local_driver, thread ) ) {
          thread->m_control = 0 ;
          result = TPI_ERROR_INTERNAL ;
        }
      }

      /* If a thread-spawn failed, terminate the created threads */

      if ( result ) {
        while ( thread_rank < --( thread_pool.m_thread_count ) ) {
          Thread * thread = thread_pool.m_thread + thread_pool.m_thread_count ;
          wait_thread( & thread->m_control , 1 ); /* Wait for blocking */
          thread->m_control = 1 ; /* Reactivate thread */
          wait_thread( & thread->m_control , 1 ); /* Wait for termination */
        }
        thread_pool.m_thread_count = 0 ;
      }

      pthread_attr_destroy( & attr );
    }
  }

  if ( ! result ) {
    local_barrier( thread_pool.m_thread );
    result = n ;
  }

  return result ;
}

/*--------------------------------------------------------------------*/

int TPI_Finalize()
{
  static int print_statistics = 0 ;

  int result ;

  result = NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result ) {

    /* Wake up threads then wait for them to terminate */
    local_start( 0 , NULL , NULL , 0 ,
                 0 , NULL , NULL , 0 , NULL );

    local_wait();

    if ( print_statistics ) {
      int i = 0 ;
      for ( ; i < thread_pool.m_thread_count ; ++i ) {
        if ( thread_pool.m_thread[i].m_barrier_wait_count ) {
          long mean = ( thread_pool.m_thread[i].m_barrier_wait_total + 0.5 ) /
                        thread_pool.m_thread[i].m_barrier_wait_count ;
          fprintf(stdout,"Thread[%d] barrier_wait( max %ld , mean %ld )\n", i ,
                   thread_pool.m_thread[i].m_barrier_wait_max , mean );
        }
      }
    }

    thread_pool.m_thread_count = 0 ;

    local_destroy_locks();

    if ( thread_pool.m_reduce_alloc ) {
      free( thread_pool.m_reduce_alloc );
      thread_pool.m_reduce_alloc = NULL ;
      thread_pool.m_reduce_alloc_size = 0 ;
    }
  }

  return result ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

static void local_block( TPI_Work * work )
{
  if ( work->rank ) {
    pthread_mutex_lock(   thread_pool.m_lock );
    pthread_mutex_unlock( thread_pool.m_lock );
  }
}

int TPI_Block()
{
  const int result =
    NULL != thread_pool.m_work_routine       ? TPI_ERROR_ACTIVE : (
    pthread_mutex_lock( thread_pool.m_lock ) ? TPI_ERROR_INTERNAL :

    local_start( thread_pool.m_thread_count ,
                 local_block , NULL ,
                 thread_pool.m_thread_count ,
                 0 /* lock_count */ ,
                 NULL , NULL , 0 , NULL ) );

  return result ;
}

int TPI_Unblock()
{
  const int result =
    local_block != thread_pool.m_work_routine  ? TPI_ERROR_ACTIVE : (
    pthread_mutex_unlock( thread_pool.m_lock ) ? TPI_ERROR_INTERNAL : 0 );

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Isblocked()
{
  return local_block == thread_pool.m_work_routine ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

#else /* ! defined( HAVE_PTHREAD ) */

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

int TPI_Lock( int i )
{
  int result = i < 0 || thread_pool.m_lock_count <= i ? TPI_ERROR_SIZE : 0 ;

  if ( ! result ) {
    if ( 0 != thread_pool.m_lock[i] ) {
      result = TPI_ERROR_LOCK ;
    }
    else {
      thread_pool.m_lock[i] = 1 ;
    }
  }
  return result ;
}

int TPI_Unlock( int i )
{
  int result = i < 0 || thread_pool.m_lock_count <= i ? TPI_ERROR_SIZE : 0 ;

  if ( ! result ) {
    if ( 0 == thread_pool.m_lock[i] ) {
      result = TPI_ERROR_LOCK ;
    }
    else {
      thread_pool.m_lock[i] = 0 ;
    }
  }
  return result ;
}

static int local_set_lock_count( const int lock_count )
{
  int result = lock_count < 0 || LOCK_COUNT_MAX < lock_count
             ? TPI_ERROR_SIZE : 0 ;

  while ( thread_pool.m_lock_init < lock_count ) {

    thread_pool.m_lock[ thread_pool.m_lock_init ] = 0 ;

    ++( thread_pool.m_lock_init );
  }

  return result ;
}

/*--------------------------------------------------------------------*/

static int local_start(
  int                   work_thread_count ,
  TPI_work_subprogram   work_subprogram  ,
  const void *          work_info ,
  int                   work_count  ,
  int                   lock_count ,
  TPI_reduce_join       reduce_join ,
  TPI_reduce_init       reduce_init ,
  int                   reduce_size ,
  void *                reduce_data )
{
  const int result = lock_count ? local_set_lock_count( lock_count ) : 0 ;

  if ( ! result ) {
    thread_pool.m_work_routine     = work_subprogram ;
    thread_pool.m_work_info        = work_info ;
    thread_pool.m_work_count       = work_count ;
    thread_pool.m_lock_count       = lock_count ;
    thread_pool.m_thread->m_reduce = reduce_data ;
  }

  return result ;
}

static void local_wait()
{
  struct TPI_Work_Struct w = { NULL , NULL , 0 , 0 , 0 };

  w.info       = thread_pool.m_work_info ;
  w.count      = thread_pool.m_work_count ;
  w.lock_count = thread_pool.m_lock_count ;
  w.reduce     = thread_pool.m_thread->m_reduce ;

  for ( w.rank = 0 ; w.rank < w.count ; ++( w.rank ) ) {
    (* thread_pool.m_work_routine )( & w );
  }

  thread_pool.m_work_routine     = NULL ;
  thread_pool.m_work_info        = NULL ;
  thread_pool.m_work_count       = 0 ;
  thread_pool.m_lock_count       = 0 ;
  thread_pool.m_thread->m_reduce = NULL ;
}

/*--------------------------------------------------------------------*/

static void local_block( TPI_Work * work ) {}

int TPI_Block()
{
  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE :

    local_start( thread_pool.m_thread_count ,
                 local_block , NULL ,
                 thread_pool.m_thread_count ,
                 0 /* lock_count */ ,
                 NULL , NULL , 0 , NULL ) ;

  return result ;
}

int TPI_Unblock()
{
  const int result =
    local_block != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Isblocked()
{
  return local_block == thread_pool.m_work_routine ;
}

/*--------------------------------------------------------------------*/

int TPI_Init( int n )
{
  int result = thread_pool.m_thread_count ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result && ( n < 1 || THREAD_COUNT_MAX + 1 <= n ) ) {
    result = TPI_ERROR_SIZE ;
  }
  else {
    Thread * const thread = thread_pool.m_thread ;

    thread->m_thread_fan         = NULL ;
    thread->m_reduce             = NULL ;
    thread->m_rank               = 0 ;
    thread->m_barrier_wait_max   = 0 ;
    thread->m_barrier_wait_total = 0 ;
    thread->m_barrier_wait_count = 0 ;
    thread->m_control            = 1 ;

    thread_pool.m_thread_count = result = n ;

    /* Initialize one lock for blocking and unblocking */

    local_set_lock_count( 1 );
  }

  return result ;
}

/*--------------------------------------------------------------------*/

int TPI_Finalize()
{
  int result =  NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result ) {
    thread_pool.m_thread_count = 0 ;
    thread_pool.m_lock_init = 0 ;
  }

  return result ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

#endif

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

int TPI_Wait()
{
  const int result =
    ( NULL        == thread_pool.m_work_routine ||
      local_block == thread_pool.m_work_routine ) ? TPI_ERROR_ACTIVE : 0 ;

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Start( TPI_work_subprogram work_subprogram  ,
               const void *        work_info ,
               int                 work_count ,
               int                 lock_count )
{
  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    work_count  < 0                    ? TPI_ERROR_SIZE :
    local_start( thread_pool.m_thread_count - 1 ,
                 work_subprogram , work_info , work_count , lock_count ,
                 NULL , NULL , 0 , NULL ) ) );

  return result ;
}

int TPI_Run( TPI_work_subprogram work_subprogram  ,
             const void *        work_info ,
             int                 work_count ,
             int                 lock_count )
{
  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    work_count  < 0                    ? TPI_ERROR_SIZE :
    local_start( thread_pool.m_thread_count ,
                 work_subprogram , work_info , work_count , lock_count ,
                 NULL , NULL , 0 , NULL ) ) );

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Run_threads( TPI_work_subprogram work_subprogram  ,
                     const void *        work_info ,
                     int                 lock_count  )
{
  const int work_count = 0 < thread_pool.m_thread_count ?
                             thread_pool.m_thread_count : 1 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    local_start( thread_pool.m_thread_count ,
                 work_subprogram , work_info , work_count , lock_count ,
                 NULL , NULL , 0 , NULL ) ) );

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Start_threads( TPI_work_subprogram work_subprogram  ,
                       const void *        work_info ,
                       int                 lock_count  )
{
  const int work_count = 1 < thread_pool.m_thread_count ?
                             thread_pool.m_thread_count - 1 : 1 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    local_start( thread_pool.m_thread_count - 1 ,
                 work_subprogram , work_info , work_count , lock_count ,
                 NULL , NULL , 0 , NULL ) ) );

  if ( ! result ) { local_wait(); }

  return result ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

int TPI_Run_reduce( TPI_work_subprogram   work_subprogram  ,
                    const void *          work_info ,
                    int                   work_count  ,
                    TPI_reduce_join       reduce_join ,
                    TPI_reduce_init       reduce_init ,
                    int                   reduce_size ,
                    void *                reduce_data )
{
  const int lock_count = 0 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    NULL == reduce_join                ? TPI_ERROR_NULL : (
    NULL == reduce_init                ? TPI_ERROR_NULL : (
    NULL == reduce_data                ? TPI_ERROR_NULL : (
    work_count  <= 0                   ? TPI_ERROR_SIZE : (
    reduce_size <= 0                   ? TPI_ERROR_SIZE : 

    local_start( thread_pool.m_thread_count ,
                 work_subprogram, work_info, work_count, lock_count,
                 reduce_join, reduce_init, reduce_size, reduce_data )))))));

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Run_threads_reduce( TPI_work_subprogram   work_subprogram  ,
                            const void *          work_info ,
                            TPI_reduce_join       reduce_join ,
                            TPI_reduce_init       reduce_init ,
                            int                   reduce_size ,
                            void *                reduce_data )
{
  const int lock_count = 0 ;
  const int work_count = 0 < thread_pool.m_thread_count ?
                             thread_pool.m_thread_count : 1 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    NULL == reduce_join                ? TPI_ERROR_NULL : (
    NULL == reduce_init                ? TPI_ERROR_NULL : (
    NULL == reduce_data                ? TPI_ERROR_NULL : (
    reduce_size <= 0                   ? TPI_ERROR_SIZE : 

    local_start( thread_pool.m_thread_count ,
                 work_subprogram , work_info , work_count , lock_count ,
                 reduce_join, reduce_init, reduce_size, reduce_data ))))));

  if ( ! result ) { local_wait(); }

  return result ;
}

int TPI_Start_reduce( TPI_work_subprogram   work_subprogram  ,
                      const void *          work_info ,
                      int                   work_count  ,
                      TPI_reduce_join       reduce_join ,
                      TPI_reduce_init       reduce_init ,
                      int                   reduce_size ,
                      void *                reduce_data )
{
  const int lock_count = 0 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    NULL == reduce_join                ? TPI_ERROR_NULL : (
    NULL == reduce_init                ? TPI_ERROR_NULL : (
    NULL == reduce_data                ? TPI_ERROR_NULL : (
    work_count  <= 0                   ? TPI_ERROR_SIZE : (
    reduce_size <= 0                   ? TPI_ERROR_SIZE : 

    local_start( thread_pool.m_thread_count - 1 ,
                 work_subprogram , work_info , work_count , lock_count ,
                 reduce_join, reduce_init, reduce_size, reduce_data )))))));

  return result ;
}

int TPI_Start_threads_reduce( TPI_work_subprogram   work_subprogram  ,
                              const void *          work_info ,
                              TPI_reduce_join       reduce_join ,
                              TPI_reduce_init       reduce_init ,
                              int                   reduce_size ,
                              void *                reduce_data )
{
  const int lock_count = 0 ;
  const int work_count = 1 < thread_pool.m_thread_count ?
                             thread_pool.m_thread_count - 1 : 1 ;

  const int result =
    NULL != thread_pool.m_work_routine ? TPI_ERROR_ACTIVE : (
    NULL == work_subprogram            ? TPI_ERROR_NULL : (
    NULL == reduce_join                ? TPI_ERROR_NULL : (
    NULL == reduce_init                ? TPI_ERROR_NULL : (
    NULL == reduce_data                ? TPI_ERROR_NULL : (
    reduce_size <= 0                   ? TPI_ERROR_SIZE : 

    local_start( thread_pool.m_thread_count - 1 ,
                 work_subprogram , work_info , work_count , lock_count ,
                 reduce_join, reduce_init, reduce_size, reduce_data ))))));

  return result ;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 44/138: TPI.h
// RELATIVE PATH: src/TPI.h
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards  <hcedwar@sandia.gov>
 *
 *  Thread Pool Interface (TPI).
 *
 *  A simple and miminalistic interface for executing subprograms
 *  in a thread parallel, shared memory mode.
 *
 *  States: the underlying thread pool has four states.
 *    1) Uninitialized: no extra threads exist, this is the initial state.
 *    2) Ready:  extra threads exist and are ready to run a subprogram.
 *    3) Active: extra threads are calling the subprogram.
 *    4) Blocked: extra threads blocked.
 *
 *  Threads are created on initialization and placed in the 'Ready' state.
 *  While in the 'Ready' state the threads are spin-waiting to minimize
 *  the cost of activating blocked threads.
 *  Threads can be blocked so that they do not compete for computatational
 *  resources with other threads created external to the TPI interface.
 *  For example, threads created by OpenMP or TBB.
 */

#ifndef ThreadPoolInterface_h
#define ThreadPoolInterface_h

#if defined( __cplusplus )
extern "C" {
#endif

/*--------------------------------------------------------------------*/
/** \brief  Version string. */
const char * TPI_Version();

/** Start up the requested number of threads, less the calling thread.
 *  Return the actual number of threads, including the calling thread,
 *  otherwise return an error.
 */
int TPI_Init( int thread_count );

/** Shut down all started threads. */
int TPI_Finalize();

/*--------------------------------------------------------------------*/
/** \brief  A utility to measure wall-clock time, which is frequently
 *          needed when performance testing HPC algorithms.
 */
double TPI_Walltime();

/*--------------------------------------------------------------------*/
/* All functions return zero for success. */

#define TPI_ERROR_NULL     ((int) -1)  /**<  NULL input */
#define TPI_ERROR_SIZE     ((int) -2)  /**<  BAD input: size or index */
#define TPI_ERROR_LOCK     ((int) -3)  /**<  BAD lock or unlock */
#define TPI_ERROR_ACTIVE   ((int) -4)  /**<  BAD input: the pool is active  */
#define TPI_ERROR_INTERNAL ((int) -5)  /**< internal resource error */

/*--------------------------------------------------------------------*/
/** \brief  Work information passed to a work subprogram. */
struct TPI_Work_Struct {
  const void * info ;       /**<  Shared info input to TPI_Run */
  void       * reduce ;     /**<  Data for reduce operation, if any */
  int          count ;      /**<  Count of work requested via TPI_Run */
  int          rank ;       /**<  Rank  of work for the current call */
  int          lock_count ; /**<  Count of locks requested via TPI_Run */
};

/** \brief  Typedef for work subprogram argument */
typedef const struct TPI_Work_Struct TPI_Work ;

/**  The interface for a parallel task */
typedef void (*TPI_work_subprogram)( TPI_Work * );

/**  The interface for a parallel reduction operation.
 *   Initialize  work->reduce value.
 */
typedef
void (*TPI_reduce_init)( TPI_Work * work );

/**  The interface for a parallel reduction operation.
 *   Perform reduction operation  work->reduce OP= reduce.
 *   Every initialized reduce value will appear exactly
 *   once as the 'reduce' argument of a call to the join function.
 */
typedef
void (*TPI_reduce_join)( TPI_Work * work , const void * reduce );

/*--------------------------------------------------------------------*/
/** \brief Run a work subprogram in thread parallel.
 *
 *  The thread pool must be in the 'paused' state when this
 *  function is called.  Thus a recursive call to TPI_Run is illegal.
 */
int TPI_Run( TPI_work_subprogram work_subprogram  ,
             const void *        work_info ,
             int                 work_count  ,
             int                 lock_count );

/** \brief Run a work and reduction subprograms in thread parallel.
 *
 *  Each call to the work_subprogram has exclusive (thread safe)
 *  access to its work->reduce data.
 *  The reduce_init and reduce_join subprograms have
 *  exclusive access to their arguments.
 */
int TPI_Run_reduce( TPI_work_subprogram   work_subprogram  ,
                    const void *          work_info ,
                    int                   work_count  ,
                    TPI_reduce_join       reduce_join ,
                    TPI_reduce_init       reduce_init ,
                    int                   reduce_size ,
                    void *                reduce_data );

/** \brief  Run a work subprogram exactly once on each thread.
 *
 *  The thread pool must be in the 'paused' state when this
 *  function is called.  Thus a recursive call to TPI_Run is illegal.
 */
int TPI_Run_threads( TPI_work_subprogram work_subprogram ,
                     const void *        work_info ,
                     int                 lock_count );

/** \brief Run a work and reduction subprograms in thread parallel.
 *
 *  Each call to the work_subprogram has exclusive (thread safe)
 *  access to its work->reduce data.
 *  The reduce_init and reduce_join subprograms have
 *  exclusive access to their arguments.
 */
int TPI_Run_threads_reduce( TPI_work_subprogram   work_subprogram ,
                            const void *          work_info ,
                            TPI_reduce_join       reduce_join ,
                            TPI_reduce_init       reduce_init ,
                            int                   reduce_size ,
                            void *                reduce_data );

/*--------------------------------------------------------------------*/
/** \brief  Start a work subprogram in thread parallel
 *          running on all but the 'main' calling thread;
 *          the 'main' calling thread returns immediately.
 *
 *  The thread pool must be in the 'paused' state when this
 *  function is called.  Thus a recursive call to TPI_Start is illegal.
 */
int TPI_Start( TPI_work_subprogram work_subprogram  ,
               const void *        work_info ,
               int                 work_count  ,
               int                 lock_count );

/** \brief  Start a work and reduction subprograms in thread parallel
 *          running on all but the 'main' calling thread;
 *          the 'main' calling thread returns immediately.
 *
 *  Each call to the work_subprogram has exclusive (thread safe)
 *  access to its work->reduce data.
 *  The reduce_init and reduce_join subprograms have
 *  exclusive access to their arguments.
 */
int TPI_Start_reduce( TPI_work_subprogram   work_subprogram  ,
                      const void *          work_info ,
                      int                   work_count  ,
                      TPI_reduce_join       reduce_join ,
                      TPI_reduce_init       reduce_init ,
                      int                   reduce_size ,
                      void *                reduce_data );

/** \brief  Run a work subprogram on each thread
 *          that is not the 'main' calling thread.
 *          The 'main' calling thread returns immediately.
 *
 *  The thread pool must be in the 'paused' state when this
 *  function is called.  Thus a recursive call to TPI_Start_threads is illegal.
 */
int TPI_Start_threads( TPI_work_subprogram work_subprogram ,
                       const void *        work_info ,
                       int                 lock_count );

/** \brief  Start a work / reduction subprogram 
 *          on each thread that is not the 'main' calling thread.
 *          The 'main' calling thread returns immediately.
 *
 *  Each call to the work_subprogram has exclusive (thread safe)
 *  access to its work->reduce data.
 *  The reduce_init and reduce_join subprograms have
 *  exclusive access to their arguments.
 */
int TPI_Start_threads_reduce( TPI_work_subprogram   work_subprogram ,
                              const void *          work_info ,
                              TPI_reduce_join       reduce_join ,
                              TPI_reduce_init       reduce_init ,
                              int                   reduce_size ,
                              void *                reduce_data );

/** \brief  Wait for a started work subprogram to complete. */
int TPI_Wait();

/*--------------------------------------------------------------------*/
/** \brief  Block threads within the operating system.
 *
 *  Normally the worker threads are unblocked and spinning for
 *  minimal start up overhead when running work subprograms.
 *  If no TPI work is to be performed for a long period of time
 *  then an application can block the worker threads.
 */
int TPI_Block();

/** \brief  Unblock blocked threads within the operating system */
int TPI_Unblock();

/** \brief  Query if threads are blocked */
int TPI_Isblocked();

/*--------------------------------------------------------------------*/
/** \brief  Blocks until lock lock_rank is obtained.
 *          The thread pool must be in the 'active' state.
 */
int TPI_Lock( int lock_rank );

/** \brief  Unlocks lock lock_rank.
 *          The thread pool must be in the 'active' state.
 */
int TPI_Unlock( int lock_rank );

/*--------------------------------------------------------------------*/

#if defined( __cplusplus )
}
#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 45/138: TPI.hpp
// RELATIVE PATH: src/TPI.hpp
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards  <hcedwar@sandia.gov>
 */

#ifndef util_ThreadPool_hpp
#define util_ThreadPool_hpp

#include <TPI.h>

namespace TPI {

typedef TPI_Work Work ;

//----------------------------------------------------------------------
/** Run  worker.*method(work)  on all threads.
 */
template<class Worker>
int Run( Worker & worker , void (Worker::*method)(Work &) ,
         int work_count , int lock_count = 0 );

//----------------------------------------------------------------------

inline int Lock( int n )    { return TPI_Lock( n ); }
inline int Unlock( int n )  { return TPI_Unlock( n ); }

/** Lock guard to insure that a lock is released
 *  when control exists a block.
 *    {
 *      TPI::LockGuard local_lock( i );
 *    }
 */
class LockGuard {
private:
  LockGuard();
  LockGuard( const LockGuard & );
  LockGuard & operator = ( const LockGuard & );
  const int m_value ;
  const int m_result ;
public:
  operator int() const { return m_result ; }

  explicit LockGuard( unsigned i_lock )
    : m_value( i_lock ), m_result( TPI_Lock(i_lock) ) {}

  ~LockGuard() { TPI_Unlock( m_value ); }
};

//----------------------------------------------------------------------

inline
int Init( int n ) { return TPI_Init( n ); }

inline
int Finalize() { return TPI_Finalize(); }

inline
double Walltime() { return TPI_Walltime(); }

//----------------------------------------------------------------------
//----------------------------------------------------------------------

namespace {

template<class Worker>
class WorkerMethodHelper {
private:
  WorkerMethodHelper();
  WorkerMethodHelper( const WorkerMethodHelper & );
  WorkerMethodHelper & operator = ( const WorkerMethodHelper & );

public:

  typedef void (Worker::*Method)( Work & );

  Worker & worker ;
  Method   method ;

  WorkerMethodHelper( Worker & w , Method m ) : worker(w), method(m) {}

  static void run( TPI_Work * work )
    {
      try {
        const WorkerMethodHelper & wm =
          * reinterpret_cast<const WorkerMethodHelper*>(work->info);
        (wm.worker.*wm.method)(*work);
      } catch(...){}
    }
};

}

//----------------------------------------------------------------------
//----------------------------------------------------------------------

template<class Worker>
inline
int Run( Worker & worker, void (Worker::*method)(Work &) ,
         int work_count , int lock_count )
{
  typedef WorkerMethodHelper<Worker> WM ;

  WM tmp( worker , method );

  return TPI_Run( reinterpret_cast<TPI_work_subprogram>(& WM::run),&tmp,work_count,lock_count);
}

//----------------------------------------------------------------------
//----------------------------------------------------------------------

}

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 46/138: TPI_Walltime.c
// RELATIVE PATH: src/TPI_Walltime.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

#include <TPI.h>

#include <stddef.h>
#ifdef _MSC_VER
#include <gettimeofday.c>
#else
#include <sys/time.h>
#endif

double TPI_Walltime()
{
  struct timeval tp ;

  gettimeofday( &tp , ((struct timezone *) NULL ) );

  return ( (double) tp.tv_sec ) + ( (double) tp.tv_usec ) / 1.0e6 ;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 47/138: BoxPartitionIB.c
// RELATIVE PATH: hhpccg/BoxPartitionIB.c
////////////////////////////////////////////////////////////////////////////////



#include <stdio.h>
#include <stdlib.h>

#include <BoxPartitionIB.h>

/*--------------------------------------------------------------------*/
/* Recursively split a box into into (up-ip) sub-boxes */

typedef const int RangeInput[2] ;
typedef       int RangeOutput[2] ;
typedef RangeInput  * const BoxInput ;
typedef RangeOutput * const BoxOutput ;

static 
void box_partition( int ip , int up , int axis ,
                    BoxInput box ,
                    int (* const p_box)[3][2] )
{
  const int np = up - ip ;
  if ( 1 == np ) {
    p_box[ip][0][0] = box[0][0] ; p_box[ip][0][1] = box[0][1] ;
    p_box[ip][1][0] = box[1][0] ; p_box[ip][1][1] = box[1][1] ;
    p_box[ip][2][0] = box[2][0] ; p_box[ip][2][1] = box[2][1] ;
  }
  else {
    const int n = box[ axis ][1] - box[ axis ][0] ;
    const int np_low = np / 2 ;  /* Rounded down */
    const int np_upp = np - np_low ;

    const int n_upp = (int) (((double) n) * ( ((double)np_upp) / ((double)np)));
    const int n_low = n - n_upp ;
    const int next_axis = ( axis + 2 ) % 3 ;

    if ( np_low ) { /* P = [ip,ip+np_low) */
      int dbox[3][2] ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      dbox[ axis ][1] = dbox[ axis ][0] + n_low ;

      box_partition( ip, ip + np_low, next_axis,
                     (const int (*)[2]) dbox, p_box );
    }

    if ( np_upp ) { /* P = [ip+np_low,ip+np_low+np_upp) */
      int dbox[3][2] ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      ip += np_low ;
      dbox[ axis ][0] += n_low ;
      dbox[ axis ][1]  = dbox[ axis ][0] + n_upp ;

      box_partition( ip, ip + np_upp, next_axis,
                     (const int (*)[2]) dbox, p_box );
    }
  }
}

void box_partition_rcb( const int np ,
                        const int root_box[3][2] ,
                        int    pbox[][3][2] )
{
  box_partition( 0 , np , 2 , root_box , pbox );
}

/*--------------------------------------------------------------------*/

static int box_intersect( BoxInput a , BoxInput b , BoxOutput c )
{
  int i ;
  for ( i = 0 ; i < 3 ; ++i ) {
    c[i][0] = a[i][0] < b[i][0] ? b[i][0] : a[i][0] ;
    c[i][1] = a[i][1] < b[i][1] ? a[i][1] : b[i][1] ;
  }

  return c[0][0] < c[0][1] && c[1][0] < c[1][1] && c[2][0] < c[2][1] ;
}
 

/*--------------------------------------------------------------------*/

static void global_to_use_box( BoxInput gbox ,
                               BoxInput pbox ,
                               const int ghost ,
                                     BoxOutput interiorBox ,
                                     BoxOutput useBox )
{
  int i = 0 ;

  for ( i = 0 ; i < 3 ; ++i ) {
    const int n = pbox[i][1] - pbox[i][0] ;

    if ( n < 0 ) {
      abort();
    }

    interiorBox[i][0] = gbox[i][0] == pbox[i][0]
                      ? gbox[i][0] :  pbox[i][0] + ghost ;

    interiorBox[i][1] = gbox[i][1] == pbox[i][1]
                      ? gbox[i][1] :  pbox[i][1] - ghost ;

    if ( interiorBox[i][1] < pbox[i][0] ) {
      interiorBox[i][1] = pbox[i][0] ;
    }

    if ( interiorBox[i][0] > pbox[i][1] ) {
      interiorBox[i][0] = pbox[i][1] ;
    }

    if ( interiorBox[i][1] < interiorBox[i][0] ) {
      interiorBox[i][1] = interiorBox[i][0] ;
    }

    useBox[i][0] = pbox[i][0] - ghost ;
    useBox[i][1] = pbox[i][1] + ghost ;

    if ( useBox[i][0] < gbox[i][0] ) { useBox[i][0] = gbox[i][0] ; }
    if ( useBox[i][1] > gbox[i][1] ) { useBox[i][1] = gbox[i][1] ; }
  }
}


/*  A use-box is the owned box plus the ghost layers.
 *  Map a global (x,y,z) to a local integer ordinate.
 */
static int map_global_to_use_box( BoxInput useBox ,
                                  const int global_x ,
                                  const int global_y ,
                                  const int global_z )
{
  const int nx = useBox[0][1] - useBox[0][0] ;
  const int ny = useBox[1][1] - useBox[1][0] ;
  const int nz = useBox[2][1] - useBox[2][0] ;
  const int ix = global_x     - useBox[0][0] ;
  const int iy = global_y     - useBox[1][0] ;
  const int iz = global_z     - useBox[2][0] ;

  const int good = 0 <= ix && ix < nx &&
                   0 <= iy && iy < ny &&
                   0 <= iz && iz < nz ;

  if ( nx < 0 || ny < 0 || nz < 0 ) {
    abort();
  }
  if ( ! good ) {
    abort();
  }

  return good ? ix + iy * nx + iz * nx * ny : -1 ;
}

int box_map_local( const int local_uses[3][2] ,
                   const int map_local_id[] ,
                   const int global_x ,
                   const int global_y ,
                   const int global_z )
{
  int i = map_global_to_use_box( local_uses , global_x , global_y , global_z );

  if ( 0 <= i ) { i = map_local_id[i] ; }

  return i ;
}


/*--------------------------------------------------------------------*/

static void resize_int( int ** a , int * allocLen , int newLen )
{
  int k = 32;
  while ( k < newLen ) { k <<= 1 ; }
  if ( NULL == *a )
    { *a = malloc( sizeof(int)*(*allocLen = k) ); }
  else if ( *allocLen < k ) 
    { *a = realloc(*a , sizeof(int)*(*allocLen = k)); }
}

void box_partition_map( 
  const int np ,
  const int my_p ,
  const int gbox[3][2] ,
  const int pbox[][3][2] ,
  const int ghost ,

  int    map_use_box[3][2] ,
  int    map_local_id[] ,
  int *  map_count_interior ,
  int *  map_count_owns ,
  int *  map_count_uses ,
  int ** map_recv_pc ,
  int ** map_send_pc ,
  int ** map_send_id )
{
  int * recv_pc = (int *) malloc( ( np + 1 ) * sizeof(int) );
  int * send_pc = (int *) malloc( ( np + 1 ) * sizeof(int) );

  int   id_length = 0 ;

  int * send_id  = NULL ;
  int   send_id_size = 0 ;

  int own_length , use_length , int_length ;
  int count_interior , count_parallel ;
  int iSend ;
  int g_ix , g_iy , g_iz ;
  int i ;

  int my_int_box[3][2] ;

  global_to_use_box( gbox , pbox[my_p] , ghost , my_int_box , map_use_box );

  own_length = ( pbox[my_p][0][1] - pbox[my_p][0][0] ) *
               ( pbox[my_p][1][1] - pbox[my_p][1][0] ) *
               ( pbox[my_p][2][1] - pbox[my_p][2][0] );

  use_length = ( map_use_box[0][1] - map_use_box[0][0] ) *
               ( map_use_box[1][1] - map_use_box[1][0] ) *
               ( map_use_box[2][1] - map_use_box[2][0] );

  int_length = ( my_int_box[0][1] - my_int_box[0][0] ) *
               ( my_int_box[1][1] - my_int_box[1][0] ) *
               ( my_int_box[2][1] - my_int_box[2][0] );

  for ( i = 0 ; i < id_length ; ++i ) { map_local_id[i] = -1 ; }

  /* Fill in locally owned portion: { interior , parallel } */

  count_interior = 0 ;
  count_parallel = int_length ;

  for ( g_iz = pbox[my_p][2][0] ; g_iz < pbox[my_p][2][1] ; ++g_iz ) {
  for ( g_iy = pbox[my_p][1][0] ; g_iy < pbox[my_p][1][1] ; ++g_iy ) {
  for ( g_ix = pbox[my_p][0][0] ; g_ix < pbox[my_p][0][1] ; ++g_ix ) {

    const int local =
      map_global_to_use_box( (BoxInput) map_use_box, g_ix, g_iy, g_iz );

    if ( local < 0 ) { 
      abort();
    }

    if ( my_int_box[2][0] <= g_iz && g_iz < my_int_box[2][1] &&
         my_int_box[1][0] <= g_iy && g_iy < my_int_box[1][1] &&
         my_int_box[0][0] <= g_ix && g_ix < my_int_box[0][1] ) {
      /* Interior */
      map_local_id[ local ] = count_interior++ ;
    }
    else {
      /* Parallel */
      map_local_id[ local ] = count_parallel++ ;
    }
  }
  }
  }

  if ( count_interior != int_length ) { abort(); }
  if ( count_parallel != own_length ) { abort(); }

  /* Fill in off-process received portion: { ( i + my_p ) % np } */

  recv_pc[0] = count_parallel ;
  recv_pc[1] = count_parallel ;
  send_pc[0] = 0 ;
  send_pc[1] = 0 ;
  iSend = 0 ;

  for ( i = 1 ; i < np ; ++i ) {
    const int ip = ( i + my_p ) % np ;
    int recv_box[3][2] ;
    int send_box[3][2] ;
    int other_int_box[3][2] ;
    int other_use_box[3][2] ;

    /* Received portions */

    if ( box_intersect( (BoxInput) map_use_box , (BoxInput) pbox[ip] , recv_box ) ) {

      for ( g_iz = recv_box[2][0] ; g_iz < recv_box[2][1] ; ++g_iz ) {
      for ( g_iy = recv_box[1][0] ; g_iy < recv_box[1][1] ; ++g_iy ) {
      for ( g_ix = recv_box[0][0] ; g_ix < recv_box[0][1] ; ++g_ix ) {

        const int local = map_global_to_use_box( (BoxInput) map_use_box, g_ix, g_iy, g_iz );

        map_local_id[ local ] = count_parallel++ ;
      }
      }
      }
    }
    recv_pc[i+1] = count_parallel ;

    /* Sent items */

    global_to_use_box( gbox, pbox[ip], ghost, other_int_box, other_use_box );

    if ( box_intersect( (BoxInput) other_use_box , (BoxInput) pbox[my_p] , send_box ) ) {

      int nSend = ( send_box[0][1] - send_box[0][0] ) *
                  ( send_box[1][1] - send_box[1][0] ) *
                  ( send_box[2][1] - send_box[2][0] );

      resize_int( & send_id , & send_id_size , (iSend + nSend ) );

      for ( g_iz = send_box[2][0] ; g_iz < send_box[2][1] ; ++g_iz ) {
      for ( g_iy = send_box[1][0] ; g_iy < send_box[1][1] ; ++g_iy ) {
      for ( g_ix = send_box[0][0] ; g_ix < send_box[0][1] ; ++g_ix ) {

        const int local = map_global_to_use_box( (BoxInput) map_use_box, g_ix, g_iy, g_iz );

        if ( map_local_id[ local ] < count_interior ) { abort(); }

        send_id[ iSend ] = map_local_id[ local ] ;
        ++iSend ;
      }
      }
      }
    }
    send_pc[i+1] = iSend ;
  }

  if ( count_parallel != use_length ) { abort(); }

  *map_count_interior = int_length ;
  *map_count_owns     = own_length ;
  *map_count_uses     = use_length ;
  *map_recv_pc        = recv_pc ;
  *map_send_pc        = send_pc ;
  *map_send_id        = send_id ;
}

/*--------------------------------------------------------------------*/

#ifdef UNIT_TEST

static int box_contain( const int a[3][2] , const int b[3][2] )
{
  return a[0][0] <= b[0][0] && b[0][1] <= a[0][1] &&
         a[1][0] <= b[1][0] && b[1][1] <= a[1][1] &&
         a[2][0] <= b[2][0] && b[2][1] <= a[2][1] ;
}

static void box_print( FILE * fp , const int a[][2] )
{
  fprintf(fp,"{ [ %d , %d ) , [ %d , %d ) , [ %d , %d ) }",
                a[0][0] , a[0][1] ,  
                a[1][0] , a[1][1] ,  
                a[2][0] , a[2][1] );
}

static int box_disjoint( BoxInput a , BoxInput b )
{
  return a[0][1] <= b[0][0] || b[0][1] <= a[0][0] ||
         a[1][1] <= b[1][0] || b[1][1] <= a[1][0] ||
         a[2][1] <= b[2][0] || b[2][1] <= a[2][0] ;
}


static void test_box( const int box[3][2] , const int np )
{
  const int ncell_box = box[0][1] * box[1][1] * box[2][1] ;
  int ncell_total = 0 ;
  int ncell_min = ncell_box ;
  int ncell_max = 0 ;
  int (*pbox)[3][2] ;
  int i , j ;

  pbox = (int (*)[3][2]) malloc( sizeof(int) * np * 3 * 2 );

  box_partition( 0 , np , 2 , box , pbox );

  for ( i = 0 ; i < np ; ++i ) {
    const int ncell = ( pbox[i][0][1] - pbox[i][0][0] ) *
                      ( pbox[i][1][1] - pbox[i][1][0] ) *
                      ( pbox[i][2][1] - pbox[i][2][0] );

    if ( ! box_contain( box , (const int (*)[2]) pbox[i] ) ) {
      fprintf(stdout,"  OUT OF BOUNDS pbox[%d/%d] = ",i,np);
      box_print(stdout,(const int (*)[2]) pbox[i]);
      fprintf(stdout,"\n");
      abort();
    }

    for ( j = i + 1 ; j < np ; ++j ) {
      if ( ! box_disjoint( (const int (*)[2]) pbox[i] ,
                           (const int (*)[2]) pbox[j] ) ) {
        fprintf(stdout,"  NOT DISJOINT pbox[%d/%d] = ",i,np);
        box_print(stdout, (const int (*)[2]) pbox[i]);
        fprintf(stdout,"\n");
        fprintf(stdout,"               pbox[%d/%d] = ",j,np);
        box_print(stdout, (const int (*)[2]) pbox[j]);
        fprintf(stdout,"\n");
        abort();
      }
    }
    ncell_total += ncell ;

    if ( ncell_max < ncell ) { ncell_max = ncell ; }
    if ( ncell < ncell_min ) { ncell_min = ncell ; }
  }

  if ( ncell_total != ncell_box ) {
    fprintf(stdout,"  WRONG CELL COUNT NP = %d\n",np);
    abort();
  }
  fprintf(stdout,"NP = %d, total = %d, avg = %d, min = %d, max = %d\n",
          np,ncell_box,ncell_box/np,ncell_min,ncell_max);

  free( pbox );
}

/*--------------------------------------------------------------------*/

static void test_maps( const int root_box[][2] , const int np )
{
  const int ghost = 1 ;
  const int nx_global = root_box[0][1] - root_box[0][0] ;
  const int ny_global = root_box[1][1] - root_box[1][0] ;
  int map_count_interior , map_count_owns , map_count_uses ;
  int map_use_box[3][2] ;
  int ieq , i , j ;
  int (*pbox)[3][2] ;
  int **local_values ;
  int **map_local_id ;
  int **map_recv_pc ;
  int **map_send_pc ;
  int **map_send_id ;
  
  pbox = (int (*)[3][2]) malloc( sizeof(int) * np * 3 * 2 );

  box_partition( 0 , np , 2 , root_box , pbox );

  local_values = (int **) malloc( sizeof(int*) * np );
  map_local_id = (int **) malloc( sizeof(int*) * np );
  map_recv_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_id  = (int **) malloc( sizeof(int*) * np );

  /* Set each local value to the global equation number */

  for ( ieq = i = 0 ; i < np ; ++i ) {
    const int (*mybox)[2] = (const int (*)[2]) pbox[i] ;
    const int nx = mybox[0][1] - mybox[0][0] ;
    const int ny = mybox[1][1] - mybox[1][0] ;
    const int nz = mybox[2][1] - mybox[2][0] ;
    int ix , iy , iz ;

    map_local_id[i] = (int *) malloc( sizeof(int) *
                                      ( nx + 2 * ghost ) *
                                      ( ny + 2 * ghost ) *
                                      ( nz + 2 * ghost ) );

    /* Generate the partition maps for this rank */
    box_partition_map( np , i , root_box ,
                        (const int (*)[3][2])  pbox , ghost ,
                        map_use_box ,
                        map_local_id[i] ,
                        & map_count_interior ,
                        & map_count_owns ,
                        & map_count_uses ,
                        & map_recv_pc[i] , 
                        & map_send_pc[i] , & map_send_id[i] );

    if ( map_count_uses != map_recv_pc[i][np] ) { abort(); }

    local_values[i] = (int *) malloc( sizeof(int) * map_count_uses );

    for ( iz = map_use_box[2][0] ; iz < map_use_box[2][1] ; ++iz ) {
    for ( iy = map_use_box[1][0] ; iy < map_use_box[1][1] ; ++iy ) {
    for ( ix = map_use_box[0][0] ; ix < map_use_box[0][1] ; ++ix ) {

      const int igrid = map_global_to_use_box((BoxInput)map_use_box,ix,iy,iz);
      const int ieq   = map_local_id[i][ igrid ];

      if ( 0 <= ieq ) {
        local_values[i][ ieq ] =
          ix + iy * nx_global + iz * nx_global * ny_global ;
      }
    }
    }
    }
  }

  /* Pair-wise compare the local values */
  /* i  == receiving processor rank */
  /* ip == sending   processor rank */
  /* j  == receiving processor data entry for message from 'ip' */
  /* jp == sending   processor data entry for message to   'i' */

  for ( i = 0 ; i < np ; ++i ) {
    for ( j = 1 ; j < np ; ++j ) {
      const int ip = ( i + j ) % np ;
      const int jp = ( i + np - ip ) % np ;
      const int nrecv = map_recv_pc[i] [j+1]  - map_recv_pc[i] [j] ;
      const int nsend = map_send_pc[ip][jp+1] - map_send_pc[ip][jp] ;
      int k ;
      if ( nrecv != nsend ) {
        fprintf(stderr,"P%d recv %d from P%d\n",i,nrecv,ip);
        fprintf(stderr,"P%d send %d to   P%d\n",ip,nsend,i);
        abort();
      }
      for ( k = 0 ; k < nrecv ; ++k ) {
        const int irecv = map_recv_pc[i][j] + k ;
        const int isend = map_send_pc[ip][jp] + k ;
        const int val_irecv = local_values[i][irecv] ;
        const int val_isend = local_values[ip][ map_send_id[ip][isend] ] ;
        if ( val_irecv != val_isend ) {
          fprintf(stderr,"P%d recv[%d] = %d , from P%d\n",i,k,val_irecv,ip);
          fprintf(stderr,"P%d send[%d] = %d , to   P%d\n",ip,k,val_isend,i);
          abort();
        }
      }
    }
  }

  for ( i = 0 ; i < np ; ++i ) {
    free( map_local_id[i] );
    free( map_recv_pc[i] );
    free( map_send_pc[i] );
    free( map_send_id[i] );
    free( local_values[i] );
  }
  free( map_send_id );
  free( map_send_pc );
  free( map_recv_pc );
  free( map_local_id );
  free( local_values );
  free( pbox );
}

/*--------------------------------------------------------------------*/

int main( int argc , char * argv[] )
{
  int np_max = 256 ;
  int box[3][2] = { { 0 , 64 } , { 0 , 64 } , { 0 , 64 } };
  int np = 0 ;

  switch( argc ) {
  case 3:
    sscanf(argv[1],"%d",&np);
    sscanf(argv[2],"%dx%dx%d",& box[0][1] , & box[1][1] , & box[2][1] );
    if ( 0 < np ) { test_box(  (const int (*)[2]) box , np ); }
    if ( 0 < np ) { test_maps( (const int (*)[2]) box , np ); }
    break ;
  default:
    for ( np = 1 ; np <= np_max ; ++np ) {
      test_box(  (const int (*)[2]) box , np );
      test_maps( (const int (*)[2]) box , np );
    }
    break ;
  }
  return 0 ;
}

#endif





////////////////////////////////////////////////////////////////////////////////
// FILE 48/138: BoxPartitionIB.h
// RELATIVE PATH: hhpccg/BoxPartitionIB.h
////////////////////////////////////////////////////////////////////////////////



#ifndef BoxPartionIB_h
#define BoxPartionIB_h

/** \brief  Partition a { [ix,jx) X [iy,jy) X [iz,jz) } box.
 *
 *  Use recursive coordinate bisection to partition a box 
 *  into np disjoint sub-boxes.  Allocate (via malloc) and
 *  populate the sub-boxes, mapping the local (x,y,z) to
 *  a local ordinal, and mappings for the send-recv messages
 *  to update the ghost cells.
 *
 *  Order local ordinates as follows:
 *    {
 *      interior ,
 *      boundary ,
 *      remote[ ( my_p + i ) % np ]
 *    } 
 *      where i = 1..(np-1)
 *
 *  usage:
 *
 *  my_nx = pbox[my_p][0][1] - pbox[my_p][0][0] ;
 *  my_ny = pbox[my_p][1][1] - pbox[my_p][1][0] ;
 *  my_nz = pbox[my_p][2][1] - pbox[my_p][2][0] ;
 *
 *  for ( x = -ghost ; x < my_nx + ghost ; ++x ) {
 *  for ( y = -ghost ; y < my_ny + ghost ; ++y ) {
 *  for ( z = -ghost ; z < my_nz + ghost ; ++z ) {
 *    const int x_global = x + pbox[my_p][0][0] ;
 *    const int y_global = y + pbox[my_p][1][0] ;
 *    const int z_global = z + pbox[my_p][2][0] ;
 *
 *    const int local_ordinal =
 *      box_map_local( pbox[my_p], ghost, map_local_id, x, y, z );
 *
 *    if ( 0 <= local_ordinal ) {
 *    }
 *  }
 *  
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int recv_processor = ( my_p + i ) % np ;
 *    const int recv_ordinal_begin = map_recv_pc[i];
 *    const int recv_ordinal_end   = map_recv_pc[i+1];
 *  }
 *
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int send_processor = ( my_p + i ) % np ;
 *    const int send_map_begin = map_send_pc[i];
 *    const int send_map_end   = map_send_pc[i+1];
 *    for ( j = send_map_begin ; j < send_map_end ; ++j ) {
 *      send_ordinal = map_send_id[j] ;
 *    }
 *  }
 */


void box_partition_rcb(
  const int np              /**< [in] Number of partitions */ ,
  const int root_box[3][2]  /**< [in] Global 3D box to partition  */ ,
  int       pbox[][3][2]    /**< [out] Partition of global 3D boxes */ );

void box_partition_map(
  const int np            /**< [in] Number of partitions */ ,
  const int my_p          /**< [in] My partition */ ,
  const int gbox[3][2]    /**< [in] Global 3D box */ ,
  const int pbox[][3][2]  /**< [in] Partitions of global 3D box */ ,
  const int ghost         /**< [in] Number of grid points to ghost */ ,

  int    map_uses_box[3][2]  /**< [out] Local box expanded by ghosting */ ,
  int    map_local_id[]      /**< [out] Mapping for local points */ ,
  int *  map_count_interior  /**< [out] Number of my interior points */ ,
  int *  map_count_owns      /**< [out] Number of points I own */ ,
  int *  map_count_uses      /**< [out] Number of points I access */ ,
  int ** map_recv_pc         /**< [out] Received prefix spans per process */ ,
  int ** map_send_pc         /**< [out] Send prefix counts per process */ ,
  int ** map_send_id         /**< [out] Send grid points */ );

/* \brief  Map a global (x,y,z) to a local ordinal.  */
int box_map_local( const int local_uses[3][2] ,
                   const int map_local_id[] ,
                   const int global_x ,
                   const int global_y ,
                   const int global_z );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 49/138: CGSolver.c
// RELATIVE PATH: hhpccg/CGSolver.c
////////////////////////////////////////////////////////////////////////////////


#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ThreadPool_config.h>
#include <TPI.h>
#include <tpi_vector.h>
#include <CGSolver.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/

void cgsolve_set_lhs( const struct distributed_crs_matrix * const matrix ,
                      const VECTOR_SCALAR * const x ,
                            VECTOR_SCALAR * const b )
{
  const int nRow = matrix->n_local_row ;
  const int nVec = matrix->p_recv_pc[ matrix->p_size ] ;

  VECTOR_SCALAR * const p =
    (VECTOR_SCALAR *) malloc( nVec * sizeof(VECTOR_SCALAR) );

  tpi_copy( nRow , x , p );

  dcrs_apply( matrix , p , b );

  free( p );
}

/*--------------------------------------------------------------------*/

/*  x += alpha * p ;
 *  r -= alpha * Ap ;
 *  return dot( r , r );
 */
static
double cgsolver_update( const int length ,
                        const VECTOR_SCALAR alpha ,
                        const VECTOR_SCALAR * p ,
                        const VECTOR_SCALAR * Ap ,
                              VECTOR_SCALAR * x ,
                              VECTOR_SCALAR * r );

/*--------------------------------------------------------------------*/

void cgsolve_blas( const struct distributed_crs_matrix * matrix ,
                   const VECTOR_SCALAR * const b ,
                         VECTOR_SCALAR * const x ,
                   const VECTOR_SCALAR tolerance ,
                   const int max_iter ,
                   const int print_iter ,
                         int    * const iter_count ,
                         VECTOR_SCALAR * const norm_resid ,
                         double * const solve_dt )
{
  const int nRow = matrix->n_local_row ;
  const int nVec = matrix->p_recv_pc[ matrix->p_size ] ;

  const VECTOR_SCALAR tol_2 = tolerance * tolerance ;

  VECTOR_SCALAR * const r  =
    (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const p  =
    (VECTOR_SCALAR *) malloc( nVec * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const Ap =
    (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );

  VECTOR_SCALAR rtrans = 0.0 ;
  VECTOR_SCALAR beta = 0.0 ;
  VECTOR_SCALAR pAp = 0.0 ;
  VECTOR_SCALAR alpha ;
  double time_begin , time_end ;

  int k ;

  tpi_copy( nRow , b , r );
  tpi_copy( nRow , x , p );

  /*  Ap = matrix * p ; */
  dcrs_apply( matrix , p , Ap );

  /*  r -= Ap ; */
  tpi_axpy( nRow , -1.0 , Ap , r );

  rtrans = tpi_dot( nRow , r , r );

  time_begin = TPI_Walltime();

  for ( k = 0 ; k < max_iter && tol_2 < rtrans ; ++k ) {

    /*  p = r + beta * p ; */
    tpi_xpby( nRow, r, beta, p ); /* parallel */

    dcrs_apply( matrix , p , Ap );

    pAp = tpi_dot( nRow , p , Ap );

    /* If orthogonal then cannot update */
    alpha = 0 < fabs( pAp ) ? rtrans / pAp : 0.0 ;

    /*  x += alpha * p ;
     *  r -= alpha * Ap ;
     *  return dot( r , r );
     */
    beta = rtrans ;

    tpi_axpy( nRow ,  alpha , p , x );
    tpi_axpy( nRow , -alpha , Ap , r );
    rtrans = tpi_dot( nRow , r , r );
    beta = rtrans / beta ;
  }

  time_end = TPI_Walltime();

#ifdef HAVE_MPI
  {
    double tb = time_begin ;
    double te = time_end ;
    MPI_Allreduce(&tb, &time_begin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&te, &time_end,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  }
#endif

  *solve_dt += time_end - time_begin ;

  *norm_resid = sqrt( rtrans );
  *iter_count = k ;

  free( Ap );
  free( p );
  free( r );
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

void cgsolve( const struct distributed_crs_matrix * matrix ,
              const VECTOR_SCALAR * const b ,
                    VECTOR_SCALAR * const x ,
              const int overlap_comm ,
              const VECTOR_SCALAR tolerance ,
              const int max_iter ,
              const int print_iter ,
                    int    * const iter_count ,
                    VECTOR_SCALAR * const norm_resid ,
                    double * const solve_dt )
{
  const int nRow = matrix->n_local_row ;
  const int nVec = matrix->p_recv_pc[ matrix->p_size ] ;

  const VECTOR_SCALAR tol_2 = tolerance * tolerance ;

  VECTOR_SCALAR * const r  =
    (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const p  =
    (VECTOR_SCALAR *) malloc( nVec * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const Ap =
    (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );

  VECTOR_SCALAR rtrans = 0.0 ;
  VECTOR_SCALAR beta = 0.0 ;
  VECTOR_SCALAR pAp = 0.0 ;
  VECTOR_SCALAR alpha ;
  double time_begin , time_end ;

  int k ;

  tpi_copy( nRow , b , r );
  tpi_copy( nRow , x , p );

  /*  gather off-processor components of 'p'.
   *  Ap = matrix * p ;
   *  return dot( Ap , p );
   */
  pAp = dcrs_apply_and_dot( matrix , p , Ap , overlap_comm );

  /*  r -= 1.0 * Ap ;
   *  return dot( r , r );
   */
  alpha = 1.0 ;
  rtrans = cgsolver_update( nRow, alpha, NULL, Ap, NULL, r ); /* parallel */

  time_begin = TPI_Walltime();

  for ( k = 0 ; k < max_iter && tol_2 < rtrans ; ++k ) {

    /*  p = r + beta * p ; */
    tpi_xpby( nRow, r, beta, p ); /* parallel */

    /*  gather off-processor components of 'p'.
     *  Ap = matrix * p ;
     *  return dot( Ap , p );
     */
    pAp = dcrs_apply_and_dot( matrix , p , Ap , overlap_comm ); /* parallel */

    /* If orthogonal then cannot update */
    alpha = 0 < fabs( pAp ) ? rtrans / pAp : 0.0 ;

    /*  x += alpha * p ;
     *  r -= alpha * Ap ;
     *  return dot( r , r );
     */
    beta = rtrans ;
    rtrans = cgsolver_update( nRow , alpha , p , Ap , x , r ); /* parallel */
    beta = rtrans / beta ;
  }

  time_end = TPI_Walltime();

#ifdef HAVE_MPI
  {
    double tb = time_begin ;
    double te = time_end ;
    MPI_Allreduce(&tb, &time_begin, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&te, &time_end,   1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
  }
#endif

  *solve_dt += time_end - time_begin ;

  *norm_resid = sqrt( rtrans );
  *iter_count = k ;

  free( Ap );
  free( p );
  free( r );
}

/*--------------------------------------------------------------------*/

struct tpi_work_cgsolve {
  const VECTOR_SCALAR * p ;
  const VECTOR_SCALAR * Ap ;
        VECTOR_SCALAR * x ;
        VECTOR_SCALAR * r ;
        VECTOR_SCALAR alpha ;
  int length ;
};

static void tpi_work_dot_join( TPI_Work * work , const void * src  )
{ *((double *) work->reduce ) += *((const double *) src); }
 
static void tpi_work_dot_init( TPI_Work * work )
{ *((double *) work->reduce ) = 0 ; }

static void tpi_work_update( TPI_Work * work )
{
  const struct tpi_work_cgsolve * const cg_work = 
    (const struct tpi_work_cgsolve *) work->info ;

  const int           length = cg_work->length ;
  const VECTOR_SCALAR alpha  = cg_work->alpha ;
  const VECTOR_SCALAR * const p  = cg_work->p ;
  const VECTOR_SCALAR * const Ap = cg_work->Ap ;
        VECTOR_SCALAR * const x  = cg_work->x ;
        VECTOR_SCALAR * const r  = cg_work->r ;

  double mag = 0 ;
  int iBeg , iEnd , i ;

  tpi_work_span( work , length , & iBeg , & iEnd );

  if ( x ) { for ( i = iBeg ; i < iEnd ; ++i ) { x[i] += alpha * p[i]; } }

  for ( i = iBeg ; i < iEnd ; ++i ) {
    const VECTOR_SCALAR val = ( r[i] -= alpha * Ap[i] );
    mag += val * val ;
  }

  *((double*) work->reduce ) = mag ;
}

double cgsolver_update( const int length ,
                        const VECTOR_SCALAR alpha ,
                        const VECTOR_SCALAR * p ,
                        const VECTOR_SCALAR * Ap ,
                              VECTOR_SCALAR * x ,
                              VECTOR_SCALAR * r )
{
  struct tpi_work_cgsolve work ;

  double result = 0.0 ;

  work.length = length ;
  work.alpha  = alpha ;
  work.p  = p ;
  work.Ap = Ap ;
  work.x  = x ;
  work.r  = r ;

  TPI_Run_threads_reduce( tpi_work_update , & work ,
                          tpi_work_dot_join , tpi_work_dot_init ,
                          sizeof(result) , & result );

#ifdef HAVE_MPI
  {
    double local = result ;
    MPI_Allreduce( & local, & result, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
  }
#endif

  return result ;
}

/*--------------------------------------------------------------------*/




////////////////////////////////////////////////////////////////////////////////
// FILE 50/138: CGSolver.h
// RELATIVE PATH: hhpccg/CGSolver.h
////////////////////////////////////////////////////////////////////////////////


#ifndef CGSolver_h
#define CGSolver_h

#include <tpi_vector.h>
#include <dcrs_matrix.h>

/*--------------------------------------------------------------------*/

void cgsolve_set_lhs( const struct distributed_crs_matrix * matrix ,
                      const VECTOR_SCALAR * const x ,
                            VECTOR_SCALAR * const b );

/* Solve with fused loops */
void cgsolve( const struct distributed_crs_matrix * matrix ,
              const VECTOR_SCALAR * const b ,
                    VECTOR_SCALAR * const x ,
              const int overlap_comm ,
              const VECTOR_SCALAR tolerance ,
              const int max_iter ,
              const int print_iter ,
                    int    * const iter_count ,
                    VECTOR_SCALAR * const norm_resid ,
                    double * const solve_dt );

/* Solve with blas-like calls */
void cgsolve_blas( const struct distributed_crs_matrix * matrix ,
                   const VECTOR_SCALAR * const b ,
                         VECTOR_SCALAR * const x ,
                   const VECTOR_SCALAR tolerance ,
                   const int max_iter ,
                   const int print_iter ,
                         int    * const iter_count ,
                         VECTOR_SCALAR * const norm_resid ,
                         double * const solve_dt );

/*--------------------------------------------------------------------*/

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 51/138: dcrs_matrix.c
// RELATIVE PATH: hhpccg/dcrs_matrix.c
////////////////////////////////////////////////////////////////////////////////


#include <stdlib.h>
#include <math.h>

#include <ThreadPool_config.h>
#include <TPI.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <dcrs_matrix.h>

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

#if ! defined( HAVE_MPI )

static
double comm_sum( double v ) { return v ; }

#define get_off_process_entries( M , V )  /* */

/*--------------------------------------------------------------------*/
#else /* defined( HAVE_MPI ) */
/*--------------------------------------------------------------------*/

static
double comm_sum( double v )
{
  double result = 0 ;
  MPI_Allreduce( & v , & result , 1 , MPI_DOUBLE , MPI_SUM , MPI_COMM_WORLD );
  return result ;
}

static
void get_off_process_entries(
  const struct distributed_crs_matrix * const matrix ,
  VECTOR_SCALAR * const vec )
{
  const int np   = matrix->p_size ;
  const int my_p = matrix->p_rank ;
  const int * const recv_pc = matrix->p_recv_pc ;
  const int * const send_pc = matrix->p_send_pc ;
  const int * const send_id = matrix->p_send_id ;
  int i , irecv ;

  for ( irecv = 0 , i = 1 ; i < np ; ++i ) {
    if ( recv_pc[i] < recv_pc[i+1] ) ++irecv ;
  }

  {
    VECTOR_SCALAR * const send_buf =
      (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * send_pc[np] );

    MPI_Request * const recv_request =
      (MPI_Request *) malloc( sizeof(MPI_Request) * irecv );

    MPI_Status * const recv_status =
      (MPI_Status *) malloc( sizeof(MPI_Status) * irecv );

    for ( irecv = 0 , i = 1 ; i < np ; ++i ) {
      const int ip = ( i + my_p ) % np ;
      const int recv_beg    = recv_pc[i];
      const int recv_length = recv_pc[i+1] - recv_beg ;
      if ( recv_length ) {
        MPI_Irecv( vec + recv_beg ,
                   recv_length * sizeof(VECTOR_SCALAR), MPI_BYTE ,
                   ip , 0 , MPI_COMM_WORLD , recv_request + irecv );
        ++irecv ;
      }
    }

    /* Gather components into send buffer */

    for ( i = 0 ; i < send_pc[np] ; ++i ) {
      send_buf[i] = vec[ send_id[i] ];
    }

    MPI_Barrier( MPI_COMM_WORLD );

    for ( i = 1 ; i < np ; ++i ) {
      const int ip = ( i + my_p ) % np ;
      const int send_beg    = send_pc[i];
      const int send_length = send_pc[i+1] - send_beg ;
      if ( send_length ) { /* Send to 'i' */
        MPI_Rsend( send_buf + send_beg ,
                   send_length * sizeof(VECTOR_SCALAR), MPI_BYTE ,
                   ip , 0 , MPI_COMM_WORLD );
      }
    }

    MPI_Waitall( irecv , recv_request , recv_status );

    free( recv_status );
    free( recv_request );
    free( send_buf );
  }
}

#endif

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

static void dcrs_apply_and_dot_span(
  const struct distributed_crs_matrix * const matrix ,
  const int span_begin ,
  const int span_end ,
  const VECTOR_SCALAR * const x ,
        VECTOR_SCALAR * const y ,
        double        * const result )
{
  const int           * const A_pc  = matrix->A_pc ;
  const int           * const A_ia  = matrix->A_ia ;
  const MATRIX_SCALAR * const A_a   = matrix->A_a ;

  double dot_x_y = *result ;

  int row = span_begin ;

  for ( ; row < span_end ; ++row ) {
    const int pcBeg = A_pc[ row ];
    const int pcEnd = A_pc[ row + 1 ];

    const int           *       ia    = A_ia + pcBeg ;
    const MATRIX_SCALAR *       a     = A_a  + pcBeg ;
    const MATRIX_SCALAR * const a_end = A_a  + pcEnd ;

    VECTOR_SCALAR y_tmp = 0 ;
    for ( ; a != a_end ; ++a , ++ia ) {
      y_tmp += *a * x[ *ia ];
    }
    dot_x_y += x[ row ] * y_tmp ;
    y[ row ] = y_tmp ;
  }

  *result = dot_x_y ;
}

static void dcrs_apply_span(
  const struct distributed_crs_matrix * const matrix ,
  const int span_begin ,
  const int span_end ,
  const VECTOR_SCALAR * const x ,
        VECTOR_SCALAR * const y )
{
  const int           * const A_pc  = matrix->A_pc ;
  const int           * const A_ia  = matrix->A_ia ;
  const MATRIX_SCALAR * const A_a   = matrix->A_a ;

  int row = span_begin ;

  for ( ; row < span_end ; ++row ) {
    const int pcBeg = A_pc[ row ];
    const int pcEnd = A_pc[ row + 1 ];

    const int           *       ia    = A_ia + pcBeg ;
    const MATRIX_SCALAR *       a     = A_a  + pcBeg ;
    const MATRIX_SCALAR * const a_end = A_a  + pcEnd ;

    VECTOR_SCALAR y_tmp = 0 ;
    for ( ; a != a_end ; ++a , ++ia ) {
      y_tmp += *a * x[ *ia ];
    }
    y[ row ] = y_tmp ;
  }
}

static void work_span( const int count , const int rank ,
                       int * jBeg , int * jEnd )
{
  const int length = *jEnd - *jBeg ;
  const int chunk  = ( length + count - 1 ) / count ;
  const int begin  = chunk * rank ;
        int end    = begin + chunk ;

  if ( length < end ) { end = length ; }

  *jEnd  = *jBeg + end ;
  *jBeg += begin ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

static void tpi_work_dot_join( TPI_Work * work , const void * src  )
{ *((double *) ( work->reduce) ) += *((const double *) src); }

static void tpi_work_dot_init( TPI_Work * work )
{ *((double *) ( work->reduce) ) = 0 ; }

/*--------------------------------------------------------------------*/

struct work_dcrs {
  const struct distributed_crs_matrix * matrix ;
  const VECTOR_SCALAR * x ;
        VECTOR_SCALAR * y ;
  int   jBeg ;
  int   jEnd ;
};

/*--------------------------------------------------------------------*/

static void tpi_work_dcrs_apply_and_dot( TPI_Work * work )
{
  const struct work_dcrs * const info = (const struct work_dcrs *) work->info ;

  int local_begin = info->jBeg ;
  int local_end   = info->jEnd ;

  work_span( work->count , work->rank , & local_begin , & local_end );

  dcrs_apply_and_dot_span( info->matrix , local_begin , local_end ,
                           info->x , info->y , (double *) work->reduce );
}

double dcrs_apply_and_dot(
  const struct distributed_crs_matrix * matrix ,
  VECTOR_SCALAR * x ,
  VECTOR_SCALAR * y ,
  const int overlap_communication )
{
  struct work_dcrs info ;

  double result = 0.0 ;

  info.matrix = matrix ;
  info.x      = x ;
  info.y      = y ;

  if ( overlap_communication &&
       matrix->n_internal_row < matrix->n_local_row ) {

    double remote_result = 0 ;

    /* Start the internal matrix-vector multiply */
    /* result += dot( output = A * input , input ); */

    info.jBeg = 0 ;
    info.jEnd = matrix->n_internal_row ;

    /*  Divide internal work evenly among worker threads.
     *  This leave the primary thread completely out of the computation.
     */
    TPI_Start_threads_reduce( tpi_work_dcrs_apply_and_dot , & info , 
                              tpi_work_dot_join ,
                              tpi_work_dot_init ,
                              sizeof(result) , & result );

    get_off_process_entries( matrix , x );

    TPI_Wait(); /* Wait for internal result */

    info.jBeg = matrix->n_internal_row ;
    info.jEnd = matrix->n_local_row ;

    TPI_Run_threads_reduce( tpi_work_dcrs_apply_and_dot , & info , 
                            tpi_work_dot_join ,
                            tpi_work_dot_init ,
                            sizeof(remote_result) , & remote_result );

    result += remote_result ;
  }
  else {
    info.jBeg = 0 ;
    info.jEnd = matrix->n_local_row ;

    get_off_process_entries( matrix , x );

    TPI_Run_threads_reduce( tpi_work_dcrs_apply_and_dot , & info , 
                            tpi_work_dot_join ,
                            tpi_work_dot_init ,
                            sizeof(result) , & result );
  }

  result = comm_sum( result );

  return result ;
}

/*--------------------------------------------------------------------*/

static void tpi_work_dcrs_apply( TPI_Work * work )
{
  const struct work_dcrs * const info = (const struct work_dcrs *) work->info ;

  int local_begin = info->jBeg ;
  int local_end   = info->jEnd ;

  work_span( work->count , work->rank , & local_begin , & local_end );

  dcrs_apply_span( info->matrix , local_begin , local_end ,
                   info->x , info->y );
}

void dcrs_apply(
  const struct distributed_crs_matrix * matrix ,
  VECTOR_SCALAR * x ,
  VECTOR_SCALAR * y )
{
  struct work_dcrs info ;

  info.matrix = matrix ;
  info.x      = x ;
  info.y      = y ;
  info.jBeg   = 0 ;
  info.jEnd   = matrix->n_local_row ;

  get_off_process_entries( matrix , x );

  TPI_Run_threads( tpi_work_dcrs_apply , & info , 0 );
}




////////////////////////////////////////////////////////////////////////////////
// FILE 52/138: dcrs_matrix.h
// RELATIVE PATH: hhpccg/dcrs_matrix.h
////////////////////////////////////////////////////////////////////////////////


#ifndef dcrs_matrix_h
#define dcrs_matrix_h

#include <tpi_vector.h>

struct distributed_crs_matrix {
  /* Global parallel */
  int   p_size ;
  int   p_rank ;
  int * p_recv_pc ; /* [np+1], span of received off-processor elements */
  int * p_send_pc ; /* [np+1], span of sent off-processor elements */
  int * p_send_id ; /* [send_pc[np]], indices of sent elements */

  /* Local and local parallel */
  int   n_local_column ; /* Number of local columns */
  int   n_local_row ;    /* Number of local rows */
  int   n_internal_row ; /* Number of local rows with internal columns */
  int * A_pc ;           /* Offsets into A_ia array for column indices */
  int * A_ia ;
  MATRIX_SCALAR * A_a ;
};

/*  1) communicate off-processor portions of input.
 *  2) apply: output = matrix * input ;
 *  3) return: dot( output , input );
 */
double dcrs_apply_and_dot( const struct distributed_crs_matrix * matrix ,
                           VECTOR_SCALAR * input ,
                           VECTOR_SCALAR * output ,
                           const int overlap_communication );

/*  1) communicate off-processor portions of input.
 *  2) apply: output = matrix * input ;
 */
void dcrs_apply( const struct distributed_crs_matrix * matrix ,
                 VECTOR_SCALAR * input ,
                 VECTOR_SCALAR * output );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 53/138: main.c
// RELATIVE PATH: hhpccg/main.c
////////////////////////////////////////////////////////////////////////////////


#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ThreadPool_config.h>
#include <TPI.h>
#include <BoxPartitionIB.h>
#include <dcrs_matrix.h>
#include <CGSolver.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/
static
void hpccg_alloc_and_fill( const int np ,
                           const int my_p ,
                           const int gbox[][2] ,
                           const int ghost ,
                           struct distributed_crs_matrix * const matrix );

/*--------------------------------------------------------------------*/

int main( int argc , char ** argv )
{
  const int ghost = 1 ;
  const int max_cube = 20 ;
  int ncube[20] = { 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 ,
                    0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 };

  FILE * print_file = stdout ;
  int print_iter = 500 ;
  int max_iter = 50 ;
  int overlap_comm = 0 ;

  float tolerance = 0.0 ; /* Force max iterations */

  int gbox[3][2] = { { 0 , 16 } , { 0 , 16 } , { 0 , 16 } };
  int nt = 0 ;
  int trials = 6 ;
  int ntest ;
  int np = 1;
  int my_p = 0 ;

#ifdef HAVE_MPI
  MPI_Init( & argc , & argv );
  MPI_Comm_size( MPI_COMM_WORLD , & np );
  MPI_Comm_rank( MPI_COMM_WORLD , & my_p );
#endif

  if ( ! my_p ) {
    const char arg_threads[] = "threads=" ;
    const char arg_cube[] = "cube=" ;
    const char arg_box[] = "box=" ;
    const char arg_max[] = "max_iter=" ;
    const char arg_trials[] = "trials=" ;
    const char arg_print[] = "print_iter=" ;
    const char arg_file[] = "print_file=" ;
    const char arg_comm[] = "overlap_comm=" ;
    const char arg_tolerance[] = "tolerance=" ;
    int i ;
    for ( i = 1 ; i < argc ; ++i ) {
      if ( ! strncmp(argv[i],arg_threads,strlen(arg_threads)) ) {
        sscanf(argv[i]+strlen(arg_threads),"%d",&nt);
      }
      else if ( ! strncmp(argv[i],arg_box,strlen(arg_box)) ) {
        sscanf(argv[i]+strlen(arg_box),"%d%*[x]%d%*[x]%d",
               & gbox[0][1] , & gbox[1][1] , & gbox[2][1] );
      }
      else if ( ! strncmp(argv[i],arg_cube,strlen(arg_cube)) ) {
        sscanf(argv[i]+strlen(arg_cube),
               "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
               ncube+0, ncube+1, ncube+2, ncube+3, ncube+4,
               ncube+5, ncube+6, ncube+7, ncube+8, ncube+9,
               ncube+10, ncube+11, ncube+12, ncube+13, ncube+14,
               ncube+15, ncube+16, ncube+17, ncube+18, ncube+19);
      }
      else if ( ! strncmp(argv[i],arg_max,strlen(arg_max)) ) {
        sscanf(argv[i]+strlen(arg_max),"%d",&max_iter);
      }
      else if ( ! strncmp(argv[i],arg_trials,strlen(arg_trials)) ) {
        sscanf(argv[i]+strlen(arg_trials),"%d",&trials);
      }
      else if ( ! strncmp(argv[i],arg_print,strlen(arg_print)) ) {
        sscanf(argv[i]+strlen(arg_print),"%d",&print_iter);
      }
      else if ( ! strncmp(argv[i],arg_comm,strlen(arg_comm)) ) {
        sscanf(argv[i]+strlen(arg_print),"%d",&overlap_comm);
      }
      else if ( ! strncmp(argv[i],arg_tolerance,strlen(arg_tolerance)) ) {
        sscanf(argv[i]+strlen(arg_print),"%f",&tolerance);
      }
      else if ( ! strncmp(argv[i],arg_file,strlen(arg_file)) ) {
        char buffer[256] ;
        sscanf(argv[i]+strlen(arg_file),"%s",buffer);
        print_file = fopen(buffer,"a");
      }
    }
  }

#ifdef HAVE_MPI
  {
    MPI_Bcast( & nt , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & gbox[0][0] , 6 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( ncube , max_cube , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & overlap_comm , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & max_iter , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & print_iter , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & trials , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & tolerance , 1 , MPI_FLOAT , 0 , MPI_COMM_WORLD );
  }
#endif

  if ( nt ) {
    TPI_Init( nt );
    TPI_Block();
    TPI_Unblock();
  }

  if ( ! my_p ) {
    fprintf(print_file,"\"PROC\" , \"THREAD\" , \"EQUATION\" , \"NON-ZERO\" , \"FUSED-AVG\", \"FUSED-MAX\", \"BLAS-AVG\", \"BLAS-MAX\", \"FUSED\", \"BLAS\"  , \"Iter\"\n");
    fprintf(print_file,"\"COUNT\", \"COUNT\"  , \"COUNT\"    , \"COUNT\"    , \"Mflops\"   , \"Mflops\"   , \"Mflops\"  , \"Mflops\"  , \"error\", \"error\" , \"COUNT\"\n");
  }

  for ( ntest = 0 ; ! ntest || ( ntest < max_cube && ncube[ntest] ) ; ++ntest ) {
    struct distributed_crs_matrix matrix ;

    if ( ncube[ntest] ) {
      gbox[0][1] = gbox[1][1] = gbox[2][1] = ncube[ntest] ;
    }

    hpccg_alloc_and_fill( np, my_p, (const int (*)[2]) gbox, ghost, &matrix);

    {
      const int nRow = matrix.n_local_row ;

      double solve_dt[2] = { 0 , 0 };
      double solve_blas_dt[2] = { 0 , 0 };
      VECTOR_SCALAR norm_resid = 0.0 ;
      VECTOR_SCALAR norm_resid_blas = 0.0 ;
      int iter_count = 0 ;
      int iter_count_blas = 0 ;
      int k ;

      VECTOR_SCALAR * const b      = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * nRow );
      VECTOR_SCALAR * const x      = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * nRow );
      VECTOR_SCALAR * const x_blas = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * nRow );
      VECTOR_SCALAR * const xexact = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * nRow );

      {
        const VECTOR_SCALAR value = 1.0 /* 1.0 / 3.0 */ ;
        int i ;
        for ( i = 0 ; i < nRow ; ++i ) xexact[i] = value ;
      }

      for ( k = 0 ; k < trials ; ++k ) {
        double dt = 0 ;
        int i ;

        for ( i = 0 ; i < nRow ; ++i ) { x_blas[i] = 0.0 ; }

        cgsolve_set_lhs( & matrix , xexact , b );

        cgsolve_blas( & matrix, b, x_blas,
                      tolerance , max_iter , print_iter ,
                      & iter_count_blas, & norm_resid_blas, & dt );

        solve_blas_dt[0] += dt ;
        if ( ! k || dt < solve_blas_dt[1] ) { solve_blas_dt[1] = dt ; }
      }

      for ( k = 0 ; k < trials ; ++k ) {
        double dt = 0 ;
        int i ;

        for ( i = 0 ; i < nRow ; ++i ) { x[i] = 0.0 ; }

        cgsolve_set_lhs( & matrix , xexact , b );

        cgsolve( & matrix, b, x, overlap_comm,
                 tolerance , max_iter , print_iter ,
                 & iter_count, & norm_resid, & dt );

        solve_dt[0] += dt ;
        if ( ! k || dt < solve_dt[1] ) { solve_dt[1] = dt ; }
      }

      {
        int nnzGlobal = matrix.A_pc[ nRow ];
        double error[3] = { 0 , 0 , 0 };

        for ( k = 0 ; k < nRow ; ++k ) {
          error[0] += xexact[k] * xexact[k] ;
          error[1] += ( x[k] - xexact[k] ) * ( x[k] - xexact[k] );
          error[2] += ( x_blas[k] - xexact[k] ) * ( x_blas[k] - xexact[k] );
        }

#ifdef HAVE_MPI
        {
          double error_global[3] = { 0.0 , 0.0 , 0.0 };
          int nnz = nnzGlobal ;

          MPI_Allreduce( & nnz , & nnzGlobal , 1 , MPI_INT , MPI_SUM ,
                         MPI_COMM_WORLD );

          MPI_Allreduce( error , error_global , 3 , MPI_DOUBLE , MPI_SUM ,
                         MPI_COMM_WORLD );

          error[0] = error_global[0];
          error[1] = error_global[1];
          error[2] = error_global[2];
        }
#endif

        error[0] = sqrt( error[0] );
        error[1] = sqrt( error[1] );
        error[2] = sqrt( error[2] );

        if ( ! my_p ) {
          const int nRowGlobal = ( gbox[0][1] - gbox[0][0] ) *
                                 ( gbox[1][1] - gbox[1][0] ) *
                                 ( gbox[2][1] - gbox[2][0] );

          const double dt_mean_fuse_step = 1.0e6 * solve_dt[0]      / (double) trials ;
          const double dt_mean_blas_step = 1.0e6 * solve_blas_dt[0] / (double) trials ;
          const double dt_min_fuse_step  = 1.0e6 * solve_dt[1] ;
          const double dt_min_blas_step  = 1.0e6 * solve_blas_dt[1] ;

          const double Mflop_step = 2 * nnzGlobal 
                                  + 3 * 2 * nRowGlobal 
                                  + 2 * 2 * nRowGlobal ;

          const double Mflop_mean_fuse = Mflop_step * iter_count / dt_mean_fuse_step ;
          const double Mflop_mean_blas = Mflop_step * iter_count_blas / dt_mean_blas_step ;

          const double Mflop_max_fuse = Mflop_step * iter_count / dt_min_fuse_step ;
          const double Mflop_max_blas = Mflop_step * iter_count_blas / dt_min_blas_step ;

          fprintf(print_file,"%8d , %8d , %8d , %8d , %10g , %10g , %10g , %10g , %10g , %10g , %d\n",
                  np , nt , nRowGlobal , nnzGlobal ,
                  Mflop_mean_fuse , Mflop_max_fuse ,
                  Mflop_mean_blas , Mflop_max_blas ,
                  error[1] / error[0] , error[2] / error[0] , iter_count );
          fflush(print_file);
        }
      }

      free( xexact );
      free( x_blas );
      free( x );
      free( b );
    }
    free( matrix.A_a );
    free( matrix.A_ia );
    free( matrix.A_pc );
    free( matrix.p_recv_pc );
    free( matrix.p_send_pc );
    free( matrix.p_send_id );
  }

  if ( nt ) { TPI_Finalize(); }

#ifdef HAVE_MPI
  MPI_Finalize();
#endif

  return 0 ;
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

static
void hpccg_alloc_and_fill( const int np ,
                           const int my_p ,
                           const int gbox[][2] ,
                           const int ghost ,
                           struct distributed_crs_matrix * const matrix )
{
  int (* const pbox)[3][2] = (int (*)[3][2]) malloc( sizeof(int)*np*3*2 );

  const int (* const my_box)[2] = (const int (*)[2]) pbox[my_p] ;

  int my_uses_box[3][2] ;
  int * map_local_ord = NULL;

  matrix->n_local_row     = 0 ;
  matrix->n_internal_row  = 0 ;
  matrix->A_pc            = NULL ;
  matrix->A_ia            = NULL ;
  matrix->A_a             = NULL ;

  matrix->p_size    = np ;
  matrix->p_rank    = my_p ;
  matrix->p_recv_pc = NULL  ;
  matrix->p_send_pc = NULL ;
  matrix->p_send_id = NULL ;

  /* Partition the global box */
  box_partition_rcb( np , gbox , pbox );

  /* Upper bound */
  map_local_ord = (int *) malloc( sizeof(int) *
                                  ( 2 * ghost + my_box[0][1]- my_box[0][0] ) *
                                  ( 2 * ghost + my_box[1][1]- my_box[1][0] ) *
                                  ( 2 * ghost + my_box[2][1]- my_box[2][0] ) );

  /* Generate local layout with ghosting. */
  box_partition_map( np, my_p, gbox,
                     (const int (* const)[3][2]) pbox,
                     ghost,
                     my_uses_box , map_local_ord ,
                     & matrix->n_internal_row ,
                     & matrix->n_local_row ,
                     & matrix->n_local_column ,
                     & matrix->p_recv_pc ,
                     & matrix->p_send_pc ,
                     & matrix->p_send_id );

  {
    const int nrow = matrix->n_local_row ;
    int * const pc = (int *) malloc( sizeof(int) * ( nrow + 1 ) );
    int * ia = NULL ;
    MATRIX_SCALAR * a = NULL ;

    int ix , iy , iz ;
    int sx , sy , sz ;

    /* Number of non zeros in each matrix row,
     * then prefix the array for offsets.
     */
    pc[0] = 0 ;

    for ( iz = my_box[2][0] ; iz < my_box[2][1] ; ++iz ) {
    for ( iy = my_box[1][0] ; iy < my_box[1][1] ; ++iy ) {
    for ( ix = my_box[0][0] ; ix < my_box[0][1] ; ++ix ) {
      const int irow = box_map_local( (const int (*const)[2]) my_uses_box, map_local_ord, ix, iy, iz );
      int count = 1 ; /* Count the diagonal */

      /* Count the off-diagonal terms to follow */
      for ( sz = -1 ; sz <= 1 ; ++sz ) {
      for ( sy = -1 ; sy <= 1 ; ++sy ) {
      for ( sx = -1 ; sx <= 1 ; ++sx ) {
        const int g_ix = ix + sx ;
        const int g_iy = iy + sy ;
        const int g_iz = iz + sz ;

        if ( my_uses_box[0][0] <= g_ix && g_ix < my_uses_box[0][1] &&
             my_uses_box[1][0] <= g_iy && g_iy < my_uses_box[1][1] &&
             my_uses_box[2][0] <= g_iz && g_iz < my_uses_box[2][1] &&
             ! ( sz == 0 && sy == 0 && sx == 0 ) ) {
          /* This column is within global bounds and is not a diagonal */
          ++count ;
        }
      }
      }
      }
      pc[ irow + 1 ] = count ;
    }
    }
    }

    for ( ix = 0 ; ix < nrow ; ++ix ) { pc[ix+1] += pc[ix] ; }

    ia = (int *)           malloc( sizeof(int)           * pc[ nrow ]  );
    a  = (MATRIX_SCALAR *) malloc( sizeof(MATRIX_SCALAR) * pc[ nrow ]  );

    for ( iz = my_box[2][0] ; iz < my_box[2][1] ; ++iz ) {
    for ( iy = my_box[1][0] ; iy < my_box[1][1] ; ++iy ) {
    for ( ix = my_box[0][0] ; ix < my_box[0][1] ; ++ix ) {
      const int irow = box_map_local( (const int (*const)[2]) my_uses_box, map_local_ord, ix, iy, iz );
      int ipc = pc[ irow ];

      /* Diagonal term first */
      ia[ ipc ] = irow ;
      a[  ipc ] = 27.0f ;
      ++ipc ;

      /* Off-diagonal terms to follow */
      for ( sz = -1 ; sz <= 1 ; ++sz ) {
      for ( sy = -1 ; sy <= 1 ; ++sy ) {
      for ( sx = -1 ; sx <= 1 ; ++sx ) {
        const int g_ix = ix + sx ;
        const int g_iy = iy + sy ;
        const int g_iz = iz + sz ;

        if ( my_uses_box[0][0] <= g_ix && g_ix < my_uses_box[0][1] &&
             my_uses_box[1][0] <= g_iy && g_iy < my_uses_box[1][1] &&
             my_uses_box[2][0] <= g_iz && g_iz < my_uses_box[2][1] &&
             ! ( sz == 0 && sy == 0 && sx == 0 ) ) {
          /* Column is within global bounds and is not a diagonal */
          /* 'icol' is mapped for communication */

          const int icol =
            box_map_local( (const int (*const)[2]) my_uses_box, map_local_ord, g_ix, g_iy, g_iz );

          if ( icol < 0 ) { abort(); }

          ia[ ipc ] = icol ;
          a[  ipc ] = -1.0f ;
          ++ipc ;
        }
      }
      }
      }
      if ( ipc != pc[ irow + 1 ] ) { abort(); }
    }
    }
    }

    matrix->A_pc = pc ;
    matrix->A_ia = ia ;
    matrix->A_a  = a ;
  }

  free( map_local_ord );
  free( pbox );
}




////////////////////////////////////////////////////////////////////////////////
// FILE 54/138: tpi_vector.c
// RELATIVE PATH: hhpccg/tpi_vector.c
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stddef.h>

#include <ThreadPool_config.h>
#include <TPI.h>
#include <tpi_vector.h>

#if defined( HAVE_MPI )
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/

struct tpi_work_vector {
        VECTOR_SCALAR alpha ;
        VECTOR_SCALAR beta ;
  const VECTOR_SCALAR * x ;
  const VECTOR_SCALAR * y ;
        VECTOR_SCALAR * w ; 
        int  n ;
};

void tpi_work_span( TPI_Work * const work , const int n ,
                    int * const iBeg , int * const iEnd )
{
  const int chunk = ( n + work->count - 1 ) / work->count ;
  const int i_end = chunk + ( *iBeg = chunk * work->rank );

  *iEnd = n < i_end ? n : i_end ;
}

/*--------------------------------------------------------------------*/

static void tpi_work_fill( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR alpha = h->alpha ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = alpha ; }
}

void tpi_fill( int n , VECTOR_SCALAR alpha , VECTOR_SCALAR * x )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.w = x ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_fill , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_scale( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR beta = h->beta ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] *= beta ; }
}

void tpi_scale( int n , const VECTOR_SCALAR alpha , VECTOR_SCALAR * x )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.w = x ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_scale , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_copy( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = x[i] ; }
}

void tpi_copy( int n , const VECTOR_SCALAR * x , VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_copy , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_axpby( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR alpha = h->alpha ;
  const VECTOR_SCALAR beta  = h->beta ;
  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = alpha * x[i] + beta * w[i] ; }
}

void tpi_axpby( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                        VECTOR_SCALAR beta  ,       VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.beta  = beta ;
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;

  TPI_Run_threads( tpi_work_axpby , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_axpy( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR alpha = h->alpha ;
  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] += alpha * x[i] ; }
}

void tpi_axpy( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                                                   VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;

  TPI_Run_threads( tpi_work_axpy , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_xpby( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR beta  = h->beta ;
  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = x[i] + beta * w[i] ; }
}

void tpi_xpby( int n , const VECTOR_SCALAR * x , VECTOR_SCALAR beta  ,
                                                 VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.beta  = beta ;
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;

  TPI_Run_threads( tpi_work_xpby , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_dot_partial( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR * const x = h->x ;
  const VECTOR_SCALAR * const y = h->y ;
  double * const s = (double *) work->reduce ;
  double tmp = *s ;
  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { tmp += x[i] * y[i] ; }

  *s = tmp ;
}

static void tpi_work_dot_partial_self( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR * const x = h->x ;
  double * const s = (double *) work->reduce ;
  double tmp = *s ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { const VECTOR_SCALAR d = x[i] ; tmp += d * d ; }

  *s = tmp ;
}

static void tpi_work_dot_join( TPI_Work * work , const void * src  )
{
  *((double *) ( work->reduce) ) += *((const double *) src);
}

static void tpi_work_dot_init( TPI_Work * work )
{
  *((double *) ( work->reduce) ) = 0 ;
}

double tpi_dot( int n , const VECTOR_SCALAR * x , const VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  double result = 0.0 ;
  tmp.x = x ;
  tmp.y = y ;
  tmp.n = n ;
  if ( x != y ) {
    TPI_Run_threads_reduce( tpi_work_dot_partial , & tmp ,
                            tpi_work_dot_join , tpi_work_dot_init ,
                            sizeof(result) , & result );
  }
  else {
    TPI_Run_threads_reduce( tpi_work_dot_partial_self , & tmp ,
                            tpi_work_dot_join , tpi_work_dot_init ,
                            sizeof(result) , & result );
  }
#if defined HAVE_MPI
  {
    double tmp = result ;
    MPI_Allreduce( & tmp , & result , 1 , MPI_DOUBLE , MPI_SUM , MPI_COMM_WORLD );
  }
#endif
  return result ;
}

/*--------------------------------------------------------------------*/




////////////////////////////////////////////////////////////////////////////////
// FILE 55/138: tpi_vector.h
// RELATIVE PATH: hhpccg/tpi_vector.h
////////////////////////////////////////////////////////////////////////////////


#ifndef tpi_vector_h
#define tpi_vector_h

#define VECTOR_SCALAR float
#define MATRIX_SCALAR float

void tpi_fill( int n , VECTOR_SCALAR alpha , VECTOR_SCALAR * x );

void tpi_scale( int n , const VECTOR_SCALAR alpha , VECTOR_SCALAR * x );

void tpi_copy( int n , const VECTOR_SCALAR * x , VECTOR_SCALAR * y );

void tpi_xpby( int n , const VECTOR_SCALAR * x ,
                             VECTOR_SCALAR beta  , VECTOR_SCALAR * y );

void tpi_axpy( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                                                   VECTOR_SCALAR * y );

void tpi_axpby( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                        VECTOR_SCALAR beta  ,       VECTOR_SCALAR * y );

double tpi_dot( int n , const VECTOR_SCALAR * x ,
                        const VECTOR_SCALAR * y );

void tpi_work_span( TPI_Work * const work , const int n ,
                    int * const iBeg , int * const iEnd );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 56/138: BoxPartition.c
// RELATIVE PATH: hpccg/BoxPartition.c
////////////////////////////////////////////////////////////////////////////////


#include <stdio.h>
#include <stdlib.h>

#include <BoxPartition.h>

/*--------------------------------------------------------------------*/

static int box_map_local_entry( const int box[][2] ,
                                const int ghost ,
                                int local_x ,
                                int local_y ,
                                int local_z )
{
  const int nx = 2 * ghost + box[0][1] - box[0][0] ;
  const int ny = 2 * ghost + box[1][1] - box[1][0] ;
  const int nz = 2 * ghost + box[2][1] - box[2][0] ;
  int result = -1 ;

  local_x += ghost ;
  local_y += ghost ;
  local_z += ghost ;

  if ( 0 <= local_x && local_x < nx &&
       0 <= local_y && local_y < ny &&
       0 <= local_z && local_z < nz ) {

    result = local_z * ny * nx + local_y * nx + local_x ;
  }
  return result ;
}

int box_map_local( const int box_local[][2] ,
                   const int ghost ,
                   const int box_local_map[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z )
{
  int result = box_map_local_entry(box_local,ghost,local_x,local_y,local_z);

  if ( 0 <= result ) {
    result = box_local_map[ result ];
  }

  return result ;
}

/*--------------------------------------------------------------------*/
/* Recursively split a box into into (up-ip) sub-boxes */

static 
void box_partition( int ip , int up , int axis ,
                    const int box[3][2] ,
                    int p_box[][3][2] )
{
  const int np = up - ip ;
  if ( 1 == np ) {
    p_box[ip][0][0] = box[0][0] ; p_box[ip][0][1] = box[0][1] ;
    p_box[ip][1][0] = box[1][0] ; p_box[ip][1][1] = box[1][1] ;
    p_box[ip][2][0] = box[2][0] ; p_box[ip][2][1] = box[2][1] ;
  }
  else {
    const int n = box[ axis ][1] - box[ axis ][0] ;
    const int np_low = np / 2 ;  /* Rounded down */
    const int np_upp = np - np_low ;

    const int n_upp = (int) (((double) n) * ( ((double)np_upp) / ((double)np)));
    const int n_low = n - n_upp ;
    const int next_axis = ( axis + 2 ) % 3 ;

    if ( np_low ) { /* P = [ip,ip+np_low) */
      int dbox[3][2] ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      dbox[ axis ][1] = dbox[ axis ][0] + n_low ;

      box_partition( ip, ip + np_low, next_axis,
                     (const int (*)[2]) dbox, p_box );
    }

    if ( np_upp ) { /* P = [ip+np_low,ip+np_low+np_upp) */
      int dbox[3][2] ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      ip += np_low ;
      dbox[ axis ][0] += n_low ;
      dbox[ axis ][1]  = dbox[ axis ][0] + n_upp ;

      box_partition( ip, ip + np_upp, next_axis,
                     (const int (*)[2]) dbox, p_box );
    }
  }
}

/*--------------------------------------------------------------------*/

static int box_disjoint( const int a[3][2] , const int b[3][2] )
{
  return a[0][1] <= b[0][0] || b[0][1] <= a[0][0] ||
         a[1][1] <= b[1][0] || b[1][1] <= a[1][0] ||
         a[2][1] <= b[2][0] || b[2][1] <= a[2][0] ;
}

static void resize_int( int ** a , int * allocLen , int newLen )
{
  int k = 32;
  while ( k < newLen ) { k <<= 1 ; }
  if ( NULL == *a )
    { *a = malloc( sizeof(int)*(*allocLen = k) ); }
  else if ( *allocLen < k ) 
    { *a = realloc(*a , sizeof(int)*(*allocLen = k)); }
}

static void box_partition_maps( 
  const int np ,
  const int my_p ,
  const int pbox[][3][2] ,
  const int ghost ,
  int ** map_local_id ,
  int ** map_recv_pc ,
  int ** map_send_pc ,
  int ** map_send_id )
{
  const int (*my_box)[2] = pbox[my_p] ;

  const int my_ix = my_box[0][0] ;
  const int my_iy = my_box[1][0] ;
  const int my_iz = my_box[2][0] ;
  const int my_nx = my_box[0][1] - my_box[0][0] ;
  const int my_ny = my_box[1][1] - my_box[1][0] ;
  const int my_nz = my_box[2][1] - my_box[2][0] ;

  const int my_use_nx = 2 * ghost + my_nx ;
  const int my_use_ny = 2 * ghost + my_ny ;
  const int my_use_nz = 2 * ghost + my_nz ;

  const int id_length = my_use_nx * my_use_ny * my_use_nz ;

  int * local_id  = (int *) malloc( id_length * sizeof(int) );
  int * recv_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );
  int * send_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );

  int * send_id  = NULL ;
  int   send_id_size = 0 ;

  int iLocal , iSend ;
  int i ;

  int my_use_box[3][2] ;

  my_use_box[0][0] = my_box[0][0] - ghost ;
  my_use_box[0][1] = my_box[0][1] + ghost ;
  my_use_box[1][0] = my_box[1][0] - ghost ;
  my_use_box[1][1] = my_box[1][1] + ghost ;
  my_use_box[2][0] = my_box[2][0] - ghost ;
  my_use_box[2][1] = my_box[2][1] + ghost ;

  for ( i = 0 ; i < id_length ; ++i ) { local_id[i] = -1 ; }

  iSend = 0 ;
  iLocal = 0 ;

  /* The vector space is partitioned by processors */

  for ( i = 0 ; i < np ; ++i ) {
    const int ip = ( i + my_p ) % np ;
    recv_pc[i] = iLocal ;
    send_pc[i] = iSend ;

    if ( ! box_disjoint( (const int (*)[2]) my_use_box , pbox[ip] ) ) {
      const int p_ix = pbox[ip][0][0] ;
      const int p_iy = pbox[ip][1][0] ;
      const int p_iz = pbox[ip][2][0] ;
      const int p_ex = pbox[ip][0][1] ;
      const int p_ey = pbox[ip][1][1] ;
      const int p_ez = pbox[ip][2][1] ;

      int local_x , local_y , local_z ;

      /* Run the span of global cells that my processor uses */

      for ( local_z = -ghost ; local_z < my_nz + ghost ; ++local_z ) {
      for ( local_y = -ghost ; local_y < my_ny + ghost ; ++local_y ) {
      for ( local_x = -ghost ; local_x < my_nx + ghost ; ++local_x ) {

        const int global_z = local_z + my_iz ;
        const int global_y = local_y + my_iy ;
        const int global_x = local_x + my_ix ;

        const int entry = 
          box_map_local_entry(my_box,ghost,local_x,local_y,local_z);

        if ( entry < 0 ) { abort(); }

        if ( p_iz <= global_z && global_z < p_ez &&
             p_iy <= global_y && global_y < p_ey &&
             p_ix <= global_x && global_x < p_ex ) {

          /* This ordinal is owned by processor 'ip' */

          local_id[ entry ] = iLocal++ ;

#if defined(DEBUG_PRINT)
if ( my_p != ip ) {
  fprintf(stdout,"  (%d,%d,%d) : P%d recv at local %d from P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }

        /* If in my ownership and used by the other processor */
        if ( my_p != ip &&
             /* In my ownership: */
             ( 0 <= local_z && local_z < my_nz &&
               0 <= local_y && local_y < my_ny &&
               0 <= local_x && local_x < my_nx ) &&
             /* In other processors usage: */
             ( p_iz - ghost <= global_z && global_z < p_ez + ghost &&
               p_iy - ghost <= global_y && global_y < p_ey + ghost &&
               p_ix - ghost <= global_x && global_x < p_ex + ghost ) ) {

          resize_int( & send_id , & send_id_size , (iSend + 1) );
          send_id[ iSend ] = local_id[ entry ] ;
          ++iSend ;

#if defined(DEBUG_PRINT)
{
  fprintf(stdout,"  (%d,%d,%d) : P%d send at local %d to P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }
      }
    }
    }
    }
  }
  recv_pc[np] = iLocal ;
  send_pc[np] = iSend ;

  *map_local_id  = local_id ;
  *map_recv_pc   = recv_pc ;
  *map_send_pc   = send_pc ;
  *map_send_id   = send_id ;
}

void box_partition_rcb( const int np , 
                        const int my_p ,
                        const int root_box[][2] , 
                        const int ghost ,
                        int (**pbox)[3][2] , 
                        int ** map_local_id ,
                        int ** map_recv_pc ,
                        int ** map_send_pc ,
                        int ** map_send_id )
{
  *pbox = (int (*)[3][2]) malloc( sizeof(int) * np * 3 * 2 );

  box_partition( 0 , np , 2 , root_box , *pbox );

  box_partition_maps( np , my_p , (const int (*)[3][2]) *pbox , ghost ,
                      map_local_id , map_recv_pc , 
                      map_send_pc , map_send_id );
}

/*--------------------------------------------------------------------*/

#ifdef UNIT_TEST

static int box_contain( const int a[3][2] , const int b[3][2] )
{
  return a[0][0] <= b[0][0] && b[0][1] <= a[0][1] &&
         a[1][0] <= b[1][0] && b[1][1] <= a[1][1] &&
         a[2][0] <= b[2][0] && b[2][1] <= a[2][1] ;
}

static void box_print( FILE * fp , const int a[][2] )
{
  fprintf(fp,"{ [ %d , %d ) , [ %d , %d ) , [ %d , %d ) }",
                a[0][0] , a[0][1] ,  
                a[1][0] , a[1][1] ,  
                a[2][0] , a[2][1] );
}

static void test_box( const int box[3][2] , const int np )
{
  const int ncell_box = box[0][1] * box[1][1] * box[2][1] ;
  int ncell_total = 0 ;
  int ncell_min = ncell_box ;
  int ncell_max = 0 ;
  int (*pbox)[3][2] ;
  int i , j ;

  pbox = (int (*)[3][2]) malloc( sizeof(int) * np * 3 * 2 );

  box_partition( 0 , np , 2 , box , pbox );

  for ( i = 0 ; i < np ; ++i ) {
    const int ncell = ( pbox[i][0][1] - pbox[i][0][0] ) *
                      ( pbox[i][1][1] - pbox[i][1][0] ) *
                      ( pbox[i][2][1] - pbox[i][2][0] );

    if ( ! box_contain( box , (const int (*)[2]) pbox[i] ) ) {
      fprintf(stdout,"  OUT OF BOUNDS pbox[%d/%d] = ",i,np);
      box_print(stdout,(const int (*)[2]) pbox[i]);
      fprintf(stdout,"\n");
      abort();
    }

    for ( j = i + 1 ; j < np ; ++j ) {
      if ( ! box_disjoint( (const int (*)[2]) pbox[i] ,
                           (const int (*)[2]) pbox[j] ) ) {
        fprintf(stdout,"  NOT DISJOINT pbox[%d/%d] = ",i,np);
        box_print(stdout, (const int (*)[2]) pbox[i]);
        fprintf(stdout,"\n");
        fprintf(stdout,"               pbox[%d/%d] = ",j,np);
        box_print(stdout, (const int (*)[2]) pbox[j]);
        fprintf(stdout,"\n");
        abort();
      }
    }
    ncell_total += ncell ;

    if ( ncell_max < ncell ) { ncell_max = ncell ; }
    if ( ncell < ncell_min ) { ncell_min = ncell ; }
  }

  if ( ncell_total != ncell_box ) {
    fprintf(stdout,"  WRONG CELL COUNT NP = %d\n",np);
    abort();
  }
  fprintf(stdout,"NP = %d, total = %d, avg = %d, min = %d, max = %d\n",
          np,ncell_box,ncell_box/np,ncell_min,ncell_max);

  free( pbox );
}

/*--------------------------------------------------------------------*/

static void test_maps( const int root_box[][2] , const int np )
{
  const int ghost = 1 ;
  const int nx_global = root_box[0][1] - root_box[0][0] ;
  const int ny_global = root_box[1][1] - root_box[1][0] ;
  int ieq , i , j ;
  int (*pbox)[3][2] ;
  int **local_values ;
  int **map_local_id ;
  int **map_recv_pc ;
  int **map_send_pc ;
  int **map_send_id ;
  
  pbox = (int (*)[3][2]) malloc( sizeof(int) * np * 3 * 2 );

  box_partition( 0 , np , 2 , root_box , pbox );

  local_values = (int **) malloc( sizeof(int*) * np );
  map_local_id = (int **) malloc( sizeof(int*) * np );
  map_recv_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_id  = (int **) malloc( sizeof(int*) * np );

  /* Set each local value to the global equation number */

  for ( ieq = i = 0 ; i < np ; ++i ) {
    const int (*mybox)[2] = (const int (*)[2]) pbox[i] ;
    const int nx = mybox[0][1] - mybox[0][0] ;
    const int ny = mybox[1][1] - mybox[1][0] ;
    const int nz = mybox[2][1] - mybox[2][0] ;
    int ix , iy , iz ;

    /* Generate the partition maps for this rank */
    box_partition_maps( np , i , (const int (*)[3][2]) pbox , ghost ,
                        & map_local_id[i] , & map_recv_pc[i] , 
                        & map_send_pc[i] , & map_send_id[i] );

    local_values[i] = (int *) malloc( sizeof(int) * map_recv_pc[i][np] );

    for ( iz = -ghost ; iz < nz + ghost ; ++iz ) {
    for ( iy = -ghost ; iy < ny + ghost ; ++iy ) {
    for ( ix = -ghost ; ix < nx + ghost ; ++ix ) {
      const int ieq = box_map_local(mybox,ghost,map_local_id[i],ix,iy,iz);

      if ( 0 <= ieq ) {
        const int ix_global = ix + mybox[0][0] ;
        const int iy_global = iy + mybox[1][0] ;
        const int iz_global = iz + mybox[2][0] ;

        if ( root_box[0][0] <= ix_global && ix_global < root_box[0][1] &&
             root_box[1][0] <= iy_global && iy_global < root_box[1][1] &&
             root_box[2][0] <= iz_global && iz_global < root_box[2][1] ) {

          local_values[i][ ieq ] = ix_global +
                                   iy_global * nx_global +
                                   iz_global * nx_global * ny_global ;
        }
        else {
          local_values[i][ ieq ] = -1 ;
        }
      }
    }
    }
    }
  }

  /* Pair-wise compare the local values */
  /* i  == receiving processor rank */
  /* ip == sending   processor rank */
  /* j  == receiving processor data entry for message from 'ip' */
  /* jp == sending   processor data entry for message to   'i' */

  for ( i = 0 ; i < np ; ++i ) {
    for ( j = 1 ; j < np ; ++j ) {
      const int ip = ( i + j ) % np ;
      const int jp = ( i + np - ip ) % np ;
      const int nrecv = map_recv_pc[i] [j+1]  - map_recv_pc[i] [j] ;
      const int nsend = map_send_pc[ip][jp+1] - map_send_pc[ip][jp] ;
      int k ;
      if ( nrecv != nsend ) {
        fprintf(stderr,"P%d recv %d from P%d\n",i,nrecv,ip);
        fprintf(stderr,"P%d send %d to   P%d\n",ip,nsend,i);
        abort();
      }
      for ( k = 0 ; k < nrecv ; ++k ) {
        const int irecv = map_recv_pc[i][j] + k ;
        const int isend = map_send_pc[ip][jp] + k ;
        const int val_irecv = local_values[i][irecv] ;
        const int val_isend = local_values[ip][ map_send_id[ip][isend] ] ;
        if ( val_irecv != val_isend ) {
          fprintf(stderr,"P%d recv[%d] = %d , from P%d\n",i,k,val_irecv,ip);
          fprintf(stderr,"P%d send[%d] = %d , to   P%d\n",ip,k,val_isend,i);
          abort();
        }
      }
    }
  }

  for ( i = 0 ; i < np ; ++i ) {
    free( map_local_id[i] );
    free( map_recv_pc[i] );
    free( map_send_pc[i] );
    free( map_send_id[i] );
    free( local_values[i] );
  }
  free( map_send_id );
  free( map_send_pc );
  free( map_recv_pc );
  free( map_local_id );
  free( local_values );
  free( pbox );
}

/*--------------------------------------------------------------------*/

int main( int argc , char * argv[] )
{
  int np_max = 256 ;
  int box[3][2] = { { 0 , 64 } , { 0 , 64 } , { 0 , 64 } };
  int np = 0 ;

  switch( argc ) {
  case 3:
    sscanf(argv[1],"%d",&np);
    sscanf(argv[2],"%dx%dx%d",& box[0][1] , & box[1][1] , & box[2][1] );
    if ( 0 < np ) { test_box(  (const int (*)[2]) box , np ); }
    if ( 0 < np ) { test_maps( (const int (*)[2]) box , np ); }
    break ;
  default:
    for ( np = 1 ; np <= np_max ; ++np ) {
      test_box(  (const int (*)[2]) box , np );
      test_maps( (const int (*)[2]) box , np );
    }
    break ;
  }
  return 0 ;
}

#endif





////////////////////////////////////////////////////////////////////////////////
// FILE 57/138: BoxPartition.h
// RELATIVE PATH: hpccg/BoxPartition.h
////////////////////////////////////////////////////////////////////////////////


/** \brief  Partition a { [ix,jx) X [iy,jy) X [iz,jz) } box.
 *
 *  Use recursive coordinate bisection to partition a box 
 *  into np disjoint sub-boxes.  Allocate (via malloc) and
 *  populate the sub-boxes, mapping the local (x,y,z) to
 *  a local ordinal, and mappings for the send-recv messages
 *  to update the ghost cells.
 *
 *  usage:
 *
 *  my_nx = pbox[my_p][0][1] - pbox[my_p][0][0] ;
 *  my_ny = pbox[my_p][1][1] - pbox[my_p][1][0] ;
 *  my_nz = pbox[my_p][2][1] - pbox[my_p][2][0] ;
 *
 *  for ( x = -ghost ; x < my_nx + ghost ; ++x ) {
 *  for ( y = -ghost ; y < my_ny + ghost ; ++y ) {
 *  for ( z = -ghost ; z < my_nz + ghost ; ++z ) {
 *    const int x_global = x + pbox[my_p][0][0] ;
 *    const int y_global = y + pbox[my_p][1][0] ;
 *    const int z_global = z + pbox[my_p][2][0] ;
 *
 *    const int local_ordinal =
 *      box_map_local( pbox[my_p], ghost, map_local_id, x, y, z );
 *
 *    if ( 0 <= local_ordinal ) {
 *    }
 *  }
 *  
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int recv_processor = ( my_p + i ) % np ;
 *    const int recv_ordinal_begin = map_recv_pc[i];
 *    const int recv_ordinal_end   = map_recv_pc[i+1];
 *  }
 *
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int send_processor = ( my_p + i ) % np ;
 *    const int send_map_begin = map_send_pc[i];
 *    const int send_map_end   = map_send_pc[i+1];
 *    for ( j = send_map_begin ; j < send_map_end ; ++j ) {
 *      send_ordinal = map_send_id[j] ;
 *    }
 *  }
 */
void box_partition_rcb( 
  const int np            /**< [in]  Number of partitions */ ,
  const int my_p          /**< [in]  My partition rank    */ ,
  const int root_box[][2] /**< [in]  3D Box to partition  */ ,
  const int ghost         /**< [in]  Ghost cell boundary  */ ,
  int (**pbox)[3][2]      /**< [out] Partition's 3D boxes */ ,
  int ** map_local_id     /**< [out] Map local cells */ ,
  int ** map_recv_pc      /**< [out] Receive spans per processor */ ,
  int ** map_send_pc      /**< [out] Send prefix counts per processor */ ,
  int ** map_send_id      /**< [out] Send message ordinals */ );

/* \brief  Map a local (x,y,z) to a local ordinal.
 */
int box_map_local( const int box_local[][2] ,
                   const int ghost ,
                   const int map_local_id[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z );




////////////////////////////////////////////////////////////////////////////////
// FILE 58/138: CGSolver.c
// RELATIVE PATH: hpccg/CGSolver.c
////////////////////////////////////////////////////////////////////////////////


#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ThreadPool_config.h>
#include <TPI.h>
#include <tpi_vector.h>
#include <CGSolver.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/

#ifdef HAVE_MPI

#define TIMER( DT , F )	\
  { double tb , te , tbg , teg , dt ; \
    tb = TPI_Walltime(); \
    F ; \
    te = TPI_Walltime(); \
    MPI_Allreduce(&tb, &tbg, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD); \
    MPI_Allreduce(&te, &teg, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD); \
    DT[0] += dt = teg - tbg ; \
    DT[1] += dt * dt ; }

#else

#define TIMER( DT , F )	\
  { const double tb = TPI_Walltime(); double dt ; \
    F ; \
    DT[0] += dt = TPI_Walltime() - tb ; \
    DT[1] += dt * dt ; }

#endif

/*--------------------------------------------------------------------*/

static
VECTOR_SCALAR comm_sum( VECTOR_SCALAR v )
{
#ifdef HAVE_MPI
  VECTOR_SCALAR result = 0 ;
  if ( sizeof(VECTOR_SCALAR) == sizeof(double) ) {
    MPI_Allreduce( & v , & result , 1 , MPI_DOUBLE , MPI_SUM , MPI_COMM_WORLD );
  }
  else {
    MPI_Allreduce( & v , & result , 1 , MPI_FLOAT , MPI_SUM , MPI_COMM_WORLD );
  }
  return result ;
#else
  return v ;
#endif
}

#ifdef HAVE_MPI
static
void comm_rhs_vector( const struct cgsolve_data * const data ,
                      VECTOR_SCALAR * const vec )
{
  const int np = data->np ;
  const int my_p = data->ip ;
  const int * const recv_pc = data->recv_pc ;
  const int * const send_pc = data->send_pc ;
  const int * const send_id = data->send_id ;
  int i , irecv ;

  for ( irecv = 0 , i = 1 ; i < np ; ++i ) {
    if ( recv_pc[i] < recv_pc[i+1] ) ++irecv ;
  }

#ifdef DEBUG_PRINT
  fflush(stdout);
  MPI_Barrier( MPI_COMM_WORLD );
  fflush(stdout);
#endif

  {
    VECTOR_SCALAR * const send_buf =
      (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * send_pc[np] );

    MPI_Request * const recv_request =
      (MPI_Request *) malloc( sizeof(MPI_Request) * irecv );

    MPI_Status * const recv_status =
      (MPI_Status *) malloc( sizeof(MPI_Status) * irecv );

    for ( irecv = 0 , i = 1 ; i < np ; ++i ) {
      const int ip = ( i + my_p ) % np ;
      const int recv_beg    = recv_pc[i];
      const int recv_length = recv_pc[i+1] - recv_beg ;
      if ( recv_length ) {
#ifdef DEBUG_PRINT
        fprintf(stdout,"  comm_rhs_vector P%d Irecv P%d : %d\n",
                       my_p, ip, recv_length );
        fflush(stdout);
#endif
        MPI_Irecv( vec + recv_beg ,
                   recv_length * sizeof(VECTOR_SCALAR), MPI_BYTE ,
                   ip , 0 , MPI_COMM_WORLD , recv_request + irecv );
        ++irecv ;
      }
    }

    /* Gather components into send buffer */

    for ( i = 0 ; i < send_pc[np] ; ++i ) {
      send_buf[i] = vec[ send_id[i] ];
    }

    MPI_Barrier( MPI_COMM_WORLD );

    for ( i = 1 ; i < np ; ++i ) {
      const int ip = ( i + my_p ) % np ;
      const int send_beg    = send_pc[i];
      const int send_length = send_pc[i+1] - send_beg ;
      if ( send_length ) { /* Send to 'i' */
#ifdef DEBUG_PRINT
        fprintf(stdout,"  comm_rhs_vector P%d Rsend P%d : %d\n",
                       my_p, ip, send_length );
        fflush(stdout);
#endif
        MPI_Rsend( send_buf + send_beg ,
                   send_length * sizeof(VECTOR_SCALAR), MPI_BYTE ,
                   ip , 0 , MPI_COMM_WORLD );
      }
    }

    MPI_Waitall( irecv , recv_request , recv_status );

    free( recv_status );
    free( recv_request );
    free( send_buf );
  }
}
#else
#define comm_rhs_vector( D , V ) /* */
#endif

/*--------------------------------------------------------------------*/

void cgsolve_set_lhs( const struct cgsolve_data * const data ,
                      const VECTOR_SCALAR * const x ,
                            VECTOR_SCALAR * const b )
{
  const int nRow = data->nRow ;
  const int nVec = data->recv_pc[ data->np ] ;
  const int   * const A_pc = data->A_pc ;
  const int   * const A_ia = data->A_ia ;
  const MATRIX_SCALAR * const A_a  = data->A_a ;

  VECTOR_SCALAR * const p = (VECTOR_SCALAR *) malloc( nVec * sizeof(VECTOR_SCALAR) );

  tpi_copy( nRow , x , p );

  comm_rhs_vector( data , p );

  tpi_crs_matrix_apply( nRow, A_pc, A_ia, A_a, p, b );

  free( p );
}

/*--------------------------------------------------------------------*/

void cgsolve( const struct cgsolve_data * const data ,
              const VECTOR_SCALAR * const b ,
                    VECTOR_SCALAR * const x ,
                    int    * const iter_count ,
                    VECTOR_SCALAR * const norm_resid ,
                    double * const dt_mxv ,  
                    double * const dt_axpby ,
                    double * const dt_dot )
{
  const int nRow = data->nRow ;
  const int nVec = data->recv_pc[ data->np ] ;
  const int max_iter = data->max_iter ;
  const int print_iter = data->print_iter ;
  const int   * const A_pc = data->A_pc ;
  const int   * const A_ia = data->A_ia ;
  const MATRIX_SCALAR * const A_a  = data->A_a ;
  const VECTOR_SCALAR tolerance = data->tolerance ;

  const VECTOR_SCALAR tol_2 = tolerance * tolerance ;

  VECTOR_SCALAR * const r  = (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const p  = (VECTOR_SCALAR *) malloc( nVec * sizeof(VECTOR_SCALAR) );
  VECTOR_SCALAR * const Ap = (VECTOR_SCALAR *) malloc( nRow * sizeof(VECTOR_SCALAR) );

  VECTOR_SCALAR rtrans = 0.0 ;

  int k ;

  tpi_copy( nRow , b , r );
  tpi_copy( nRow , x , p );

  comm_rhs_vector( data , p ); tpi_crs_matrix_apply( nRow, A_pc, A_ia, A_a, p, Ap );

  tpi_axpby( nRow , -1.0, Ap, 1.0 , r );

  /* Include timing dot product for 2 * #iter dot products */
  TIMER( dt_dot , rtrans = comm_sum( tpi_dot( nRow , r , r ) ) );

  for ( k = 0 ; k < max_iter && tol_2 < rtrans ; ++k ) {
    VECTOR_SCALAR alpha ;
    VECTOR_SCALAR beta = 0.0 ;
    VECTOR_SCALAR pAp = 0.0 ;

    if ( k ) {
      const VECTOR_SCALAR oldrtrans = rtrans ;
      TIMER( dt_dot , rtrans = comm_sum( tpi_dot( nRow , r , r ) ) );
      beta = rtrans / oldrtrans ;
    }

    TIMER( dt_axpby , tpi_axpby( nRow, 1.0, r, beta, p ) );

    TIMER( dt_mxv , comm_rhs_vector( data , p ); tpi_crs_matrix_apply( nRow, A_pc, A_ia, A_a, p, Ap ) );

    TIMER( dt_dot , pAp = comm_sum( tpi_dot( nRow , p , Ap ) ) );

    if ( 0 < fabs( pAp ) ) {
      alpha = rtrans / pAp ;
    }
    else {
      alpha = rtrans = 0.0 ; /* Orthogonal, cannot continue */
    }

    if ( ! ( ( k + 1 ) % print_iter ) ) {
      fprintf(stdout,"  cgsolve | r(%d) | = %g\n",k,sqrt(rtrans));
      fflush(stdout);
    }
  
    TIMER( dt_axpby , tpi_axpby( nRow , alpha,  p,  1.0, x) );
    TIMER( dt_axpby , tpi_axpby( nRow , -alpha, Ap, 1.0, r) );
  }

  *norm_resid = sqrt( rtrans );
  *iter_count = k ;

  free( Ap );
  free( p );
  free( r );
}

/*--------------------------------------------------------------------*/




////////////////////////////////////////////////////////////////////////////////
// FILE 59/138: CGSolver.h
// RELATIVE PATH: hpccg/CGSolver.h
////////////////////////////////////////////////////////////////////////////////


#include <tpi_vector.h>

struct cgsolve_data {
  int             nRow ; 
  int           * A_pc ; 
  int           * A_ia ; 
  MATRIX_SCALAR * A_a ; 
  int             max_iter ; 
  int             print_iter ; 
  VECTOR_SCALAR   tolerance ; 

  int     np ; 
  int     ip ; 
  int   * recv_pc ; 
  int   * send_pc ; 
  int   * send_id ; 
}; 

void cgsolve_set_lhs( const struct cgsolve_data * data ,
                      const VECTOR_SCALAR * const x ,
                            VECTOR_SCALAR * const b );

void cgsolve( const struct cgsolve_data * data ,
              const VECTOR_SCALAR * const b ,
                    VECTOR_SCALAR * const x ,
                    int    * const iter_count ,
                    VECTOR_SCALAR * const norm_resid ,
                    double * const dt_mxv ,
                    double * const dt_axpby ,
                    double * const dt_dot );




////////////////////////////////////////////////////////////////////////////////
// FILE 60/138: main.c
// RELATIVE PATH: hpccg/main.c
////////////////////////////////////////////////////////////////////////////////


#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <ThreadPool_config.h>
#include <TPI.h>
#include <BoxPartition.h>
#include <CGSolver.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/

static
void hpccg_alloc_and_fill( const int np ,
                           const int my_p ,
                           const int gbox[][2] ,
                           const int ghost ,
                           struct cgsolve_data * const data )
{
  int (*pbox)[3][2] = NULL ;
  int * map_local_ord = NULL;

  data->nRow = 0 ;
  data->A_pc = NULL ;
  data->A_ia = NULL ;
  data->A_a  = NULL ;

  data->np = np ;
  data->ip = my_p ;
  data->recv_pc = NULL  ;
  data->send_pc = NULL ;
  data->send_id = NULL ;

  box_partition_rcb( np, my_p,
                     (const int (*)[2]) gbox, ghost,
                     & pbox ,
                     & map_local_ord ,
                     & data->recv_pc ,
                     & data->send_pc ,
                     & data->send_id );

  {
    const int (* const my_box)[2] = (const int (*)[2]) pbox[my_p] ;
    const int bx = my_box[0][0] ;
    const int by = my_box[1][0] ;
    const int bz = my_box[2][0] ;
    const int nx = my_box[0][1] - bx ;
    const int ny = my_box[1][1] - by ;
    const int nz = my_box[2][1] - bz ;
    const int n = nx * ny * nz ;
    const int nnz = 27 * n ; /* Upper bound */
    int    * const pc = (int *)   malloc( sizeof(int) * ( n + 1 ) );
    int    * const ia = (int *)   malloc( sizeof(int) * nnz );
    MATRIX_SCALAR  * const a  = (MATRIX_SCALAR *) malloc( sizeof(MATRIX_SCALAR) * nnz );

    int irow = 0 ;
    int ipc  = 0 ;
    int ix , iy , iz ;
    int sx , sy , sz ;

    for ( iz = 0 ; iz < nz ; ++iz ) {
    for ( iy = 0 ; iy < ny ; ++iy ) {
    for ( ix = 0 ; ix < nx ; ++ix , ++irow ) {

      if ( irow != box_map_local( my_box, ghost, map_local_ord,ix,iy,iz) ) {
        fprintf(stderr,"P%d:  irow[%d] != box_map_local(%d,%d,%d) = %d\n",
                my_p,irow,ix,iy,iz,
                box_map_local( my_box, ghost, map_local_ord, ix, iy, iz) );
      }

      pc[ irow ] = ipc ;   /* Beginning of row coefficients */
      /* Diagonal term first */
      ia[ ipc ] = irow ;
      a[  ipc ] = 27.0f ;
      ++ipc ;

      /* Off-diagonal terms to follow */
      for ( sz = -1 ; sz <= 1 ; ++sz ) {
      for ( sy = -1 ; sy <= 1 ; ++sy ) {
      for ( sx = -1 ; sx <= 1 ; ++sx ) {
        const int dx = ix + sx ;
        const int dy = iy + sy ;
        const int dz = iz + sz ;
        const int global_x = dx + bx ;
        const int global_y = dy + by ;
        const int global_z = dz + bz ;

        if ( gbox[0][0] <= global_x && global_x < gbox[0][1] &&
             gbox[1][0] <= global_y && global_y < gbox[1][1] &&
             gbox[2][0] <= global_z && global_z < gbox[2][1] &&
             ! ( sz == 0 && sy == 0 && sx == 0 ) ) {
          /* 'icol' is mapped for communication */

          const int icol =
            box_map_local(my_box,ghost,map_local_ord,dx,dy,dz);

          if ( icol < 0 ) {
            fprintf(stderr,"P%d : bad column at local (%d,%d,%d) global(%d,%d,%d)\n",
                    my_p, dx,dy,dz,global_x,global_y,global_z);
            fflush(stderr);
            abort();
          }

          ia[ ipc ] = icol ;
          a[  ipc ] = -1.0f ;
          ++ipc ;
        }
      }
      }
      }
    }
    }
    }

    pc[irow] = ipc ;

    data->nRow = irow ;
    data->A_pc = pc ;
    data->A_ia = ia ;
    data->A_a  = a ;
  }

  free( map_local_ord );
  free( pbox );
}

/*--------------------------------------------------------------------*/

int main( int argc , char ** argv )
{
  const int ghost = 1 ;
  const int max_cube = 20 ;
  int ncube[20] = { 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 ,
                    0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 , 0 };

  FILE * print_file = stdout ;
  int print_iter = 500 ;
  int max_iter = 50 ;

  VECTOR_SCALAR tolerance = 0.0 ; /* Force max iterations */

  int gbox[3][2] = { { 0 , 16 } , { 0 , 16 } , { 0 , 16 } };
  int nt = 0 ;
  int trials = 5 ;
  int ntest ;
  int np = 1;
  int my_p = 0 ;

#ifdef HAVE_MPI
  MPI_Init( & argc , & argv );
  MPI_Comm_size( MPI_COMM_WORLD , & np );
  MPI_Comm_rank( MPI_COMM_WORLD , & my_p );
#endif

  if ( ! my_p ) {
    const char arg_threads[] = "threads=" ;
    const char arg_cube[] = "cube=" ;
    const char arg_box[] = "box=" ;
    const char arg_max[] = "max_iter=" ;
    const char arg_trials[] = "trials=" ;
    const char arg_print[] = "print_iter=" ;
    const char arg_file[] = "print_file=" ;
    int i ;
    for ( i = 1 ; i < argc ; ++i ) {
      if ( ! strncmp(argv[i],arg_threads,strlen(arg_threads)) ) {
        sscanf(argv[i]+strlen(arg_threads),"%d",&nt);
      }
      else if ( ! strncmp(argv[i],arg_box,strlen(arg_box)) ) {
        sscanf(argv[i]+strlen(arg_box),"%d%*[x]%d%*[x]%d",
               & gbox[0][1] , & gbox[1][1] , & gbox[2][1] );
      }
      else if ( ! strncmp(argv[i],arg_cube,strlen(arg_cube)) ) {
        sscanf(argv[i]+strlen(arg_cube),
               "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d",
               ncube+0, ncube+1, ncube+2, ncube+3, ncube+4,
               ncube+5, ncube+6, ncube+7, ncube+8, ncube+9,
               ncube+10, ncube+11, ncube+12, ncube+13, ncube+14,
               ncube+15, ncube+16, ncube+17, ncube+18, ncube+19);
      }
      else if ( ! strncmp(argv[i],arg_max,strlen(arg_max)) ) {
        sscanf(argv[i]+strlen(arg_max),"%d",&max_iter);
      }
      else if ( ! strncmp(argv[i],arg_trials,strlen(arg_trials)) ) {
        sscanf(argv[i]+strlen(arg_trials),"%d",&trials);
      }
      else if ( ! strncmp(argv[i],arg_print,strlen(arg_print)) ) {
        sscanf(argv[i]+strlen(arg_print),"%d",&print_iter);
      }
      else if ( ! strncmp(argv[i],arg_file,strlen(arg_file)) ) {
        char buffer[256] ;
        sscanf(argv[i]+strlen(arg_file),"%s",buffer);
        print_file = fopen(buffer,"a");
      }
    }
  }

#ifdef HAVE_MPI
  {
    MPI_Bcast( & nt , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & gbox[0][0] , 6 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( ncube , max_cube , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & max_iter , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & print_iter , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
    MPI_Bcast( & trials , 1 , MPI_INT , 0 , MPI_COMM_WORLD );
  }
#endif

  if ( nt ) {
    TPI_Init( nt );
    TPI_Block();
    TPI_Unblock();
  }

  if ( ! my_p ) {
    fprintf(print_file,"\"PROC\" , \"THREAD\" , \"EQUATION\" , \"NON-ZERO\" , \"MXV\"    , \"AXPBY\"  , \"DOT\" , \"Xerror\" , \"Iter\"\n");
    fprintf(print_file,"\"COUNT\" , \"COUNT\"  , \"COUNT\"    , \"COUNT\"    , \"Mflops\" , \"Mflops\" , \"Mflops\" , \"L2norm\" , \"COUNT\"\n");
  }

  for ( ntest = 0 ; ! ntest || ( ntest < max_cube && ncube[ntest] ) ; ++ntest ) {
    struct cgsolve_data cgdata ;

    if ( ncube[ntest] ) {
      gbox[0][1] = gbox[1][1] = gbox[2][1] = ncube[ntest] ;
    }

    hpccg_alloc_and_fill( np, my_p, (const int (*)[2]) gbox, ghost, &cgdata);

    cgdata.max_iter   = max_iter ;
    cgdata.print_iter = print_iter ;
    cgdata.tolerance  = tolerance ;

    {
      double dt_mxv[2] = { 0 , 0 };
      double dt_axpby[2] = { 0 , 0 };
      double dt_dot[2] = { 0 , 0 };
      VECTOR_SCALAR norm_resid = 0.0 ;
      int iter_count = 0 ;
      int iter_total = 0 ;
      int k ;

      VECTOR_SCALAR * const b      = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * cgdata.nRow );
      VECTOR_SCALAR * const x      = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * cgdata.nRow );
      VECTOR_SCALAR * const xexact = (VECTOR_SCALAR *) malloc( sizeof(VECTOR_SCALAR) * cgdata.nRow );

      {
        const VECTOR_SCALAR value = 1.0 /* 1.0 / 3.0 */ ;
        int i ;
        for ( i = 0 ; i < cgdata.nRow ; ++i ) xexact[i] = value ;
      }

      for ( k = 0 ; k < trials ; ++k ) {
        int i ;

        for ( i = 0 ; i < cgdata.nRow ; ++i ) { x[i] = 0.0 ; }

        cgsolve_set_lhs( & cgdata , xexact , b );

        cgsolve( & cgdata, b, x,
                 & iter_count, & norm_resid,
                 dt_mxv , dt_axpby , dt_dot );

        iter_total += iter_count ;
      }

      {
        int nnzGlobal = cgdata.A_pc[ cgdata.nRow ];
        double error[2] = { 0 , 0 };

        for ( k = 0 ; k < cgdata.nRow ; ++k ) {
          error[0] += ( x[k] - xexact[k] ) * ( x[k] - xexact[k] );
          error[1] += xexact[k] * xexact[k] ;
        }

#ifdef HAVE_MPI
        {
          double error_global[2] = { 0.0 , 0.0 };
          int nnz = nnzGlobal ;

          MPI_Allreduce( & nnz , & nnzGlobal , 1 , MPI_INT , MPI_SUM ,
                         MPI_COMM_WORLD );

          MPI_Allreduce( error , error_global , 2 , MPI_DOUBLE , MPI_SUM ,
                         MPI_COMM_WORLD );

          error[0] = error_global[0];
          error[1] = error_global[1];
        }
#endif

        error[0] = sqrt( error[0] );
        error[1] = sqrt( error[1] );

        if ( ! my_p ) {
          const int nRowGlobal = ( gbox[0][1] - gbox[0][0] ) *
                                 ( gbox[1][1] - gbox[1][0] ) *
                                 ( gbox[2][1] - gbox[2][0] );

          const double mflop_mxv =
             1.0e-6 * ( iter_total ) * 2 * nnzGlobal / dt_mxv[0] ;

          const double mflop_axpby =
             1.0e-6 * ( iter_total * 3 ) * 3 * nRowGlobal / dt_axpby[0] ;

          const double mflop_dot =
             1.0e-6 * ( iter_total * 2 ) * 2 * nRowGlobal / dt_dot[0] ;

          fprintf(print_file,"%8d , %8d , %8d , %8d , %10g , %10g , %10g , %g , %d\n",
                  np , nt , nRowGlobal , nnzGlobal ,
                  mflop_mxv , mflop_axpby , mflop_dot ,
                  error[0] / error[1] , iter_total );
          fflush(print_file);
        }
      }

      free( xexact );
      free( x );
      free( b );
    }
    free( cgdata.A_a );
    free( cgdata.A_ia );
    free( cgdata.A_pc );
    free( cgdata.recv_pc );
    free( cgdata.send_pc );
    free( cgdata.send_id );
  }

  if ( nt ) { TPI_Finalize(); }

#ifdef HAVE_MPI
  MPI_Finalize();
#endif

  return 0 ;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 61/138: tpi_vector.c
// RELATIVE PATH: hpccg/tpi_vector.c
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>

#include <stddef.h>

#include <TPI.h>
#include <tpi_vector.h>

/*--------------------------------------------------------------------*/

struct tpi_work_vector {
        VECTOR_SCALAR alpha ;
        VECTOR_SCALAR beta ;
  const VECTOR_SCALAR * x ;
  const VECTOR_SCALAR * y ;
        VECTOR_SCALAR * w ; 
        int  n ;
};

static void tpi_work_span( TPI_Work * const work , const int n ,
                           int * const iBeg , int * const iEnd )
{
  const int chunk = ( n + work->count - 1 ) / work->count ;
  const int i_end = chunk + ( *iBeg = chunk * work->rank );

  *iEnd = n < i_end ? n : i_end ;
}

/*--------------------------------------------------------------------*/

static void tpi_work_fill( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR alpha = h->alpha ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = alpha ; }
}

void tpi_fill( int n , VECTOR_SCALAR alpha , VECTOR_SCALAR * x )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.w = x ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_fill , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_scale( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR beta = h->beta ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] *= beta ; }
}

void tpi_scale( int n , const VECTOR_SCALAR alpha , VECTOR_SCALAR * x )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.w = x ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_scale , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_copy( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = x[i] ; }
}

void tpi_copy( int n , const VECTOR_SCALAR * x , VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;
  TPI_Run_threads( tpi_work_copy , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_axpby( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  const VECTOR_SCALAR alpha = h->alpha ;
  const VECTOR_SCALAR beta  = h->beta ;
  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR * const w = h->w ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { w[i] = alpha * x[i] + beta * w[i] ; }
}

void tpi_axpby( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                        VECTOR_SCALAR beta  ,       VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  tmp.alpha = alpha ;
  tmp.beta  = beta ;
  tmp.x = x ;
  tmp.w = y ;
  tmp.n = n ;

  TPI_Run_threads( tpi_work_axpby , & tmp , 0 );
}

/*--------------------------------------------------------------------*/

static void tpi_work_dot_partial( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  VECTOR_SCALAR * const s = (VECTOR_SCALAR *) work->reduce ;
  const VECTOR_SCALAR * const x = h->x ;
  const VECTOR_SCALAR * const y = h->y ;
  VECTOR_SCALAR tmp = *s ;
  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { tmp += x[i] * y[i] ; }

  *s = tmp ;
}

static void tpi_work_dot_partial_self( TPI_Work * work )
{
  const struct tpi_work_vector * const h =
    (struct tpi_work_vector *) work->info ;

  VECTOR_SCALAR * const s = (VECTOR_SCALAR *) work->reduce ;
  const VECTOR_SCALAR * const x = h->x ;
  VECTOR_SCALAR tmp = *s ;

  int i , iEnd ;

  tpi_work_span( work , h->n , & i , & iEnd );

  for ( ; i < iEnd ; ++i ) { const VECTOR_SCALAR d = x[i] ; tmp += d * d ; }

  *s = tmp ;
}

static void tpi_work_dot_join( TPI_Work * work , const void * src  )
{
  *((VECTOR_SCALAR *) ( work->reduce) ) += *((const VECTOR_SCALAR *) src);
}

static void tpi_work_dot_init( TPI_Work * work )
{
  *((VECTOR_SCALAR *) ( work->reduce) ) = 0 ;
}

VECTOR_SCALAR tpi_dot( int n , const VECTOR_SCALAR * x , const VECTOR_SCALAR * y )
{
  struct tpi_work_vector tmp = { 0.0 , 0.0 , NULL , NULL , NULL , 0 };
  VECTOR_SCALAR result = 0.0 ;
  tmp.x = x ;
  tmp.y = y ;
  tmp.n = n ;
  if ( x != y ) {
    TPI_Run_threads_reduce( tpi_work_dot_partial , & tmp ,
                            tpi_work_dot_join , tpi_work_dot_init ,
                            sizeof(result) , & result );
  }
  else {
    TPI_Run_threads_reduce( tpi_work_dot_partial_self , & tmp ,
                            tpi_work_dot_join , tpi_work_dot_init ,
                            sizeof(result) , & result );
  }
  return result ;
}

/*--------------------------------------------------------------------*/

struct tpi_crs_matrix {
        int      nRow ;
  const int    * A_pc ;
  const int    * A_ia ;
  const MATRIX_SCALAR * A_a ;
  const VECTOR_SCALAR * x ;
        VECTOR_SCALAR * y ;
};

static void tpi_work_crs_matrix_apply( TPI_Work * work )
{
  const struct tpi_crs_matrix * const h =
    (struct tpi_crs_matrix *) work->info ;

  const int   * const A_pc = h->A_pc ;
  const int   * const A_ia = h->A_ia ;
  const MATRIX_SCALAR * const A_a  = h->A_a ;
  const VECTOR_SCALAR * const x = h->x ;

  const int nRow  = h->nRow ;
  const int chunk = ( nRow + work->count - 1 ) / work->count ;

  int row    = chunk * work->rank ;
  int rowEnd = chunk + row ;

  if ( nRow < rowEnd ) { rowEnd = nRow ; }

  {
    const int * const pc_end = A_pc + rowEnd ;
    const int *       pc     = A_pc + row ;
    VECTOR_SCALAR *   y      = h->y + row ;

    for ( ; pc != pc_end ; ++pc , ++y ) {
      const int   *       ia    = A_ia + *pc ;
      const MATRIX_SCALAR *       a     = A_a  + *pc ;
      const MATRIX_SCALAR * const a_end = A_a  + pc[1] ;
      VECTOR_SCALAR tmp = 0 ;
      for ( ; a != a_end ; ++a , ++ia ) {
        tmp += *a * x[ *ia ];
      }
      *y = tmp ;
    }
  }
}

/*--------------------------------------------------------------------*/

void tpi_crs_matrix_apply(
  const int      nRow ,
  const int    * A_pc ,
  const int    * A_ia ,
  const MATRIX_SCALAR * A_a ,
  const VECTOR_SCALAR * x ,
        VECTOR_SCALAR * y )
{
  struct tpi_crs_matrix h = { 0 , NULL , NULL , NULL , NULL , NULL };
  h.nRow = nRow ;
  h.A_pc = A_pc ;
  h.A_ia = A_ia ;
  h.A_a  = A_a ;
  h.x    = x ;
  h.y    = y ;
  TPI_Run_threads( tpi_work_crs_matrix_apply , & h , 0 );
}





////////////////////////////////////////////////////////////////////////////////
// FILE 62/138: tpi_vector.h
// RELATIVE PATH: hpccg/tpi_vector.h
////////////////////////////////////////////////////////////////////////////////


#include <ThreadPool_config.h>

#ifndef tpi_vector_h
#define tpi_vector_h

#define VECTOR_SCALAR float
#define MATRIX_SCALAR float

void tpi_fill( int n , VECTOR_SCALAR alpha , VECTOR_SCALAR * x );

void tpi_scale( int n , const VECTOR_SCALAR alpha , VECTOR_SCALAR * x );

void tpi_copy( int n , const VECTOR_SCALAR * x , VECTOR_SCALAR * y );

void tpi_axpby( int n , VECTOR_SCALAR alpha , const VECTOR_SCALAR * x ,
                        VECTOR_SCALAR beta  ,       VECTOR_SCALAR * y );

VECTOR_SCALAR tpi_dot( int n , const VECTOR_SCALAR * x ,
                               const VECTOR_SCALAR * y );

void tpi_crs_matrix_apply(
  const int             nRow ,
  const int           * A_pc ,
  const int           * A_ia ,
  const MATRIX_SCALAR * A_a ,
  const VECTOR_SCALAR * x ,
        VECTOR_SCALAR * y );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 63/138: test_c_dnax.c
// RELATIVE PATH: test/test_c_dnax.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 *
 *  Multi-array 'axpby'
 */

#include <math.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <TPI.h>

#if defined( HAVE_MPI )
#include <mpi.h>
#endif

int test_c_tpi_dnax( int , int );

int main( int argc , char ** argv )
{
  int num_thread[] = { 1 , 2 , 4 , 6 , 8 , 12 , 16 };
  int num_test = sizeof(num_thread) / sizeof(int);
 
  const int ntrial = 1 < argc ? atoi( argv[1] ) : 2 ;
  int i ;

#if defined( HAVE_MPI )
  int rank ;
 
  MPI_Init( & argc , & argv );
  MPI_Comm_rank( MPI_COMM_WORLD , & rank );
  if ( 0 == rank ) {
#endif


  fprintf( stdout , "\"TESTING Multiarray 'axpby' with: %s\"\n" ,
           TPI_Version() );
 
  for ( i = 0 ; i < num_test ; ++i ) {
    test_c_tpi_dnax( num_thread[i] , ntrial );
  }

#if defined( HAVE_MPI )
  }
  MPI_Finalize();
#endif
 
  return 0 ;
}

/*------------------------------------------------------------------------*/

typedef double SCALAR ;

/*------------------------------------------------------------------------*/

struct TestTPI_DNAX {
  SCALAR * coef ;
  SCALAR * array ;
  unsigned number ;
  unsigned length ;
  unsigned stride ;
  unsigned chunk_length ;
};

/*------------------------------------------------------------------------*/

static
void test_dnax_column( const unsigned num_array , 
                       const unsigned stride ,
                       const unsigned length , 
                       const SCALAR * const coef ,
                       SCALAR * const array )
{
  unsigned i = 0 ;
  for ( ; i < length ; ++i ) {
    SCALAR * const a = array + i ;
    SCALAR tmp = 0 ;
    unsigned j = 0 ;
    for ( ; j < num_array ; ++j ) { tmp += coef[j] * a[ j * stride ] ; }
    a[0] = tmp ;
  }
}

static
void test_dnax_row( const unsigned num_array , 
                    const unsigned stride ,
                    const unsigned length , 
                    const SCALAR * const coef ,
                    SCALAR * const array )
{
  unsigned i = 0 ;
  for ( ; i < length ; ++i ) {
    SCALAR * const a = array + i * stride ;
    SCALAR tmp = 0 ;
    unsigned j = 0 ;
    for ( ; j < num_array ; ++j ) { tmp += coef[j] * a[j] ; }
    a[0] = tmp ;
  }
}

/*------------------------------------------------------------------------*/
/*  The multi-array storage is flat: every array is fully contiguous.
 *  Work corresponds to a span of the array.
 */
static
void test_dnax_flat_work( TPI_Work * work )
{
  const struct TestTPI_DNAX * const info =
    (struct TestTPI_DNAX *) work->info ;

  const unsigned which_chunk = work->rank ;
  const unsigned beg_local   = info->chunk_length * which_chunk ;
  const unsigned max_local   = info->length - beg_local ;
  const unsigned len_local   = info->chunk_length < max_local ?
                               info->chunk_length : max_local ;

  test_dnax_column( info->number ,
                    info->stride ,
                    len_local ,
                    info->coef ,
                    info->array + beg_local );

  return ;
}

/*  The multi-array storage is chunked: each array has a contiguous chunk;
 *  but chunk-subarrays are contiguously grouped.
 */
static
void test_dnax_column_work( TPI_Work * work )
{
  const struct TestTPI_DNAX * const info =
    (struct TestTPI_DNAX *) work->info ;

  const unsigned which_chunk = work->rank ;
  const unsigned beg_local   = info->chunk_length * which_chunk ;
  const unsigned max_local   = info->length - beg_local ;
  const unsigned len_local   = info->chunk_length < max_local ?
                               info->chunk_length : max_local ;

  const unsigned chunk_size = info->chunk_length * info->number ;

  test_dnax_column( info->number ,
                    info->chunk_length ,
                    len_local ,
                    info->coef ,
                    info->array + which_chunk * chunk_size );

  return ;
}

static
void test_dnax_row_work( TPI_Work * work )
{
  const struct TestTPI_DNAX * const info =
    (struct TestTPI_DNAX *) work->info ;

  const unsigned which_chunk = work->rank ;
  const unsigned beg_local   = info->chunk_length * which_chunk ;
  const unsigned max_local   = info->length - beg_local ;
  const unsigned len_local   = info->chunk_length < max_local ?
                               info->chunk_length : max_local ;

  const unsigned chunk_size = info->chunk_length * info->number ;

  test_dnax_row( info->number ,
                 info->number ,
                 len_local ,
                 info->coef ,
                 info->array + which_chunk * chunk_size );

  return ;
}

/*------------------------------------------------------------------------*/
/* Process identical block of allocated memory as a
 * as a flat array, chunked-column, and chunked-row.
 */

static
void test_tpi_dnax_driver( const int nthread ,
                           const unsigned Mflop_target ,
                           const unsigned num_trials ,
                           const unsigned num_test ,
                           const unsigned num_test_array[] ,
                           const unsigned length_array ,
                           const unsigned length_chunk )
{
  const unsigned max_array = num_test_array[ num_test - 1 ];

  const unsigned num_chunk =
    ( length_array + length_chunk - 1 ) / length_chunk ;

  const unsigned stride_array = num_chunk * length_chunk ;
  const unsigned size_alloc   = max_array * stride_array ;

  SCALAR * const coef  = (SCALAR *) malloc( max_array * sizeof(SCALAR) );
  SCALAR * const array = (SCALAR *) malloc( size_alloc * sizeof(SCALAR) );

  struct TestTPI_DNAX data = { NULL , NULL , 0 , 0 , 0 , 0 };

  unsigned i_test , i , j ;

  data.coef = coef ;

  if ( NULL == array ) {
    fprintf(stderr,"allocation failure for %u\n",size_alloc);
    abort();
  }

  for ( i = 0 ; i < max_array ; ++i ) { coef[i] = 0 ; }

  printf("\n\"test_tpi_dnax[%d]( length_array = %u , stride_array = %u )\"\n",
         nthread , length_array , stride_array );
  printf("\"NUMBER OF THREADS\" , %d\n" , nthread );
  printf("\"NUMBER OF CHUNKS\" , %u\n" , num_chunk );
  printf("\"NUMBER OF TRIALS\" , %u \n", num_trials );

  printf("\"TEST\" , \"#ARRAY\" \"DT-MEAN\" , \"DT-STDDEV\" , \"MFLOP-MEAN\" , \"MFLOP-STDDEV\"\n");

  /*----------------------------------------------------------------------*/

  for ( i_test = 0 ; i_test < num_test ; ++i_test ) {
    const unsigned num_array = num_test_array[ i_test ];
    const unsigned num_sets  = max_array / num_array ;

    const double mflop_cycle =
      ((double)( 2 * num_array * length_array )) / 1.0e6 ;

    const unsigned ncycle = 1 + (unsigned)( Mflop_target / mflop_cycle );

    double dt_sum = 0 ;
    double dt_sum_2 = 0 ;

    data.length       = length_array ;
    data.number       = num_array ;
    data.stride       = stride_array ;
    data.chunk_length = length_chunk ;

    for ( i = 0 ; i < size_alloc ; ++i ) { array[i] = 0 ; }

    for ( j = 0 ; j < num_trials ; ++j ) {

      double dt_tmp = TPI_Walltime();
      for ( i = 0 ; i < ncycle ; ++i ) {
        data.array = array + stride_array * num_array * ( i % num_sets );
        TPI_Run( & test_dnax_flat_work , & data , num_chunk , 0 );
      }
      dt_tmp = TPI_Walltime() - dt_tmp ;

      dt_sum += dt_tmp ;
      dt_sum_2 += dt_tmp * dt_tmp ;
    }

    {
      const double dt_mean = dt_sum / num_trials ;
      const double dt_sdev = sqrt( ( num_trials * dt_sum_2 - dt_sum * dt_sum ) / ( num_trials * ( num_trials - 1 ) ) );
      const double mflop_mean = mflop_cycle * ncycle / dt_mean ;
      const double mflop_sdev = mflop_mean * dt_sdev / ( dt_mean + dt_sdev );

      printf("\"FLAT  ARRAY\"  , %6u , %9.5g , %9.3g , %9.5g , %9.3g\n",
             num_array, dt_mean, dt_sdev, mflop_mean, mflop_sdev );
    }
  }

  /*----------------------------------------------------------------------*/

  for ( i_test = 0 ; i_test < num_test ; ++i_test ) {

    const unsigned num_array = num_test_array[ i_test ];
    const unsigned num_sets  = max_array / num_array ;

    const double mflop_cycle =
      ((double)( 2 * num_array * length_array )) / 1.0e6 ;

    const unsigned ncycle = 1 + (unsigned)( Mflop_target / mflop_cycle );

    double dt_sum = 0 ;
    double dt_sum_2 = 0 ;

    data.length       = length_array ;
    data.number       = num_array ;
    data.stride       = stride_array ;
    data.chunk_length = length_chunk ;

    for ( i = 0 ; i < size_alloc ; ++i ) { array[i] = 0 ; }

    for ( j = 0 ; j < num_trials ; ++j ) {

      double dt_tmp = TPI_Walltime();
      for ( i = 0 ; i < ncycle ; ++i ) {
        data.array = array + stride_array * num_array * ( i % num_sets );
        TPI_Run( & test_dnax_column_work , & data , num_chunk , 0 );
      }
      dt_tmp = TPI_Walltime() - dt_tmp ;

      dt_sum += dt_tmp ;
      dt_sum_2 += dt_tmp * dt_tmp ;
    }

    {
      const double dt_mean = dt_sum / num_trials ;
      const double dt_sdev = sqrt( ( num_trials * dt_sum_2 - dt_sum * dt_sum ) / ( num_trials * ( num_trials - 1 ) ) );
      const double mflop_mean = mflop_cycle * ncycle / dt_mean ;
      const double mflop_sdev = mflop_mean * dt_sdev / ( dt_mean + dt_sdev );

      printf("\"CHUNK COLUMN\" , %6u , %9.5g , %9.3g , %9.5g , %9.3g\n",
             num_array, dt_mean, dt_sdev, mflop_mean, mflop_sdev );
    }
  }

  /*----------------------------------------------------------------------*/

  for ( i_test = 0 ; i_test < num_test ; ++i_test ) {

    const unsigned num_array = num_test_array[ i_test ];
    const unsigned num_sets  = max_array / num_array ;

    const double mflop_cycle =
      ((double)( 2 * num_array * length_array )) / 1.0e6 ;

    const unsigned ncycle = 1 + (unsigned)( Mflop_target / mflop_cycle );

    double dt_sum = 0 ;
    double dt_sum_2 = 0 ;

    data.length       = length_array ;
    data.number       = num_array ;
    data.stride       = stride_array ;
    data.chunk_length = length_chunk ;

    for ( i = 0 ; i < size_alloc ; ++i ) { array[i] = 0 ; }

    for ( j = 0 ; j < num_trials ; ++j ) {

      double dt_tmp = TPI_Walltime();

      for ( i = 0 ; i < ncycle ; ++i ) {
        data.array = array + stride_array * num_array * ( i % num_sets );
        TPI_Run( & test_dnax_row_work , & data , num_chunk , 0 );
      }
      dt_tmp = TPI_Walltime() - dt_tmp ;

      dt_sum += dt_tmp ;
      dt_sum_2 += dt_tmp * dt_tmp ;
    }

    {
      const double dt_mean = dt_sum / num_trials ;
      const double dt_sdev = sqrt( ( num_trials * dt_sum_2 - dt_sum * dt_sum ) / ( num_trials * ( num_trials - 1 ) ) );
      const double mflop_mean = mflop_cycle * ncycle / dt_mean ;
      const double mflop_sdev = mflop_mean * dt_sdev / ( dt_mean + dt_sdev );

      printf("\"CHUNK ROW\"    , %6u , %9.5g , %9.3g , %9.5g , %9.3g\n",
             num_array, dt_mean, dt_sdev, mflop_mean, mflop_sdev );
    }
  }

  /*----------------------------------------------------------------------*/

  free( array );
  free( coef );
}

/*------------------------------------------------------------------------*/

int test_c_tpi_dnax( int nthread , int ntrial )
{
  const unsigned Mflop_target = 10 ;
  const unsigned num_array[6] = { 2 , 5 , 10 , 20 , 50 , 100 };
  const unsigned ntest = sizeof(num_array) / sizeof(unsigned);

  if ( ntrial <= 0 ) { ntrial = 7 ; }

  TPI_Init( nthread );

  test_tpi_dnax_driver( nthread ,
                        Mflop_target * nthread ,
                        ntrial    /* number trials */ ,
                        ntest     /* number of tests */ ,
                        num_array /* number of arrays for each test */ ,
                        1e6       /* array computation length */ ,
                        1000      /* chunk length */ );

  TPI_Finalize();

  return 0 ;
}






////////////////////////////////////////////////////////////////////////////////
// FILE 64/138: test_mpi_sum.c
// RELATIVE PATH: test/test_mpi_sum.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <TPI.h>
#include <ThreadPool_config.h>

int rand_r( unsigned int * );

/*--------------------------------------------------------------------*/

#if defined(HAVE_MPI)

#include <mpi.h>

typedef MPI_Comm COMM ;

#else

typedef int COMM ;

#endif

static int comm_size( COMM );
static int comm_rank( COMM );
static void comm_reduce_dmax( COMM , double * );
static void comm_reduce_dsum( COMM , double * );
static void comm_reduce_d4_sum( COMM , double * );

/*--------------------------------------------------------------------*/

static void my_span( const unsigned count , const unsigned rank ,
                     const unsigned size ,
                     unsigned * begin , unsigned * length )
{
  const unsigned int max = ( size + count - 1 ) / count ;
  const unsigned int end = size - max * ( count - ( rank + 1 ) );
  if ( rank ) {
    *begin  = end - max ;
    *length = max ;
  }
  else {
    *begin  = 0 ;
    *length = end ;
  }
}

/*--------------------------------------------------------------------*/

#define LESS_ABS( X , Y )	( ( X < 0 ? -X : X ) < ( Y < 0 ? -Y : Y ) )

static void d2_add_d( double v[] , const double a )
{
  const int AltV = a < 0 ? ( - a < ( v[0] < 0 ? - v[0] : v[0] ) )
                         : (   a < ( v[0] < 0 ? - v[0] : v[0] ) );

  const double VpA = v[0] + a ;

  v[1] += AltV ? ( a - ( VpA - v[0] ) ) : ( v[0] - ( VpA - a ) );
  v[0]  = VpA + v[1] ;
  v[1] += VpA - v[0] ;
}

void d4_dot( double v[] , unsigned n , const double * x , const double * y )
{
  double * pos = v ;
  double * neg = v + 2 ;
  const double * const x_end = x + n ;
  for ( ; x < x_end ; ++x , ++y ) {
    const double a = *x * *y ;
    if ( a < 0 ) { d2_add_d( neg , a ); }
    else         { d2_add_d( pos , a ); }
  }
}

double ddot( unsigned n , const double * x , const double * y )
{
  double val = 0 ;
  const double * const x_end = x + n ;
  for ( ; x < x_end ; ++x , ++y ) { val += *x * *y ; }
  return val ;
}

/*--------------------------------------------------------------------*/

struct TaskXY {
  unsigned int   nreduce ;
  unsigned int   n ;
  const double * x ;
  const double * y ;
};

static
void reduce_init( TPI_Work * work )
{
  struct TaskXY * const info = (struct TaskXY *) work->info ;
  double        * const dst  = (double *)        work->reduce ;

  if ( info->nreduce == 4 ) {
    dst[0] = 0 ;
    dst[1] = 0 ;
    dst[2] = 0 ;
    dst[3] = 0 ;
  }
  else if ( info->nreduce == 1 ) {
    dst[0] = 0 ;
  }
}

static
void reduce_join( TPI_Work * work , const void * arg_src )
{
  struct TaskXY * const info = (struct TaskXY *) work->info ;
  double        * const dst  = (double *)        work->reduce ;
  const double  * const src  = (const double *)  arg_src ;

  if ( info->nreduce == 4 ) {
    d2_add_d( dst ,     src[0] );
    d2_add_d( dst ,     src[1] );
    d2_add_d( dst + 2 , src[2] );
    d2_add_d( dst + 2 , src[3] );
  }
  else if ( info->nreduce == 1 ) {
    dst[0] += src[0] ;
  }
}

/*--------------------------------------------------------------------*/

static
void work_d4_dot_tp( TPI_Work * work )
{
  struct TaskXY * const info = (struct TaskXY *) work->info ;
  double        * const dst  = (double *)        work->reduce ;

  unsigned int begin , length ;

  my_span( work->count , work->rank , info->n , & begin , & length );

  d4_dot( dst , length , info->x + begin , info->y + begin );
}

double d4_dot_tp( COMM comm, unsigned nwork, unsigned n,
                  const double * x, const double * y )
{
  struct TaskXY info = { 4 , 0 , NULL , NULL };
  double result[4] = { 0 , 0 , 0 , 0 };
  info.n = n ;
  info.x = x ;
  info.y = y ;

  if ( nwork ) {
    TPI_Run_reduce( work_d4_dot_tp , & info , nwork ,
                    reduce_join, reduce_init, sizeof(result) , result );
  }
  else {
    TPI_Run_threads_reduce( work_d4_dot_tp , & info ,
                            reduce_join, reduce_init, sizeof(result), result);
  }

  comm_reduce_d4_sum( comm , result );

  d2_add_d( result , result[2] );
  d2_add_d( result , result[3] );

  return result[0] ;
}

static
void task_ddot_tp( TPI_Work * work )
{
  struct TaskXY * const info = (struct TaskXY *) work->info ;
  double        * const dst  = (double *) work->reduce ;
  unsigned int begin , length ;

  my_span( work->count , work->rank , info->n , & begin , & length );

  *dst += ddot( length , info->x + begin , info->y + begin );

  return ;
}

double ddot_tp( COMM comm, unsigned nwork, unsigned n,
                const double * x, const double * y )
{
  struct TaskXY info = { 1 , 0 , NULL , NULL };
  double result = 0 ;
  info.n = n ;
  info.x = x ;
  info.y = y ;

  if ( nwork ) {
    TPI_Run_reduce( task_ddot_tp , & info , nwork ,
                    reduce_join, reduce_init, sizeof(result), & result);
  }
  else {
    TPI_Run_threads_reduce( task_ddot_tp , & info ,
                            reduce_join, reduce_init, sizeof(result), & result);
  }

  comm_reduce_dsum( comm , & result );

  return result ;
}

/*--------------------------------------------------------------------*/

void dfill_rand( unsigned seed , unsigned n , double * x , double mag )
{
  const double scale = 2.0 * mag / (double) RAND_MAX ;
  double * const xe = x + n ;
  for ( ; xe != x ; ++x , ++seed ) {
    unsigned s = seed ;
    *x = scale * ((double) rand_r( & s )) - mag ;
  }
}

struct FillWork {
  double   mag ;
  double * beg ;
  unsigned length ;
  unsigned seed ;
};

static void task_dfill_rand( TPI_Work * work )
{
  struct FillWork * const w = (struct FillWork *) work->info ;

  unsigned int begin , length ;

  my_span( work->count, work->rank, w->length, & begin , & length );

  dfill_rand( w->seed + begin , length , w->beg + begin , w->mag );
}

void dfill_rand_tp( unsigned nblock , unsigned seed ,
                    unsigned n , double * x , double mag )
{
  struct FillWork data ;
  data.mag    = mag ;
  data.beg    = x ;
  data.length = n ;
  data.seed   = seed ;
  if ( nblock ) {
    const int nwork = ( n + nblock - 1 ) / nblock ;
    TPI_Run( & task_dfill_rand , & data , nwork , 0 );
  }
  else {
    TPI_Run_threads( & task_dfill_rand , & data , 0 );
  }
}

/*--------------------------------------------------------------------*/

static
void test_ddot_performance(
  COMM comm ,
  const int nthreads ,
  const int nblock ,
  const unsigned int num_trials ,
  const unsigned int num_tests ,
  const unsigned int length_array[]  /* Global array length for each test */ ,
  const double   mag )
{
  const unsigned int ddot_flop   = 2 ;  /* 1 mult, 1 sum */
  const unsigned int d4_dot_flop = 12 ; /* 1 mult, 7 sum, 4 compare */

  const unsigned int p_rank = comm_rank( comm );
  const unsigned int p_size = comm_size( comm );

  const unsigned int max_array = length_array[ num_tests - 1 ];

  unsigned int local_max_size = 0 ;
  unsigned int i_test ;

  TPI_Init( nthreads );

  if ( 0 == p_rank ) {
    fprintf(stdout,"\n\"DDOT and D4DOT Performance testing\"\n");
    fprintf(stdout,"\"MPI size = %u , TPI size = %d , BlockSize = %d , #Trials = %u\"\n",p_size,nthreads,nblock,num_trials);
    fprintf(stdout,"\"TEST\" , \"LENGTH\" , \"#CYCLE\" , \"DT-MEAN\" , \"DT-STDDEV\" , \"MFLOP-MEAN\" , \"MFLOP-STDDEV\"\n");
  }

  for ( i_test = 0 ; i_test < num_tests ; ++i_test ) {
    const unsigned length = length_array[ i_test ]; /* Global */
    const unsigned ncycle = 2 * max_array / length ;
    const unsigned local_max = ncycle * ( ( length + p_size - 1 ) / p_size );
    if ( local_max_size < local_max ) { local_max_size = local_max ; }
  }

  {
    double * const x = (double*) malloc(local_max_size * 2 * sizeof(double));
    double * const y = x + local_max_size ;

    unsigned int i , j ;

    dfill_rand_tp( nblock, 0,              local_max_size, x, mag );
    dfill_rand_tp( nblock, local_max_size, local_max_size, y, mag );

    for ( i_test = 0 ; i_test < num_tests ; ++i_test ) {
      const unsigned length = length_array[ i_test ]; /* Global */
      const unsigned ncycle = 2 * max_array / length ;

      unsigned int local_begin , local_length , local_nwork ;

      double dt_sum = 0.0 ;
      double dt_sum_2 = 0.0 ;

      my_span( p_size, p_rank, length, & local_begin , & local_length );

      local_nwork = nblock ? ( local_length + nblock - 1 ) / nblock : 0 ;

      /*--------------------------------------------------------------*/

      for ( i = 0 ; i < num_trials ; ++i ) {
        double dt = TPI_Walltime();
        for ( j = 0 ; j < ncycle ; ++j ) {
            ddot_tp( comm, local_nwork, local_length,
                     x + j * local_length ,
                     y + j * local_length );
        }
        dt = TPI_Walltime() - dt ;
        comm_reduce_dmax( comm , & dt );
        dt_sum   += dt ;
        dt_sum_2 += dt * dt ;
      }

      if ( 0 == p_rank ) {
        const double mflop = ((double)( ddot_flop * length * ncycle ) ) / ((double) 1e6 );

        const double dt_mean = dt_sum / num_trials ;
        const double dt_sdev = sqrt( ( num_trials * dt_sum_2 - dt_sum * dt_sum ) /
                                     ( num_trials * ( num_trials - 1 ) ) );
        const double mflop_mean = mflop / dt_mean ;
        const double mflop_sdev = mflop_mean * dt_sdev / ( dt_mean + dt_sdev );

        fprintf(stdout,"\"DDOT\"  , %8u , %8u , %9.5g , %9.5g , %9.5g , %9.5g\n",
                length, ncycle, dt_mean, dt_sdev, mflop_mean, mflop_sdev );
        fflush(stdout);
      }
    }

    for ( i_test = 0 ; i_test < num_tests ; ++i_test ) {
      const unsigned length = length_array[ i_test ]; /* Global */
      const unsigned ncycle = 2 * max_array / length ;

      unsigned int local_begin , local_length , local_nwork ;

      double dt_sum = 0 ;
      double dt_sum_2 = 0 ;

      my_span( p_size, p_rank, length, & local_begin , & local_length );

      local_nwork = nblock ? ( local_length + nblock - 1 ) / nblock : 0 ;

      /*--------------------------------------------------------------*/

      for ( i = 0 ; i < num_trials ; ++i ) {
        double dt = TPI_Walltime();
        for ( j = 0 ; j < ncycle ; ++j ) {
            d4_dot_tp( comm, local_nwork, local_length,
                       x + j * local_length ,
                       y + j * local_length );
        }
        dt = TPI_Walltime() - dt ;
        comm_reduce_dmax( comm , & dt );
        dt_sum   += dt ;
        dt_sum_2 += dt * dt ;
      }

      if ( 0 == p_rank ) {
        const double mflop = ((double)( d4_dot_flop * length * ncycle ) ) / ((double) 1e6 );

        const double dt_mean = dt_sum / num_trials ;
        const double dt_sdev = sqrt( ( num_trials * dt_sum_2 - dt_sum * dt_sum ) /
                                     ( num_trials * ( num_trials - 1 ) ) );
        const double mflop_mean = mflop / dt_mean ;
        const double mflop_sdev = mflop_mean * dt_sdev / ( dt_mean + dt_sdev );

        fprintf(stdout,"\"D4DOT\" , %8u , %8u , %9.5g , %9.5g , %9.5g , %9.5g\n",
                length, ncycle, dt_mean, dt_sdev, mflop_mean, mflop_sdev );
        fflush(stdout);
      }
    }

    /*--------------------------------------------------------------*/

    free( x );
  }

  TPI_Finalize();

  return ;
}

/*--------------------------------------------------------------------*/

static
void test_ddot_accuracy(
  COMM comm ,
  const int nthreads ,
  const int nblock ,
  const unsigned int num_tests ,
  const unsigned int length_array[]  /* Global array length for each test */ ,
  const double   mag )
{
  const unsigned int p_rank = comm_rank( comm );
  const unsigned int p_size = comm_size( comm );

  const unsigned int max_array = length_array[ num_tests - 1 ];
  const unsigned int local_max_size = ( max_array + p_size - 1 ) / p_size ;

  unsigned int i_test ;

  TPI_Init( nthreads );

  if ( 0 == p_rank ) {
    fprintf(stdout,"\n\"DDOT and D4DOT Accuracy testing\"\n");
    fprintf(stdout,"\"MPI size = %u , TPI size = %d , BlockSize = %d\"\n",p_size,nthreads,nblock);
    fprintf(stdout,"\"TEST\" , \"LENGTH\" , \"VALUE\"\n");
  }

  {
    double * const x = (double*) malloc(local_max_size * 2 * sizeof(double));
    double * const y = x + local_max_size ;

    for ( i_test = 0 ; i_test < num_tests ; ++i_test ) {
      const unsigned length      = length_array[ i_test ]; /* Global */
      const unsigned length_half = length / 2 ;

      unsigned local_begin , local_length , local_nwork ;

      double val_ddot ;

      my_span( p_size, p_rank, length, & local_begin , & local_length );

      local_nwork = nblock ? ( local_length + nblock - 1 ) / nblock : 0 ;

      /*--------------------------------------------------------------*/

      if ( local_begin < length_half ) {
        const unsigned len = local_length < length_half - local_begin
                           ? local_length : length_half - local_begin ;

        dfill_rand_tp( nblock,          local_begin, len, x, mag );
        dfill_rand_tp( nblock, length + local_begin, len, y, mag );
      }

      if ( length_half < local_begin + local_length ) {
        const unsigned beg = length_half > local_begin
                           ? length_half : local_begin ;
        const unsigned off = beg - local_begin ;
        const unsigned len = local_length - off ;

        dfill_rand_tp( nblock,          beg - length_half, len, x + off, mag );
        dfill_rand_tp( nblock, length + beg - length_half, len, y + off, - mag );
      }

      /*--------------------------------------------------------------*/

      val_ddot = ddot_tp( comm, local_nwork, local_length, x, y );

      if ( 0 == p_rank ) {
        fprintf(stdout,"\"DDOT\"  , %8u , %9.3g\n", length , val_ddot );
        fflush(stdout);
      }
    }

    for ( i_test = 0 ; i_test < num_tests ; ++i_test ) {
      const unsigned length      = length_array[ i_test ]; /* Global */
      const unsigned length_half = length / 2 ;

      unsigned local_begin , local_length , local_nwork ;

      double val_d4_dot ;

      my_span( p_size, p_rank, length, & local_begin , & local_length );

      local_nwork = nblock ? ( local_length + nblock - 1 ) / nblock : 0 ;

      /*--------------------------------------------------------------*/

      if ( local_begin < length_half ) {
        const unsigned len = local_length < length_half - local_begin
                           ? local_length : length_half - local_begin ;

        dfill_rand_tp( nblock,          local_begin, len, x, mag );
        dfill_rand_tp( nblock, length + local_begin, len, y, mag );
      }

      if ( length_half < local_begin + local_length ) {
        const unsigned beg = length_half > local_begin
                           ? length_half : local_begin ;
        const unsigned off = beg - local_begin ;
        const unsigned len = local_length - off ;

        dfill_rand_tp( nblock,          beg - length_half, len, x + off, mag );
        dfill_rand_tp( nblock, length + beg - length_half, len, y + off, - mag );
      }

      /*--------------------------------------------------------------*/

      val_d4_dot = d4_dot_tp( comm, local_nwork, local_length, x , y );

      if ( 0 == p_rank ) {
        fprintf(stdout,"\"DDOT\"  , %8u , %9.3g\n", length , val_d4_dot );
        fflush(stdout);
      }
    }

    /*--------------------------------------------------------------*/

    free( x );
  }

  TPI_Finalize();

  return ;
}

/*--------------------------------------------------------------------*/

const unsigned test_lengths[] = 
  { 1e4 , 2e4 , 5e4 ,
    1e5 , 2e5 , 5e5 ,
    1e6 , 2e6 , 5e6 , 1e7 };

const unsigned test_count = sizeof(test_lengths) / sizeof(unsigned);
const unsigned nblock = 2500 ;

const double test_mag = 1e4 ;

static void test_performance(
  COMM comm , const int test_thread_count , const int test_thread[] )
{
  const unsigned num_trials = 11 ;

  int i ;

  for ( i = 0 ; i < test_thread_count ; ++i ) {

    test_ddot_performance( comm , test_thread[i] , nblock,
                           num_trials , test_count , test_lengths , test_mag );

    test_ddot_performance( comm , test_thread[i] , 0,
                           num_trials , test_count , test_lengths , test_mag );
  }
}

static void test_accuracy(
  COMM comm , const int test_thread_count , const int test_thread[] ,
              unsigned test_do )
{
  int i ;

  if ( test_count < test_do ) { test_do = test_count ; }

  for ( i = 0 ; i < test_thread_count ; ++i ) {

    test_ddot_accuracy( comm, test_thread[i], nblock,
                        test_do, test_lengths, test_mag );

    test_ddot_accuracy( comm, test_thread[i], 0,
                        test_do, test_lengths, test_mag );
  }
}

/*--------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

#define TEST_THREAD_MAX 128

#if defined(HAVE_MPI)

int main( int argc , char **argv )
{
  int nthread[ TEST_THREAD_MAX ];
  int i ;

  MPI_Init( & argc , & argv );

  for ( i = 0 ; i < TEST_THREAD_MAX ; ++i ) { nthread[i] = 0 ; }

  if ( 0 == comm_rank( MPI_COMM_WORLD ) ) {
    if ( 1 < argc && argc < TEST_THREAD_MAX ) {
      nthread[0] = 1 ;
      nthread[1] = argc - 1 ;
      for ( i = 1 ; i < argc ; ++i ) { nthread[i+1] = atoi( argv[i] ); }
    }
    else {
      nthread[0] = 0 ;
      nthread[1] = 1 ;
      nthread[2] = 1 ;
    }
  }

  MPI_Bcast( nthread , TEST_THREAD_MAX , MPI_INT , 0 , MPI_COMM_WORLD );

  if ( nthread[0] ) {
    test_accuracy(    MPI_COMM_WORLD , nthread[1] , nthread + 2 , test_count );
    test_performance( MPI_COMM_WORLD , nthread[1] , nthread + 2 );
  }
  else {
    test_accuracy(    MPI_COMM_WORLD , nthread[1] , nthread + 2 , 3 );
  }

  MPI_Finalize();

  return 0 ;
}

static int comm_size( COMM comm )
{
  int size = 0 ;
  MPI_Comm_size( comm , & size );
  return size ;
}

static int comm_rank( COMM comm )
{
  int rank = 0 ;
  MPI_Comm_rank( comm , & rank );
  return rank ;
}

static void comm_reduce_dmax( COMM comm , double * val )
{
  double tmp ;
  if ( MPI_SUCCESS ==
       MPI_Allreduce( val , & tmp , 1 , MPI_DOUBLE , MPI_MAX , comm ) ) {
    *val = tmp ;
  }
  else {
    *val = 0 ;
  }
}

static void comm_reduce_dsum( COMM comm , double * val )
{
  double tmp ;
  if ( MPI_SUCCESS ==
       MPI_Allreduce( val , & tmp , 1 , MPI_DOUBLE , MPI_SUM , comm ) ) {
    *val = tmp ;
  }
  else {
    *val = 0 ;
  }
}

static void comm_reduce_d4_op( void * argin ,
                               void * argout ,
                               int * n ,
                               MPI_Datatype * d )
{
  if ( d && n && *n == 4 ) {
    double * const in  = (double*) argin ;
    double * const out = (double*) argout ;
    d2_add_d( out ,     in[0] );
    d2_add_d( out ,     in[1] );
    d2_add_d( out + 2 , in[2] );
    d2_add_d( out + 2 , in[3] );
  }
  return ; 
}

static void comm_reduce_d4_sum( COMM comm , double * val )
{
  double tmp[4] ;
  MPI_Op mpi_op = MPI_OP_NULL ;

  /* Use Reduce->Bcast instead of Allreduce due to a bug with the SUN MPI. */

  MPI_Op_create( comm_reduce_d4_op , 0 , & mpi_op );
  MPI_Reduce( val , tmp , 4 , MPI_DOUBLE , mpi_op , 0 , comm );
  MPI_Bcast(        tmp , 4 , MPI_DOUBLE ,          0 , comm );
  MPI_Op_free( & mpi_op );

  val[0] = tmp[0] ;
  val[1] = tmp[1] ;
  val[2] = tmp[2] ;
  val[3] = tmp[3] ;
}

#else

int main( int argc , char **argv )
{
  int nthread[ TEST_THREAD_MAX ];
  int i ;

  for ( i = 0 ; i < TEST_THREAD_MAX ; ++i ) { nthread[i] = 0 ; }

  if ( 1 < argc && argc < TEST_THREAD_MAX ) {
    nthread[0] = 1 ;
    nthread[1] = argc - 1 ;
    for ( i = 1 ; i < argc ; ++i ) { nthread[i+1] = atoi( argv[i] ); }
  }
  else {
    nthread[0] = 0 ;
    nthread[1] = 4 ;
    nthread[2] = 1 ;
    nthread[3] = 2 ;
    nthread[4] = 4 ;
    nthread[5] = 8 ;
  }

  if ( nthread[0] ) {
    test_accuracy(    0 , nthread[1] , nthread + 2 , test_count );
    test_performance( 0 , nthread[1] , nthread + 2 );
  }
  else {
    test_accuracy(    0 , nthread[1] , nthread + 2 , 3 );
  }

  return 0 ;
}

static int comm_size( COMM comm ) { return comm ? -1 : 1 ; }
static int comm_rank( COMM comm ) { return comm ? -1 : 0 ; }
static void comm_reduce_dmax( COMM comm , double * val )
{
  if ( comm ) { *val = 0 ; }
  return ;
}
static void comm_reduce_dsum( COMM comm , double * val )
{
  if ( comm ) { *val = 0 ; }
  return ;
}
static void comm_reduce_d4_sum( COMM comm , double * val )
{
  if ( comm ) { val[0] = val[1] = val[2] = val[3] = 0 ; }
  return ;
}

#endif

/*--------------------------------------------------------------------*/




////////////////////////////////////////////////////////////////////////////////
// FILE 65/138: test_pthreads.c
// RELATIVE PATH: test/test_pthreads.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <TPI.h>

/*------------------------------------------------------------------------*/
/* Test various ways of controling worker threads */

typedef struct TestPthreads_struct {
  pthread_mutex_t  m_lock ;
  pthread_cond_t   m_cond ;
  int              m_thread_rank ;
  int              m_thread_count ;
} TestPthreads ;

/*------------------------------------------------------------------------*/
/*------------------------------------------------------------------------*/

static void * test_driver( void * arg )
{
  TestPthreads * const data = (TestPthreads*) arg ;
  TestPthreads * const root = data - data->m_thread_rank ;

  /*------------------------------*/
  /* Initializing */

  pthread_mutex_lock(   & data->m_lock );

  pthread_mutex_lock(   & root->m_lock );
  pthread_cond_signal(  & root->m_cond );
  pthread_mutex_unlock( & root->m_lock );

  /*------------------------------*/

  while ( data->m_thread_rank ) { 
    pthread_cond_wait( & data->m_cond , & data->m_lock );
  } 
  pthread_mutex_unlock( & data->m_lock );

  /*------------------------------*/
  /* Terminating */

  pthread_mutex_lock( & root->m_lock );
  if ( 0 == --( root->m_thread_count ) ) {
    pthread_cond_signal( & root->m_cond );
  }
  pthread_mutex_unlock( & root->m_lock );

  return NULL ;
}


static void test_run( pthread_attr_t * const thread_attr ,
                      const int number_threads ,
                      const int number_trials ,
                      const int number_loops ,
                      double * const dt_start_stop ,
                      double * const dt_loop )
{
  TestPthreads data[ number_threads ];
  double dt_total ;
  double dt_run = 0 ;
  int j ;

  dt_total = TPI_Walltime();

  for ( j = 0 ; j < number_trials ; ++j ) {
    int i ;

    for ( i = 0 ; i < number_threads ; ++i ) {
      pthread_cond_init( & data[i].m_cond , NULL );
      pthread_mutex_init( & data[i].m_lock , NULL );
      data[i].m_thread_rank = i ;
      data[i].m_thread_count = number_threads ;
    }

    pthread_mutex_lock( & data->m_lock );

    for ( i = 1 ; i < number_threads ; ++i ) {
      pthread_t pt ;
      pthread_create( & pt, thread_attr, & test_driver , data + i );
      pthread_cond_wait( & data->m_cond , & data->m_lock );
      pthread_mutex_lock( & data[i].m_lock );
    }

    /* Running */

    {
      double dt = TPI_Walltime();
      int k ;

      for ( k = 1 ; k < number_loops ; ++k ) {
        for ( i = 1 ; i < number_threads ; ++i ) {
          pthread_cond_signal(  & data[i].m_cond );
          pthread_mutex_unlock( & data[i].m_lock );
        }

        /* Work goes here */

        for ( i = 1 ; i < number_threads ; ++i ) {
          pthread_mutex_lock( & data[i].m_lock );
        }
      }

      dt_run += TPI_Walltime() - dt ;
    }

    /* Termination */

    --( data->m_thread_count );

    if ( data->m_thread_count ) {
      for ( i = 1 ; i < number_threads ; ++i ) {
        data[i].m_thread_rank = 0 ;
        pthread_cond_signal(  & data[i].m_cond );
        pthread_mutex_unlock( & data[i].m_lock );
      }

      pthread_cond_wait( & data->m_cond , & data->m_lock );
    }

    pthread_mutex_unlock( & data->m_lock );

    for ( i = 0 ; i < number_threads ; ++i ) {
      pthread_cond_destroy( & data[i].m_cond );
      pthread_mutex_destroy( & data[i].m_lock );
    }
  }

  dt_total = TPI_Walltime() - dt_total ;

  *dt_loop       = 1.0e6 * dt_run / (double) ( number_trials * number_loops );
  *dt_start_stop = 1.0e6 * ( dt_total - dt_run ) / (double) number_trials ;
}

/*------------------------------------------------------------------------*/
/*------------------------------------------------------------------------*/

static double test_mutex_init_destroy( const int number )
{
  pthread_mutex_t mutex ;
  double dt ;
  int i ;
  dt = TPI_Walltime();
  for ( i = 0 ; i < number ; ++i ) {
    pthread_mutex_init( & mutex , NULL );
    pthread_mutex_destroy( & mutex );
  }
  dt = ( TPI_Walltime() - dt ) / (double) number ;
  return dt ;
}

static double test_mutex_lock_unlock( const int number )
{
  pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER ;
  double dt ;
  int i ;

  dt = TPI_Walltime();
  for ( i = 0 ; i < number ; ++i ) {
    pthread_mutex_lock( & mutex );
    pthread_mutex_unlock( & mutex );
  }
  dt = ( TPI_Walltime() - dt ) / (double) number ;

  pthread_mutex_destroy( & mutex );
  return dt ;
}

/*------------------------------------------------------------------------*/

void test_pthreads_performance( int n_test , int * n_concurrent )
{
  const int n_mutex = 1e4 /* 1e8 */ ;
  const int n_trial = 1e2 /* 1e4 */ ;
  const int n_loop  = 1e3 /* 1e4 */ ;

  {
    const double dt = 1e6 * test_mutex_init_destroy( n_mutex );
    fprintf(stdout,"\n\"test pthreads mutex init/destroy (microsec)\" , %g\n",dt);
  }

  {
    const double dt = 1e6 * test_mutex_lock_unlock( n_mutex );
    fprintf(stdout,"\n\"test pthreads mutex lock/unlock (microsec)\" , %g\n",dt);
  }

  /*------------------------------------------------------------------*/

  {
    int i ;

    pthread_attr_t thread_attr ;

    fprintf(stdout,"\n\"test pthreads SCOPE_SYSTEM run-blocking\"\n");
    fprintf(stdout,"\"#Threads\" , \"#Spawned\" \"Spawn (microsec)\" , \"Loop (microsec)\"\n");

    pthread_attr_init( & thread_attr );
    pthread_attr_setscope(       & thread_attr, PTHREAD_SCOPE_SYSTEM );
    pthread_attr_setdetachstate( & thread_attr, PTHREAD_CREATE_DETACHED );

    for ( i = 0 ; i < n_test ; ++i ) {
      const int nthread = n_concurrent[i] ;
      double dt_start_stop , dt_loop ;

      test_run( & thread_attr, nthread, n_trial, n_loop,
                & dt_start_stop , & dt_loop );

      fprintf( stdout, "%d , %d , %g , %g\n",
               nthread , nthread - 1 , dt_start_stop , dt_loop );
      fflush( stdout );
    }

    pthread_attr_destroy( & thread_attr );
  }

  /*------------------------------------------------------------------*/

  {
    int i ;

    pthread_attr_t thread_attr ;

    fprintf(stdout,"\n\"test pthreads SCOPE_PROCESS run-blocking\"\n");
    fprintf(stdout,"\"#Threads\" , \"#Spawned\" \"Spawn (microsec)\" , \"Loop (microsec)\"\n");

    pthread_attr_init( & thread_attr );
    pthread_attr_setscope(       & thread_attr, PTHREAD_SCOPE_PROCESS );
    pthread_attr_setdetachstate( & thread_attr, PTHREAD_CREATE_DETACHED );

    for ( i = 0 ; i < n_test ; ++i ) {
      const int nthread = n_concurrent[i] ;
      double dt_start_stop , dt_loop ;

      test_run( & thread_attr, nthread, n_trial, n_loop,
                & dt_start_stop , & dt_loop );

      fprintf( stdout, "%d , %d , %g , %g\n",
               nthread , nthread - 1 , dt_start_stop , dt_loop );
      fflush( stdout );
    }

    pthread_attr_destroy( & thread_attr );
  }

  /*------------------------------------------------------------------*/

  fflush( stdout );
}

/*------------------------------------------------------------------------*/





////////////////////////////////////////////////////////////////////////////////
// FILE 66/138: test_tpi.cpp
// RELATIVE PATH: test/test_tpi.cpp
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

#include <stdexcept>
#include <iostream>
#include <TPI.hpp>

/*------------------------------------------------------------------------*/
/*--------------------------------------------------------------------*/

template<unsigned N> class TEST ;

template<unsigned N>
class TEST {
public:
  int m_flag[N] ;
  ~TEST() {}
  TEST();
  void flag( TPI::Work & );
  void verify();
private:
  TEST( const TEST & );
  TEST & operator = ( const TEST & );
};

template<unsigned N>
TEST<N>::TEST()
{
  for ( unsigned i = 0 ; i < N ; ++i ) { m_flag[i] = 0 ; }
}

template<unsigned N>
void TEST<N>::flag( TPI::Work & work )
{
  static const char method[] = "TEST::flag" ;
  if ( work.count != (int) N ) {
    std::cerr << method
              << "<" << N << "> count(" << work.count << ") failed"
              << std::endl ;
    throw std::exception();
  }
  m_flag[ work.rank ] = 1 ;
}

template<unsigned N>
void TEST<N>::verify()
{
  static const char method[] = "TEST::verify" ;

  for ( unsigned i = 0 ; i < N ; ++i ) {
    if ( ! m_flag[i] ) {
      std::cerr << method
                << "<" << N << "> m_flag[" << i << "] failed"
                << std::endl ;
      throw std::exception();
    }
    else {
      m_flag[i] = 0 ;
    }
  }
}

void test_tpi_cpp( int np )
{
  TEST<1> test_1 ;
  TEST<2> test_2 ;
  TEST<4> test_4 ;
  TEST<8> test_8 ;
  TEST<16> test_16 ;

  TPI::Init( np );

  TPI::Run( test_1 , & TEST<1>::flag , 1 );
  TPI::Run( test_2 , & TEST<2>::flag , 2 );
  TPI::Run( test_4 , & TEST<4>::flag , 4 );
  TPI::Run( test_8 , & TEST<8>::flag , 8 );
  TPI::Run( test_16 , & TEST<16>::flag , 16 );

  test_1.verify();
  test_2.verify();
  test_4.verify();
  test_8.verify();
  test_16.verify();

  TPI::Finalize();
}

int main( int argc , char ** argv )
{
  if ( argc ) { std::cout << argv[0] ; }
  else        { std::cout << "test" ; }
  test_tpi_cpp(1); std::cout << " 1 " ;
  test_tpi_cpp(2); std::cout << " 2 " ;
  test_tpi_cpp(4); std::cout << " 4 " ;
  test_tpi_cpp(8); std::cout << " 8 " ;
  test_tpi_cpp(16); std::cout << " 16 " ;
  std::cout << " passed" << std::endl ;
  return 0 ;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 67/138: test_tpi_unit.c
// RELATIVE PATH: test/test_tpi_unit.c
////////////////////////////////////////////////////////////////////////////////

/*------------------------------------------------------------------------*/
/*                    TPI: Thread Pool Interface                          */
/*                Copyright (2008) Sandia Corporation                     */
/*                                                                        */
/*  Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive   */
/*  license for use of this work by or on behalf of the U.S. Government.  */
/*                                                                        */
/*  This library is free software; you can redistribute it and/or modify  */
/*  it under the terms of the GNU Lesser General Public License as        */
/*  published by the Free Software Foundation; either version 2.1 of the  */
/*  License, or (at your option) any later version.                       */
/*                                                                        */
/*  This library is distributed in the hope that it will be useful,       */
/*  but WITHOUT ANY WARRANTY; without even the implied warranty of        */
/*  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU     */
/*  Lesser General Public License for more details.                       */
/*                                                                        */
/*  You should have received a copy of the GNU Lesser General Public      */
/*  License along with this library; if not, write to the Free Software   */
/*  Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307   */
/*  USA                                                                   */
/*------------------------------------------------------------------------*/
/**
 * @author H. Carter Edwards
 */

#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <TPI.h>

#if defined( HAVE_MPI )
#include <mpi.h>
#endif

/*--------------------------------------------------------------------*/

static void test_work( TPI_Work * );
static void test_reduce_work( TPI_Work * );
static void test_reduce_init( TPI_Work * );
static void test_reduce_join( TPI_Work * , const void * );
static void test_reduce_via_lock( TPI_Work * );
static void test_reduce_via_nolock( TPI_Work * );

void test_tpi_init(   const int ntest, const int nthread[], const int ntrial);
void test_tpi_block(  const int ntest, const int nthread[], const int ntrial);
void test_tpi_reduce( const int ntest, const int nthread[], const int ntrial);
void test_tpi_work(   const int ntest, const int nthread[],
                      const int nwork , const int ntrial );
void test_tpi_work_async(
  const int ntest , const int nthread[] , const int nwork , const int ntrial );

int main( int argc , char ** argv )
{
  int num_thread[] = { 1 , 2 , 4 , 6 , 8 , 12 , 16 };
  int num_test = sizeof(num_thread) / sizeof(int);

#if defined( HAVE_MPI )
  int rank ;

  MPI_Init( & argc , & argv );
  MPI_Comm_rank( MPI_COMM_WORLD , & rank );
  if ( 0 == rank ) {
#endif
 
  const int ntrial = 1 < argc ? atoi( argv[1] ) : 5 ;
  const int nwork  = 2 < argc ? atoi( argv[2] ) : 100 ;
 
  /* Get the configuration print message out. */
  fprintf( stdout , "\"%s\"\n" , TPI_Version() );
  fprintf( stdout , "\"Unit Testing: ntrial = %d , nwork = %d\"\n" , ntrial , nwork );
 
  test_tpi_init(   num_test , num_thread , ntrial );
  test_tpi_block(  num_test , num_thread , ntrial );
  test_tpi_reduce( num_test , num_thread , ntrial );
  test_tpi_work(   num_test , num_thread , nwork , ntrial );
  test_tpi_work_async( num_test , num_thread , nwork , ntrial );
 
#if defined( HAVE_MPI )
  }
  MPI_Finalize();
#endif

  return 0 ;
}

/*--------------------------------------------------------------------*/

void test_tpi_init( const int ntest , const int nthread[] , const int ntrial )
{
  int j ;

  fprintf( stdout , "\n\"TEST TPI_Init / TPI_Finalize\"\n" );
  fprintf( stdout , "\"#Thread\" , \"#Trial\" , \"TPI_Init(avg-msec)\" , \"TPI_Init(stddev-msec)\" , \"TPI_Finalize(avg-msec)\" , \"TPI_Finalize(stddev-msec)\"\n");

  for ( j = 0 ; j < ntest ; ++j ) {
    const int nth = nthread[j];
    double dt_init_total   = 0.0 ;
    double dt_init_total_2 = 0.0 ;
    double dt_fin_total    = 0.0 ;
    double dt_fin_total_2  = 0.0 ;
    int i ;
    int result ;

    for ( i = 0 ; i < ntrial ; ++i ) {
      double t , dt ;

      t = TPI_Walltime();
      result = TPI_Init( nth );
      dt = TPI_Walltime() - t ;
      dt_init_total += dt ;
      dt_init_total_2 += dt * dt ;

      if ( result != nth ) {
        fprintf(stderr,"%d != TPI_Init(%d) : FAILED at trial %d\n",
                result , nth , i );
        abort();
      }

      t = TPI_Walltime();
      TPI_Finalize();
      dt = TPI_Walltime() - t ;
      dt_fin_total += dt ;
      dt_fin_total_2 += dt * dt ;
    }

    if ( 1 < ntrial ) {
      const double init_mean = 1.0e6 * dt_init_total / ntrial ;
      const double init_sdev = 1.0e6 * sqrt( ( ntrial * dt_init_total_2 -
                                       dt_init_total * dt_init_total ) /
                                     ( ntrial * ( ntrial - 1 ) ) );

      const double fin_mean = 1.0e6 * dt_fin_total / ntrial ;
      const double fin_sdev = 1.0e6 * sqrt( ( ntrial * dt_fin_total_2 -
                                      dt_fin_total * dt_fin_total ) /
                                    ( ntrial * ( ntrial - 1 ) ) );
      
      fprintf(stdout,"%d , %d , %10g , %10g , %10g , %10g\n",
              nth , ntrial , init_mean , init_sdev , fin_mean , fin_sdev );
    }
  }
}

/*--------------------------------------------------------------------*/

void test_tpi_block( const int ntest , const int nthread[] , const int ntrial )
{
  int i, j ;

  fprintf( stdout , "\n\"TEST TPI_Block / TPI_Unblock\"\n" );
  fprintf( stdout , "\"#Thread\" , \"#Trial\" , \"TPI_Block(avg-msec)\" , \"TPI_Block(stddev-msec)\" , \"TPI_Unblock(avg-msec)\" , \"TPI_Unblock(stddev-msec)\"\n");

  for ( j = 0 ; j < ntest ; ++j ) {
    const int nth = nthread[j];

    double dt_block_total   = 0.0 ;
    double dt_block_total_2 = 0.0 ;
    double dt_unblock_total    = 0.0 ;
    double dt_unblock_total_2  = 0.0 ;

    int result = TPI_Init( nth );

    if ( result != nth ) {
      fprintf(stderr,"%d != TPI_Init(%d) : FAILED\n", result , nth );
      abort();
    }

    for ( i = 0 ; i < ntrial ; ++i ) {
      double t , dt ;

      t = TPI_Walltime();
      TPI_Block();
      dt = TPI_Walltime() - t ;
      dt_block_total += dt ;
      dt_block_total_2 += dt * dt ;


      t = TPI_Walltime();
      TPI_Unblock();
      dt = TPI_Walltime() - t ;
      dt_unblock_total += dt ;
      dt_unblock_total_2 += dt * dt ;
    }

    TPI_Finalize();

    if ( 1 < ntrial ) {
      const double block_mean = 1.0e6 * dt_block_total / ntrial ;
      const double block_sdev = 1.0e6 * sqrt( ( ntrial * dt_block_total_2 -
                                        dt_block_total * dt_block_total ) /
                                      ( ntrial * ( ntrial - 1 ) ) );

      const double unblock_mean = 1.0e6 * dt_unblock_total / ntrial ;
      const double unblock_sdev = 1.0e6 * sqrt( ( ntrial * dt_unblock_total_2 -
                                          dt_unblock_total * dt_unblock_total) /
                                        ( ntrial * ( ntrial - 1 ) ) );
      
      fprintf(stdout,"%d , %d , %10g , %10g , %10g , %10g\n",
              nth , ntrial , block_mean , block_sdev , unblock_mean , unblock_sdev );
    }
  }
}

/*--------------------------------------------------------------------*/

void test_tpi_reduce( const int ntest , const int nthread[] , const int ntrial )
{
  int j ;

  fprintf( stdout , "\n\"TEST TPI_Run_threads(reduce) / TPI_Run_threads_reduce\"\n" );
  fprintf( stdout , "\"#Thread\" , \"#Trial\" , \"TPI_Run_threads(avg-msec)\" , \"TPI_Run_threads(stddev-msec)\" , \"TPI_Run_threads_reduce(avg-msec)\" , \"TPI_Run_threads_reduce(stddev-msec)\"\n");

  for ( j = 0 ; j < ntest ; ++j ) {
    const int nth = nthread[j];

    double dt_lock_total   = 0.0 ;
    double dt_lock_total_2 = 0.0 ;
    double dt_reduce_total    = 0.0 ;
    double dt_reduce_total_2  = 0.0 ;
    int i ;

    int result = TPI_Init( nth );

    if ( result != nth ) {
      fprintf(stderr,"%d != TPI_Init(%d) : FAILED\n", result , nth );
    }

    for ( i = 0 ; i < ntrial ; ++i ) {
      double t , dt ;
      int value = 0 ;
      int * const ptr = & value ;

      t = TPI_Walltime();
      TPI_Run_threads( test_reduce_via_lock , & ptr , 1 );
      dt = TPI_Walltime() - t ;
      dt_lock_total += dt ;
      dt_lock_total_2 += dt * dt ;

      if ( value != nth ) {
        fprintf(stderr,
                "TPI_Run_threads(reduce,...) : FAILED at trial %d\n",
                i );
        abort();
      }

      value = 0 ;

      t = TPI_Walltime();
      TPI_Run_threads_reduce( test_reduce_via_nolock , NULL ,
                              test_reduce_join , test_reduce_init ,
                              sizeof(value) , & value );
  
      dt = TPI_Walltime() - t ;
      dt_reduce_total += dt ;
      dt_reduce_total_2 += dt * dt ;

      if ( value != nth ) {
        fprintf(stderr,
                "TPI_Run_threads_reduce(...) : FAILED at trial %d\n",
                i );
        abort();
      }
    }

    TPI_Finalize();

    if ( 1 < ntrial ) {
      const double lock_mean = 1.0e6 * dt_lock_total / ntrial ;
      const double lock_sdev = 1.0e6 * sqrt( ( ntrial * dt_lock_total_2 -
                                       dt_lock_total * dt_lock_total ) /
                                     ( ntrial * ( ntrial - 1 ) ) );

      const double reduce_mean = 1.0e6 * dt_reduce_total / ntrial ;
      const double reduce_sdev = 1.0e6 * sqrt( ( ntrial * dt_reduce_total_2 -
                                         dt_reduce_total * dt_reduce_total) /
                                       ( ntrial * ( ntrial - 1 ) ) );
      
      fprintf(stdout,"%d , %d , %10g , %10g , %10g , %10g\n",
              nth, ntrial, lock_mean, lock_sdev, reduce_mean, reduce_sdev);
    }
  }
}

/*--------------------------------------------------------------------*/

void test_tpi_work( const int ntest , const int nthread[] , const int nwork ,
                    const int ntrial )
{
  int * const flags = (int *) malloc( sizeof(int) * nwork );
  int j ;

  fprintf( stdout , "\n\"TEST TPI_Run / TPI_Run_reduce\"\n" );
  fprintf( stdout , "\"#Thread\" , \"#Work\" , \"#Trial\" , \"TPI_Run(avg-msec)\" , \"TPI_Run(stddev-msec)\" , \"TPI_Run_reduce(avg-msec)\" , \"TPI_Run_reduce(stddev-msec)\"\n");

  for ( j = 0 ; j < ntest ; ++j ) {
    const int nth = nthread[j];

    double dt_work_total   = 0.0 ;
    double dt_work_total_2 = 0.0 ;
    double dt_reduce_total    = 0.0 ;
    double dt_reduce_total_2  = 0.0 ;
    int i , k ;

    int result = TPI_Init( nth );

    if ( result != nth ) {
      fprintf(stderr,"%d != TPI_Init(%d) : FAILED\n", result , nth );
    }

    for ( i = 0 ; i < ntrial ; ++i ) {
      double t , dt ;
      int value = 0 ;

      for ( k = 0 ; k < nwork ; ++k ) { flags[k] = 0 ; }

      t = TPI_Walltime();
      TPI_Run( test_work , & flags , nwork , 0 );
      dt = TPI_Walltime() - t ;
      dt_work_total += dt ;
      dt_work_total_2 += dt * dt ;

      for ( k = 0 ; k < nwork && flags[k] ; ++k );

      if ( k < nwork ) {
        fprintf(stderr, "TPI_Run(...) : FAILED at trial %d\n", i );
        abort();
      }

      for ( k = 0 ; k < nwork ; ++k ) { flags[k] = 0 ; }

      t = TPI_Walltime();
      TPI_Run_reduce( test_reduce_work , & flags , nwork ,
                      test_reduce_join , test_reduce_init ,
                      sizeof(value) , & value );
  
      dt = TPI_Walltime() - t ;
      dt_reduce_total += dt ;
      dt_reduce_total_2 += dt * dt ;

      for ( k = 0 ; k < nwork && flags[k] ; ++k );

      if ( value != nwork || k < nwork ) {
        fprintf(stderr, "TPI_Run_reduce(...) : FAILED at trial %d\n", i );
        abort();
      }
    }

    TPI_Finalize();

    if ( 1 < ntrial ) {
      const double work_mean = 1.0e6 * dt_work_total / ntrial ;
      const double work_sdev = 1.0e6 * sqrt( ( ntrial * dt_work_total_2 -
                                       dt_work_total * dt_work_total ) /
                                     ( ntrial * ( ntrial - 1 ) ) );

      const double reduce_mean = 1.0e6 * dt_reduce_total / ntrial ;
      const double reduce_sdev = 1.0e6 * sqrt( ( ntrial * dt_reduce_total_2 -
                                         dt_reduce_total * dt_reduce_total) /
                                       ( ntrial * ( ntrial - 1 ) ) );
      
      fprintf(stdout,"%d , %d , %d , %10g , %10g , %10g , %10g\n",
              nth, ntrial, nwork, work_mean, work_sdev, reduce_mean, reduce_sdev);
    }
  }

  free( flags );
}

/*--------------------------------------------------------------------*/

void test_tpi_work_async(
  const int ntest , const int nthread[] , const int nwork , const int ntrial )
{
  int * const flags = (int *) malloc( sizeof(int) * nwork );
  int j ;

  fprintf( stdout , "\n\"TEST TPI_Start / TPI_Start_reduce\"\n" );
  fprintf( stdout , "\"#Thread\" , \"#Work\" , \"#Trial\" , \"TPI_Start(avg-msec)\" , \"TPI_Start(stddev-msec)\" , \"TPI_Start_reduce(avg-msec)\" , \"TPI_Start_reduce(stddev-msec)\"\n");

  for ( j = 0 ; j < ntest ; ++j ) {
    const int nth = nthread[j];

    double dt_work_total   = 0.0 ;
    double dt_work_total_2 = 0.0 ;
    double dt_reduce_total    = 0.0 ;
    double dt_reduce_total_2  = 0.0 ;
    int i , k ;

    int result = TPI_Init( nth );

    if ( result != nth ) {
      fprintf(stderr,"%d != TPI_Init(%d) : FAILED\n", result , nth );
    }

    for ( i = 0 ; i < ntrial ; ++i ) {
      double t , dt ;
      int value = 0 ;

      for ( k = 0 ; k < nwork ; ++k ) { flags[k] = 0 ; }

      t = TPI_Walltime();
      TPI_Start( test_work , & flags , nwork , 0 );
      TPI_Wait();
      dt = TPI_Walltime() - t ;
      dt_work_total += dt ;
      dt_work_total_2 += dt * dt ;

      for ( k = 0 ; k < nwork && flags[k] ; ++k );

      if ( k < nwork ) {
        fprintf(stderr, "TPI_Run(...) : FAILED at trial %d\n", i );
        abort();
      }

      for ( k = 0 ; k < nwork ; ++k ) { flags[k] = 0 ; }

      t = TPI_Walltime();

      TPI_Start_reduce( test_reduce_work , & flags , nwork ,
                        test_reduce_join , test_reduce_init ,
                        sizeof(value) , & value );
      TPI_Wait();
  
      dt = TPI_Walltime() - t ;
      dt_reduce_total += dt ;
      dt_reduce_total_2 += dt * dt ;

      for ( k = 0 ; k < nwork && flags[k] ; ++k );

      if ( value != nwork || k < nwork ) {
        fprintf(stderr, "TPI_Run_reduce(...) : FAILED at trial %d\n", i );
        abort();
      }
    }

    TPI_Finalize();

    if ( 1 < ntrial ) {
      const double work_mean = 1.0e6 * dt_work_total / ntrial ;
      const double work_sdev = 1.0e6 * sqrt( ( ntrial * dt_work_total_2 -
                                       dt_work_total * dt_work_total ) /
                                     ( ntrial * ( ntrial - 1 ) ) );

      const double reduce_mean = 1.0e6 * dt_reduce_total / ntrial ;
      const double reduce_sdev = 1.0e6 * sqrt( ( ntrial * dt_reduce_total_2 -
                                         dt_reduce_total * dt_reduce_total) /
                                       ( ntrial * ( ntrial - 1 ) ) );
      
      fprintf(stdout,"%d , %d , %d , %10g , %10g , %10g , %10g\n",
              nth, ntrial, nwork, work_mean, work_sdev, reduce_mean, reduce_sdev);
    }
  }

  free( flags );
}

/*--------------------------------------------------------------------*/

static void test_work( TPI_Work * work )
{
  int * const flags = * (int *const*) work->info ;
  flags[ work->rank ] = 1 ;
}

static void test_reduce_work( TPI_Work * work )
{
  int * const flags = * (int *const*) work->info ;
  flags[ work->rank ] = 1 ;

  *((int *) work->reduce) += 1 ;
}

static void test_reduce_init( TPI_Work * work )
{
  *((int *) work->reduce) = 0 ;
}

static void test_reduce_join( TPI_Work * work , const void * src )
{
  *((int *) work->reduce) += *( (const int *) src );
}

static void test_reduce_via_lock( TPI_Work * work )
{
  int * const value = * ((int *const*) work->info );
  int result ;
  if ( ( result = TPI_Lock(0) ) ) {
    fprintf(stderr,"TPI_Lock(0) = %d : FAILED\n", result);
    abort();
  }
  *value += 1 ;
  if ( ( result = TPI_Unlock(0) ) ) {
    fprintf(stderr,"TPI_Unlock(0) = %d : FAILED\n", result);
    abort();
  }
}

static void test_reduce_via_nolock( TPI_Work * work )
{
  int * const value = (int *) work->reduce ;
  *value += 1 ;
}

/*--------------------------------------------------------------------*/




////////////////////////////////////////////////////////////////////////////////
// FILE 68/138: CudaCall.hpp
// RELATIVE PATH: cuda/CudaCall.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef stk_algsup_CudaCall_hpp
#define stk_algsup_CudaCall_hpp

#include <cuda.h>
#include <cuda_runtime.h>

//----------------------------------------------------------------
inline
void stk_cuda_call(cudaError err , const char* name )
{
  if ( err != cudaSuccess ) {
    fprintf(stderr, "%s error: %s\n",name, cudaGetErrorString(err) );
    exit(-1);
  }
}

#define CUDA_CALL( cuda_fn ) stk_cuda_call( cuda_fn , #cuda_fn )


#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 69/138: CudaMemoryModel.hpp
// RELATIVE PATH: cuda/CudaMemoryModel.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _CudaMemoryModel_hpp_
#define _CudaMemoryModel_hpp_

#include <iostream>
#ifdef MINIFE_HAVE_CUDA

#include <stdio.h>
#include <stdexcept>
#include <map>

#include <cuda.h>
#include <cuda_runtime.h>
#include <CudaCall.hpp>

class CudaMemoryModel {
  public:
    CudaMemoryModel()
     : host_to_device_map(),
       device_to_host_map()
    {}

    /** Destructor
     * Upon destruction this class de-allocates all device-buffers that
     * it was tracking.
     */
    virtual ~CudaMemoryModel();

    /** Return a device-pointer corresponding to the given host-ptr and size.
     * The returned device-pointer points to a buffer which has been allocated
     * on the CUDA device with length buf_size*sizeof(T), but not initialized.
     *
     * If a device-pointer has already been allocated for the given host-pointer
     * (by a previous call to this method) then that (previously-allocated) device-pointer
     * is returned.
     */
    template<class T>
    T* get_buffer(const T* host_ptr, size_t buf_size);

    /** Destroy (free) the specified device-pointer.
     *
     * De-allocates the cuda-device buffer.
     */
    template<class T>
    void destroy_buffer(T*& device_ptr);

    /** Copy the contents of the given host-ptr to the given device-ptr.
     * If the given device-ptr is not known (was not created by a previous
     * call to get_buffer), an exception is thrown.
     */
    template<class T>
    void copy_to_buffer(const T* host_ptr, size_t buf_size, T* device_ptr);

    /** Copy the contents of the given device-ptr to the given host-ptr.
     * If the given device-ptr is not known (was not created by a previous
     * call to get_buffer), an exception is thrown.
     */
    template<class T>
    void copy_from_buffer(T* host_ptr, size_t buf_size, const T* device_ptr);

 private:
  std::map<const void*,void*> host_to_device_map;
  std::map<const void*,const void*> device_to_host_map;
};

//------------------------------------------------------------------------------
template<class T>
inline
T* CudaMemoryModel::get_buffer(const T* host_ptr, size_t buf_size)
{
  T* device_ptr = NULL;

  std::map<const void*,void*>::iterator iter = host_to_device_map.find(host_ptr);

  if (iter == host_to_device_map.end()) {
    CUDA_CALL( cudaMalloc( (void**)&device_ptr, sizeof(T)*buf_size) );

    host_to_device_map.insert( std::make_pair(host_ptr, device_ptr) );
    device_to_host_map.insert( std::make_pair(device_ptr, host_ptr) );
  }
  else {
    device_ptr = reinterpret_cast<T*>(iter->second);
  }

  return device_ptr;
}

//------------------------------------------------------------------------------
template<class T>
inline
void CudaMemoryModel::destroy_buffer(T*& device_ptr)
{
  std::map<const void*,const void*>::iterator iter = device_to_host_map.find(device_ptr);
  if (iter != device_to_host_map.end()) {
    const void* host_ptr = iter->second;
    if (host_ptr != NULL) {
      std::map<const void*,void*>::iterator iter2 = host_to_device_map.find(host_ptr);
      if (iter2 != host_to_device_map.end()) {
        host_to_device_map.erase(iter2);
      }
    }
    CUDA_CALL( cudaFree(device_ptr) );
    device_ptr = NULL;
    device_to_host_map.erase(iter);
  }
}

//------------------------------------------------------------------------------
template<class T>
inline
void CudaMemoryModel::copy_to_buffer(const T* host_ptr, size_t buf_size, T* device_ptr)
{
  std::map<const void*,const void*>::iterator iter = device_to_host_map.find(device_ptr);
  if (iter == device_to_host_map.end()) {
    //failed to find device_ptr in device_to_host_map
    throw std::runtime_error("CudaMemoryModel::copy_to_buffer ERROR, device_ptr not known.");
  }

  CUDA_CALL( cudaMemcpy( device_ptr, host_ptr, sizeof(T)*buf_size, cudaMemcpyHostToDevice) );
}

//------------------------------------------------------------------------------
template<class T>
inline
void CudaMemoryModel::copy_from_buffer(T* host_ptr, size_t buf_size, const T* device_ptr)
{
  std::map<const void*,const void*>::iterator iter = device_to_host_map.find(device_ptr);
  if (iter == device_to_host_map.end()) {
    //failed to find device_ptr in device_to_host_map
    throw std::runtime_error("CudaMemoryModel::copy_from_buffer ERROR, device_ptr not known.");
  }

  CUDA_CALL( cudaMemcpy( host_ptr, device_ptr, sizeof(T)*buf_size, cudaMemcpyDeviceToHost) );
}

inline
CudaMemoryModel::~CudaMemoryModel()
{
  std::map<const void*,const void*>::iterator
    iter = device_to_host_map.begin(),
    iter_end = device_to_host_map.end();

  for(; iter!=iter_end; ++iter) {
    //cast away const so we can free the pointer:
    void* dev_ptr = const_cast<void*>(iter->first);
    CUDA_CALL( cudaFree(dev_ptr) );
  }
}

#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 70/138: CudaNode.cpp
// RELATIVE PATH: cuda/CudaNode.cpp
////////////////////////////////////////////////////////////////////////////////

#include <CudaNode.hpp>
#include <stdexcept>
#include <iostream>
#include <cutil_inline_runtime.h>

// some CUDA rules of thumb employed here (stolen from slides by Mike Bailey, Oregon State)
// -The number of Blocks should be at least twice the number of MPs 
// -The number of Threads per Block should be a multiple of 64 
// -  192 or 256 are good numbers for Threads/Block 
// We will enforce that numThreads is a power of two (to ease the reduction kernel)
// greater than 64

CUDANode::CUDANode(int device, int numBlocks, int numThreads, int verbose)
: numBlocks_(numBlocks)
, numThreads_(numThreads)
, h_blk_mem_(NULL)
, d_blk_mem_(NULL)
, blk_mem_size_(0)
{
  using std::cout;
  using std::endl;
  using std::runtime_error;
  // enforce that numThreads_ is a multiple of 64
  if (numThreads_ != 64 && numThreads_ != 128 && numThreads_ != 256 && numThreads_ != 512
      && numThreads_ != 1 && numThreads_ != 2 && numThreads_ != 4 && numThreads_ != 8 && numThreads_ != 16
      && numThreads_ != 32) {
//    throw runtime_error("CUDANode::CUDANode(): number of threads per block must be a power of two in [1,512].");
  }
  int deviceCount; cudaGetDeviceCount(&deviceCount); 
  if (device >= deviceCount) {
    if (deviceCount == 0) {
//      throw runtime_error("CUDANode::CUDANode(): system has no CUDA devices.");
    }
    if (verbose) {
      cout << "CUDANode::CUDANode(): specified device number not valid. Using device 0." << endl;
    }
    device = 0;
  }
  cudaDeviceProp deviceProp; 
  int deviceAlreadyBeingUsed = -1;
  cudaGetDevice(&deviceAlreadyBeingUsed);
  if (deviceAlreadyBeingUsed >= 0 && deviceAlreadyBeingUsed < deviceCount) {
    device = deviceAlreadyBeingUsed;
  }
  else {
    cudaSetDevice(device);
  }
  cudaGetDeviceProperties(&deviceProp, device); 
  // as of CUDA 2.1, device prop contains the following fields
  // char name[256]; 
  // size_t totalGlobalMem, sharedMemPerBlock; 
  // int regsPerBlock, warpSize; 
  // size_t memPitch; 
  // int maxThreadsPerBlock, maxThreadsDim[3], maxGridSize[3]; 
  // size_t totalConstMem; 
  // int major, minor;
  // int clockRate; 
  // size_t textureAlignment; 
  // int deviceOverlap; 
  // int multiProcessorCount; 
  // int kernelExecTimeoutEnabled; 
  if (verbose) {
    cout << "CUDANode attached to device #" << device << " \"" << deviceProp.name 
         << "\", of compute capability " << deviceProp.major << "." << deviceProp.minor
         << endl;
  }
  totalMem_ = deviceProp.totalGlobalMem;

  expand_blk_mem(numBlocks_*8);
} 

void CUDANode::expand_blk_mem(size_t size_in_bytes)
{
  if (blk_mem_size_ >= size_in_bytes) return;

  if (d_blk_mem_ != NULL) {
    cutilSafeCallNoSync( cudaFree(d_blk_mem_) );
    delete [] h_blk_mem_;
  }

  cutilSafeCallNoSync( cudaMalloc(&d_blk_mem_, size_in_bytes) );
  h_blk_mem_ = new char[size_in_bytes];
  blk_mem_size_ = size_in_bytes;
}

CUDANode::~CUDANode()
{
  if (d_blk_mem_ != NULL) {
    cutilSafeCallNoSync( cudaFree(d_blk_mem_) );
    d_blk_mem_ = NULL; 
    delete [] h_blk_mem_;
    h_blk_mem_ = NULL;
  }
  blk_mem_size_ = 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 71/138: CudaNode.cuh
// RELATIVE PATH: cuda/CudaNode.cuh
////////////////////////////////////////////////////////////////////////////////

#ifndef CUDANODE_CUH_
#define CUDANODE_CUH_

#include <stdio.h>
#include <cuda.h>
#include <sharedmem.cuh>
#include <cutil_inline_runtime.h>
#include <cublas.h>

// must define this before including any kernels
#define KERNEL_PREFIX __device__ __host__

#include <CudaNode.hpp>

#include <DotOp.hpp>

#ifdef CUDANODE_INCLUDE_PARALLEL_FOR
template <class WDP>
__global__ void
Tkern1D(int length, WDP wd, int stride)
{
  unsigned int i = blockIdx.x*blockDim.x + threadIdx.x;
  while(i < length) {
    wd(i);
    i += stride;
  }
}

template <class WDP>
void CUDANode::parallel_for(int length, WDP wd) {
  if (length == 0) return;
  unsigned int stride = numThreads_ * numBlocks_;
  Tkern1D<WDP> <<< numBlocks_, numThreads_ >>>(length,wd,stride);
}
#endif // parallel_for

#ifdef CUDANODE_INCLUDE_PARALLEL_REDUCE
template<typename SCALAR>
void call_dot(DotOp<SCALAR>& wd)
{
  printf("ERROR, unknown scalar-type, skipping cuda dot-product.\n");
}
template<>
void call_dot(DotOp<double>& wd)
{
  wd.result = cublasDdot(wd.n, wd.x, 1, wd.y, 1);
}
template<>
void call_dot(DotOp<float>& wd)
{
  wd.result = cublasSdot(wd.n, wd.x, 1, wd.y, 1);
}

template <class WDP>
void CUDANode::parallel_reduce(int length, WDP& wd) 
{
  if (length == 1) {
    wd.result = wd.generate(0);
    return;
  }

  call_dot(wd);
}
#endif // parallel_reduce

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 72/138: CudaNode.hpp
// RELATIVE PATH: cuda/CudaNode.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef CUDANODE_HPP_
#define CUDANODE_HPP_

#include <CudaMemoryModel.hpp>

// forward declaration
class CUDANode;

class CUDANode : public CudaMemoryModel {
  public:

    CUDANode(int device = 0, int numBlocks = -1, int numThreads = 256, int verbose = 1);

    ~CUDANode();

    //@{ Computational methods

    template <class WDP>
    void parallel_for(int length, WDP wdp);

    template <class WDP>
    void parallel_reduce(int length, WDP& wd);

    //@} 

    static CUDANode& singleton(int device=0, int numBlocks=-1, int numThreads=256)
    {
      static CUDANode* cuda_node = NULL;
      if (cuda_node == NULL) {
        cuda_node = new CUDANode(device, numBlocks, numThreads);
      }
      return *cuda_node;
    }
      
  private:
    //template <class WDP, int FirstLevel>
    //void call_reduce(int length, WDP wd, int threads, int blocks, void * d_blkpart);
    // numBlocks_ is 
    // - the number of blocks launched in a call to parallel_for()
    // - not used by parallel_reduce()
    int numBlocks_;
    // numThreads_ is required to be a power-of-two (our requirement) between 1 and 512 (CUDA's requirement). It is:
    // - the maximum number of threads used by parallel_reduce()
    // - the number of threads per block in a call to parallel_for()
    int numThreads_;
    // total global device memory, in bytes
    int totalMem_;

    void expand_blk_mem(size_t size_in_bytes);

    char* h_blk_mem_;
    void* d_blk_mem_;
    size_t blk_mem_size_;

};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 73/138: CudaNodeImpl.hpp
// RELATIVE PATH: cuda/CudaNodeImpl.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef CUDANODE_IMPL_HPP_
#define CUDANODE_IMPL_HPP_

#include <CudaNode.hpp>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cutil_inline_runtime.h>
#include <stdlib.h>
#include <stdexcept>

// TODO: consider using cudaMallocHost to allocate page-locked host memory
//       this speeds up transfer between device and host, and could be very 
//       useful in the case of Import/Export multivector operations

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 74/138: Matrix.cu
// RELATIVE PATH: cuda/Matrix.cu
////////////////////////////////////////////////////////////////////////////////

#define CUDANODE_INCLUDE_PARALLEL_FOR

// include for CudaNode method implementations
#include <CudaNode.cuh>

// includes for all operators for which Matrix needs support
#include <MatvecOp.hpp>
#include <MatrixInitOp.hpp>
#include <MatrixCopyOp.hpp>

#include <Vector.hpp>
#include <SparseMatrix.hpp>

// explicit instantiations for Matrix class
#define EXPLICIT_MATRIX_SUPPORT(MATRIX,VECTOR) \
template void CUDANode::parallel_for<MatvecOp< MATRIX, VECTOR > >(int , MatvecOp< MATRIX, VECTOR >);

typedef miniFE::SparseMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,CUDANode> Matrix_type;
typedef miniFE::Vector<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL,CUDANode> Vector_type;

EXPLICIT_MATRIX_SUPPORT(Matrix_type,Vector_type)




////////////////////////////////////////////////////////////////////////////////
// FILE 75/138: Vector.cu
// RELATIVE PATH: cuda/Vector.cu
////////////////////////////////////////////////////////////////////////////////

#define CUDANODE_INCLUDE_PARALLEL_REDUCE
#define CUDANODE_INCLUDE_PARALLEL_FOR

// include for CudaNode method implementations
#include <CudaNode.cuh>

// includes for all operators for which Vector needs support
#include <WaxpbyOp.hpp>
#include <DotOp.hpp>
#include <MemInitOp.hpp>
#include <FEComputeElem.hpp>

// explicit instantiations for Vectors
#define EXPLICIT_VECTOR_SUPPORT(GLOBALORDINAL, SCALAR) \
template void CUDANode::parallel_for<WaxpbyOp< SCALAR > >(int , WaxpbyOp< SCALAR >); \
template void CUDANode::parallel_reduce< DotOp< SCALAR > >(int ,  DotOp< SCALAR >& ); \
template void CUDANode::parallel_for<FEComputeElem< GLOBALORDINAL, SCALAR > >(int , FEComputeElem< GLOBALORDINAL, SCALAR > );

EXPLICIT_VECTOR_SUPPORT(MINIFE_GLOBAL_ORDINAL, MINIFE_SCALAR)



////////////////////////////////////////////////////////////////////////////////
// FILE 76/138: cutil_inline_runtime.h
// RELATIVE PATH: cuda/cutil_inline_runtime.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _CUTIL_INLINE_FUNCTIONS_RUNTIME_H_
#define _CUTIL_INLINE_FUNCTIONS_RUNTIME_H_

#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#include <cufft.h>

// We define these calls here, so the user doesn't need to include __FILE__ and __LINE__
// The advantage is the developers gets to use the inline function so they can debug
#define cutilSafeCallNoSync(err)     __cudaSafeCallNoSync(err, __FILE__, __LINE__)
#define cutilSafeCall(err)           __cudaSafeCall      (err, __FILE__, __LINE__)
#define cutilSafeThreadSync()        __cudaSafeThreadSync(__FILE__, __LINE__)
#define cutilCheckMsg(msg)           __cutilCheckMsg     (msg, __FILE__, __LINE__)

inline void __cudaSafeCallNoSync( cudaError err, const char *file, const int line )
{
    if( cudaSuccess != err) {
        fprintf(stderr, "cudaSafeCallNoSync() Runtime API error in file <%s>, line %i : %s.\n",
                file, line, cudaGetErrorString( err) );
        exit(-1);
    }
}

inline void __cudaSafeCall( cudaError err, const char *file, const int line )
{
    if( cudaSuccess != err) {
        fprintf(stderr, "cudaSafeCall() Runtime API error in file <%s>, line %i : %s.\n",
                file, line, cudaGetErrorString( err) );
        exit(-1);
    }
}

inline void __cudaSafeThreadSync( const char *file, const int line )
{
    cudaError err = cudaThreadSynchronize();
    if ( cudaSuccess != err) {
        fprintf(stderr, "cudaThreadSynchronize() Driver API error in file '%s' in line %i : %s.\n",
                file, line, cudaGetErrorString( err) );
        exit(-1);
    }
}

inline void __cutilCheckMsg( const char *errorMessage, const char *file, const int line )
{
    cudaError_t err = cudaGetLastError();
    if( cudaSuccess != err) {
        fprintf(stderr, "cutilCheckMsg() CUTIL CUDA error: %s in file <%s>, line %i : %s.\n",
                errorMessage, file, line, cudaGetErrorString( err) );
        exit(-1);
    }
#ifdef _DEBUG
    err = cudaThreadSynchronize();
    if( cudaSuccess != err) {
        fprintf(stderr, "cutilCheckMsg cudaThreadSynchronize error: %s in file <%s>, line %i : %s.\n",
                errorMessage, file, line, cudaGetErrorString( err) );
        exit(-1);
    }
#endif
}

#endif // _CUTIL_INLINE_FUNCTIONS_RUNTIME_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 77/138: perform_element_loop.hpp
// RELATIVE PATH: basic/perform_element_loop.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _perform_element_loop_hpp_
#define _perform_element_loop_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <BoxIterator.hpp>
#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <box_utils.hpp>
#include <Hex8_box_utils.hpp>
#include <Hex8_ElemData.hpp>

namespace miniFE {

template<typename GlobalOrdinal,
         typename MatrixType, typename VectorType>
void
perform_element_loop(const simple_mesh_description<GlobalOrdinal>& mesh,
                     const Box& local_elem_box,
                     MatrixType& A, VectorType& b,
                     Parameters& /*params*/)
{
  typedef typename MatrixType::ScalarType Scalar;

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  //We will iterate the local-element-box (local portion of the mesh), and
  //get element-IDs in preparation for later assembling the FE operators
  //into the global sparse linear-system.

  GlobalOrdinal num_elems = get_num_ids<GlobalOrdinal>(local_elem_box);
  std::vector<GlobalOrdinal> elemIDs(num_elems);

  BoxIterator iter = BoxIterator::begin(local_elem_box);
  BoxIterator end  = BoxIterator::end(local_elem_box);

  for(size_t i=0; iter != end; ++iter, ++i) {
    elemIDs[i] = get_id<GlobalOrdinal>(global_elems_x, global_elems_y, global_elems_z,
                                       iter.x, iter.y, iter.z);
//#ifdef MINIFE_DEBUG
//std::cout << "elem ID " << elemIDs[i] << " ("<<iter.x<<","<<iter.y<<","<<iter.z<<")"<<std::endl;
//#endif
  }

  //Now do the actual finite-element assembly loop:

  ElemData<GlobalOrdinal,Scalar> elem_data;

  compute_gradient_values(elem_data.grad_vals);

  timer_type t_gn = 0, t_ce = 0, t_si = 0;
  timer_type t0 = 0;
  for(size_t i=0; i<elemIDs.size(); ++i) {
    //Given an element-id, populate elem_data with the
    //element's node_ids and nodal-coords:

    TICK();
    get_elem_nodes_and_coords(mesh, elemIDs[i], elem_data);
    TOCK(t_gn);

    //Next compute element-diffusion-matrix and element-source-vector:

    TICK();
    compute_element_matrix_and_vector(elem_data);
    TOCK(t_ce);

    //Now assemble the (dense) element-matrix and element-vector into the
    //global sparse linear system:

    TICK();
    sum_into_global_linear_system(elem_data, A, b);
    TOCK(t_si);
  }
//std::cout << std::endl<<"get-nodes: " << t_gn << std::endl;
//std::cout << "compute-elems: " << t_ce << std::endl;
//std::cout << "sum-in: " << t_si << std::endl;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 78/138: perform_element_loop_TBB_pipe.hpp
// RELATIVE PATH: basic/perform_element_loop_TBB_pipe.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _perform_element_loop_TBB_pipe_hpp_
#define _perform_element_loop_TBB_pipe_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#ifdef MINIFE_HAVE_TBB

#include <LockingMatrix.hpp>
#include <LockingVector.hpp>
#include <BoxIterator.hpp>
#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <Hex8_box_utils.hpp>
#include <Hex8_ElemData.hpp>

#include <tbb/pipeline.h>

namespace miniFE {

//---------------------------------------------------------------------
//This file contains three 'filter' classes, and a 'perform_element_loop'
//function that uses those filter classes to run a TBB pipeline.
//
//The filter classes are as follows:
//1. GetElemNodesCoords
//     For each element in the mesh, create an elem-data object with coords
//     and node-ids.
//2. Compute_FE_Operators
//     Given an elem-data object (with coords and node-ids), compute the
//     diffusion-matrix and source-vector.
//3. LockingSumIntoLinearSystem
//     Given an elem-data object (with diffusion-matrix and source-vector),
//     assemble into global-sparse linear-system. Uses a lock on each
//     matrix row to ensure that multiple threads don't update the same row
//     at the same time.
//... or:
//3. SumIntoLinearSystem
//     Given an elem-data object (with diffusion-matrix and source-vector),
//     assemble into global-sparse linear-system.
//     There are several of these filters, usually 1 per thread, and each
//     will be responsible for a certain slice of equations. It will check
//     the elem-data for equations that are in its slice, assemble those, and
//     pass the elem-data on so that the next SumIntoLinearSystem filter can
//     deal with equations in a different 'slice'.
//
//---------------------------------------------------------------------

//---------------------------------------------------------------------

/** Filter 1.: GetElemNodesCoords
 */
template<typename GlobalOrdinal,typename Scalar>
class GetElemNodesCoords : public tbb::filter {
public:
  GetElemNodesCoords(const std::vector<GlobalOrdinal>& elemIDs,
                     const simple_mesh_description<GlobalOrdinal>& mesh,
                     size_t num_elems_at_a_time)
   : tbb::filter(/*is_serial=*/true),
     elemIDs_(elemIDs),
     i_(0),
     mesh_(mesh),
     num_elems_(num_elems_at_a_time)
  {
    if (num_elems_ < 1) num_elems_ = 1;
  }

  ~GetElemNodesCoords(){}

private:
  /** This operator launches an elem-data object for a 'group' (size num_elems_)
    * of elements. When all elements have been launched, return NULL to signal
    * that we're done issuing data.
   */
  void* operator()(void* item) {
    if (i_ >= elemIDs_.size()) return NULL;

    size_t num = num_elems_;
    if (i_+num > elemIDs_.size()) num = elemIDs_.size() - i_;

    std::vector<ElemData<GlobalOrdinal,Scalar> >* elemdata_vec = new std::vector<ElemData<GlobalOrdinal,Scalar> >(num);

    size_t i=0;
    while (i_ < elemIDs_.size() && i < num) {
      get_elem_nodes_and_coords(mesh_, elemIDs_[i_], (*elemdata_vec)[i]);
      ++i_;
      ++i;
    }

    return elemdata_vec;
  }

  const std::vector<GlobalOrdinal>& elemIDs_;
  size_t i_;
  const simple_mesh_description<GlobalOrdinal>& mesh_;
  size_t num_elems_;
};

//---------------------------------------------------------------------

/** Filter 2.: Compute_FE_Operators
 */
template<typename GlobalOrdinal,typename Scalar>
class Compute_FE_Operators : public tbb::filter {
public:
  Compute_FE_Operators() : tbb::filter(/*is_serial=*/false) {}
  ~Compute_FE_Operators() {}

private:
  /** This operator takes a vector of elem-data objects which are assumed
    * to have nodal-coordinates already populated, and computes the
    * element-diffusion-matrix and element-source-vector for each.
   */
  void* operator()(void* item) {
    if (item == NULL) return NULL;
    std::vector<ElemData<GlobalOrdinal,Scalar> >* elemdata = static_cast<std::vector<ElemData<GlobalOrdinal,Scalar> >*>(item);

    for(size_t i=0; i<elemdata->size(); ++i) {
      compute_element_matrix_and_vector((*elemdata)[i]);
    }
    return elemdata;
  }
};

//---------------------------------------------------------------------

/** Filter 3.: SumIntoLinearSystem
 */
template<typename MatrixType, typename VectorType>
class SumIntoLinearSystem : public tbb::filter {
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

public:
  SumIntoLinearSystem(GlobalOrdinal myFirstRow,
                      GlobalOrdinal myLastRow,
                      MatrixType& mat, VectorType& vec)
   : tbb::filter(/*is_serial=*/true),
     A_(mat), b_(vec),
     myFirstRow_(myFirstRow),
     myLastRow_(myLastRow)
  {
  }

  ~SumIntoLinearSystem() {}

private:
  /** This operator takes a vector of elem-data objects which have an
    * element-diffusion-matrix and source-vector, looks through it for
    * any rows in this filter's slice of the global matrix, assembles
    * those rows into the linear-system, then passes the elem-data object
    * on for use by the next assembly filter.
    * If this assembly filter is responsible for the last slice of the
    * row-space, then this is the last filter and so we delete the
    * elem-data object.
    */
  void* operator()(void* item) {
    if (item == NULL) return NULL;
    std::vector<ElemData<GlobalOrdinal,Scalar> >* elemdata_vec = static_cast<std::vector<ElemData<GlobalOrdinal,Scalar> >*>(item);

    for(size_t e=0; e<elemdata_vec->size(); ++e) {
      ElemData<GlobalOrdinal,Scalar>& elemdata = (*elemdata_vec)[e];
      size_t nnodes = elemdata.nodes_per_elem;
      for(size_t i=0; i<nnodes; ++i) {
        GlobalOrdinal row = elemdata.elem_node_ids[i];
        if (row < myFirstRow_ || row > myLastRow_) continue;
  
        sum_into_row(row, nnodes, elemdata.elem_node_ids,
                     &(elemdata.elem_diffusion_matrix[i*nnodes]), A_);
        sum_into_vector(1, &row, &(elemdata.elem_source_vector[i]), b_);
      }
    }

    if (myLastRow_ >= A_.rows.size()) {
      delete elemdata_vec;
      return NULL;
    }

    return elemdata_vec;
  }

  MatrixType& A_;
  VectorType& b_;
  GlobalOrdinal myFirstRow_;
  GlobalOrdinal myLastRow_;
};

//---------------------------------------------------------------------

static tbb::atomic<size_t> matrix_suminto;

/** Filter 3.: SumIntoLinearSystem with locking
 */
template<typename MatrixType, typename VectorType>
class LockingSumIntoLinearSystem : public tbb::filter {
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

public:
  LockingSumIntoLinearSystem(MatrixType& mat, VectorType& vec)
   : tbb::filter(/*is_serial=*/false),
     A_(mat), b_(vec)
  {
  }

  ~LockingSumIntoLinearSystem() {}

private:
  /** This operator takes a vector of elem-data objects which have an
    * element-diffusion-matrix and source-vector, and assembles into
    * the linear-system, using locking to make sure no other
    * thread is assembling the same global row at the same time.
    */
  void* operator()(void* item) {
    if (item == NULL) return NULL;
    std::vector<ElemData<GlobalOrdinal,Scalar> >* elemdata_vec = static_cast<std::vector<ElemData<GlobalOrdinal,Scalar> >*>(item);

    for(size_t e=0; e<elemdata_vec->size(); ++e) {
      ElemData<GlobalOrdinal,Scalar>& elemdata = (*elemdata_vec)[e];
      size_t nnodes = elemdata.nodes_per_elem;
      size_t offset = 0;
      for(size_t i=0; i<nnodes; ++i) {
        GlobalOrdinal row = elemdata.elem_node_ids[i];
        //The contiguous row starting from the diagonal is the upper triangle.
        const Scalar* row_coefs = &elemdata.elem_diffusion_matrix[offset];
        const GlobalOrdinal* col_inds = &elemdata.elem_node_ids[i];
        size_t row_len = nnodes-i;

        ++matrix_suminto;
  
        A_.sum_in(row, row_len, col_inds, row_coefs);

        //Now we have to loop to sum in the lower triangle:
        for(size_t j=i+1; j<nnodes; ++j) {
          const Scalar* row_coef = &row_coefs[j];
          const GlobalOrdinal* col = &col_inds[j];
          A_.sum_in(*col, 1, &row, row_coef);
        }

        b_.sum_in(1, &row, &(elemdata.elem_source_vector[i]));
      }
    }

    delete elemdata_vec;
    return NULL;
  }

  LockingMatrix<MatrixType> A_;
  LockingVector<VectorType> b_;
};

//---------------------------------------------------------------------

template<typename GlobalOrdinal,
         typename MatrixType, typename VectorType>
void
perform_element_loop(const simple_mesh_description<GlobalOrdinal>& mesh,
                     const Box& local_elem_box,
                     MatrixType& A, VectorType& b,
                     Parameters& params)
{
  typedef typename MatrixType::ScalarType Scalar;

  if (A.rows.size() == 0) return;

  int num_threads = params.numthreads;

  //We will iterate the local-element-box (local portion of the mesh), and
  //assemble the FE operators into the global sparse linear-system.

  tbb::pipeline pipe;
  
  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  GlobalOrdinal num_elems = get_num_ids<GlobalOrdinal>(local_elem_box);
  std::vector<GlobalOrdinal> elemIDs(num_elems);

  BoxIterator iter = BoxIterator::begin(local_elem_box);
  BoxIterator end  = BoxIterator::end(local_elem_box);

  for(size_t i=0; iter != end; ++iter, ++i) {
    elemIDs[i] = get_id<GlobalOrdinal>(global_elems_x, global_elems_y, global_elems_z,
                                       iter.x, iter.y, -iter.z);
  }

  //Create the first stage of the pipeline, the filter that will
  //launch elem-data from the mesh, through the pipeline.
  GetElemNodesCoords<GlobalOrdinal,Scalar> get_nodes_coords(elemIDs, mesh, params.elem_group_size);

  //Create the second stage of the pipeline, the parallel filter that will
  //compute element-matrices and element-vectors.
  Compute_FE_Operators<GlobalOrdinal,Scalar> fe_ops;

  //Add the filters to the pipeline:
  pipe.add_filter(get_nodes_coords);
  pipe.add_filter(fe_ops);

  LockingSumIntoLinearSystem<MatrixType,VectorType>* sum_into_linsys = NULL;
  size_t num_assembly_filters = 0;
  std::vector<SumIntoLinearSystem<MatrixType,VectorType>*> linsys;

  bool use_locking = params.use_locking==1;
  if (use_locking) {
    sum_into_linsys = new LockingSumIntoLinearSystem<MatrixType,VectorType>(A, b);
    pipe.add_filter(*sum_into_linsys);
  }
  else {
    //If not using locking, create several assembly filters, each of which
    //will be responsible for assembling rows into a certain slice of the
    //global matrix.
  
    num_assembly_filters = num_threads/3;
    if (num_assembly_filters == 0) num_assembly_filters = 1;
    num_assembly_filters = 2;
  
    size_t num_rows = A.rows.size();
    size_t rows_per_thread = num_rows/num_assembly_filters;
    if (num_rows % num_assembly_filters > 0) ++rows_per_thread;
    size_t first_row = A.rows[0];
    for(int i=0; i<num_assembly_filters; ++i) {
      size_t last_row = first_row + rows_per_thread - 1;
      SumIntoLinearSystem<MatrixType,VectorType> * sum_into = new SumIntoLinearSystem<MatrixType,VectorType>(first_row, last_row, A, b);
      linsys.push_back(sum_into);
      pipe.add_filter(*sum_into);
  
      first_row += rows_per_thread;
    }
  }

  //Running the pipeline carries out the element-loop and assembly.
  pipe.run(num_threads);

  pipe.clear();

  if (use_locking) {
    std::cout << "\n{number of matrix conflicts: " << miniFE_num_matrix_conflicts << "}"<<std::endl;
    std::cout << "{number of vector conflicts: " << miniFE_num_vector_conflicts << "}"<<std::endl;
    std::cout << "matrix_suminto: " << matrix_suminto << std::endl;
  }
  else {
    std::cout << "no locking, num-assembly-filters: "<<num_assembly_filters<<std::endl;
  }

  delete sum_into_linsys;
  for(size_t i=0; i<linsys.size(); ++i) delete linsys[i];
}

}//namespace miniFE

#else
#error "ERROR, this file shouldn't be compiled if MINIFE_HAVE_TBB is not defined."
#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 79/138: perform_element_loop_TBB_pllfor1.hpp
// RELATIVE PATH: basic/perform_element_loop_TBB_pllfor1.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _perform_element_loop_TBB_pllfor1_hpp_
#define _perform_element_loop_TBB_pllfor1_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#ifdef MINIFE_HAVE_TBB

#include <LockingMatrix.hpp>
#include <LockingVector.hpp>
#include <BoxIterator.hpp>
#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <Hex8_box_utils.hpp>
#include <Hex8_ElemData.hpp>
#include <mytimer.hpp>

namespace miniFE {

//---------------------------------------------------------------------

template<typename GlobalOrdinal,typename Scalar,
         typename MatrixType, typename VectorType>
struct FEAssembleSumInto {
  const simple_mesh_description<GlobalOrdinal>* mesh;
  GlobalOrdinal* elemIDs;
  LockingMatrix<MatrixType>* A;
  LockingVector<VectorType>* b;

inline void operator()(int i)
{
  ElemData<GlobalOrdinal,Scalar> elem_data;
  GlobalOrdinal elemID = elemIDs[i];
  get_elem_nodes_and_coords(*mesh, elemID, elem_data.elem_node_ids,
                            elem_data.elem_node_coords);
  compute_element_matrix_and_vector(elem_data);
  sum_into_global_linear_system(elem_data, *A, *b);
}
};

template<typename GlobalOrdinal,
         typename MatrixType, typename VectorType>
void
perform_element_loop(const simple_mesh_description<GlobalOrdinal>& mesh,
                     const Box& local_elem_box,
                     MatrixType& A, VectorType& b,
                     Parameters& params)
{
  typedef typename MatrixType::ScalarType Scalar;

  if (A.rows.size() == 0) return;

  int num_threads = params.numthreads;

  timer_type t0 = mytimer();

  //We will iterate the local-element-box (local portion of the mesh), and
  //assemble the FE operators into the global sparse linear-system.
  
  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  GlobalOrdinal num_elems = get_num_ids<GlobalOrdinal>(local_elem_box);
  std::vector<GlobalOrdinal> elemIDs(num_elems);

  BoxIterator iter = BoxIterator::begin(local_elem_box);
  BoxIterator end  = BoxIterator::end(local_elem_box);

  for(size_t i=0; iter != end; ++iter, ++i) {
    elemIDs[i] = get_id<GlobalOrdinal>(global_elems_x, global_elems_y, global_elems_z,
                                       iter.x, iter.y, iter.z);
  }

  LockingMatrix<MatrixType> lockingA(A);
  LockingVector<VectorType> lockingb(b);

  FEAssembleSumInto<GlobalOrdinal,Scalar,MatrixType,VectorType> fe_op;
  fe_op.mesh = &mesh;
  fe_op.elemIDs = &elemIDs[0];
  fe_op.A = &lockingA;
  fe_op.b = &lockingb;
  
  typedef typename VectorType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& compute_node = b.compute_node;

  compute_node.parallel_for(elemIDs.size(), fe_op);

  std::cout << "\n{number of matrix conflicts: " << miniFE_num_matrix_conflicts << "}"<<std::endl;
  std::cout << "{number of vector conflicts: " << miniFE_num_vector_conflicts << "}"<<std::endl;
}

}//namespace miniFE

#else
#error "ERROR, this file shouldn't be compiled if MINIFE_HAVE_TBB is not defined."
#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 80/138: perform_element_loop_TBB_pllfor2.hpp
// RELATIVE PATH: basic/perform_element_loop_TBB_pllfor2.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _perform_element_loop_TBB_pllfor2_hpp_
#define _perform_element_loop_TBB_pllfor2_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#ifdef MINIFE_HAVE_TBB

#ifdef MINIFE_HAVE_CUDA
#include <CudaNode.hpp>
#endif

#include <LockingMatrix.hpp>
#include <LockingVector.hpp>
#include <ElemData.hpp>
#include <BoxIterator.hpp>
#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <Hex8_box_utils.hpp>
#include <GetNodesCoords.hpp>
#include <FEComputeElem.hpp>
#include <SumInLinSys.hpp>
#include <mytimer.hpp>

namespace miniFE {

//---------------------------------------------------------------------

template<typename GlobalOrdinal,
         typename MatrixType, typename VectorType>
void
perform_element_loop(const simple_mesh_description<GlobalOrdinal>& mesh,
                     const Box& local_elem_box,
                     MatrixType& A, VectorType& b,
                     Parameters& params)
{
  typedef typename MatrixType::ScalarType Scalar;

  if (A.rows.size() == 0) return;

  int num_threads = params.numthreads;

  timer_type t0 = mytimer();

  //We will iterate the local-element-box (local portion of the mesh), and
  //assemble the FE operators into the global sparse linear-system.
  
  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  GlobalOrdinal num_elems = get_num_ids<GlobalOrdinal>(local_elem_box);
  std::vector<GlobalOrdinal> elemIDs(num_elems);

  BoxIterator iter = BoxIterator::begin(local_elem_box);
  BoxIterator end  = BoxIterator::end(local_elem_box);

  for(size_t i=0; iter != end; ++iter, ++i) {
    elemIDs[i] = get_id<GlobalOrdinal>(global_elems_x, global_elems_y, global_elems_z,
                                       iter.x, iter.y, iter.z);
  }

  std::vector<GlobalOrdinal> node_ordinals(num_elems*Hex8::numNodesPerElem);
  std::vector<Scalar> node_coords(num_elems*Hex8::numNodesPerElem*Hex8::spatialDim);
  std::vector<Scalar> elem_matrices(num_elems*Hex8::numNodesPerElem*Hex8::numNodesPerElem);
  std::vector<Scalar> elem_vectors(num_elems*Hex8::numNodesPerElem);

  LockingMatrix<MatrixType> lockingA(A);
  LockingVector<VectorType> lockingb(b);

  GetNodesCoords<GlobalOrdinal,Scalar> get_nodes_coords;
  get_nodes_coords.elemIDs = &elemIDs[0];
  get_nodes_coords.mesh = &mesh;
  get_nodes_coords.node_ordinals = &node_ordinals[0];
  get_nodes_coords.elem_node_coords = &node_coords[0];
  
  typedef typename VectorType::ComputeNodeType ComputeNodeType;

  ComputeNodeType& compute_node = b.compute_node;

  compute_node.parallel_for(elemIDs.size(), get_nodes_coords);

  timer_type t_gn = mytimer() - t0;
  t0 = mytimer();

#ifdef MINIFE_HAVE_CUDA
  CUDANode& elem_compute_node = CUDANode::singleton();
#else
  ComputeNodeType& elem_compute_node = compute_node;
#endif
  timer_type t_ccn = mytimer() - t0;
  t0 = mytimer();

  Scalar* d_node_coords = elem_compute_node.get_buffer(&node_coords[0], node_coords.size());
  Scalar* d_elem_matrices = elem_compute_node.get_buffer(&elem_matrices[0], elem_matrices.size());
  Scalar* d_elem_vectors  = elem_compute_node.get_buffer(&elem_vectors[0], elem_vectors.size());

  elem_compute_node.copy_to_buffer(&node_coords[0], node_coords.size(), d_node_coords);

  FEComputeElem<GlobalOrdinal,Scalar> fe_compute_elem;
  fe_compute_elem.elem_node_coords = &d_node_coords[0];
  fe_compute_elem.elem_diffusion_matrix = &d_elem_matrices[0];
  fe_compute_elem.elem_source_vector = &d_elem_vectors[0];

  elem_compute_node.parallel_for(elemIDs.size(), fe_compute_elem);

  elem_compute_node.copy_from_buffer(&elem_matrices[0], elem_matrices.size(), d_elem_matrices);
  elem_compute_node.copy_from_buffer(&elem_vectors[0], elem_vectors.size(), d_elem_vectors);

 timer_type t_ce = mytimer() - t0;

  t0 = mytimer();
  SumInLinSys<GlobalOrdinal,Scalar,MatrixType,VectorType> sum_in;
  sum_in.node_ordinals = &node_ordinals[0];
  sum_in.elem_diffusion_matrix = &elem_matrices[0];
  sum_in.elem_source_vector = &elem_vectors[0];
  sum_in.A = &lockingA;
  sum_in.b = &lockingb;

  compute_node.parallel_for(elemIDs.size(), sum_in);

  timer_type t_si = mytimer() - t0;
  std::cout << "time to get nodes/coords: " << t_gn << std::endl;
  std::cout << "time to create compute-node: " << t_ccn << ", time to compute elements: " << t_ce << std::endl;
  std::cout << "time to sum into linsys: " << t_si << std::endl;
  std::cout << "\n{number of matrix conflicts: " << miniFE_num_matrix_conflicts << "}"<<std::endl;
  std::cout << "{number of vector conflicts: " << miniFE_num_vector_conflicts << "}"<<std::endl;
}

}//namespace miniFE

#else
#error "ERROR, this file shouldn't be compiled if MINIFE_HAVE_TBB is not defined."
#endif

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 81/138: sharedmem.cuh
// RELATIVE PATH: basic/sharedmem.cuh
////////////////////////////////////////////////////////////////////////////////

/*
* Copyright 1993-2006 NVIDIA Corporation.  All rights reserved.
*
* NOTICE TO USER:
*
* This source code is subject to NVIDIA ownership rights under U.S. and
* international Copyright laws.
*
* NVIDIA MAKES NO REPRESENTATION ABOUT THE SUITABILITY OF THIS SOURCE
* CODE FOR ANY PURPOSE.  IT IS PROVIDED "AS IS" WITHOUT EXPRESS OR
* IMPLIED WARRANTY OF ANY KIND.  NVIDIA DISCLAIMS ALL WARRANTIES WITH
* REGARD TO THIS SOURCE CODE, INCLUDING ALL IMPLIED WARRANTIES OF
* MERCHANTABILITY, NONINFRINGEMENT, AND FITNESS FOR A PARTICULAR PURPOSE.
* IN NO EVENT SHALL NVIDIA BE LIABLE FOR ANY SPECIAL, INDIRECT, INCIDENTAL,
* OR CONSEQUENTIAL DAMAGES, OR ANY DAMAGES WHATSOEVER RESULTING FROM LOSS
* OF USE, DATA OR PROFITS, WHETHER IN AN ACTION OF CONTRACT, NEGLIGENCE
* OR OTHER TORTIOUS ACTION, ARISING OUT OF OR IN CONNECTION WITH THE USE
* OR PERFORMANCE OF THIS SOURCE CODE.
*
* U.S. Government End Users.  This source code is a "commercial item" as
* that term is defined at 48 C.F.R. 2.101 (OCT 1995), consisting  of
* "commercial computer software" and "commercial computer software
* documentation" as such terms are used in 48 C.F.R. 12.212 (SEPT 1995)
* and is provided to the U.S. Government only as a commercial end item.
* Consistent with 48 C.F.R.12.212 and 48 C.F.R. 227.7202-1 through
* 227.7202-4 (JUNE 1995), all U.S. Government End Users acquire the
* source code with only those rights set forth herein.
*/

#ifndef _SHAREDMEM_H_
#define _SHAREDMEM_H_

//****************************************************************************
// Because dynamically sized shared memory arrays are declared "extern",
// we can't templatize them directly.  To get around this, we declare a 
// simple wrapper struct that will declare the extern array with a different 
// name depending on the type.  This avoids compiler errors about duplicate
// definitions.
// 
// To use dynamically allocated shared memory in a templatized __global__ or 
// __device__ function, just replace code like this:
//
//
//  template<class T>
//  __global__ void
//  foo( T* g_idata, T* g_odata) 
//  {
//      // Shared mem size is determined by the host app at run time
//      extern __shared__  T sdata[];
//      ...
//      doStuff(sdata);
//      ...
//   }
//  
//   With this
//  template<class T>
//  __global__ void
//  foo( T* g_idata, T* g_odata) 
//  {
//      // Shared mem size is determined by the host app at run time
//      SharedMemory<T> smem;
//      T* sdata = smem.getPointer();
//      ...
//      doStuff(sdata);
//      ...
//   }
//****************************************************************************

// This is the un-specialized struct.  Note that we prevent instantiation of this 
// struct by putting an undefined symbol in the function body so it won't compile.
template <typename T>
struct SharedMemory
{
    // Ensure that we won't compile any un-specialized types
    __device__ T* getPointer() {
        extern __device__ void error(void);
        error();
        return NULL;
    }
};

// Following are the specializations for the following types.
// int, uint, char, uchar, short, ushort, long, ulong, bool, float, and double
// One could also specialize it for user-defined types.

template <>
struct SharedMemory <int>
{
    __device__ int* getPointer() { extern __shared__ int s_int[]; return s_int; }    
};

template <>
struct SharedMemory <unsigned int>
{
    __device__ unsigned int* getPointer() { extern __shared__ unsigned int s_uint[]; return s_uint; }    
};

template <>
struct SharedMemory <char>
{
    __device__ char* getPointer() { extern __shared__ char s_char[]; return s_char; }    
};

template <>
struct SharedMemory <unsigned char>
{
    __device__ unsigned char* getPointer() { extern __shared__ unsigned char s_uchar[]; return s_uchar; }    
};

template <>
struct SharedMemory <short>
{
    __device__ short* getPointer() { extern __shared__ short s_short[]; return s_short; }    
};

template <>
struct SharedMemory <unsigned short>
{
    __device__ unsigned short* getPointer() { extern __shared__ unsigned short s_ushort[]; return s_ushort; }    
};

template <>
struct SharedMemory <long>
{
    __device__ long* getPointer() { extern __shared__ long s_long[]; return s_long; }    
};

template <>
struct SharedMemory <unsigned long>
{
    __device__ unsigned long* getPointer() { extern __shared__ unsigned long s_ulong[]; return s_ulong; }    
};

template <>
struct SharedMemory <bool>
{
    __device__ bool* getPointer() { extern __shared__ bool s_bool[]; return s_bool; }    
};

template <>
struct SharedMemory <float>
{
    __device__ float* getPointer() { extern __shared__ float s_float[]; return s_float; }    
};

template <>
struct SharedMemory <double>
{
    __device__ double* getPointer() { extern __shared__ double s_double[]; return s_double; }    
};


#endif //_SHAREDMEM_H_



////////////////////////////////////////////////////////////////////////////////
// FILE 82/138: simple_mesh_description.hpp
// RELATIVE PATH: basic/simple_mesh_description.hpp
////////////////////////////////////////////////////////////////////////////////


#ifndef _simple_mesh_description_hpp_
#define _simple_mesh_description_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <utils.hpp>
#include <set>
#include <map>

namespace miniFE {

template<typename GlobalOrdinal>
class simple_mesh_description {
public:
  simple_mesh_description(const Box& global_box_in, const Box& local_box_in)
  {
   Box local_node_box;
    for(int i=0; i<3; ++i) {
      global_box[i][0] = global_box_in[i][0];
      global_box[i][1] = global_box_in[i][1];
      local_box[i][0] = local_box_in[i][0];
      local_box[i][1] = local_box_in[i][1];
      local_node_box[i][0] = local_box_in[i][0];
      local_node_box[i][1] = local_box_in[i][1];
      //num-owned-nodes == num-elems+1 in this dimension if the elem box is not empty
      //and we are at the high end of the global range in that dimension:
      if (local_box_in[i][1] > local_box_in[i][0] && local_box_in[i][1] == global_box[i][1]) local_node_box[i][1] += 1;
    }

    int max_node_x = global_box[0][1]+1;
    int max_node_y = global_box[1][1]+1;
    int max_node_z = global_box[2][1]+1;
    create_map_id_to_row(max_node_x, max_node_y, max_node_z, local_node_box,
                         map_ids_to_rows);

    //As described in analytic_soln.hpp,
    //we will impose a 0 boundary-condition on faces x=0, y=0, z=0, y=1, z=1
    //we will impose a 1 boundary-condition on face x=1

#ifdef MINIFE_DEBUG
std::cout<<std::endl;
#endif
    const int X=0;
    const int Y=1;
    const int Z=2;

    const int x1 = max_node_x - 1;
    const int y1 = max_node_y - 1;
    const int z1 = max_node_z - 1;

    //if we're on the x=0 face:
    if (global_box[X][0] == local_box[X][0]) {
      int miny = local_node_box[Y][0];
      int minz = local_node_box[Z][0];
      int maxy = local_node_box[Y][1];
      int maxz = local_node_box[Z][1];
      //expand y and z dimensions to include ghost layer
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[Y][1] < max_node_y) ++maxy;
      if (local_node_box[Z][1] < max_node_z) ++maxz;

      for(int iz=minz; iz<maxz; ++iz) {
        for(int iy=miny; iy<maxy; ++iy) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             0, iy, iz);
#ifdef MINIFE_DEBUG
std::cout<<"x=0 BC, node "<<nodeID<<", (0,"<<iy<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the y=0 face:
    if (global_box[Y][0] == local_box[Y][0]) {
      int minx = local_node_box[X][0];
      int minz = local_node_box[Z][0];
      int maxx = local_node_box[X][1];
      int maxz = local_node_box[Z][1];
      //expand x and z dimensions to include ghost layer
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[X][1] < max_node_x) ++maxx;
      if (local_node_box[Z][1] < max_node_z) ++maxz;

      for(int iz=minz; iz<maxz; ++iz) {
        for(int ix=minx; ix<maxx; ++ix) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, 0, iz);
#ifdef MINIFE_DEBUG
std::cout<<"y=0 BC, node "<<nodeID<<", ("<<ix<<",0,"<<iz<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the z=0 face:
    if (global_box[Z][0] == local_box[Z][0]) {
      int minx = local_node_box[X][0];
      int miny = local_node_box[Y][0];
      int maxx = local_node_box[X][1];
      int maxy = local_node_box[Y][1];
      //expand x and y dimensions to include ghost layer
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[X][1] < max_node_x) ++maxx;
      if (local_node_box[Y][1] < max_node_y) ++maxy;

      for(int iy=miny; iy<maxy; ++iy) {
        for(int ix=minx; ix<maxx; ++ix) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, iy, 0);
#ifdef MINIFE_DEBUG
std::cout<<"z=0 BC, node "<<nodeID<<", ("<<ix<<","<<iy<<",0)"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the x=1 face:
    if (global_box[X][1] == local_box[X][1]) {
      int minz = local_node_box[Z][0];
      int miny = local_node_box[Y][0];
      int maxz = local_node_box[Z][1];
      int maxy = local_node_box[Y][1];
      //expand z and y dimensions to include ghost layer
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[Z][1] < max_node_z) ++maxz;
      if (local_node_box[Y][1] < max_node_y) ++maxy;

      for(int iy=miny; iy<maxy; ++iy) {
        for(int iz=minz; iz<maxz; ++iz) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             x1, iy, iz);
          int row = map_id_to_row(nodeID);
#ifdef MINIFE_DEBUG
std::cout<<"x=1 BC, node "<<nodeID<<", row "<<row<<", ("<<x1<<","<<iy<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_1.insert(row);
        }
      }
    }

    //if we're on the y=1 face:
    if (global_box[Y][1] == local_box[Y][1]) {
      int minz = local_node_box[Z][0];
      int minx = local_node_box[X][0];
      int maxz = local_node_box[Z][1];
      int maxx = local_node_box[X][1];
      //expand z and x dimensions to include ghost layer
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Z][1] < max_node_z) ++maxz;
      if (local_node_box[X][1] < max_node_x) ++maxx;

      for(int ix=minx; ix<maxx; ++ix) {
        for(int iz=minz; iz<maxz; ++iz) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, y1, iz);
#ifdef MINIFE_DEBUG
std::cout<<"y=1 BC, node "<<nodeID<<", ("<<ix<<","<<y1<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the z=1 face:
    if (global_box[Z][1] == local_box[Z][1]) {
      int miny = local_node_box[Y][0];
      int minx = local_node_box[X][0];
      int maxy = local_node_box[Y][1];
      int maxx = local_node_box[X][1];
      //expand x and y dimensions to include ghost layer
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Y][1] < max_node_y) ++maxy;
      if (local_node_box[X][1] < max_node_x) ++maxx;

      for(int ix=minx; ix<maxx; ++ix) {
        for(int iy=miny; iy<maxy; ++iy) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, iy, z1);
#ifdef MINIFE_DEBUG
std::cout<<"z=1 BC, node "<<nodeID<<", ("<<ix<<","<<iy<<","<<z1<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

  }

  GlobalOrdinal map_id_to_row(const GlobalOrdinal& id) const
  {
    return find_row_for_id(id, map_ids_to_rows);
  }

  std::set<GlobalOrdinal> bc_rows_0;
  std::set<GlobalOrdinal> bc_rows_1;
  std::map<GlobalOrdinal,GlobalOrdinal> map_ids_to_rows;
  Box global_box;
  Box local_box;
};//class simple_mesh_description

}//namespace miniFE

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 83/138: time_kernels.hpp
// RELATIVE PATH: basic/time_kernels.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _time_kernels_hpp_
#define _time_kernels_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <cmath>

#include <Vector_functions.hpp>
#include <mytimer.hpp>

#ifdef MINIFE_HAVE_CUDA
#include <cuda.h>
#endif

namespace miniFE {

template<typename OperatorType,
         typename VectorType,
         typename Matvec>
void
time_kernels(OperatorType& A,
             const VectorType& b,
             VectorType& x,
             Matvec matvec,
             typename OperatorType::LocalOrdinalType max_iter,
             typename OperatorType::ScalarType& xdotp,
             timer_type* my_kern_times)
{
  typedef typename OperatorType::ScalarType ScalarType;
  typedef typename OperatorType::LocalOrdinalType OrdinalType;
  typedef typename TypeTraits<ScalarType>::magnitude_type magnitude_type;

  timer_type t0 = 0, tWAXPY = 0, tDOT = 0, tMATVEC = 0;

  int myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (!A.has_local_indices) {
    std::cerr << "miniFE::time_kernels ERROR, A.has_local_indices is false, needs to be true. This probably means "
       << "miniFE::make_local_matrix(A) was not called prior to calling miniFE::time_kernels."
       << std::endl;
    return;
  }

  OrdinalType nrows = A.rows.size();
  OrdinalType ncols = A.num_cols;

  VectorType p(0, ncols, b.compute_node);

  ScalarType one = 1.0;
  ScalarType zero = 0.0;

  typedef typename VectorType::ComputeNodeType ComputeNodeType;
  ComputeNodeType& compute_node = x.compute_node;

  //The following lines that create and initialize buffers are no-ops in many
  //cases, but perform actual allocations and copies if a off-cpu device such as
  //a GPU is being used by compute_node.

  //Do any required allocations for buffers that will be needed during CG:
  ScalarType* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  ScalarType* d_p = compute_node.get_buffer(&p.coefs[0], p.coefs.size());
  ScalarType* d_b = compute_node.get_buffer(&b.coefs[0], b.coefs.size());
  OrdinalType* d_Arowoff = compute_node.get_buffer(&A.row_offsets[0], A.row_offsets.size());
  OrdinalType* d_Acols   = compute_node.get_buffer(&A.packed_cols[0], A.packed_cols.size());
  ScalarType* d_Acoefs  = compute_node.get_buffer(&A.packed_coefs[0], A.packed_coefs.size());

  //Copy data to buffers that need to be initialized from input data:
  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&b.coefs[0], b.coefs.size(), d_b);
  compute_node.copy_to_buffer(&A.row_offsets[0], A.row_offsets.size(), d_Arowoff);
  compute_node.copy_to_buffer(&A.packed_cols[0], A.packed_cols.size(), d_Acols);
  compute_node.copy_to_buffer(&A.packed_coefs[0], A.packed_coefs.size(), d_Acoefs);

  TICK();
  for(OrdinalType i=0; i<max_iter; ++i) {
    waxpby(one, x, zero, x, p);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tWAXPY);

  TICK();
  for(OrdinalType i=0; i<max_iter; ++i) {
    matvec(A, p, x);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tMATVEC);

  TICK();
  xdotp = 0;
  for(OrdinalType i=0; i<max_iter; ++i) {
    xdotp += dot(x, p);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tDOT);

  my_kern_times[WAXPY] = tWAXPY;
  my_kern_times[DOT] = tDOT;
  my_kern_times[MATVEC] = tMATVEC;
  my_kern_times[TOTAL] = 0;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 84/138: utest.cpp
// RELATIVE PATH: basic/utest.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER
#include <iostream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <utest_case.hpp>
#include <utest_cases.hpp>

int main(int argc, char** argv) {

#ifdef HAVE_MPI
  MPI_Init(&argc, &argv);
#endif

  //utest_case.hpp declares the 'get_utest_cases' function.

  std::vector<utest_case*>& utest_cases = get_utest_cases();
  bool tests_passed = true;

  for(size_t i=0; i<utest_cases.size(); ++i) {
    bool passed = utest_cases[i]->run();
    if (passed) std::cout << "   pass: " << utest_cases[i]->name() << std::endl;
    else {
      std::cout << "!!!FAIL: " << utest_cases[i]->name() << std::endl;
      tests_passed = false;
    }
  }

  if (!tests_passed) {
    std::cout << "at least 1 test failed."<<std::endl;
  }

#ifdef HAVE_MPI
  MPI_Finalize();
#endif

  return 0;
}




////////////////////////////////////////////////////////////////////////////////
// FILE 85/138: utest_case.hpp
// RELATIVE PATH: basic/utest_case.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _utest_case_hpp_
#define _utest_case_hpp_

#include <vector>

class utest_case;

std::vector<utest_case*>& get_utest_cases()
{
  static std::vector<utest_case*> utest_cases;
  return utest_cases;
}

//When a class that inherits the utest_case class is constructed,
//it gets added to the vector of utest_cases returned by
//the above 'get_utest_cases' function.
class utest_case {
public:
  utest_case(){ get_utest_cases().push_back(this); }
  ~utest_case(){}
  virtual const char* name() = 0;
  virtual bool run() = 0;
};

//The following macro declares and instantiates a class that
//inherits the above utest_case interfaces.
//
//use the macro like this:
//   UTEST_CASE(mytest)
//   {
//      ... test code here ...
//   }
//
//See example usages in utest_cases.hpp
//
#define UTEST_CASE(TESTNAME) \
  class TESTNAME##_utest : public utest_case { \
  public: \
    TESTNAME##_utest(){} \
    const char* name() {return #TESTNAME;} \
    bool run(); \
  }; \
  \
  TESTNAME##_utest instance_##TESTNAME##_utest; \
  \
  bool TESTNAME##_utest::run()

#define TEST_EQUAL(A,B) \
  if ((A) != (B)) return false;

#define TEST_EQUAL_TOL(A,B,tol) \
  if (std::abs((A) - (B)) > tol) return false;

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 86/138: utest_cases.hpp
// RELATIVE PATH: basic/utest_cases.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _utest_cases_hpp_
#define _utest_cases_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <iostream>
#include <cmath>

#include <BoxPartition.hpp>
#include <box_utils.hpp>
#include <simple_mesh_description.hpp>
#include <generate_matrix_structure.hpp>
#include <Hex8.hpp>
#include <Hex8_box_utils.hpp>
#include <assemble_FE_data.hpp>
#include <Parameters.hpp>
#include <make_local_matrix.hpp>
#include <exchange_externals.hpp>
#include <Vector_functions.hpp>
#include <BoxIterator.hpp>
#include <mytimer.hpp>

#include <SerialComputeNode.hpp>

#ifdef MINIFE_HAVE_TPI
#include <TPI.h>
#include <TPINode.hpp>
#endif

#ifdef MINIFE_HAVE_TBB
#include <tbb/task_scheduler_init.h>
#include <TBBNode.hpp>
#endif

#ifdef MINIFE_HAVE_CUDA
#include <CudaNode.hpp>
#endif

#include <utest_case.hpp>

typedef MINIFE_SCALAR Scalar;
typedef MINIFE_LOCAL_ORDINAL LocalOrdinal;
typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinal;

template<typename T>
inline
int check_get_id(int nx, int ny, int nz, int x, int y, int z, T expected, const char* testname)
{
  T val = miniFE::get_id<T>(nx,ny,nz,x,y,z);
  if (val != expected) {
    std::cout << testname << " failed. val=" << val<<", expected " << expected << std::endl;
    return -1;
  }
  return 0;
}

UTEST_CASE(box_partition)
{
  int global_box[3][2] = { { 0, 2000 }, { 0, 2000}, { 0, 2000} };
  int numprocs = 4, myproc = 0;

  int (*local_boxes0)[3][2] = (int(*)[3][2])std::malloc(sizeof(int)*numprocs*3*2);
  int (*local_boxes1)[3][2] = (int(*)[3][2])std::malloc(sizeof(int)*numprocs*3*2);
  int (*local_boxes2)[3][2] = (int(*)[3][2])std::malloc(sizeof(int)*numprocs*3*2);
  int (*local_boxes3)[3][2] = (int(*)[3][2])std::malloc(sizeof(int)*numprocs*3*2);

  box_partition(0, numprocs, 2, global_box, local_boxes0);
  box_partition(0, numprocs, 2, global_box, local_boxes1);
  box_partition(0, numprocs, 2, global_box, local_boxes2);
  box_partition(0, numprocs, 2, global_box, local_boxes3);

  for(int i=1; i<numprocs; ++i) {
    if (miniFE::get_num_ids<int>(local_boxes0[i]) !=
        miniFE::get_num_ids<int>(local_boxes0[0])) {
      return false;
    }
    if (miniFE::get_num_ids<int>(local_boxes1[i]) !=
        miniFE::get_num_ids<int>(local_boxes1[0])) {
      return false;
    }
    if (miniFE::get_num_ids<int>(local_boxes2[i]) !=
        miniFE::get_num_ids<int>(local_boxes2[0])) {
      return false;
    }
    if (miniFE::get_num_ids<int>(local_boxes3[i]) !=
        miniFE::get_num_ids<int>(local_boxes3[0])) {
      return false;
    }

    if (miniFE::get_num_ids<int>(local_boxes0[i]) < 0 ||
        miniFE::get_num_ids<int>(local_boxes0[i]) > 2000000000) {
      return false;
    }
  }

  std::free(local_boxes0);
  std::free(local_boxes1);
  std::free(local_boxes2);
  std::free(local_boxes3);

  return true;
}

UTEST_CASE(generate_matrix_structure1)
{
  int global_box[3][2] = {{ 0, 1 }, { 0, 1 }, { 0, 1 } };
  int box[3][2] = {{ 0, 1 }, { 0, 1 }, { 0, 1 } };

  miniFE::simple_mesh_description<int> mesh(global_box, box);

  SerialComputeNode compute_node;
  miniFE::CSRMatrix<Scalar, int, int, SerialComputeNode> A(compute_node);

  miniFE::generate_matrix_structure(mesh, A);

  int nodes_x = global_box[0][1]+1;
  int nodes_y = global_box[1][1]+1;
  int nodes_z = global_box[2][1]+1;
  int nrows = nodes_x*nodes_y*nodes_z;
  
  if (A.rows.size() != nrows) {
    return false;
  }

  if (A.row_offsets[nrows] != 64) {
    return false;
  }

  return true;
}

UTEST_CASE(generate_matrix_structure2)
{
  int global_box[3][2] = {{ 0, 2 }, { 0, 2 }, { 0, 2 } };
  int box[3][2] = {{ 0, 2 }, { 0, 2 }, { 0, 2 } };

  miniFE::simple_mesh_description<int> mesh(global_box, box);

  SerialComputeNode compute_node;
  miniFE::CSRMatrix<Scalar, int, int,SerialComputeNode> A(compute_node);

  int nodes_x = global_box[0][1]+1;
  int nodes_y = global_box[1][1]+1;
  int nodes_z = global_box[2][1]+1;
  int nrows = nodes_x*nodes_y*nodes_z;
  
  if (nrows != 27) {
    return false;
  }

  miniFE::generate_matrix_structure(mesh, A);

  if (A.row_offsets.size() != nrows+1) {
    return false;
  }

  if (A.row_offsets[nrows] != 343) {
    return false;
  }

  if (A.row_offsets[14]-A.row_offsets[13] != 27) {
    return false;
  }

  return true;
}

UTEST_CASE(get_hex8_node_coords_3d)
{
  std::vector<Scalar> coords(24);
  coords[0] = 0;
  coords[1] = 0;
  coords[2] = 0;
  coords[3] = 1;
  coords[4] = 0;
  coords[5] = 0;
  coords[6] = 1;
  coords[7] = 0;
  coords[8] = -1;
  coords[9] = 0;
  coords[10] = 0;
  coords[11] = -1;
  coords[12] = 0;
  coords[13] = 1;
  coords[14] = 0;
  coords[15] = 1;
  coords[16] = 1;
  coords[17] = 0;
  coords[18] = 1;
  coords[19] = 1;
  coords[20] = -1;
  coords[21] = 0;
  coords[22] = 1;
  coords[23] = -1;

  std::vector<Scalar> testcoords(24);

  miniFE::get_hex8_node_coords_3d(0, 0, 0, 1.0, &testcoords[0]);

  if (coords != testcoords) {
    return false;
  }

  return true;
}

inline
void get_test_elem_mat(std::vector<Scalar>& elem_mat)
{
//after much careful debugging, I'm convinced that the following is a
//correct element-diffusion matrix for the element with local-node-0 at
//coordinates 0,0,0. So pasting this into a unit-test will guard against
//unintended changes as I continue working on the code for various reasons.

  elem_mat.resize(36);
elem_mat[0] = 0.6666666664477059;
elem_mat[1] = 1.094804871759614e-10;
elem_mat[2] = -0.1666666666666667;
elem_mat[3] = 1.094805019211109e-10;
elem_mat[4] = 1.094804871759614e-10;
elem_mat[5] = -0.1666666666666667;
elem_mat[6] = -0.1666666667761472;
elem_mat[7] = -0.1666666666666667;
elem_mat[8] = 0.666666666447706;
elem_mat[9] = 1.094804941148553e-10;
elem_mat[10] = -0.1666666666666667;
elem_mat[11] = -0.1666666666666667;
elem_mat[12] = 1.094804732981736e-10;
elem_mat[13] = -0.1666666666666667;
elem_mat[14] = -0.1666666667761472;
elem_mat[15] = 0.666666666447706;
elem_mat[16] = 1.094804841401953e-10;
elem_mat[17] = -0.1666666667761472;
elem_mat[18] = -0.1666666666666667;
elem_mat[19] = 1.094804871759614e-10;
elem_mat[20] = -0.1666666666666667;
elem_mat[21] = 0.6666666664477059;
elem_mat[22] = -0.1666666666666668;
elem_mat[23] = -0.1666666667761472;
elem_mat[24] = -0.1666666666666667;
elem_mat[25] = 1.094804702624075e-10;
elem_mat[26] = 0.666666666447706;
elem_mat[27] = 1.094804802370675e-10;
elem_mat[28] = -0.1666666666666667;
elem_mat[29] = 1.094804698287266e-10;
elem_mat[30] = 0.666666666447706;
elem_mat[31] = 1.094805079926431e-10;
elem_mat[32] = -0.1666666666666667;
elem_mat[33] = 0.666666666447706;
elem_mat[34] = 1.094804663592797e-10;
elem_mat[35] = 0.666666666447706;
}

UTEST_CASE(diffusionMatrix)
{
  std::vector<Scalar> elem_mat_correct(64);
  get_test_elem_mat(elem_mat_correct);

  const size_t len = miniFE::Hex8::numNodesPerElem*miniFE::Hex8::numNodesPerElem;
  Scalar elem_mat[len];
  Scalar testcoords[miniFE::Hex8::numNodesPerElem*miniFE::Hex8::spatialDim];

  miniFE::get_hex8_node_coords_3d(0, 0, 0, 1.0, &testcoords[0]);

  miniFE::Hex8::diffusionMatrix_symm(testcoords, elem_mat);

  for(size_t i=0; i<len; ++i) {
    if (std::abs(elem_mat[i] - elem_mat_correct[i]) > 1.e-6) {
      return false;
    }
  }

  Scalar elem_vec_correct[miniFE::Hex8::numNodesPerElem];
  elem_vec_correct[0] = 0.125;
  elem_vec_correct[1] = 0.125;
  elem_vec_correct[2] = 0.125;
  elem_vec_correct[3] = 0.125;
  elem_vec_correct[4] = 0.125;
  elem_vec_correct[5] = 0.125;
  elem_vec_correct[6] = 0.125;
  elem_vec_correct[7] = 0.125;

  Scalar elem_vec[miniFE::Hex8::numNodesPerElem];
  miniFE::Hex8::sourceVector(testcoords, elem_vec);

  const size_t nn = miniFE::Hex8::numNodesPerElem;
  for(size_t i=0; i<nn; ++i) {
    if (std::abs(elem_vec[i] - elem_vec_correct[i]) > 1.e-13) {
      return false;
    }
  }

  return true;
}

UTEST_CASE(sum_into_row)
{
  SerialComputeNode compute_node;
  miniFE::CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> A(compute_node);
  A.rows.resize(1,0);
  A.row_offsets.resize(2,0);
  A.row_offsets[1] = 4;
  A.packed_cols.resize(4);
  A.packed_cols[0] = 0;
  A.packed_cols[1] = 1;
  A.packed_cols[2] = 2;
  A.packed_cols[3] = 3;
  A.packed_coefs.resize(4,0);

  std::vector<int> indices(4);
  indices[0] = 2;
  indices[1] = 0;
  indices[2] = 1;
  indices[3] = 3;
  std::vector<Scalar> coefs(4);
  coefs[0] = 2.0;
  coefs[1] = 0.0;
  coefs[2] = 1.0;
  coefs[3] = 3.0;

  miniFE::sum_into_row(0, 4, &indices[0], &coefs[0], A);

  coefs[0] = 0.0;
  coefs[1] = 1.0;
  coefs[2] = 2.0;
  coefs[3] = 3.0;

  if (coefs != A.packed_coefs) {
    return false;
  }

  return true;
}

UTEST_CASE(sum_in_elem_matrix)
{
  SerialComputeNode compute_node;
  miniFE::CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> A(compute_node);
  A.rows.resize(4,0);
  A.rows[0] = 0;
  A.rows[1] = 1;
  A.rows[2] = 2;
  A.rows[3] = 3;
  A.row_offsets.resize(5,0);
  A.row_offsets[1] = 4;
  A.row_offsets[2] = 8;
  A.row_offsets[3] = 12;
  A.row_offsets[4] = 16;
  A.packed_cols.resize(16);
  A.packed_cols[0] = 0;
  A.packed_cols[1] = 1;
  A.packed_cols[2] = 2;
  A.packed_cols[3] = 3;
  A.packed_cols[4] = 0;
  A.packed_cols[5] = 1;
  A.packed_cols[6] = 2;
  A.packed_cols[7] = 3;
  A.packed_cols[8] = 0;
  A.packed_cols[9] = 1;
  A.packed_cols[10] = 2;
  A.packed_cols[11] = 3;
  A.packed_cols[12] = 0;
  A.packed_cols[13] = 1;
  A.packed_cols[14] = 2;
  A.packed_cols[15] = 3;

  A.packed_coefs.resize(16,0);

  std::vector<int> indices(4);
  indices[0] = 2;
  indices[1] = 0;
  indices[2] = 1;
  indices[3] = 3;
  std::vector<Scalar> coefs(16);
  coefs[0] = 2.0;
  coefs[1] = 0.0;
  coefs[2] = 1.0;
  coefs[3] = 3.0;
  coefs[4] = 2.0;
  coefs[5] = 0.0;
  coefs[6] = 1.0;
  coefs[7] = 3.0;
  coefs[8] = 2.0;
  coefs[9] = 0.0;
  coefs[10] = 1.0;
  coefs[11] = 3.0;
  coefs[12] = 2.0;
  coefs[13] = 0.0;
  coefs[14] = 1.0;
  coefs[15] = 3.0;

  miniFE::sum_in_elem_matrix(4, &indices[0], &coefs[0], A);

  coefs[0] = 0.0;
  coefs[1] = 1.0;
  coefs[2] = 2.0;
  coefs[3] = 3.0;
  coefs[4] = 0.0;
  coefs[5] = 1.0;
  coefs[6] = 2.0;
  coefs[7] = 3.0;
  coefs[8] = 0.0;
  coefs[9] = 1.0;
  coefs[10] = 2.0;
  coefs[11] = 3.0;
  coefs[12] = 0.0;
  coefs[13] = 1.0;
  coefs[14] = 2.0;
  coefs[15] = 3.0;

  if (coefs != A.packed_coefs) {
    return false;
  }

  return true;
}

UTEST_CASE(assemble_FE_data)
{
  int global_box[3][2] = {{ 0, 1 }, { 0, 1 }, { 0, 1 } };
  int box[3][2] = {{ 0, 1 }, { 0, 1 }, { 0, 1 } };

  miniFE::simple_mesh_description<int> mesh(global_box, box);

  SerialComputeNode compute_node;
  miniFE::CSRMatrix<Scalar, int, int, SerialComputeNode> A(compute_node);

  miniFE::generate_matrix_structure(mesh, A);

  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> b(0, 8, compute_node);

  const int num_nodes = 8;

  std::vector<Scalar> symm_elem_mat_correct;
  get_test_elem_mat(symm_elem_mat_correct);
  std::vector<Scalar> full_elem_mat_correct(num_nodes*num_nodes);

  int offset = 0;
  for(int i=0; i<num_nodes; ++i) {
    for(int j=0; j<num_nodes; ++j) {
      if (j>=i) {
        Scalar coef = symm_elem_mat_correct[offset++];
        full_elem_mat_correct[i*num_nodes+j] = coef;
        full_elem_mat_correct[j*num_nodes+i] = coef;
      }
    }
  }

  std::vector<int> elem_node_ids(num_nodes);
  elem_node_ids[0] = 0;
  elem_node_ids[1] = 1;
  elem_node_ids[2] = 5;
  elem_node_ids[3] = 4;
  elem_node_ids[4] = 2;
  elem_node_ids[5] = 3;
  elem_node_ids[6] = 7;
  elem_node_ids[7] = 6;

  //now for each row of of the 8x8 elem_mat_correct, reorder that
  //row according to the order of elem_node_ids, rows and columns.
  std::vector<Scalar> elem_mat_reordered(num_nodes*num_nodes);
  offset = 0;
  int row = 0;
  for(int i=0; i<num_nodes; ++i) {
    row = num_nodes*elem_node_ids[i];
    for(int j=0; j<num_nodes; ++j) {
      elem_mat_reordered[row+elem_node_ids[j]] = full_elem_mat_correct[offset+j];
    }
    offset += num_nodes;
  }

  //now elem_mat_reordered should contain the same coefficients,
  //in the same order, as the assembled-matrix coefficients that will be
  //produced in A by assemble_FE_data:

  miniFE::Parameters params;
  params.use_locking = 1;

  miniFE::assemble_FE_data(mesh, A, b, params);

  std::vector<Scalar>& assembled_mat = A.packed_coefs;

  for(size_t i=0; i<elem_mat_reordered.size(); ++i) {
    if (std::abs(elem_mat_reordered[i] - assembled_mat[i]) > 1.e-13) {
      return false;
    }
  }

  return true;
}

UTEST_CASE(pll_matvec2)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 2) {
    if (myproc == 0) std::cout <<"pll_matvec2_utest only runs when numprocs=2."<<std::endl;
    return true;
  }

  //create the following matrix and vector:
  //
  // A = | 1 1      |  x = | 1 |
  //     | 2 1 -1 1 |      | 2 |
  //     |  -2  1   |      | 3 |
  //     |   2    1 |      | 4 |
  //
  // with the first 2 rows on proc 0 and the other rows on proc 1.
  //
  //So a matvec should produce y = | 3 |
  //                               | 5 |
  //                               |-1 |
  //                               | 8 |

  SerialComputeNode compute_node;

  miniFE::CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> A(compute_node);
  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> x(myproc, 4,compute_node) ,y(myproc, 4,compute_node);

  A.rows.resize(2, 0);
  if (myproc == 0) {
    A.rows[0] = 0; A.rows[1] = 1;
  }
  else {
    A.rows[0] = 2; A.rows[1] = 3;
  }

  A.row_offsets.resize(3, 0);
  if (myproc == 0) {
    A.row_offsets[1] = 2; A.row_offsets[2] = 6;
  }
  else {
    A.row_offsets[1] = 2; A.row_offsets[2] = 4;
  }

  if (myproc == 0) {
    A.packed_cols.resize(6, 0);
    A.packed_cols[1] = 1;
    A.packed_cols[2] = 0;
    A.packed_cols[3] = 1;
    A.packed_cols[4] = 2;
    A.packed_cols[5] = 3;
  }
  else {
    A.packed_cols.resize(4, 0);
    A.packed_cols[0] = 1;
    A.packed_cols[1] = 2;
    A.packed_cols[2] = 1;
    A.packed_cols[3] = 3;
  }
  if (myproc == 0) {
    A.packed_coefs.resize(6, 1);
    A.packed_coefs[2] = 2;
    A.packed_coefs[4] = -1;
  }
  else {
    A.packed_coefs.resize(4, 1);
    A.packed_coefs[0] = -2;
    A.packed_coefs[2] = 2;
  }

  if (myproc == 0) {
    x.coefs[0] = 1; x.coefs[1] = 2;
  }
  else {
    x.coefs[0] = 3; x.coefs[1] = 4;
  }

  miniFE::make_local_matrix(A);
  miniFE::exchange_externals(A, x);
  miniFE::matvec(A, x, y);

  if (myproc == 0) {
    if (y.coefs[0] != 3.0 || y.coefs[1] != 5.0) {
      std::cout << "proc 0: pll_matvec2_utest failed" << std::endl;
      return false;
    }
  }
  else {
    if (y.coefs[0] != -1.0 || y.coefs[1] != 8.0) {
      std::cout << "proc 1: pll_matvec2_utest failed" << std::endl;
      return false;
    }
  }

  return true;
}

UTEST_CASE(pll_matvec3)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 3) {
    if (myproc == 0) std::cout <<"pll_matvec3_utest only runs when numprocs=3."<<std::endl;
    return true;
  }

  //create the following matrix and vector:
  //
  // cols: 0  1  2  3  4  5 
  // A = | 1       -1        |  x = | 1 |
  //     |    1          -1  |      | 2 |
  //     | 2     1    -1     |      | 3 |
  //     |          1        |      | 4 |
  //     |    2        1     |      | 5 |
  //     |          2     1  |      | 6 |
  //
  // with the first 2 rows on proc 0, next 2 on proc 1, last 2 on proc 2.
  //
  //So a matvec should produce y = |-3 |
  //                               |-4 |
  //                               | 0 |
  //                               | 4 |
  //                               | 9 |
  //                               |14 |

  SerialComputeNode compute_node;

  miniFE::CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> A(compute_node);
  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,SerialComputeNode> x(myproc, 6, compute_node) ,y(myproc, 6, compute_node);

  A.rows.resize(2, 0);
  A.rows[0] = myproc*2; A.rows[1] = myproc*2+1;

  A.row_offsets.resize(3, 0);
  if (myproc == 0) {
    A.row_offsets[1] = 2; A.row_offsets[2] = 4;
  }
  else if (myproc == 1) {
    A.row_offsets[1] = 3; A.row_offsets[2] = 4;
  }
  else {
    A.row_offsets[1] = 2; A.row_offsets[2] = 4;
  }

  A.packed_cols.resize(4, 0);
  if (myproc == 0) {
    A.packed_cols[1] = 3;
    A.packed_cols[2] = 1;
    A.packed_cols[3] = 5;
  }
  else if (myproc == 1) {
    A.packed_cols[1] = 2;
    A.packed_cols[2] = 4;
    A.packed_cols[3] = 3;
  }
  else {
    A.packed_cols[0] = 1;
    A.packed_cols[1] = 4;
    A.packed_cols[2] = 3;
    A.packed_cols[3] = 5;
  }

  A.packed_coefs.resize(4, 1);
  if (myproc == 0) {
    A.packed_coefs[1] = -1;
    A.packed_coefs[3] = -1;
  }
  else if (myproc == 1) {
    A.packed_coefs[0] = 2;
    A.packed_coefs[2] = -1;
  }
  else {
    A.packed_coefs[0] = 2;
    A.packed_coefs[2] = 2;
  }

  if (myproc == 0) {
    x.coefs[0] = 1; x.coefs[1] = 2;
  }
  else if (myproc == 1) {
    x.coefs[0] = 3; x.coefs[1] = 4;
  }
  else {
    x.coefs[0] = 5; x.coefs[1] = 6;
  }

  miniFE::make_local_matrix(A);
  miniFE::exchange_externals(A, x);
  miniFE::matvec(A, x, y);

  if (myproc == 0) {
    if (y.coefs[0] != -3.0 || y.coefs[1] != -4.0) {
      std::cout << "proc 0: pll_matvec3 failed" << std::endl;
      return false;
    }
  }
  else if (myproc == 1) {
    if (y.coefs[0] != 0.0 || y.coefs[1] != 4.0) {
      std::cout << "proc 1: pll_matvec3 failed" << std::endl;
      return false;
    }
  }
  else {
    if (y.coefs[0] != 9.0 || y.coefs[1] != 14.0) {
      std::cout << "proc 2: pll_matvec3 failed" << std::endl;
      return false;
    }
  }

  return true;
}

UTEST_CASE(ComputeNode_waxpy1)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"ComputeNode_waxpy1 only runs when numprocs=1."<<std::endl;
    return true;
  }

#ifdef MINIFE_HAVE_CUDA
  CUDANode compute_node(0,16,64);
  typedef CUDANode ComputeNodeType;
#else
  SerialComputeNode compute_node;
  typedef SerialComputeNode ComputeNodeType;
#endif

  size_t len = 10;

  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, len, compute_node), y(0, len, compute_node), w(0, len, compute_node);

  std::vector<GlobalOrdinal> inds(len, 0);
  for(size_t i=0; i<len; ++i) inds[i] = i;

  std::vector<Scalar> coefs(len, 1);

  miniFE::sum_into_vector(len, &inds[0], &coefs[0], x);
  miniFE::sum_into_vector(len, &inds[0], &coefs[0], y);
  miniFE::sum_into_vector(len, &inds[0], &coefs[0], w);

  Scalar* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  Scalar* d_y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());

  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&y.coefs[0], y.coefs.size(), d_y);

  miniFE::waxpby(1.0, x, 1.0, y, w);

  Scalar* d_w = compute_node.get_buffer(&w.coefs[0], w.coefs.size());
  compute_node.copy_from_buffer(&w.coefs[0], w.coefs.size(), d_w);

  Scalar expected = 2;
  Scalar tol = 1.e-7;

  for(size_t i=0; i<len; ++i) { 
    if (std::abs(w.coefs[i]-expected) > tol) {
      return false;
    }
  }
  return true;
}

UTEST_CASE(ComputeNode_dot1)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"ComputeNode_dot1 only runs when numprocs=1."<<std::endl;
    return true;
  }

#ifdef MINIFE_HAVE_CUDA
  CUDANode compute_node(0,1,64);
  typedef CUDANode ComputeNodeType;
#else
  SerialComputeNode compute_node;
  typedef SerialComputeNode ComputeNodeType;
#endif

  size_t N = 100;
  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, N, compute_node), y(0, N, compute_node);

  std::vector<int> inds(N, 0);
  for(size_t i=0; i<N; ++i) inds[i] = i;

  std::vector<Scalar> coefs(N, 1);

  miniFE::sum_into_vector(N, &inds[0], &coefs[0], x);
  miniFE::sum_into_vector(N, &inds[0], &coefs[0], y);

  Scalar* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  Scalar* d_y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());

  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&y.coefs[0], y.coefs.size(), d_y);

  Scalar dot_prod = miniFE::dot(x,y);

  if (dot_prod != N) {
    return false;
  }

  return true;
}

UTEST_CASE(ComputeNode_TBB_dot1)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"ComputeNode_TBB_dot1_utest only runs when numprocs=1."<<std::endl;
    return true;
  }

#ifdef MINIFE_HAVE_TBB
  TBBNode compute_node(2);
  typedef TBBNode ComputeNodeType;

  size_t N = 10;
  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, N, compute_node), y(0, N, compute_node);

  std::vector<GlobalOrdinal> inds(N, 0);
  for(size_t i=0; i<N; ++i) inds[i] = i;

  std::vector<Scalar> coefs(N, 1);

  miniFE::sum_into_vector(inds.size(), &inds[0], &coefs[0], x);
  miniFE::sum_into_vector(inds.size(), &inds[0], &coefs[0], y);

  Scalar dot_prod = miniFE::dot(x,y);

  if (dot_prod != N) {
    return false;
  }

#else
  std::cout << "ComputeNode_TBB_dot1_utest only runs when MINIFE_HAVE_TBB is defined."<<std::endl;
#endif
  return true;
}

UTEST_CASE(ComputeNode_dot2)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"ComputeNode_dot2_utest only runs when numprocs=1."<<std::endl;
    return true;
  }

#ifdef MINIFE_HAVE_CUDA
  CUDANode compute_node(0,64,128);
  typedef CUDANode ComputeNodeType;
#else
  SerialComputeNode compute_node;
  typedef SerialComputeNode ComputeNodeType;
#endif

  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, 10, compute_node), y(0, 10, compute_node);

  size_t len = 10;
  std::vector<int> inds(len, 0);
  for(size_t i=0; i<len; ++i) inds[i] = i;

  std::vector<Scalar> coefs(len, 1);

  miniFE::sum_into_vector(len, &inds[0], &coefs[0], x);
  miniFE::sum_into_vector(len, &inds[0], &coefs[0], y);

  Scalar* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  Scalar* d_y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());

  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&y.coefs[0], y.coefs.size(), d_y);

  Scalar dot_prod = miniFE::dot(x, y);

  if (std::abs(dot_prod-10.0) > 1.e-12) {
    return false;
  }
  return true;
}

UTEST_CASE(ser_matvec1)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"ser_matvec1_utest only runs when numprocs=1."<<std::endl;
    return 0;
  }

  //create the following matrix and vector:
  //
  // A = | 1 1      |  x = | 1 |
  //     | 2 1 -1 1 |      | 2 |
  //     |  -2  1   |      | 3 |
  //     |   2    1 |      | 4 |
  //
  // with the first 2 rows on proc 0 and the other rows on proc 1.
  //
  //So a matvec should produce y = | 3 |
  //                               | 5 |
  //                               |-1 |
  //                               | 8 |

#ifdef MINIFE_HAVE_CUDA
  CUDANode compute_node(0,64,128);
  typedef CUDANode ComputeNodeType;
#else
  SerialComputeNode compute_node;
  typedef SerialComputeNode ComputeNodeType;
#endif

  miniFE::CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> A(compute_node);
  miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, 4,compute_node) ,y(0, 4,compute_node);

  A.rows.resize(4, 0);
  A.rows[0] = 0; A.rows[1] = 1;
  A.rows[2] = 2; A.rows[3] = 3;

  A.row_offsets.resize(5, 0);
  A.row_offsets[1] = 2; A.row_offsets[2] = 6;
  A.row_offsets[3] = 8; A.row_offsets[4] = 10;

  A.packed_cols.resize(10, 0);
  A.packed_cols[1] = 1;
  A.packed_cols[2] = 0;
  A.packed_cols[3] = 1;
  A.packed_cols[4] = 2;
  A.packed_cols[5] = 3;
  A.packed_cols[6] = 1;
  A.packed_cols[7] = 2;
  A.packed_cols[8] = 1;
  A.packed_cols[9] = 3;

  A.packed_coefs.resize(10, 1);
  A.packed_coefs[2] = 2;
  A.packed_coefs[4] = -1;
  A.packed_coefs[6] = -2;
  A.packed_coefs[8] = 2;

  x.coefs[0] = 1; x.coefs[1] = 2; x.coefs[2] = 3; x.coefs[3] = 4;

  for(size_t i=0; i<y.coefs.size(); ++i) y.coefs[i] = 0;

  miniFE::make_local_matrix(A);

  Scalar* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);

  LocalOrdinal* d_Arowoff = compute_node.get_buffer(&A.row_offsets[0], A.row_offsets.size());
  GlobalOrdinal* d_Acols   = compute_node.get_buffer(&A.packed_cols[0], A.packed_cols.size());
  Scalar* d_Acoefs  = compute_node.get_buffer(&A.packed_coefs[0], A.packed_coefs.size());

  compute_node.copy_to_buffer(&A.row_offsets[0], A.row_offsets.size(), d_Arowoff);
  compute_node.copy_to_buffer(&A.packed_cols[0], A.packed_cols.size(), d_Acols);
  compute_node.copy_to_buffer(&A.packed_coefs[0], A.packed_coefs.size(), d_Acoefs);

  miniFE::matvec(A, x, y);

  Scalar* ybuf = compute_node.get_buffer(&y.coefs[0], y.coefs.size());
  compute_node.copy_from_buffer(&y.coefs[0], y.coefs.size(), ybuf);

  if (std::abs(y.coefs[0] - 3.0) > 1.e-12) {
    std::cout << "failed 0. y.coefs[0]=" <<y.coefs[0]<<", expected 3.0" << std::endl;
    return false;
  }

  if (std::abs(y.coefs[1] - 5.0) > 1.e-12) {
    std::cout << "failed 1. y.coefs[1]=" <<y.coefs[1]<<", expected 5.0" << std::endl;
    return false;
  }

  if (std::abs(y.coefs[2] - -1.0) > 1.e-12) {
    std::cout << "failed 2. y.coefs[2]=" <<y.coefs[2]<<", expected -1.0" << std::endl;
    return false;
  }

  if (std::abs(y.coefs[3] - 8.0) > 1.e-12) {
    std::cout << "failed 3. y.coefs[3]=" <<y.coefs[3]<<", expected 8.0" << std::endl;
    return false;
  }

  return true;
}

using miniFE::mytimer;

UTEST_CASE(waxpby_perf)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs != 1) {
    if (myproc == 0) std::cout <<"waxpby_perf_utest only runs when numprocs=1."<<std::endl;
    return true;
  }

  size_t num_iters = 10;
  size_t len = 8193;

#ifdef MINIFE_HAVE_CUDA
  CUDANode compute_node(0,16,64);
  typedef CUDANode ComputeNodeType;
#else
  SerialComputeNode compute_node;
  typedef SerialComputeNode ComputeNodeType;
#endif

  miniFE::timer_type t0 = 0, tWAXPY = 0;

  while(tWAXPY < 1.e-2) {

    tWAXPY = 0;
    len *= 2;

    miniFE::Vector<Scalar,LocalOrdinal,GlobalOrdinal,ComputeNodeType> x(0, len,compute_node) ,y(0, len,compute_node), w(0, len,compute_node);
  
    Scalar one = 1, zero = 0;
  
    for(size_t i=0; i<len; ++i) {
      x.coefs[i] = one;
      y.coefs[i] = one;
      w.coefs[i] = zero;
    }

    Scalar* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
    Scalar* d_y = compute_node.get_buffer(&y.coefs[0], y.coefs.size());

    compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
    compute_node.copy_to_buffer(&y.coefs[0], y.coefs.size(), d_y);

    TICK();
    for(size_t i=0; i<num_iters; ++i) {
      miniFE::waxpby(one, x, one, y, w);
    }
    TOCK(tWAXPY);

#ifdef MINIFE_HAVE_CUDA
//on cuda this time tends to stay very small because (I think) the
//waxpby function returns before the cuda calculation finishes. So if we
//don't artificially make this time large, this loop will go on forever.
    if (tWAXPY < 1.e-2) tWAXPY = 1.e-2;
#endif
  }

  Scalar waxpy_flops = len*3.0*num_iters;
  Scalar waxpy_mflops = tWAXPY>1.e-2 ? 1.e-6 * (waxpy_flops/tWAXPY) : 0;

  std::cout << "waxpby_perf_utest: WAXPBY time: " << tWAXPY << ", len: " << len << ", num_iters: " << num_iters
      << ", MFLOPS: " << waxpy_mflops << std::endl;
  return true;
}

UTEST_CASE(matmat3x3_1)
{
  Scalar A[] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
  Scalar B[] = {1, 1, 1, 2, 2, 2, 3, 3, 3};
  Scalar C[9];

  miniFE::matmat3x3<Scalar>(A, B, C);

  TEST_EQUAL(C[0], 6.0);
  TEST_EQUAL(C[1], 15.0);
  TEST_EQUAL(C[2], 24.0);
  TEST_EQUAL(C[3], 12.0);
  TEST_EQUAL(C[4], 30.0);
  TEST_EQUAL(C[5], 48.0);
  TEST_EQUAL(C[6], 18.0);
  TEST_EQUAL(C[7], 45.0);
  TEST_EQUAL(C[8], 72.0);

  return true;
}

UTEST_CASE(matmat3x3_X_3xn_1)
{
  Scalar A[] = {1, 4, 7, 2, 5, 8, 3, 6, 9};
  Scalar B[] = {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6};
  Scalar C[18];

  miniFE::matmat3x3_X_3xn<Scalar>(A, 6, B, C);

  TEST_EQUAL(C[0], 6.0);
  TEST_EQUAL(C[1], 15.0);
  TEST_EQUAL(C[2], 24.0);
  TEST_EQUAL(C[3], 12.0);
  TEST_EQUAL(C[4], 30.0);
  TEST_EQUAL(C[5], 48.0);
  TEST_EQUAL(C[6], 18.0);
  TEST_EQUAL(C[7], 45.0);
  TEST_EQUAL(C[8], 72.0);
  TEST_EQUAL(C[9], 24.0);
  TEST_EQUAL(C[10], 60.0);
  TEST_EQUAL(C[11], 96.0);
  TEST_EQUAL(C[12], 30.0);
  TEST_EQUAL(C[13], 75.0);
  TEST_EQUAL(C[14], 120.0);
  TEST_EQUAL(C[15], 36.0);
  TEST_EQUAL(C[16], 90.0);
  TEST_EQUAL(C[17], 144.0);

  return true;
}

UTEST_CASE(matTransMat3x3_X_3xn_1)
{
  Scalar A[] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
  Scalar B[] = {1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 6};
  Scalar C[18];

  miniFE::matTransMat3x3_X_3xn<Scalar>(A, 6, B, C);

  TEST_EQUAL(C[0], 6.0);
  TEST_EQUAL(C[1], 15.0);
  TEST_EQUAL(C[2], 24.0);
  TEST_EQUAL(C[3], 12.0);
  TEST_EQUAL(C[4], 30.0);
  TEST_EQUAL(C[5], 48.0);
  TEST_EQUAL(C[6], 18.0);
  TEST_EQUAL(C[7], 45.0);
  TEST_EQUAL(C[8], 72.0);
  TEST_EQUAL(C[9], 24.0);
  TEST_EQUAL(C[10], 60.0);
  TEST_EQUAL(C[11], 96.0);
  TEST_EQUAL(C[12], 30.0);
  TEST_EQUAL(C[13], 75.0);
  TEST_EQUAL(C[14], 120.0);
  TEST_EQUAL(C[15], 36.0);
  TEST_EQUAL(C[16], 90.0);
  TEST_EQUAL(C[17], 144.0);

  return true;
}

UTEST_CASE(BoxIterator1)
{
  int box1[3][2] = {{ 0, 2 }, { 0, 2 }, { 0, 2 } };
  miniFE::BoxIterator iter = miniFE::BoxIterator::begin(box1);
  miniFE::BoxIterator end = miniFE::BoxIterator::end(box1);

  for(int iz=box1[2][0]; iz<box1[2][1]; ++iz) {
   for(int iy=box1[1][0]; iy<box1[1][1]; ++iy) {
    for(int ix=box1[0][0]; ix<box1[0][1]; ++ix) {
      TEST_EQUAL((iter == end), false);
      TEST_EQUAL(ix, iter.x);
      TEST_EQUAL(iy, iter.y);
      TEST_EQUAL(iz, iter.z);
      ++iter;
    }
   }
  }

  TEST_EQUAL((iter == end), true);

  return true;
}

UTEST_CASE(BoxIterator_get_coords)
{
  const int nx=2;
  const int ny=3;
  const int nz=4;
  int box1[3][2] = {{ 0, nx }, { 0, ny }, { 0, nz } };
  miniFE::BoxIterator iter = miniFE::BoxIterator::begin(box1);
  miniFE::BoxIterator end = miniFE::BoxIterator::end(box1);

  for(; iter!=end; ++iter) {
    int elemID = miniFE::get_id<int>(nx,ny,nz,iter.x,iter.y,-iter.z);
    int x, y, z;
    miniFE::get_coords<int>(elemID, nx,ny,nz, x,y,z);
    TEST_EQUAL(x,iter.x);
    TEST_EQUAL(y,iter.y);
    TEST_EQUAL(z,-iter.z);
  }

  return true;
}

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 87/138: verify_solution.hpp
// RELATIVE PATH: basic/verify_solution.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _verify_solution_hpp_
#define _verify_solution_hpp_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#include <sstream>
#include <stdexcept>
#include <map>
#include <algorithm>

#include <simple_mesh_description.hpp>
#include <analytic_soln.hpp>
#include <box_utils.hpp>
#include <utils.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar>
struct err_info {
  Scalar err;
  Scalar computed;
  Scalar analytic;
  Scalar coords[3];
};

template<typename VectorType>
void
verify_solution(const simple_mesh_description<typename VectorType::GlobalOrdinalType>& mesh,
                const VectorType& x)
{
  typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
  typedef typename VectorType::ScalarType Scalar;

  int global_nodes_x = mesh.global_box[0][1]+1;
  int global_nodes_y = mesh.global_box[1][1]+1;
  int global_nodes_z = mesh.global_box[2][1]+1;
  Box box;
  copy_box(mesh.local_box, box);

  //num-owned-nodes in each dimension is num-elems+1
  //only if num-elems > 0 in that dimension *and*
  //we are at the high end of the global range in that dimension:
  if (box[0][1] > box[0][0] && box[0][1] == mesh.global_box[0][1]) ++box[0][1];
  if (box[1][1] > box[1][0] && box[1][1] == mesh.global_box[1][1]) ++box[1][1];
  if (box[2][1] > box[2][0] && box[2][1] == mesh.global_box[2][1]) ++box[2][1];

  GlobalOrdinal nrows = get_num_ids<GlobalOrdinal>(box);

  std::vector<GlobalOrdinal> rows(nrows);
  std::vector<Scalar> row_coords(nrows*3);

  unsigned roffset = 0;

  for(int iz=box[2][0]; iz<box[2][1]; ++iz) {
   for(int iy=box[1][0]; iy<box[1][1]; ++iy) {
    for(int ix=box[0][0]; ix<box[0][1]; ++ix) {
      GlobalOrdinal row_id =
          get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
                                ix, iy, iz);
      Scalar x, y, z;
      get_coords(row_id, global_nodes_x, global_nodes_y, global_nodes_z, x, y, z);

      rows[roffset] = mesh.map_id_to_row(row_id);
      row_coords[roffset*3] = x;
      row_coords[roffset*3+1] = y;
      row_coords[roffset*3+2] = z;
      ++roffset;
    }
   }
  }

  if (x.local_size != rows.size() || x.local_size != nrows) {
    throw std::runtime_error("verify_solution ERROR, size mismatch");
  }

  const int num_terms = 300;

  err_info<Scalar> max_error;
  max_error.err = 0.0;

  for(size_t i=0; i<rows.size(); ++i) {
    Scalar computed_soln = x.coefs[i];
    Scalar x = row_coords[i*3];
    Scalar y = row_coords[i*3+1];
    Scalar z = row_coords[i*3+2];
    Scalar analytic_soln = 0.0;
    //set exact boundary-conditions:
    if (x == 1.0) {
      //x==1 is first, we want soln to be 1 even around the edges
      //of the x==1 plane where y and/or z may be 0 or 1...
      analytic_soln = 1;
    }
    else if (x == 0.0 || y == 0.0 || z == 0.0) {
      analytic_soln = 0;
    }
    else if (y == 1.0 || z == 1.0) {
      analytic_soln = 0;
    }
    else {
      analytic_soln = soln(x, y, z, num_terms, num_terms);
    }

#ifdef MINIFE_DEBUG
std::cout<<"("<<x<<","<<y<<","<<z<<") row "<<rows[i]<<": computed: "<<computed_soln<<",  analytic: "<<analytic_soln<<std::endl;
#endif
    Scalar err = std::abs(analytic_soln - computed_soln);
    if (err > max_error.err) {
      max_error.err = err;
      max_error.computed = computed_soln;
      max_error.analytic = analytic_soln;
      max_error.coords[0] = x;
      max_error.coords[1] = y;
      max_error.coords[2] = z;
    }
  }

  Scalar local_max_err = max_error.err;
  Scalar global_max_err = 0;
#ifdef HAVE_MPI
  MPI_Allreduce(&local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#else
  global_max_err = local_max_err;
#endif

  if (local_max_err == global_max_err) {
    if (max_error.err > 1.e-6) {
      std::cout << "max absolute error is "<<max_error.err<<":"<<std::endl;
      std::cout << "   at position ("<<max_error.coords[0]<<","<<max_error.coords[1]<<","<<max_error.coords[2]<<"), "<<std::endl;
      std::cout << "   computed solution: "<<max_error.computed<<",  analytic solution: "<<max_error.analytic<<std::endl;
    }
    else {
      std::cout << "solution matches analytic solution to within 1.e-6 or better."<<std::endl;
    }
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 88/138: ElemData.hpp
// RELATIVE PATH: fem/ElemData.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _ElemData_hpp_
#define _ElemData_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <Hex8_enums.hpp>

namespace miniFE {

template<typename GlobalOrdinal, typename Scalar>
struct ElemData {
  ElemData() : nodes_per_elem(Hex8::numNodesPerElem) {}
  ~ElemData(){}

  const size_t nodes_per_elem;
  GlobalOrdinal elem_node_ids[Hex8::numNodesPerElem];
  Scalar grad_vals[Hex8::numGaussPointsPerDim * Hex8::numGaussPointsPerDim * Hex8::numGaussPointsPerDim * Hex8::numNodesPerElem * Hex8::spatialDim];
  Scalar elem_node_coords[Hex8::numNodesPerElem*Hex8::spatialDim];
  Scalar elem_diffusion_matrix[(Hex8::numNodesPerElem*(Hex8::numNodesPerElem+1))/2];
  Scalar elem_source_vector[Hex8::numNodesPerElem];
};

template<typename GlobalOrdinal, typename Scalar>
struct ElemDataPtr {
  ElemDataPtr() : nodes_per_elem(Hex8::numNodesPerElem) {}
  ~ElemDataPtr(){}

  const size_t nodes_per_elem;
  GlobalOrdinal elem_node_ids[Hex8::numNodesPerElem];
  Scalar grad_vals[Hex8::numGaussPointsPerDim * Hex8::numGaussPointsPerDim * Hex8::numGaussPointsPerDim * Hex8::numNodesPerElem * Hex8::spatialDim];
  Scalar elem_node_coords[(Hex8::numNodesPerElem*(Hex8::spatialDim+1))/2];
  Scalar* elem_diffusion_matrix;
  Scalar* elem_source_vector;
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 89/138: Hex8.hpp
// RELATIVE PATH: fem/Hex8.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Hex8_hpp_
#define _Hex8_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef KERNEL_PREFIX 
#define KERNEL_PREFIX
#endif

#include <gauss_pts.hpp>
#include <matrix_algebra_3x3.hpp>
#include <Hex8_enums.hpp>

namespace miniFE {

namespace Hex8 {

template<typename Scalar>
KERNEL_PREFIX void shape_fns(const Scalar* x, Scalar* values_at_nodes)
{
  //assumptions: values_at_nodes has length numNodesPerElem
  //             x has length 3 (hard-coded spatialDim)

  const Scalar u = 1.0 - x[0];
  const Scalar v = 1.0 - x[1];
  const Scalar w = 1.0 - x[2];

  const Scalar up1 = 1.0 + x[0];
  const Scalar vp1 = 1.0 + x[1];
  const Scalar wp1 = 1.0 + x[2];

  values_at_nodes[0] = 0.125 *   u *   v *   w;//(1-x)*(1-y)*(1-z)
  values_at_nodes[1] = 0.125 * up1 *   v *   w;//(1+x)*(1-y)*(1-z)
  values_at_nodes[2] = 0.125 * up1 * vp1 *   w;//(1+x)*(1+y)*(1-z)
  values_at_nodes[3] = 0.125 *   u * vp1 *   w;//(1-x)*(1+y)*(1-z)
  values_at_nodes[4] = 0.125 *   u *   v * wp1;//(1-x)*(1-y)*(1+z)
  values_at_nodes[5] = 0.125 * up1 *   v * wp1;//(1+x)*(1-y)*(1+z)
  values_at_nodes[6] = 0.125 * up1 * vp1 * wp1;//(1+x)*(1+y)*(1+z)
  values_at_nodes[7] = 0.125 *   u * vp1 * wp1;//(1-x)*(1+y)*(1+z)
}

template<typename Scalar>
KERNEL_PREFIX void gradients(const Scalar* x, Scalar* values_per_fn)
{
  //assumptions values_per_fn has length 24 (numNodesPerElem*spatialDim)
  //        spatialDim == 3

  const Scalar u = 1.0 - x[0];
  const Scalar v = 1.0 - x[1];
  const Scalar w = 1.0 - x[2];

  const Scalar up1 = 1.0 + x[0];
  const Scalar vp1 = 1.0 + x[1];
  const Scalar wp1 = 1.0 + x[2];

//fn 0
  values_per_fn[0] = -0.125 *  v *  w;
  values_per_fn[1] = -0.125 *  u *  w;
  values_per_fn[2] = -0.125 *  u *  v;
//fn 1
  values_per_fn[3] =  0.125 *  v   *  w;
  values_per_fn[4] = -0.125 *  up1 *  w;
  values_per_fn[5] = -0.125 *  up1 *  v;
//fn 2
  values_per_fn[6] =  0.125 *  vp1 *  w;
  values_per_fn[7] =  0.125 *  up1 *  w;
  values_per_fn[8] = -0.125 *  up1 *  vp1;
//fn 3
  values_per_fn[9]  = -0.125 *  vp1 *  w;
  values_per_fn[10] =  0.125 *  u   *  w;
  values_per_fn[11] = -0.125 *  u   *  vp1;
//fn 4
  values_per_fn[12] = -0.125 *  v   * wp1;
  values_per_fn[13] = -0.125 *  u   * wp1;
  values_per_fn[14] =  0.125 *  u   * v;
//fn 5
  values_per_fn[15] =  0.125 *  v * wp1;
  values_per_fn[16] = -0.125 *  up1 * wp1;
  values_per_fn[17] =  0.125 *  up1 * v;
//fn 6
  values_per_fn[18] =  0.125 *  vp1 * wp1;
  values_per_fn[19] =  0.125 *  up1 * wp1;
  values_per_fn[20] =  0.125 *  up1 * vp1;
//fn 7
  values_per_fn[21] = -0.125 *  vp1 * wp1;
  values_per_fn[22] =  0.125 *  u   * wp1;
  values_per_fn[23] =  0.125 *  u   * vp1;
}

template<typename Scalar>
KERNEL_PREFIX void gradients_and_detJ(const Scalar* elemNodeCoords,
                                          const Scalar* grad_vals,
                                          Scalar& detJ)
{
/**
  pt is the point at which the jacobian is to be computed.
*/

  //assumptions on the lengths of input arguments:
  //elemNodeCoords has length numNodesPerElem*spatialDim,
  //grad_vals has length numNodesPerElem*spatialDim

  const Scalar zero = 0;

  Scalar J00 = zero;
  Scalar J01 = zero;
  Scalar J02 = zero;

  Scalar J10 = zero;
  Scalar J11 = zero;
  Scalar J12 = zero;

  Scalar J20 = zero;
  Scalar J21 = zero;
  Scalar J22 = zero;

  size_t i_X_spatialDim = 0;
  for(size_t i=0; i<numNodesPerElem; ++i) {
//    size_t offset = 0;
//    for(size_t gd=0; gd<spatialDim; ++gd) {
//
//      Scalar gval = grad_vals[i_X_spatialDim+gd];
//
//      for(size_t jd=0; jd<spatialDim; ++jd) {
//        J[offset++] += gval*elemNodeCoords[i_X_spatialDim+jd];
//      }
//    }
    //for optimization, unroll the above double-loop over spatialDim:
    //(hard-coded assumption that spatialDim == 3)
    J00 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+0];
    J01 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+1];
    J02 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+2];

    J10 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+0];
    J11 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+1];
    J12 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+2];

    J20 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+0];
    J21 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+1];
    J22 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+2];

    i_X_spatialDim += spatialDim;
  }

  Scalar term0 = J22*J11 - J21*J12;
  Scalar term1 = J22*J01 - J21*J02;
  Scalar term2 = J12*J01 - J11*J02;

  detJ = J00*term0 - J10*term1 + J20*term2;
}

template<typename Scalar>
KERNEL_PREFIX void gradients_and_invJ_and_detJ(const Scalar* elemNodeCoords,
                                               const Scalar* grad_vals,
                                               Scalar* invJ,
                                               Scalar& detJ)
{
/**
  pt is the point at which the jacobian is to be computed.
*/

  //assumptions on the lengths of input arguments:
  //pt has length spatialDim,
  //elemNodeCoords has length numNodesPerElem*spatialDim,
  //grad_vals has length numNodesPerElem*spatialDim, and
  //J has length spatialDim*spatialDim

  const Scalar zero = 0;

  //
  //First we compute the jacobian J:
  //
  Scalar J00 = zero;
  Scalar J01 = zero;
  Scalar J02 = zero;

  Scalar J10 = zero;
  Scalar J11 = zero;
  Scalar J12 = zero;

  Scalar J20 = zero;
  Scalar J21 = zero;
  Scalar J22 = zero;

  size_t i_X_spatialDim = 0;
  for(size_t i=0; i<numNodesPerElem; ++i) {
//    size_t offset = 0;
//    for(size_t gd=0; gd<spatialDim; ++gd) {
//
//      Scalar gval = grad_vals[i_X_spatialDim+gd];
//
//      for(size_t jd=0; jd<spatialDim; ++jd) {
//        J[offset++] += gval*elemNodeCoords[i_X_spatialDim+jd];
//      }
//    }
    //for optimization, unroll the above double-loop over spatialDim:
    //(a hard-coded assumption that spatialDim == 3)
    J00 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+0];
    J01 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+1];
    J02 += grad_vals[i_X_spatialDim+0]*elemNodeCoords[i_X_spatialDim+2];

    J10 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+0];
    J11 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+1];
    J12 += grad_vals[i_X_spatialDim+1]*elemNodeCoords[i_X_spatialDim+2];

    J20 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+0];
    J21 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+1];
    J22 += grad_vals[i_X_spatialDim+2]*elemNodeCoords[i_X_spatialDim+2];

    i_X_spatialDim += spatialDim;
  }

  Scalar term0 = J22*J11 - J21*J12;
  Scalar term1 = J22*J01 - J21*J02;
  Scalar term2 = J12*J01 - J11*J02;

  detJ = J00*term0 - J10*term1 + J20*term2;

  Scalar inv_detJ = 1.0/detJ;

  invJ[0] =  term0*inv_detJ;
  invJ[1] = -term1*inv_detJ;
  invJ[2] =  term2*inv_detJ;

  invJ[3] = -(J22*J10 - J20*J12)*inv_detJ;
  invJ[4] =  (J22*J00 - J20*J02)*inv_detJ;
  invJ[5] = -(J12*J00 - J10*J02)*inv_detJ;

  invJ[6] =  (J21*J10 - J20*J11)*inv_detJ;
  invJ[7] = -(J21*J00 - J20*J01)*inv_detJ;
  invJ[8] =  (J11*J00 - J10*J01)*inv_detJ;
}

template<typename Scalar>
KERNEL_PREFIX void diffusionMatrix_symm(const Scalar* elemNodeCoords,
                        const Scalar* grad_vals,
                        Scalar* elem_mat)
{
  int len = (numNodesPerElem * (numNodesPerElem+1))/2;
  const Scalar zero = 0;
  miniFE::fill(elem_mat, elem_mat+len, zero);

  Scalar gpts[numGaussPointsPerDim];
  Scalar gwts[numGaussPointsPerDim];

  gauss_pts(numGaussPointsPerDim, gpts, gwts);

  const Scalar k = 1.0;
  Scalar detJ = 0.0;

  Scalar dpsidx[numNodesPerElem], dpsidy[numNodesPerElem], dpsidz[numNodesPerElem];

  Scalar invJ[spatialDim*spatialDim];

  //The following nested loop implements equations 3.4.5 and 3.4.7 on page 88
  //of Reddy & Gartling, "The Finite Element Method in Heat Transfer and Fluid
  //Dynamics", 2nd edition,
  //to compute the element diffusion matrix for the steady conduction equation.

  Scalar pt[spatialDim];

#ifdef MINIFE_DEBUG
  Scalar volume = zero;
#endif

  size_t gv_offset = 0;
  for(size_t ig=0; ig<numGaussPointsPerDim; ++ig) {
    Scalar wi = gwts[ig];

    for(size_t jg=0; jg<numGaussPointsPerDim; ++jg) {
      Scalar wi_wj = wi*gwts[jg];

      for(size_t kg=0; kg<numGaussPointsPerDim; ++kg) {
        Scalar wi_wj_wk = wi_wj*gwts[kg];
        const Scalar* grad_vals_ptr = &grad_vals[gv_offset];
        gv_offset += numNodesPerElem*spatialDim;
        gradients_and_invJ_and_detJ(elemNodeCoords, grad_vals_ptr, invJ, detJ);

#ifdef MINIFE_DEBUG
        volume += detJ;
#endif
        Scalar k_detJ_wi_wj_wk = k*detJ*wi_wj_wk;

        const Scalar* gv = grad_vals_ptr;
        for(int i=0; i<numNodesPerElem; ++i) {
          Scalar gv0 = gv[0], gv1 = gv[1], gv2 = gv[2];
          dpsidx[i] = gv0 * invJ[0] +
                      gv1 * invJ[1] +
                      gv2 * invJ[2];
          dpsidy[i] = gv0 * invJ[3] +
                      gv1 * invJ[4] +
                      gv2 * invJ[5];
          dpsidz[i] = gv0 * invJ[6] +
                      gv1 * invJ[7] +
                      gv2 * invJ[8];
          gv += spatialDim;
        }

        int offset = 0;
        for(int m=0; m<numNodesPerElem; ++m) {
          const Scalar dpsidx_m = dpsidx[m];
          const Scalar dpsidy_m = dpsidy[m];
          const Scalar dpsidz_m = dpsidz[m];

          elem_mat[offset++] += k_detJ_wi_wj_wk *
                              ((dpsidx_m*dpsidx_m) +
                               (dpsidy_m*dpsidy_m) +
                               (dpsidz_m*dpsidz_m));

          for(int n=m+1; n<numNodesPerElem; ++n) {
            elem_mat[offset++] += k_detJ_wi_wj_wk *
                                  ((dpsidx_m * dpsidx[n]) +
                                   (dpsidy_m * dpsidy[n]) +
                                   (dpsidz_m * dpsidz[n]));
          }
        }

      }//for kg
    }//for jg
  }//for ig

//int offset = 0;
//std::cout.precision(16);
//for(int m=0; m<numNodesPerElem; ++m) {
//  for(int n=m; n<numNodesPerElem; ++n) {
//std::cout<<"elem_mat["<<offset<<"] = "<<elem_mat[offset]<<";"<<std::endl;
//   ++offset;
//  }
//}
#ifdef MINIFE_DEBUG
//  std::cout << "element volume: " << volume << std::endl;
//  if (std::abs(volume - 1) > 1.e-7) {
//    std::cout << "element volume is "<<volume<<", expected 1.0."<<std::endl;
//  }
#endif
}

template<typename Scalar>
KERNEL_PREFIX void sourceVector(const Scalar* elemNodeCoords,
                                const Scalar* grad_vals,
                                Scalar* elem_vec)
{
  int len = numNodesPerElem;
  const Scalar zero = 0;
  miniFE::fill(elem_vec, elem_vec+len, zero);

  Scalar gpts[numGaussPointsPerDim];
  Scalar gwts[numGaussPointsPerDim];

  Scalar psi[numNodesPerElem];

  gauss_pts(numGaussPointsPerDim, gpts, gwts);

  Scalar Q = 1.0;

  Scalar pt[spatialDim];

  size_t gv_offset = 0;
  for(size_t ig=0; ig<numGaussPointsPerDim; ++ig) {
    pt[0] = gpts[ig];
    Scalar wi = gwts[ig];

    for(size_t jg=0; jg<numGaussPointsPerDim; ++jg) {
      pt[1] = gpts[jg];
      Scalar wj = gwts[jg];

      for(size_t kg=0; kg<numGaussPointsPerDim; ++kg) {
        pt[2] = gpts[kg];
        Scalar wk = gwts[kg];
    
        shape_fns(pt, psi);
        const Scalar* grad_vals_ptr = &grad_vals[gv_offset];
        gv_offset += numNodesPerElem*spatialDim;
        Scalar detJ;
        gradients_and_detJ(elemNodeCoords, grad_vals_ptr, detJ);
    
        Scalar term = Q*detJ*wi*wj*wk;

        for(int i=0; i<numNodesPerElem; ++i) {
          elem_vec[i] += psi[i]*term;
        }
      }
    }
  }
}

}//namespace Hex8

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 90/138: Hex8_ElemData.hpp
// RELATIVE PATH: fem/Hex8_ElemData.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Hex8_ElemData_hpp_
#define _Hex8_ElemData_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <Hex8_enums.hpp>
#include <Hex8.hpp>
#include <ElemData.hpp>

namespace miniFE {

template<typename Scalar>
void compute_gradient_values(Scalar* grad_vals)
{
  Scalar gpts[Hex8::numGaussPointsPerDim];
  Scalar gwts[Hex8::numGaussPointsPerDim];

  gauss_pts(Hex8::numGaussPointsPerDim, gpts, gwts);

  Scalar pt[Hex8::spatialDim];

  Scalar* grad_vals_ptr = grad_vals;
  for(size_t ig=0; ig<Hex8::numGaussPointsPerDim; ++ig) {
    pt[0] = gpts[ig];
    for(size_t jg=0; jg<Hex8::numGaussPointsPerDim; ++jg) {
      pt[1] = gpts[jg];
      for(size_t kg=0; kg<Hex8::numGaussPointsPerDim; ++kg) {
        pt[2] = gpts[kg];

        Hex8::gradients(pt, grad_vals_ptr);

        grad_vals_ptr += Hex8::numNodesPerElem*Hex8::spatialDim;
      }
    }
  }
}

template<typename GlobalOrdinal,typename Scalar>
void
compute_element_matrix_and_vector(ElemData<GlobalOrdinal,Scalar>& elem_data)
{
  Hex8::diffusionMatrix_symm(elem_data.elem_node_coords, elem_data.grad_vals,
                             elem_data.elem_diffusion_matrix);
  Hex8::sourceVector(elem_data.elem_node_coords, elem_data.grad_vals,
                     elem_data.elem_source_vector);
}

template<typename GlobalOrdinal,typename Scalar>
void
compute_element_matrix_and_vector(ElemDataPtr<GlobalOrdinal,Scalar>& elem_data)
{
  Hex8::diffusionMatrix_symm(elem_data.elem_node_coords, elem_data.grad_vals,
                             elem_data.elem_diffusion_matrix);
  Hex8::sourceVector(elem_data.elem_node_coords, elem_data.grad_vals,
                     elem_data.elem_source_vector);
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 91/138: Hex8_enums.hpp
// RELATIVE PATH: fem/Hex8_enums.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Hex8_enums_hpp_
#define _Hex8_enums_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

namespace miniFE {

namespace Hex8 {

//   !!!!!!!
//Important note: there are places in miniFE code where
//loops over spatialDim are unrolled (spatialDim is assumed to be 3).
//Thus, changing this enum is not enough to make miniFE code
//work for spatialDim values other than 3.
//   !!!!!!!
enum {
  spatialDim = 3,
  numNodesPerElem = 8,
  numGaussPointsPerDim = 2
};

}//namespace Hex8

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 92/138: analytic_soln.hpp
// RELATIVE PATH: fem/analytic_soln.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _analytic_soln_hpp_
#define _analytic_soln_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cmath>

#ifndef MINIFE_SCALAR
#define MINIFE_SCALAR double;
#endif

namespace miniFE {

typedef MINIFE_SCALAR Scalar;

// The 'soln' function below computes the analytic solution for
// steady state temperature in a brick-shaped domain (formally called
// a rectangular parallelepiped). The inputs to the function are
// the x,y,z coordinates of the point at which temperature is to be
// computed, and the number of terms p,q in the series expansion.
//
// The equations used for the temperature solution are equations 9 and 10
// in section 6.2 of Carslaw & Jaeger, "Conduction of Heat in Solids".
//
// The paralellepiped being used is defined by this domain:
// 0 <= x <= 1.0
// 0 <= y <= 1.0
// 0 <= z <= 1.0
//
// With boundary conditions prescribing the temperature to be 1.0 on
// the x==1.0 face, and 0.0 on all other faces.
//
// Thus, in the equations from Carslaw & Jaeger, the following constants
// are used:
//
// a == b == c == 1.0  (the extents of the domain)
// v1 == 0.0           (temperature at x == 0.0)
// v2 == 1.0           (temperature at x == 1.0)
//

const Scalar PI = 3.141592653589793238462;
const Scalar PI_SQR = PI*PI;
const Scalar term0 = 16.0/(PI_SQR);

inline Scalar fcn_l(int p, int q)
{
  return std::sqrt((2*p+1)*(2*p+1)*PI_SQR + (2*q+1)*(2*q+1)*PI_SQR);
}

inline Scalar fcn(int n, Scalar u)
{
  return (2*n+1)*PI*u;
}

inline Scalar soln(Scalar x, Scalar y, Scalar z, int max_p, int max_q)
{
  Scalar sum = 0;
  for(int p=0; p<=max_p; ++p) {
    const Scalar p21y = fcn(p, y);
    const Scalar sin_py = std::sin(p21y)/(2*p+1);
    for(int q=0; q<=max_q; ++q) {
      const Scalar q21z = fcn(q, z);
      const Scalar sin_qz = std::sin(q21z)/(2*q+1);

      const Scalar l = fcn_l(p, q);

      const Scalar sinh1 = std::sinh(l*x);
      const Scalar sinh2 = std::sinh(l);

      const Scalar tmp = (sinh1*sin_py)*(sin_qz/sinh2);

      //if the scalar l gets too big, sinh(l) becomes inf.
      //if that happens, tmp is a NaN.
      //crude check for NaN:
      //if tmp != tmp, tmp is NaN
      if (tmp == tmp) {
        sum += tmp;
      }
      else {
        //if we got a NaN, break out of this inner loop and go to
        //the next iteration of the outer loop.
        break;
      }
    }
  }
  return term0*sum;
}

}//namespace miniFE

#endif /* _analytic_soln_hpp_ */



////////////////////////////////////////////////////////////////////////////////
// FILE 93/138: gauss_pts.hpp
// RELATIVE PATH: fem/gauss_pts.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _gauss_pts_hpp_
#define _gauss_pts_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef KERNEL_PREFIX 
#define KERNEL_PREFIX
#endif

namespace miniFE {

template<typename Scalar>
inline
KERNEL_PREFIX void gauss_pts(int N, Scalar* pts, Scalar* wts)
{
  const Scalar x2 = 0.577350269; // 1.0/sqrt(3.0)
  const Scalar x3 = 0.77459667; // sqrt(3.0/5.0)
  const Scalar w1 = 0.55555556; // 5.0/9.0
  const Scalar w2 = 0.88888889; // 8.0/9.0

  switch(N) {
  case 1:
    pts[0] = 0.0; wts[0] = 2.0;
    break;
  case 2:
    pts[0] = -x2; wts[0] = 1.0;
    pts[1] = x2;  wts[1] = 1.0;
    break;
  case 3:
    pts[0] =  -x3;  wts[0] = w1;
    pts[1] =  0.0;  wts[1] = w2;
    pts[2] =   x3;  wts[2] = w1;
    break;
  default:
    break;
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 94/138: matrix_algebra_3x3.hpp
// RELATIVE PATH: fem/matrix_algebra_3x3.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _matrix_algebra_3x3_hpp_
#define _matrix_algebra_3x3_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef KERNEL_PREFIX
#define KERNEL_PREFIX
#endif

namespace miniFE {

template<typename Scalar>
#ifdef __CUDACC__
  __host__ __device__
#endif
KERNEL_PREFIX void fill(Scalar* begin, Scalar* end, const Scalar& val)
{
  while(begin != end) {*begin++ = val;}
}

template<typename Scalar>
KERNEL_PREFIX void inverse_and_determinant3x3(const Scalar* J, Scalar* invJ, Scalar& detJ)
{
  //hardwired "3x3" in function-name allows us to assume
  //that J and invJ have length 9:

  Scalar J00 = J[0];
  Scalar J01 = J[1];
  Scalar J02 = J[2];

  Scalar J10 = J[3];
  Scalar J11 = J[4];
  Scalar J12 = J[5];

  Scalar J20 = J[6];
  Scalar J21 = J[7];
  Scalar J22 = J[8];

  Scalar term0 = J22*J11 - J21*J12;
  Scalar term1 = J22*J01 - J21*J02;
  Scalar term2 = J12*J01 - J11*J02;

  detJ = J00*term0 - J10*term1 + J20*term2;

  Scalar inv_detJ = 1.0/detJ;

  invJ[0] =  term0*inv_detJ;
  invJ[1] = -term1*inv_detJ;
  invJ[2] =  term2*inv_detJ;

  invJ[3] = -(J22*J10 - J20*J12)*inv_detJ;
  invJ[4] =  (J22*J00 - J20*J02)*inv_detJ;
  invJ[5] = -(J12*J00 - J10*J02)*inv_detJ;

  invJ[6] =  (J21*J10 - J20*J11)*inv_detJ;
  invJ[7] = -(J21*J00 - J20*J01)*inv_detJ;
  invJ[8] =  (J11*J00 - J10*J01)*inv_detJ;
}

template<typename Scalar>
KERNEL_PREFIX void matmat3x3(const Scalar* A, const Scalar* B, Scalar* C)
{
  //hardwired "3x3" in function-name allows us to assume args have length 9:
  //A,B,C are all assumed to be ordered such that columns are contiguous.

  const Scalar zero = 0;
  miniFE::fill(C, C+9, zero);

  for(int i=0; i<3; ++i) {
    for(int j=0; j<3; ++j) {
      C[i+j*3] = A[i+0]*B[j*3+0]
               + A[i+3]*B[j*3+1]
               + A[i+6]*B[j*3+2];
    }
  }
}

template<typename Scalar>
KERNEL_PREFIX Scalar determinant3x3(const Scalar* J)
{
  //hardwired "3x3" in function-name allows us to assume that J has length 9:

  Scalar J00 = J[0];
  Scalar J01 = J[1];
  Scalar J02 = J[2];

  Scalar J10 = J[3];
  Scalar J11 = J[4];
  Scalar J12 = J[5];

  Scalar J20 = J[6];
  Scalar J21 = J[7];
  Scalar J22 = J[8];

  Scalar term0 = J22*J11 - J21*J12;
  Scalar term1 = J22*J01 - J21*J02;
  Scalar term2 = J12*J01 - J11*J02;

  Scalar detJ = J00*term0 - J10*term1 + J20*term2;

  return detJ;
}

template<typename Scalar>
KERNEL_PREFIX void matmat3x3_X_3xn(const Scalar* A, int n, const Scalar* B, Scalar* C)
{
  //A is 3x3, B is 3xn. So C is also 3xn.
  //A,B,C are all assumed to be ordered such that columns are contiguous.

  Scalar* Cj = C;
  const Scalar* Bj = B;
  for(int j=0; j<n; ++j) {
    Cj[0] = A[0]*Bj[0] + A[3]*Bj[1] + A[6]*Bj[2];
    Cj[1] = A[1]*Bj[0] + A[4]*Bj[1] + A[7]*Bj[2];
    Cj[2] = A[2]*Bj[0] + A[5]*Bj[1] + A[8]*Bj[2];
    Bj += 3;
    Cj += 3;
  }
}

template<typename Scalar>
KERNEL_PREFIX void matTransMat3x3_X_3xn(const Scalar* A, int n, const Scalar* B, Scalar* C)
{
  //A is 3x3, B is 3xn. So C is also 3xn.
  //A,B,C are all assumed to be ordered such that columns are contiguous.

  Scalar* Cj = C;
  const Scalar* Bj = B;
  for(int j=0; j<n; ++j) {
    Cj[0] = A[0]*Bj[0] + A[1]*Bj[1] + A[2]*Bj[2];
    Cj[1] = A[3]*Bj[0] + A[4]*Bj[1] + A[5]*Bj[2];
    Cj[2] = A[6]*Bj[0] + A[7]*Bj[1] + A[8]*Bj[2];
    Bj += 3;
    Cj += 3;
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 95/138: verify_solution.hpp
// RELATIVE PATH: fem/verify_solution.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _verify_solution_hpp_
#define _verify_solution_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <sstream>
#include <stdexcept>
#include <map>
#include <algorithm>

#include <simple_mesh_description.hpp>
#include <analytic_soln.hpp>
#include <box_utils.hpp>
#include <utils.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar>
struct err_info {
  Scalar err;
  Scalar computed;
  Scalar analytic;
  Scalar coords[3];
};

template<typename VectorType>
int
verify_solution(const simple_mesh_description<typename VectorType::GlobalOrdinalType>& mesh,
                const VectorType& x, double tolerance, bool verify_whole_domain = false)
{
  typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
  typedef typename VectorType::ScalarType Scalar;

  int global_nodes_x = mesh.global_box[0][1]+1;
  int global_nodes_y = mesh.global_box[1][1]+1;
  int global_nodes_z = mesh.global_box[2][1]+1;
  Box box;
  copy_box(mesh.local_box, box);

  //num-owned-nodes in each dimension is num-elems+1
  //only if num-elems > 0 in that dimension *and*
  //we are at the high end of the global range in that dimension:
  if (box[0][1] > box[0][0] && box[0][1] == mesh.global_box[0][1]) ++box[0][1];
  if (box[1][1] > box[1][0] && box[1][1] == mesh.global_box[1][1]) ++box[1][1];
  if (box[2][1] > box[2][0] && box[2][1] == mesh.global_box[2][1]) ++box[2][1];

  std::vector<GlobalOrdinal> rows;
  std::vector<Scalar> row_coords;

  int roffset = 0;
  for(int iz=box[2][0]; iz<box[2][1]; ++iz) {
   for(int iy=box[1][0]; iy<box[1][1]; ++iy) {
    for(int ix=box[0][0]; ix<box[0][1]; ++ix) {
      GlobalOrdinal row_id =
          get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
                                ix, iy, iz);
      Scalar x, y, z;
      get_coords(row_id, global_nodes_x, global_nodes_y, global_nodes_z, x, y, z);

      bool verify_this_point = false;
      if (verify_whole_domain) verify_this_point = true;
      else if (std::abs(x - 0.5) < 0.05 && std::abs(y - 0.5) < 0.05 && std::abs(z - 0.5) < 0.05) {
        verify_this_point = true;
      }

      if (verify_this_point) {
        rows.push_back(roffset);
        row_coords.push_back(x);
        row_coords.push_back(y);
        row_coords.push_back(z);
      }

      ++roffset;
    }
   }
  }

  int return_code = 0;

  const int num_terms = 300;

  err_info<Scalar> max_error;
  max_error.err = 0.0;

  for(size_t i=0; i<rows.size(); ++i) {
    Scalar computed_soln = x.coefs[rows[i]];
    Scalar x = row_coords[i*3];
    Scalar y = row_coords[i*3+1];
    Scalar z = row_coords[i*3+2];
    Scalar analytic_soln = 0.0;
    //set exact boundary-conditions:
    if (x == 1.0) {
      //x==1 is first, we want soln to be 1 even around the edges
      //of the x==1 plane where y and/or z may be 0 or 1...
      analytic_soln = 1;
    }
    else if (x == 0.0 || y == 0.0 || z == 0.0) {
      analytic_soln = 0;
    }
    else if (y == 1.0 || z == 1.0) {
      analytic_soln = 0;
    }
    else {
      analytic_soln = soln(x, y, z, num_terms, num_terms);
    }

#ifdef MINIFE_DEBUG_VERBOSE
std::cout<<"("<<x<<","<<y<<","<<z<<") row "<<rows[i]<<": computed: "<<computed_soln<<",  analytic: "<<analytic_soln<<std::endl;
#endif
    Scalar err = std::abs(analytic_soln - computed_soln);
    if (err > max_error.err) {
      max_error.err = err;
      max_error.computed = computed_soln;
      max_error.analytic = analytic_soln;
      max_error.coords[0] = x;
      max_error.coords[1] = y;
      max_error.coords[2] = z;
    }
  }

  Scalar local_max_err = max_error.err;
  Scalar global_max_err = 0;
#ifdef HAVE_MPI
  MPI_Allreduce(&local_max_err, &global_max_err, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
#else
  global_max_err = local_max_err;
#endif

  if (local_max_err == global_max_err) {
    if (max_error.err > tolerance) {
      std::cout << "max absolute error is "<<max_error.err<<":"<<std::endl;
      std::cout << "   at position ("<<max_error.coords[0]<<","<<max_error.coords[1]<<","<<max_error.coords[2]<<"), "<<std::endl;
      std::cout << "   computed solution: "<<max_error.computed<<",  analytic solution: "<<max_error.analytic<<std::endl;
    }
    else {
      std::cout << "solution matches analytic solution to within "<<tolerance<<" or better."<<std::endl;
    }
  }

  if (global_max_err > tolerance) {
    return_code = 1;
  }

  return return_code;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 96/138: CSRMatrix.hpp
// RELATIVE PATH: src/CSRMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _CSRMatrix_hpp_
#define _CSRMatrix_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <algorithm>
#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal>
struct
CSRMatrix {
  CSRMatrix()
   : has_local_indices(false),
     rows(), row_offsets(), row_offsets_external(),
     packed_cols(), packed_coefs(),
     num_cols(0)
#ifdef HAVE_MPI
     ,external_index(), external_local_index(), elements_to_send(),
      neighbors(), recv_length(), send_length(), send_buffer(), request()
#endif
  {
  }

  ~CSRMatrix()
  {}

  typedef Scalar        ScalarType;
  typedef LocalOrdinal  LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;

  bool                       has_local_indices;
  std::vector<GlobalOrdinal> rows;
  std::vector<LocalOrdinal>  row_offsets;
  std::vector<LocalOrdinal>  row_offsets_external;
  std::vector<GlobalOrdinal> packed_cols;
  std::vector<Scalar>        packed_coefs;
  LocalOrdinal               num_cols;

#ifdef HAVE_MPI
  std::vector<GlobalOrdinal> external_index;
  std::vector<GlobalOrdinal>  external_local_index;
  std::vector<GlobalOrdinal> elements_to_send;
  std::vector<int>           neighbors;
  std::vector<LocalOrdinal>  recv_length;
  std::vector<LocalOrdinal>  send_length;
  std::vector<Scalar>        send_buffer;
  std::vector<MPI_Request>   request;
#endif

  size_t num_nonzeros() const
  {
    return row_offsets[row_offsets.size()-1];
  }

  void reserve_space(unsigned nrows, unsigned ncols_per_row)
  {
    rows.resize(nrows);
    row_offsets.resize(nrows+1);
    packed_cols.reserve(nrows * ncols_per_row);
    packed_coefs.reserve(nrows * ncols_per_row);

    #pragma omp parallel for
    for(MINIFE_GLOBAL_ORDINAL i = 0; i < nrows; ++i) {
	rows[i] = 0;
	row_offsets[i] = 0;
    }

    #pragma omp parallel for
    for(MINIFE_GLOBAL_ORDINAL i = 0; i < (nrows * ncols_per_row); ++i) {
	packed_cols[i] = 0;
	packed_coefs[i] = 0;
    }
  }

  void get_row_pointers(GlobalOrdinalType row, size_t& row_length,
                        GlobalOrdinalType*& cols,
                        ScalarType*& coefs)
  {
    ptrdiff_t local_row = -1;
    //first see if we can get the local-row index using fast direct lookup:
    if (rows.size() >= 1) {
      ptrdiff_t idx = row - rows[0];
      if (idx < rows.size() && rows[idx] == row) {
        local_row = idx;
      }
    }
 
    //if we didn't get the local-row index using direct lookup, try a
    //more expensive binary-search:
    if (local_row == -1) {
      typename std::vector<GlobalOrdinal>::iterator row_iter =
          std::lower_bound(rows.begin(), rows.end(), row);
  
      //if we still haven't found row, it's not local so jump out:
      if (row_iter == rows.end() || *row_iter != row) {
        row_length = 0;
        return;
      }
  
      local_row = row_iter - rows.begin();
    }

    LocalOrdinalType offset = row_offsets[local_row];
    row_length = row_offsets[local_row+1] - offset;
    cols = &packed_cols[offset];
    coefs = &packed_coefs[offset];
  }
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 97/138: ELLMatrix.hpp
// RELATIVE PATH: src/ELLMatrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _ELLMatrix_hpp_
#define _ELLMatrix_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <algorithm>
#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal>
struct
ELLMatrix {
  ELLMatrix()
   : has_local_indices(false),
     rows(),
     cols(), coefs(),
     num_cols(0),
     num_cols_per_row(0)
#ifdef HAVE_MPI
     ,external_index(), external_local_index(), elements_to_send(),
      neighbors(), recv_length(), send_length(), send_buffer(), request()
#endif
  {
  }

  ~ELLMatrix()
  {}

  typedef Scalar        ScalarType;
  typedef LocalOrdinal  LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;

  bool                       has_local_indices;
  std::vector<GlobalOrdinal> rows;
  std::vector<GlobalOrdinal> cols;
  std::vector<Scalar>        coefs;
  LocalOrdinal               num_cols;
  LocalOrdinal               num_cols_per_row;

#ifdef HAVE_MPI
  std::vector<GlobalOrdinal> external_index;
  std::vector<GlobalOrdinal>  external_local_index;
  std::vector<GlobalOrdinal> elements_to_send;
  std::vector<int>           neighbors;
  std::vector<LocalOrdinal>  recv_length;
  std::vector<LocalOrdinal>  send_length;
  std::vector<Scalar>        send_buffer;
  std::vector<MPI_Request>   request;
#endif

  size_t num_nonzeros() const
  {
    return rows.size()*num_cols_per_row;
  }

  void reserve_space(unsigned nrows, unsigned ncols_per_row)
  {
    rows.resize(nrows);
    cols.resize(nrows * ncols_per_row);
    coefs.resize(nrows * ncols_per_row);
    num_cols_per_row = ncols_per_row;
  }

  void get_row_pointers(GlobalOrdinalType row, size_t& row_length,
                        GlobalOrdinalType*& cols_ptr,
                        ScalarType*& coefs_ptr)
  {
    ptrdiff_t local_row = -1;
    //first see if we can get the local-row index using fast direct lookup:
    if (rows.size() >= 1) {
      ptrdiff_t idx = row - rows[0];
      if (idx < rows.size() && rows[idx] == row) {
        local_row = idx;
      }
    }
 
    //if we didn't get the local-row index using direct lookup, try a
    //more expensive binary-search:
    if (local_row == -1) {
      typename std::vector<GlobalOrdinal>::iterator row_iter =
          std::lower_bound(rows.begin(), rows.end(), row);
  
      //if we still haven't found row, it's not local so jump out:
      if (row_iter == rows.end() || *row_iter != row) {
        row_length = 0;
        return;
      }
  
      local_row = row_iter - rows.begin();
    }

    cols_ptr = &cols[local_row*num_cols_per_row];
    coefs_ptr = &coefs[local_row*num_cols_per_row];
    
    int idx = num_cols_per_row-1;
    while(idx>=0) {
      if (cols_ptr[idx] != 0) break;
      --idx;
    }
    row_length = idx+1;
  }
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 98/138: GetNodesCoords.hpp
// RELATIVE PATH: src/GetNodesCoords.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _GETNODESCOORDS_HPP_
#define _GETNODESCOORDS_HPP_

#include <Hex8_enums.hpp>
#include <simple_mesh_description.hpp>

template<typename GlobalOrdinal,typename Scalar>
struct GetNodesCoords {
  const miniFE::simple_mesh_description<GlobalOrdinal>* mesh;
  GlobalOrdinal* elemIDs;
  GlobalOrdinal* node_ordinals;
  Scalar* elem_node_coords;

inline void operator()(int i)
{
  unsigned nnodes = miniFE::Hex8::numNodesPerElem;
  GlobalOrdinal elemID = elemIDs[i];
  GlobalOrdinal* node_ords = node_ordinals+i*nnodes;
  Scalar* node_coords = elem_node_coords+i*nnodes*miniFE::Hex8::spatialDim;
  get_elem_nodes_and_coords(*mesh, elemID, node_ords, node_coords);
}
};

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 99/138: Hex8_box_utils.hpp
// RELATIVE PATH: src/Hex8_box_utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Hex8_box_utils_hpp_
#define _Hex8_box_utils_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <stdexcept>

#include <box_utils.hpp>
#include <ElemData.hpp>
#include <simple_mesh_description.hpp>
#include <Hex8.hpp>

namespace miniFE {


template<typename GlobalOrdinal>
void get_hex8_node_ids(int nx, int ny,
                       GlobalOrdinal node0,
                       GlobalOrdinal* elem_node_ids)
{
//Given box dimensions nx and ny, and a starting node
//(local-node-0 for a hex8), compute the other nodes
//of the hex8 using the exodus ordering convention.
  elem_node_ids[0] = node0;
  elem_node_ids[1] = node0 + 1;
  elem_node_ids[2] = node0 + nx + 1;
  elem_node_ids[3] = node0 + nx;
  elem_node_ids[4] = node0 +     nx*ny;
  elem_node_ids[5] = node0 + 1 + nx*ny;
  elem_node_ids[6] = node0 + nx + nx*ny + 1;
  elem_node_ids[7] = node0 + nx + nx*ny;
}

template<typename Scalar>
void get_hex8_node_coords_3d(Scalar x, Scalar y, Scalar z,
                             Scalar hx, Scalar hy, Scalar hz,
                             Scalar* elem_node_coords)
{
  //Input: x,y,z are the coordinates of local-node 0 for a Hex8.
  //'hx', 'hy', 'hz' are the lengths of the sides of the element
  //in each direction.

  elem_node_coords[0] = x;
  elem_node_coords[1] = y;
  elem_node_coords[2] = z;

  elem_node_coords[3] = x + hx;
  elem_node_coords[4] = y;
  elem_node_coords[5] = z;

  elem_node_coords[6] = x + hx;
  elem_node_coords[7] = y + hy;
  elem_node_coords[8] = z;

  elem_node_coords[9]  = x;
  elem_node_coords[10] = y + hy;
  elem_node_coords[11] = z;

  elem_node_coords[12] = x;
  elem_node_coords[13] = y;
  elem_node_coords[14] = z + hz;

  elem_node_coords[15] = x + hx;
  elem_node_coords[16] = y;
  elem_node_coords[17] = z + hz;

  elem_node_coords[18] = x + hx;
  elem_node_coords[19] = y + hy;
  elem_node_coords[20] = z + hz;

  elem_node_coords[21] = x;
  elem_node_coords[22] = y + hy;
  elem_node_coords[23] = z + hz;
}

template<typename GlobalOrdinal, typename Scalar>
void
get_elem_nodes_and_coords(const simple_mesh_description<GlobalOrdinal>& mesh,
                          GlobalOrdinal elemID,
                          GlobalOrdinal* node_ords, Scalar* node_coords)
{
  int global_nodes_x = mesh.global_box[0][1]+1;
  int global_nodes_y = mesh.global_box[1][1]+1;
  int global_nodes_z = mesh.global_box[2][1]+1;
 
  if (elemID < 0) {
    //I don't think this can happen, but check for the sake of paranoia...
    throw std::runtime_error("get_elem_nodes_and_coords ERROR, negative elemID");
  }

  int elem_int_x, elem_int_y, elem_int_z;
  get_int_coords(elemID, global_nodes_x-1, global_nodes_y-1, global_nodes_z-1,
             elem_int_x, elem_int_y, elem_int_z);
  GlobalOrdinal nodeID = get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z, elem_int_x, elem_int_y, elem_int_z);

#ifdef MINIFE_DEBUG_VERBOSE
  std::cout<<"\nelemID: "<<elemID<<", nodeID: "<<nodeID<<std::endl;
#endif
  get_hex8_node_ids(global_nodes_x, global_nodes_y, nodeID, node_ords);

  //Map node-IDs to rows because each processor may have a non-contiguous block of
  //node-ids, but needs a contiguous block of row-numbers:
#ifdef MINIFE_DEBUG_VERBOSE
  std::cout<<"elem "<<elemID<<" nodes: ";
#endif
  for(int i=0; i<Hex8::numNodesPerElem; ++i) {
#ifdef MINIFE_DEBUG_VERBOSE
    std::cout<<node_ords[i]<<" ";
#endif
    node_ords[i] = mesh.map_id_to_row(node_ords[i]);
  }
#ifdef MINIFE_DEBUG_VERBOSE
  std::cout << std::endl;
#endif

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];
 
  Scalar ix,iy,iz;
  get_coords<GlobalOrdinal,Scalar>(nodeID, global_nodes_x,global_nodes_y,global_nodes_z,
                            ix,iy,iz);
  Scalar hx = 1.0/global_elems_x;
  Scalar hy = 1.0/global_elems_y;
  Scalar hz = 1.0/global_elems_z;
  get_hex8_node_coords_3d(ix, iy, iz, hx, hy, hz, node_coords);
#ifdef MINIFE_DEBUG_VERBOSE
  int offset = 0;
  for(int i=0; i<Hex8::numNodesPerElem; ++i) {
    std::cout << "("<<node_coords[offset++]<<","<<node_coords[offset++]<<","<<node_coords[offset++]<<")";
  }
  std::cout << std::endl;
#endif
}

template<typename GlobalOrdinal, typename Scalar>
void
get_elem_nodes_and_coords(const simple_mesh_description<GlobalOrdinal>& mesh,
                          GlobalOrdinal elemID,
                          ElemData<GlobalOrdinal,Scalar>& elem_data)
{
  get_elem_nodes_and_coords(mesh, elemID, elem_data.elem_node_ids, elem_data.elem_node_coords);
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 100/138: MatrixCopyOp.hpp
// RELATIVE PATH: src/MatrixCopyOp.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _MatrixCopyOp_hpp_
#define _MatrixCopyOp_hpp_

template<typename MatrixType>
struct MatrixCopyOp {
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::ScalarType ScalarType;

  const GlobalOrdinalType* src_rows;
  const LocalOrdinalType*  src_rowoffsets;
  const GlobalOrdinalType* src_cols;
  const ScalarType*        src_coefs;

  GlobalOrdinalType* dest_rows;
  LocalOrdinalType*  dest_rowoffsets;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;

  inline void operator()(int i)
  {
    dest_rows[i] = src_rows[i];
    dest_rowoffsets[i] = src_rowoffsets[i];
    for(int j=src_rowoffsets[i]; j<src_rowoffsets[i+1]; ++j) {
      dest_cols[j] = src_cols[j];
      dest_coefs[j] = src_coefs[j];
    }
  }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 101/138: MatrixInitOp.hpp
// RELATIVE PATH: src/MatrixInitOp.hpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _MatrixInitOp_hpp_
#define _MatrixInitOp_hpp_

#include <simple_mesh_description.hpp>
#include <box_utils.hpp>

#include <CSRMatrix.hpp>
#include <ELLMatrix.hpp>

#include <algorithm>

template<typename GlobalOrdinal>
void sort_if_needed(GlobalOrdinal* list,
                    GlobalOrdinal list_len)
{
  bool need_to_sort = false;
  for(GlobalOrdinal i=list_len-1; i>=1; --i) {
    if (list[i] < list[i-1]) {
      need_to_sort = true;
      break;
    }
  }

  if (need_to_sort) {
    std::sort(list,list+list_len);
  }
}

template<typename MatrixType>
struct MatrixInitOp {
};

template<>
struct MatrixInitOp<miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL> > {
  MatrixInitOp(const std::vector<MINIFE_GLOBAL_ORDINAL>& rows_vec,
               const std::vector<MINIFE_LOCAL_ORDINAL>& row_offsets_vec,
               const std::vector<int>& row_coords_vec,
               int global_nx, int global_ny, int global_nz,
               MINIFE_GLOBAL_ORDINAL global_n_rows,
               const miniFE::simple_mesh_description<MINIFE_GLOBAL_ORDINAL>& input_mesh,
               miniFE::CSRMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL>& matrix)
   : rows(&rows_vec[0]),
     row_offsets(&row_offsets_vec[0]),
     row_coords(&row_coords_vec[0]),
     global_nodes_x(global_nx),
     global_nodes_y(global_ny),
     global_nodes_z(global_nz),
     global_nrows(global_n_rows),
     mesh(&input_mesh),
     dest_rows(&matrix.rows[0]),
     dest_rowoffsets(&matrix.row_offsets[0]),
     dest_cols(&matrix.packed_cols[0]),
     dest_coefs(&matrix.packed_coefs[0]),
     n(matrix.rows.size())
  {
    if (matrix.packed_cols.capacity() != matrix.packed_coefs.capacity()) {
      std::cout<<"Warning, packed_cols.capacity ("<<matrix.packed_cols.capacity()<<") != "
        << "packed_coefs.capacity ("<<matrix.packed_coefs.capacity()<<")"<<std::endl;
    }

    size_t nnz = row_offsets_vec[n];
    if (matrix.packed_cols.capacity() < nnz) {
      std::cout<<"Warning, packed_cols.capacity ("<<matrix.packed_cols.capacity()<<") < "
        " nnz ("<<nnz<<")"<<std::endl;
    }

    matrix.packed_cols.resize(nnz);
    matrix.packed_coefs.resize(nnz);
    dest_rowoffsets[n] = nnz;
  }

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const GlobalOrdinalType* rows;
  const LocalOrdinalType*  row_offsets;
  const int*               row_coords;

  int global_nodes_x;
  int global_nodes_y;
  int global_nodes_z;

  GlobalOrdinalType global_nrows;

  GlobalOrdinalType* dest_rows;
  LocalOrdinalType*  dest_rowoffsets;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;

  const miniFE::simple_mesh_description<GlobalOrdinalType>* mesh;

  inline void operator()(int i)
  {
    dest_rows[i] = rows[i];
    int offset = row_offsets[i];
    dest_rowoffsets[i] = offset;
    int ix = row_coords[i*3];
    int iy = row_coords[i*3+1];
    int iz = row_coords[i*3+2];
    GlobalOrdinalType nnz = 0;
    for(int sz=-1; sz<=1; ++sz) {
      for(int sy=-1; sy<=1; ++sy) {
        for(int sx=-1; sx<=1; ++sx) {
          GlobalOrdinalType col_id =
              miniFE::get_id<GlobalOrdinalType>(global_nodes_x, global_nodes_y, global_nodes_z,
                                   ix+sx, iy+sy, iz+sz);
          if (col_id >= 0 && col_id < global_nrows) {
            GlobalOrdinalType col = mesh->map_id_to_row(col_id);
            dest_cols[offset+nnz] = col;
            dest_coefs[offset+nnz] = 0;
            ++nnz;
          }
        }
      }
    }

    sort_if_needed(&dest_cols[offset], nnz);
  }
};

template<>
struct MatrixInitOp<miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL> > {
  MatrixInitOp(const std::vector<MINIFE_GLOBAL_ORDINAL>& rows_vec,
               const std::vector<MINIFE_LOCAL_ORDINAL>& /*row_offsets_vec*/,
               const std::vector<int>& row_coords_vec,
               int global_nx, int global_ny, int global_nz,
               MINIFE_GLOBAL_ORDINAL global_n_rows,
               const miniFE::simple_mesh_description<MINIFE_GLOBAL_ORDINAL>& input_mesh,
               miniFE::ELLMatrix<MINIFE_SCALAR,MINIFE_LOCAL_ORDINAL,MINIFE_GLOBAL_ORDINAL>& matrix)
   : rows(&rows_vec[0]),
     row_coords(&row_coords_vec[0]),
     global_nodes_x(global_nx),
     global_nodes_y(global_ny),
     global_nodes_z(global_nz),
     global_nrows(global_n_rows),
     mesh(&input_mesh),
     dest_rows(&matrix.rows[0]),
     dest_cols(&matrix.cols[0]),
     dest_coefs(&matrix.coefs[0]),
     n(matrix.rows.size()),
     ncols_per_row(matrix.num_cols_per_row)
  {
  }

  typedef MINIFE_GLOBAL_ORDINAL GlobalOrdinalType;
  typedef MINIFE_LOCAL_ORDINAL LocalOrdinalType;
  typedef MINIFE_SCALAR ScalarType;

  const GlobalOrdinalType* rows;
  const int*               row_coords;

  int global_nodes_x;
  int global_nodes_y;
  int global_nodes_z;

  GlobalOrdinalType global_nrows;

  GlobalOrdinalType* dest_rows;
  GlobalOrdinalType* dest_cols;
  ScalarType*        dest_coefs;
  int n;
  int ncols_per_row;

  const miniFE::simple_mesh_description<GlobalOrdinalType>* mesh;

  inline void operator()(int i)
  {
    dest_rows[i] = rows[i];
    int offset = i*ncols_per_row;
    int ix = row_coords[i*3];
    int iy = row_coords[i*3+1];
    int iz = row_coords[i*3+2];
    GlobalOrdinalType nnz = 0;
    for(int sz=-1; sz<=1; ++sz)
      for(int sy=-1; sy<=1; ++sy)
        for(int sx=-1; sx<=1; ++sx) {
          GlobalOrdinalType col_id =
              miniFE::get_id<GlobalOrdinalType>(global_nodes_x, global_nodes_y, global_nodes_z,
                                   ix+sx, iy+sy, iz+sz);
          if (col_id >= 0 && col_id < global_nrows) {
            GlobalOrdinalType col = mesh->map_id_to_row(col_id);
            dest_cols[offset+nnz] = col;
            dest_coefs[offset+nnz] = 0;
            ++nnz;
          }
        }

    sort_if_needed(&dest_cols[offset], nnz);
  }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 102/138: SparseMatrix_functions.hpp
// RELATIVE PATH: src/SparseMatrix_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _SparseMatrix_functions_hpp_
#define _SparseMatrix_functions_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <set>
#include <algorithm>
#include <sstream>
#include <fstream>

#include <Vector.hpp>
#include <Vector_functions.hpp>
#include <ElemData.hpp>
#include <MatrixInitOp.hpp>
#include <MatrixCopyOp.hpp>
#include <exchange_externals.hpp>
#include <mytimer.hpp>

#ifdef MINIFE_HAVE_TBB
#include <LockingMatrix.hpp>
#endif

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

  template<typename MatrixType>
    void init_matrix(MatrixType& M,
        const std::vector<typename MatrixType::GlobalOrdinalType>& rows,
        const std::vector<typename MatrixType::LocalOrdinalType>& row_offsets,
        const std::vector<int>& row_coords,
        int global_nodes_x,
        int global_nodes_y,
        int global_nodes_z,
        typename MatrixType::GlobalOrdinalType global_nrows,
        const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh)
    {
      MatrixInitOp<MatrixType> mat_init(rows, row_offsets, row_coords,
          global_nodes_x, global_nodes_y, global_nodes_z,
          global_nrows, mesh, M);

      for(int i=0; i<mat_init.n; ++i) {
        mat_init(i);
      }
    }

  template<typename T, typename U>
    void sort_with_companions(ptrdiff_t len, T* array, U* companions)
    {
      ptrdiff_t i, j, index;
      U companion;

      for (i=1; i < len; i++) {
        index = array[i];
        companion = companions[i];
        j = i;
        while ((j > 0) && (array[j-1] > index))
        {
          array[j] = array[j-1];
          companions[j] = companions[j-1];
          j = j - 1;
        }
        array[j] = index;
        companions[j] = companion;
      }
    }

  template<typename MatrixType>
    void write_matrix(const std::string& filename, MatrixType& mat)
    {
      typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
      typedef typename MatrixType::ScalarType ScalarType;

      int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
      MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
      MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

      std::ostringstream osstr;
      osstr << filename << "." << numprocs << "." << myproc;
      std::string full_name = osstr.str();
      std::ofstream ofs(full_name.c_str());

      size_t nrows = mat.rows.size();
      size_t nnz = mat.num_nonzeros();

      for(int p=0; p<numprocs; ++p) {
        if (p == myproc) {
          if (p == 0) {
            ofs << nrows << " " << nnz << std::endl;
          }
          for(size_t i=0; i<nrows; ++i) {
            size_t row_len = 0;
            GlobalOrdinalType* cols = NULL;
            ScalarType* coefs = NULL;
            mat.get_row_pointers(mat.rows[i], row_len, cols, coefs);

            for(size_t j=0; j<row_len; ++j) {
              ofs << mat.rows[i] << " " << cols[j] << " " << coefs[j] << std::endl;
            }
          }
        }
#ifdef HAVE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
      }
    }

  template<typename GlobalOrdinal,typename Scalar>
    void sum_into_row(int row_len,
        GlobalOrdinal* row_indices,
        Scalar* row_coefs,
        int num_inputs,
        const GlobalOrdinal* input_indices,
        const Scalar* input_coefs)
    {
      for(size_t i=0; i<num_inputs; ++i) {
        GlobalOrdinal* loc = std::lower_bound(row_indices, row_indices+row_len,
            input_indices[i]);
        if (loc-row_indices < row_len && *loc == input_indices[i]) {
          //if(flag && *loc==6)
          //std::cout<<"  ("<<*loc<<":"<<row_coefs[loc-row_indices]<<" += "<<input_coefs[i]<<")"<<std::endl;
#pragma omp atomic
          row_coefs[loc-row_indices] += input_coefs[i];
        }
      }
    }

  template<typename MatrixType>
    void sum_into_row(typename MatrixType::GlobalOrdinalType row,
        size_t num_indices,
        const typename MatrixType::GlobalOrdinalType* col_inds,
        const typename MatrixType::ScalarType* coefs,
        MatrixType& mat)
    {
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
      typedef typename MatrixType::ScalarType Scalar;

      size_t row_len = 0;
      GlobalOrdinal* mat_row_cols = NULL;
      Scalar* mat_row_coefs = NULL;

      mat.get_row_pointers(row, row_len, mat_row_cols, mat_row_coefs);
      if (row_len == 0) return;

      sum_into_row(row_len, mat_row_cols, mat_row_coefs, num_indices, col_inds, coefs);
    }

  template<typename MatrixType>
    void sum_in_symm_elem_matrix(size_t num,
        const typename MatrixType::GlobalOrdinalType* indices,
        const typename MatrixType::ScalarType* coefs,
        MatrixType& mat)
    {
      typedef typename MatrixType::ScalarType Scalar;
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

      //indices is length num (which should be nodes-per-elem)
      //coefs is the upper triangle of the element diffusion matrix
      //which should be length num*(num+1)/2
      //std::cout<<std::endl;

      int row_offset = 0;
      bool flag = false;
      for(size_t i=0; i<num; ++i) {
        GlobalOrdinal row = indices[i];

        const Scalar* row_coefs = &coefs[row_offset];
        const GlobalOrdinal* row_col_inds = &indices[i];
        size_t row_len = num - i;
        row_offset += row_len;

        size_t mat_row_len = 0;
        GlobalOrdinal* mat_row_cols = NULL;
        Scalar* mat_row_coefs = NULL;

        mat.get_row_pointers(row, mat_row_len, mat_row_cols, mat_row_coefs);
        if (mat_row_len == 0) continue;

        sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
            row_len, row_col_inds, row_coefs);

        int offset = i;
        for(size_t j=0; j<i; ++j) {
          Scalar coef = coefs[offset];
          //std::cout<<"i: "<<i<<", j: "<<j<<", offset: "<<offset<<std::endl;
          sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
              1, &indices[j], &coef);
          offset += num - (j+1);
        }
      }
    }

  template<typename MatrixType>
    void sum_in_elem_matrix(size_t num,
        const typename MatrixType::GlobalOrdinalType* indices,
        const typename MatrixType::ScalarType* coefs,
        MatrixType& mat)
    {
      size_t offset = 0;

      for(size_t i=0; i<num; ++i) {
        sum_into_row(indices[i], num,
            &indices[0], &coefs[offset], mat);
        offset += num;
      }
    }

  template<typename GlobalOrdinal, typename Scalar, typename MatrixType, typename VectorType>
    void sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
        MatrixType& A, VectorType& b)
    {
      sum_in_symm_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
          elem_data.elem_diffusion_matrix, A);
      sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
          elem_data.elem_source_vector, b);
    }

#ifdef MINIFE_HAVE_TBB
  template<typename MatrixType>
    void sum_in_elem_matrix(size_t num,
        const typename MatrixType::GlobalOrdinalType* indices,
        const typename MatrixType::ScalarType* coefs,
        LockingMatrix<MatrixType>& mat)
    {
      size_t offset = 0;

      for(size_t i=0; i<num; ++i) {
        mat.sum_in(indices[i], num, &indices[0], &coefs[offset]);
        offset += num;
      }
    }

  template<typename GlobalOrdinal, typename Scalar, typename MatrixType, typename VectorType>
    void sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
        LockingMatrix<MatrixType>& A, LockingVector<VectorType>& b)
    {
      sum_in_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
          elem_data.elem_diffusion_matrix, A);
      sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
          elem_data.elem_source_vector, b);
    }
#endif

  template<typename MatrixType>
    void add_to_diagonal(typename MatrixType::ScalarType value, MatrixType& mat)
    {
      for(size_t i=0; i<mat.rows.size(); ++i) {
        sum_into_row(mat.rows[i], 1, &mat.rows[i], &value, mat);
      }
    }

  template<typename MatrixType>
    double parallel_memory_overhead_MB(const MatrixType& A)
    {
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
      typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
      double mem_MB = 0;

#ifdef HAVE_MPI
      double invMB = 1.0/(1024*1024);
      mem_MB = invMB*A.external_index.size()*sizeof(GlobalOrdinal);
      mem_MB += invMB*A.external_local_index.size()*sizeof(GlobalOrdinal);
      mem_MB += invMB*A.elements_to_send.size()*sizeof(GlobalOrdinal);
      mem_MB += invMB*A.neighbors.size()*sizeof(int);
      mem_MB += invMB*A.recv_length.size()*sizeof(LocalOrdinal);
      mem_MB += invMB*A.send_length.size()*sizeof(LocalOrdinal);

      double tmp = mem_MB;
      MPI_Allreduce(&tmp, &mem_MB, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

      return mem_MB;
    }

  template<typename MatrixType>
    void rearrange_matrix_local_external(MatrixType& A)
    {
      //This function will rearrange A so that local entries are contiguous at the front
      //of A's memory, and external entries are contiguous at the back of A's memory.
      //
      //A.row_offsets will describe where the local entries occur, and
      //A.row_offsets_external will describe where the external entries occur.

      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
      typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
      typedef typename MatrixType::ScalarType Scalar;

      size_t nrows = A.rows.size();
      std::vector<LocalOrdinal> tmp_row_offsets(nrows*2);
      std::vector<LocalOrdinal> tmp_row_offsets_external(nrows*2);

      LocalOrdinal num_local_nz = 0;
      LocalOrdinal num_extern_nz = 0;

      //First sort within each row of A, so that local entries come
      //before external entries within each row.
      //tmp_row_offsets describe the locations of the local entries, and
      //tmp_row_offsets_external describe the locations of the external entries.
      //
      for(size_t i=0; i<nrows; ++i) {
        GlobalOrdinal* row_begin = &A.packed_cols[A.row_offsets[i]];
        GlobalOrdinal* row_end = &A.packed_cols[A.row_offsets[i+1]];

        Scalar* coef_row_begin = &A.packed_coefs[A.row_offsets[i]];

        tmp_row_offsets[i*2] = A.row_offsets[i];
        tmp_row_offsets[i*2+1] = A.row_offsets[i+1];
        tmp_row_offsets_external[i*2] = A.row_offsets[i+1];
        tmp_row_offsets_external[i*2+1] = A.row_offsets[i+1];

        ptrdiff_t row_len = row_end - row_begin;

        sort_with_companions(row_len, row_begin, coef_row_begin);

        GlobalOrdinal* row_iter = std::lower_bound(row_begin, row_end, nrows);

        LocalOrdinal offset = A.row_offsets[i] + row_iter-row_begin;
        tmp_row_offsets[i*2+1] = offset;
        tmp_row_offsets_external[i*2] = offset;

        num_local_nz += tmp_row_offsets[i*2+1]-tmp_row_offsets[i*2];
        num_extern_nz += tmp_row_offsets_external[i*2+1]-tmp_row_offsets_external[i*2];
      }

      //Next, copy the external entries into separate arrays.

      std::vector<GlobalOrdinal> ext_cols(num_extern_nz);
      std::vector<Scalar> ext_coefs(num_extern_nz);
      std::vector<LocalOrdinal> ext_offsets(nrows+1);
      LocalOrdinal offset = 0;
      for(size_t i=0; i<nrows; ++i) {
        ext_offsets[i] = offset;
        for(LocalOrdinal j=tmp_row_offsets_external[i*2];
            j<tmp_row_offsets_external[i*2+1]; ++j) {
          ext_cols[offset] = A.packed_cols[j];
          ext_coefs[offset++] = A.packed_coefs[j];
        }
      }
      ext_offsets[nrows] = offset;

      //Now slide all local entries down to the beginning of A's packed arrays

      A.row_offsets.resize(nrows+1);
      offset = 0;
      for(size_t i=0; i<nrows; ++i) {
        A.row_offsets[i] = offset;
        for(LocalOrdinal j=tmp_row_offsets[i*2]; j<tmp_row_offsets[i*2+1]; ++j) {
          A.packed_cols[offset] = A.packed_cols[j];
          A.packed_coefs[offset++] = A.packed_coefs[j];
        }
      }
      A.row_offsets[nrows] = offset;

      //Finally, copy the external entries back into A.packed_cols and
      //A.packed_coefs, starting at the end of the local entries.

      for(LocalOrdinal i=offset; i<offset+ext_cols.size(); ++i) {
        A.packed_cols[i] = ext_cols[i-offset];
        A.packed_coefs[i] = ext_coefs[i-offset];
      }

      A.row_offsets_external.resize(nrows+1);
      for(size_t i=0; i<=nrows; ++i) A.row_offsets_external[i] = ext_offsets[i] + offset;
    }

  //------------------------------------------------------------------------
  template<typename MatrixType>
    void zero_row_and_put_1_on_diagonal(MatrixType& A, typename MatrixType::GlobalOrdinalType row)
    {
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
      typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
      typedef typename MatrixType::ScalarType Scalar;

      size_t row_len = 0;
      GlobalOrdinal* cols = NULL;
      Scalar* coefs = NULL;
      A.get_row_pointers(row, row_len, cols, coefs);

      for(size_t i=0; i<row_len; ++i) {
        if (cols[i] == row) coefs[i] = 1;
        else coefs[i] = 0;
      }
    }

  //------------------------------------------------------------------------
  template<typename MatrixType, typename VectorType>
    void impose_dirichlet(typename MatrixType::ScalarType prescribed_value,
        MatrixType& A,
        VectorType& b,
        int global_nx,
        int global_ny,
        int global_nz,
        const std::set<typename MatrixType::GlobalOrdinalType>& bc_rows)
    {
      typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
      typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
      typedef typename MatrixType::ScalarType Scalar;

      GlobalOrdinal first_local_row = A.rows.size()>0 ? A.rows[0] : 0;
      GlobalOrdinal last_local_row  = A.rows.size()>0 ? A.rows[A.rows.size()-1] : -1;

      typename std::set<GlobalOrdinal>::const_iterator
        bc_iter = bc_rows.begin(), bc_end = bc_rows.end();
      for(; bc_iter!=bc_end; ++bc_iter) {
        GlobalOrdinal row = *bc_iter;
        if (row >= first_local_row && row <= last_local_row) {
          size_t local_row = row - first_local_row;
          b.coefs[local_row] = prescribed_value;
          zero_row_and_put_1_on_diagonal(A, row);
        }
      }

      const int ROW_COUNT = A.rows.size();

#pragma omp parallel for
      for(MINIFE_GLOBAL_ORDINAL i=0; i < ROW_COUNT; ++i) {
        GlobalOrdinal row = A.rows[i];

        if (bc_rows.find(row) != bc_rows.end()) continue;

        size_t row_length = 0;
        GlobalOrdinal* cols = NULL;
        Scalar* coefs = NULL;
        A.get_row_pointers(row, row_length, cols, coefs);

        Scalar sum = 0;
        for(size_t j=0; j<row_length; ++j) {
          if (bc_rows.find(cols[j]) != bc_rows.end()) {
            sum += coefs[j];
            coefs[j] = 0;
          }
        }

#pragma omp atomic
        b.coefs[i] -= sum*prescribed_value;
      }
    }

  static timer_type exchtime = 0;

  //------------------------------------------------------------------------
  //Compute matrix vector product y = A*x where:
  //
  // A - input matrix
  // x - input vector
  // y - result vector
  //
#if defined(MINIFE_CSR_MATRIX)
  template<typename MatrixType>
    __global__ void matvec_kernel(const MINIFE_LOCAL_ORDINAL rows_size,
        const typename MatrixType::LocalOrdinalType *Arowoffsets,
        const typename MatrixType::GlobalOrdinalType *Acols,
        const typename MatrixType::ScalarType *Acoefs,
        const typename MatrixType::ScalarType *xcoefs,
        typename MatrixType::ScalarType *ycoefs)
    {
      MINIFE_LOCAL_ORDINAL row = blockIdx.x * blockDim.x + threadIdx.x;
      if (row < rows_size) {
        MINIFE_GLOBAL_ORDINAL row_start = Arowoffsets[row];
        MINIFE_GLOBAL_ORDINAL row_end   = Arowoffsets[row+1];
        MINIFE_SCALAR sum = 0;

        // Use the unroll factor in the OpenMP program 
#pragma unroll 27
        for(MINIFE_GLOBAL_ORDINAL i = row_start; i < row_end; ++i) {
          sum += Acoefs[i] * xcoefs[Acols[i]];
        }
        ycoefs[row] = sum;
      }
    }

  template<typename MatrixType, typename VectorType>
    struct matvec_std {
      void operator()(MatrixType& A,
          VectorType& x,
          VectorType& y,
          const typename MatrixType::LocalOrdinalType *d_Arowoffsets,
          const typename MatrixType::GlobalOrdinalType *d_Acols,
          const typename MatrixType::ScalarType *d_Acoefs,
          const typename MatrixType::ScalarType *d_xcoefs,
          typename MatrixType::ScalarType *d_ycoefs)
      {
        exchange_externals(A, x);
        const MINIFE_LOCAL_ORDINAL rows_size = (MINIFE_LOCAL_ORDINAL) A.rows.size();
        dim3 grids ((rows_size+255)/256);
        dim3 threads (256);
        matvec_kernel<MatrixType><<<grids, threads>>>(
            rows_size, d_Arowoffsets, d_Acols, d_Acoefs, d_xcoefs, d_ycoefs);
      }
    };
#elif defined(MINIFE_ELL_MATRIX)
  template<typename MatrixType, typename VectorType>
    struct matvec_std {
      void operator()(MatrixType& A,
          VectorType& x,
          VectorType& y)
      {
        exchange_externals(A, x);

        typedef typename MatrixType::ScalarType ScalarType;
        typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
        typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;

        int row_len = A.num_cols_per_row;
        int n = A.rows.size();
        const GlobalOrdinalType* Acols      = &A.cols[0];
        const ScalarType* Acoefs            = &A.coefs[0];
        const ScalarType* xcoefs = &x.coefs[0];
        ScalarType* ycoefs = &y.coefs[0];
        ScalarType beta = 0;

#pragma omp parallel for
        for(int row=0; row<n; ++row) {
          ScalarType sum = beta*ycoefs[row];

          int row_start=row*row_len;
          int row_end=row_start+row_len;

          for(LocalOrdinalType i=row_start; i<row_end; ++i) {
            sum += Acoefs[i]*xcoefs[Acols[i]];
          }

          ycoefs[row] = sum;
        }
      }
    };
#endif

  template<typename MatrixType, typename VectorType>
    void matvec(MatrixType& A, VectorType& x, VectorType& y,
        typename MatrixType::LocalOrdinalType *d_Arowoffsets,
        typename MatrixType::GlobalOrdinalType *d_Acols,
        typename MatrixType::ScalarType *d_Acoefs,
        typename MatrixType::ScalarType *d_xcoefs,
        typename MatrixType::ScalarType *d_ycoefs)
    {
      matvec_std<MatrixType,VectorType> mv;
      mv(A, x, y, d_Arowoffsets, d_Acols, d_Acoefs, d_xcoefs, d_ycoefs);
    }


  template<typename MatrixType, typename VectorType>
    struct matvec_overlap {
      void operator()(MatrixType& A,
          VectorType& x,
          VectorType& y,
          typename MatrixType::LocalOrdinalType *d_Arowoffsets,
          typename MatrixType::GlobalOrdinalType *d_Acols,
          typename MatrixType::ScalarType *d_Acoefs,
          typename MatrixType::ScalarType *d_xcoefs,
          typename MatrixType::ScalarType *d_ycoefs)

      {
#ifdef HAVE_MPI
        begin_exchange_externals(A, x);
#endif

        typedef typename MatrixType::ScalarType ScalarType;
        typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
        typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;


        int n = A.rows.size();
        const LocalOrdinalType* Arowoffsets = &A.row_offsets[0];
        const GlobalOrdinalType* Acols      = &A.packed_cols[0];
        const ScalarType* Acoefs            = &A.packed_coefs[0];
        const ScalarType* xcoefs = &x.coefs[0];
        ScalarType* ycoefs = &y.coefs[0];
        ScalarType beta = 0;

        for(int row=0; row<n; ++row) {
          ScalarType sum = beta*ycoefs[row];

          for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
            sum += Acoefs[i]*xcoefs[Acols[i]];
          }

          ycoefs[row] = sum;
        }

#ifdef HAVE_MPI
        finish_exchange_externals(A.neighbors.size());

        Arowoffsets = &A.row_offsets_external[0];
        beta = 1;

        for(int row=0; row<n; ++row) {
          ScalarType sum = beta*ycoefs[row];

          for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
            sum += Acoefs[i]*xcoefs[Acols[i]];
          }

          ycoefs[row] = sum;
        }
#endif
      }
    };

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 103/138: Vector.hpp
// RELATIVE PATH: src/Vector.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Vector_hpp_
#define _Vector_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <vector>

namespace miniFE {


template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal>
struct Vector {
  typedef Scalar ScalarType;
  typedef LocalOrdinal LocalOrdinalType;
  typedef GlobalOrdinal GlobalOrdinalType;

  Vector(GlobalOrdinal startIdx, LocalOrdinal local_sz)
   : startIndex(startIdx),
     local_size(local_sz),
     coefs(local_size)
  {
    #pragma omp parallel for
    for(MINIFE_LOCAL_ORDINAL i=0; i < local_size; ++i) {
	coefs[i] = 0;	 
    }
  }

  ~Vector()
  {
  }

  GlobalOrdinal startIndex;
  LocalOrdinal local_size;
  std::vector<Scalar> coefs;
};


}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 104/138: Vector_functions.hpp
// RELATIVE PATH: src/Vector_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Vector_functions_hpp_
#define _Vector_functions_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <vector>
#include <sstream>
#include <fstream>
#include <cuda.h>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef MINIFE_HAVE_TBB
#include <LockingVector.hpp>
#endif

#include <TypeTraits.hpp>
#include <Vector.hpp>

#define MINIFE_MIN(X, Y)  ((X) < (Y) ? (X) : (Y))

namespace miniFE {


  template<typename VectorType>
    void write_vector(const std::string& filename,
        const VectorType& vec)
    {
      int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
      MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
      MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

      std::ostringstream osstr;
      osstr << filename << "." << numprocs << "." << myproc;
      std::string full_name = osstr.str();
      std::ofstream ofs(full_name.c_str());

      typedef typename VectorType::ScalarType ScalarType;

      const std::vector<ScalarType>& coefs = vec.coefs;
      for(int p=0; p<numprocs; ++p) {
        if (p == myproc) {
          if (p == 0) {
            ofs << vec.local_size << std::endl;
          }

          typename VectorType::GlobalOrdinalType first = vec.startIndex;
          for(size_t i=0; i<vec.local_size; ++i) {
            ofs << first+i << " " << coefs[i] << std::endl;
          }
        }
#ifdef HAVE_MPI
        MPI_Barrier(MPI_COMM_WORLD);
#endif
      }
    }

  template<typename VectorType>
    void sum_into_vector(size_t num_indices,
        const typename VectorType::GlobalOrdinalType* indices,
        const typename VectorType::ScalarType* coefs,
        VectorType& vec)
    {
      typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
      typedef typename VectorType::ScalarType Scalar;

      GlobalOrdinal first = vec.startIndex;
      GlobalOrdinal last = first + vec.local_size - 1;

      std::vector<Scalar>& vec_coefs = vec.coefs;

      for(size_t i=0; i<num_indices; ++i) {
        if (indices[i] < first || indices[i] > last) continue;
        size_t idx = indices[i] - first;

#pragma omp atomic
        vec_coefs[idx] += coefs[i];
      }
    }

#ifdef MINIFE_HAVE_TBB
  template<typename VectorType>
    void sum_into_vector(size_t num_indices,
        const typename VectorType::GlobalOrdinalType* indices,
        const typename VectorType::ScalarType* coefs,
        LockingVector<VectorType>& vec)
    {
      vec.sum_in(num_indices, indices, coefs);
    }
#endif

  //------------------------------------------------------------
  //Compute the update of a vector with the sum of two scaled vectors where:
  //
  // w = alpha*x + beta*y
  //
  // x,y - input vectors
  //
  // alpha,beta - scalars applied to x and y respectively
  //
  // w - output vector
  //
  template <typename VectorType> 
    __global__  void waxby_kernel(
        const int n,
        const typename VectorType::ScalarType alpha, 
        const typename VectorType::ScalarType *xcoefs, 
        const typename VectorType::ScalarType beta,
        const typename VectorType::ScalarType *ycoefs, 
        typename VectorType::ScalarType *wcoefs) 
    {
      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) wcoefs[idx] = alpha * xcoefs[idx] + beta * ycoefs[idx];
    }

  template <typename VectorType> 
    __global__  void yaxby_kernel(
        const int n,
        const typename VectorType::ScalarType alpha, 
        const typename VectorType::ScalarType *xcoefs, 
        const typename VectorType::ScalarType beta,
        typename VectorType::ScalarType *ycoefs )
    {
      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) ycoefs[idx] = alpha * xcoefs[idx] + beta * ycoefs[idx];
    }

  template <typename VectorType> 
    __global__  void wxby_kernel(
        const int n,
        const typename VectorType::ScalarType *xcoefs, 
        const typename VectorType::ScalarType beta,
        const typename VectorType::ScalarType *ycoefs, 
        typename VectorType::ScalarType *wcoefs) 
    {
      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) wcoefs[idx] = xcoefs[idx] + beta * ycoefs[idx];
    }

  template <typename VectorType> 
    __global__  void yxby_kernel(
        const int n,
        const typename VectorType::ScalarType *xcoefs, 
        const typename VectorType::ScalarType beta,
        typename VectorType::ScalarType *ycoefs)
    {
      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) ycoefs[idx] = xcoefs[idx] + beta * ycoefs[idx];
    }

  template <typename VectorType> 
    __global__  void wx_kernel(
        const int n,
        const typename VectorType::ScalarType *xcoefs, 
        typename VectorType::ScalarType *wcoefs) 
    {

      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) wcoefs[idx] = xcoefs[idx];
    }

  template <typename VectorType> 
    __global__  void dyx_kernel(
        const int n,
        const typename VectorType::ScalarType *xcoefs, 
        typename VectorType::ScalarType *ycoefs) 
    {

      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) ycoefs[idx] += xcoefs[idx];
    }

  template <typename VectorType> 
    __global__  void wax_kernel(
        const int n,
        const typename VectorType::ScalarType alpha, 
        const typename VectorType::ScalarType *xcoefs, 
        typename VectorType::ScalarType *wcoefs) 
    {

      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) wcoefs[idx] = alpha * xcoefs[idx];
    }

  template <typename VectorType> 
    __global__  void dyax_kernel(
        const int n,
        const typename VectorType::ScalarType alpha, 
        const typename VectorType::ScalarType *xcoefs, 
        typename VectorType::ScalarType *ycoefs) 
    {

      int idx=blockIdx.x*blockDim.x+threadIdx.x;
      if (idx<n) ycoefs[idx] += alpha * xcoefs[idx];
    }
  //------------------------------------------------------------
  //Compute the update of a vector with the sum of two scaled vectors where:
  //
  // w = alpha*x + beta*y
  //
  // x,y - input vectors
  //
  // alpha,beta - scalars applied to x and y respectively
  //
  // w - output vector
  //
  template<typename VectorType>
    void
    waxpby(typename VectorType::ScalarType alpha, const VectorType& x,
        typename VectorType::ScalarType beta, const VectorType& y,
        VectorType& w,
        typename VectorType::ScalarType *d_xcoefs,
        typename VectorType::ScalarType *d_ycoefs,
        typename VectorType::ScalarType *d_wcoefs)
    {
#ifdef MINIFE_DEBUG
      std::cout << "Starting WAXPBY..." << std::endl;
#endif

#ifdef MINIFE_DEBUG
      if (y.local_size < x.local_size || w.local_size < x.local_size) {
        std::cerr << "miniFE::waxpby ERROR, y and w must be at least as long as x." << std::endl;
        return;
      }
#endif


      const int n = x.coefs.size();
      dim3 grids ((n+255)/256);
      dim3 threads (256);

      if(beta == 0.0) {
        if(alpha == 1.0) {
          wx_kernel<VectorType><<<grids, threads>>>(n, d_xcoefs, d_wcoefs);
        } else {
          wax_kernel<VectorType><<<grids, threads>>>(n, alpha, d_xcoefs, d_wcoefs);
        }
      } else {
        if(alpha == 1.0) {
          wxby_kernel<VectorType><<<grids, threads>>>(n, d_xcoefs, beta, d_ycoefs, d_wcoefs);
        } else {
          waxby_kernel<VectorType><<<grids, threads>>>(n, alpha, d_xcoefs, beta, d_ycoefs, d_wcoefs);
        }
      }

#ifdef MINIFE_DEBUG
      std::cout << "Finished WAXPBY." << std::endl;
#endif
    }

  template<typename VectorType>
    void
    daxpby(const MINIFE_SCALAR alpha, 
        const VectorType& x,
        const MINIFE_SCALAR beta, 
        VectorType& y,
        MINIFE_SCALAR *d_xcoefs,
        MINIFE_SCALAR *d_ycoefs)
    {

      const MINIFE_LOCAL_ORDINAL n = MINIFE_MIN(x.coefs.size(), y.coefs.size());

      dim3 grids ((n+255)/256);
      dim3 threads (256);

      if(alpha == 1.0 && beta == 1.0) {
        dyx_kernel<VectorType><<<grids, threads>>>(n, d_xcoefs, d_ycoefs);
      } else if (beta == 1.0) {
        dyax_kernel<VectorType><<<grids, threads>>>(n, alpha, d_xcoefs, d_ycoefs);
      } else if (alpha == 1.0) {
        yxby_kernel<VectorType><<<grids, threads>>>(n, d_xcoefs, beta, d_ycoefs);
      } else if (beta == 0.0) {
        wax_kernel<VectorType><<<grids, threads>>>(n, alpha, d_xcoefs, d_ycoefs);  // reuse the "wax" kernel
      } else {
        yaxby_kernel<VectorType><<<grids, threads>>>(n, alpha, d_xcoefs, beta, d_ycoefs);
      }

    }

  template<typename Scalar>
    __global__ void dot_kernel(const MINIFE_LOCAL_ORDINAL n, 
        const Scalar* x, 
        const Scalar* y, 
              Scalar* d) 
    {
      Scalar sum=0;
      for(int idx=blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=gridDim.x*blockDim.x) {
        sum+=x[idx]*y[idx];
      }

      //Do a shared memory reduction on the dot product
      __shared__ Scalar red[256];
      red[threadIdx.x]=sum;
#pragma unroll
      for (int n = 128; n > 0; n = n/2) {
        __syncthreads();
        if(threadIdx.x<n)  {sum+=red[threadIdx.x+n]; red[threadIdx.x]=sum;}
      }

      //save partial dot products
      if(threadIdx.x==0) d[blockIdx.x]=sum;
    }

  template<typename Scalar>
    __global__ void final_reduce(Scalar *d) {
      Scalar sum = d[threadIdx.x];
      __shared__ Scalar red[256];

      red[threadIdx.x]=sum;
#pragma unroll
      for (int n = 128; n > 0; n = n/2) {
        __syncthreads();
        if(threadIdx.x<n)  {sum+=red[threadIdx.x+n]; red[threadIdx.x]=sum;}
      }
      //save final dot product at the front
      if(threadIdx.x==0) d[0]=sum;
    }


  //-----------------------------------------------------------
  //Compute the dot product of two vectors where:
  //
  // x,y - input vectors
  //
  // result - return-value
  //
  template<typename Vector>
    typename TypeTraits<typename Vector::ScalarType>::magnitude_type
    dot(const Vector& x,
        const Vector& y,
        typename Vector::ScalarType *d_xcoefs,
        typename Vector::ScalarType *d_ycoefs)
    {
      const MINIFE_LOCAL_ORDINAL n = x.coefs.size();
      typedef typename Vector::ScalarType Scalar;
      Scalar result = 0;
      int BLOCK_SIZE = 256;
      int NUM_BLOCKS = std::min(1024,(n+BLOCK_SIZE-1)/BLOCK_SIZE);
      dim3 grids (NUM_BLOCKS);
      dim3 threads (BLOCK_SIZE);
      Scalar* d;
      cudaMalloc((void**)&d, sizeof(Scalar)*1024);
      cudaMemset(d, 0, sizeof(Scalar)*1024);
      dot_kernel<Scalar><<<grids, threads>>>(n, d_xcoefs, d_ycoefs, d);
      final_reduce<Scalar><<<1, 256>>>(d);
      cudaMemcpy(&result, d, sizeof(Scalar), cudaMemcpyDeviceToHost);
      cudaFree(d);

#ifdef HAVE_MPI
      typedef typename TypeTraits<typename Vector::ScalarType>::magnitude_type magnitude;
      magnitude local_dot = result, global_dot = 0;
      MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
      MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);
      return global_dot;
#else
      return result;
#endif
    }

  template<typename Vector>
    typename TypeTraits<typename Vector::ScalarType>::magnitude_type
    dot_r2(const Vector& x, const typename Vector::ScalarType *d_xcoefs)
    {
#ifdef HAVE_MPI
#ifdef MINIFE_DEBUG
      int myrank;
      MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
      std::cout << "[" << myrank << "] Starting dot..." << std::endl;
#endif
#endif

      const MINIFE_LOCAL_ORDINAL n = x.coefs.size();
      typedef typename Vector::ScalarType Scalar;
      Scalar result = 0;
      int BLOCK_SIZE = 256;
      int NUM_BLOCKS = std::min(1024,(n+BLOCK_SIZE-1)/BLOCK_SIZE);
      dim3 grids (NUM_BLOCKS);
      dim3 threads (BLOCK_SIZE);
      Scalar* d;
      cudaMalloc((void**)&d, sizeof(Scalar)*1024);
      cudaMemset(d, 0, sizeof(Scalar)*1024);
      dot_kernel<Scalar><<<grids, threads>>>(n, d_xcoefs, d_xcoefs, d);
      final_reduce<Scalar><<<1, 256>>>(d);
      cudaMemcpy(&result, d, sizeof(Scalar), cudaMemcpyDeviceToHost);
      cudaFree(d);

#ifdef HAVE_MPI
      typedef typename TypeTraits<typename Vector::ScalarType>::magnitude_type magnitude;
      magnitude local_dot = result, global_dot = 0;
      MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
      MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);

#ifdef MINIFE_DEBUG
      std::cout << "[" << myrank << "] Completed dot." << std::endl;
#endif

      return global_dot;
#else
#ifdef MINIFE_DEBUG
      std::cout << "[" << 0 << "] Completed dot." << std::endl;
#endif
      return result;
#endif
    }

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 105/138: YAML_Doc.cpp
// RELATIVE PATH: src/YAML_Doc.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <ctime>
#include <cstdlib>
#include <ctime>
#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#ifdef REDSTORM
#include <time.h>
#include <sys/stat.h>
#include <sys/types.h>
#endif
#include "YAML_Doc.hpp"
using namespace std;

//set the microapp_name and version which will become part of the YAML doc.
YAML_Doc::YAML_Doc(const std::string& miniApp_Name, const std::string& miniApp_Version, const std::string& destination_Directory, const std::string& destination_FileName){
  miniAppName = miniApp_Name;
  miniAppVersion = miniApp_Version;
  destinationDirectory = destination_Directory;
  destinationFileName = destination_FileName;
}

//inherits the destructor from YAML_Element
YAML_Doc::~YAML_Doc(void){
}

/*
* generates YAML from the elements of the document and saves it
* to a file
*/
string YAML_Doc::generateYAML(){
  string yaml;
  yaml =  yaml + "Mini-Application Name: " + miniAppName + "\n";
  yaml =  yaml + "Mini-Application Version: " + miniAppVersion + "\n";
  for(size_t i=0; i<children.size(); i++){
    yaml = yaml + children[i]->printYAML("");
  }
  
  time_t rawtime;
  tm * ptm;
  time ( &rawtime );
  ptm = localtime(&rawtime);
  char sdate[25];
  //use tm_mon+1 because tm_mon is 0 .. 11 instead of 1 .. 12
  sprintf (sdate,"%04d:%02d:%02d-%02d:%02d:%02d",ptm->tm_year + 1900, ptm->tm_mon+1,
    ptm->tm_mday, ptm->tm_hour, ptm->tm_min,ptm->tm_sec);

  string filename;
  if (destinationFileName=="") 
    filename = miniAppName + "-" + miniAppVersion + "_";
  else 
    filename = destinationFileName;
  filename = filename + string(sdate) + ".yaml";
  if (destinationDirectory!="" && destinationDirectory!=".") {
    string mkdir_cmd = "mkdir " + destinationDirectory;
#ifdef REDSTORM
    mkdir(destinationDirectory.c_str(),0755);
#else
    system(mkdir_cmd.c_str());
#endif
    filename = destinationDirectory + "/" + destinationFileName;
  }
  else 
    filename = "./" + filename;

  ofstream myfile;
  myfile.open(filename.c_str());
  myfile << yaml;
  myfile.close();
  return yaml;
}





////////////////////////////////////////////////////////////////////////////////
// FILE 106/138: YAML_Doc.hpp
// RELATIVE PATH: src/YAML_Doc.hpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef YAML_DOC_H
#define YAML_DOC_H
#include <string>
#include <vector>
#include "YAML_Element.hpp"

//! The Mantevo YAML_Doc class for the uniform collecting and reporting of performance data for mini-applications

/*!

The YAML_Doc class works in conjuction with the YAML_Element class to facilitate easy collecting and reporting of YAML-formatted
data that can be then registered with the Mantevo results collection website.

\code

//EXAMPLE CODE FOR GENERATING YAML

  YAML_Doc doc("hpccg","1.0");
  doc.add("final_residual",1.4523e-13);
  doc.add("time","4.893"); 
 
//note: the following line will remove the data (4.890) associated with "time"
  doc.get("time")->add("total",4.243);

//note:  the following line will likewise remove the data (1.243) associated with "time"
  doc.get("time")->get("total")->add("time",2.457);
  doc.get("time")->get("total")->add("flops",4.88e5);
  doc.get("time")->add("ddot",1.243);
  doc.get("time")->add("sparsemv","");
  doc.get("time")->get("sparsemv")->add("time",0.3445);
  doc.get("time")->get("sparsemv")->add("overhead","");
  doc.get("time")->get("sparsemv")->get("overhead")->add("time",0.0123);
  doc.get("time")->get("sparsemv")->get("overhead")->add("percentage",0.034);
  cout << doc.generateYAML() << endl; 
  return 0;

\endcode

Below is the output generated by the above code:

\verbatim

final_residual: 1.4523e-13
time: 
  total:
    time: 2.457
    flops: 4.88e5
  ddot: 1.243
  sparsemv:
    time: 0.3445
    overhead:
      time: 0.0123
      percentage: 0.034

\endverbatim

\note {No value is allowed to be attached to a key that has children.  If children are added to a key, the value is simply set to "".}

*/
class YAML_Doc: public YAML_Element {
  public:
  //! Constructor: accepts mini-application name and version as strings, optionally accepts directory and file name for printing results.
  /*!
    The sole constructor for this class accepts and name and version number for the mini-application as well as optional directory 
    and file name information for results that are generated by the generateYAML() method.
    \param miniApp_Name (in) string containing name of the mini-application
    \param miniApp_Version (in) string containing the version of the mini-application
    \param destination_Directory (in, optional) path of diretory where results file will be stored, relative to current working directory. 
           If this value is not supplied, the results file will be stored in the current working directory.  If the directory does not exist
	   it will be created.
    \param destination_FileName (in, optional) root name of the results file.  A suffix of ".yaml" will be automatically appended.  If no
           file name is specified the filename will be constructed by concatenating the miniAppName + miniAppVersion + ".yaml" strings.
  */
  YAML_Doc(const std::string& miniApp_Name, const std::string& miniApp_Version, const std::string& destination_Directory = "", const std::string& destination_FileName = "");
  //! Destructor
  ~YAML_Doc();
  //! Generate YAML results to standard out and to a file using specified directory and filename, using current directory and miniAppName + miniAppVersion + ".yaml" by default
  std::string generateYAML();

protected:
  std::string miniAppName;
  std::string miniAppVersion;
  std::string destinationDirectory;
  std::string destinationFileName;
};
#endif /* YAML_DOC_H */




////////////////////////////////////////////////////////////////////////////////
// FILE 107/138: YAML_Element.cpp
// RELATIVE PATH: src/YAML_Element.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <vector>
#include <iostream>
#include <fstream>
#include <sstream>
#include "YAML_Element.hpp"
using namespace std;
YAML_Element::YAML_Element(const std::string& key_arg, const std::string& value_arg){
  key = key_arg;
  value = value_arg;
}

YAML_Element::~YAML_Element(){
  for (size_t i=0; i<children.size(); i++) {
    delete children[i];
  }
  children.clear();
}

/*
* Add an element to the vector
* QUESTION: if an element is not added because the key already exists,
* will this lead to memory leakage?
*/
YAML_Element* YAML_Element::add(const std::string& key_arg, double value_arg) {
  this->value = "";
  string converted_value = convert_double_to_string(value_arg);
  YAML_Element* element = new YAML_Element(key_arg,converted_value);
  children.push_back(element);
  return element;
}

YAML_Element* YAML_Element::add(const std::string& key_arg, int value_arg) {
  this->value = "";
  string converted_value = convert_int_to_string(value_arg);
  YAML_Element* element = new YAML_Element(key_arg,converted_value);
  children.push_back(element);
  return element;
}

#ifndef MINIFE_NO_LONG_LONG

YAML_Element* YAML_Element::add(const std::string& key_arg, long long value_arg) {
  this->value = "";
  string converted_value = convert_long_long_to_string(value_arg);
  YAML_Element* element = new YAML_Element(key_arg,converted_value);
  children.push_back(element);
  return element;
}

#endif

YAML_Element* YAML_Element::add(const std::string& key_arg, size_t value_arg) {
  this->value = "";
  string converted_value = convert_size_t_to_string(value_arg);
  YAML_Element* element = new YAML_Element(key_arg,converted_value);
  children.push_back(element);
  return element;
}

YAML_Element* YAML_Element::add(const std::string& key_arg, const std::string& value_arg) {
  this->value = "";
  YAML_Element* element = new YAML_Element(key_arg, value_arg);
  children.push_back(element);
  return element;
}

/*
* returns pointer to the YAML_Element for the given key.
* I, cam, believe an exception should be thrown if there is no
* element in the vector for the specified key
*/
YAML_Element* YAML_Element::get(const std::string& key_arg) {
  for (size_t i=0; i<children.size(); i++) {
    if(children[i]->getKey() == key_arg){
      return children[i];
    }
  }
  return 0;
}

/*
* prints a line of a YAML document.  Correct YAML depends on
* correct spacing; the parameter space should be the proper
* amount of space for the parent element
*/
string YAML_Element::printYAML(std::string space){
  string yaml_line = space + key + ": " + value + "\n";
  for(int i=0; i<2; i++) space = space + " ";
  for(size_t i=0; i<children.size(); i++){
    yaml_line = yaml_line + children[i]->printYAML(space);
  }
  return yaml_line;
}

string YAML_Element::convert_double_to_string(double value_arg){
  stringstream strm;
  strm << value_arg;
  return strm.str();
}
string YAML_Element::convert_int_to_string(int value_arg){
  stringstream strm;
  strm << value_arg;
  return strm.str();
}

#ifndef MINIFE_NO_LONG_LONG

string YAML_Element::convert_long_long_to_string(long long value_arg){
  stringstream strm;
  strm << value_arg;
  return strm.str();
}

#endif

string YAML_Element::convert_size_t_to_string(size_t value_arg){
  stringstream strm;
  strm << value_arg;
  return strm.str();
}



////////////////////////////////////////////////////////////////////////////////
// FILE 108/138: YAML_Element.hpp
// RELATIVE PATH: src/YAML_Element.hpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef YAML_ELEMENT_H
#define YAML_ELEMENT_H
#include <string>
#include <vector>
//! The Mantevo YAML_Element class for registering key-value pairs of performance data

/*!
  Mantevo mini-applications generate a collection of performance data for each run of the executable.  YAML_Element, and
  the related YAML_Doc class, provide a uniform facility for gathering and reporting this data using the YAML text format.
*/
class YAML_Element {
  public:

  //! Default constructor.
  YAML_Element (){key="";value="";}
  //! Construct with known key-value pair
  YAML_Element (const std::string& key_arg, const std::string& value_arg);
  //! Destructor
  ~YAML_Element ();
  //! Key accessor method
  std::string getKey(){return key;}
  //! Add a child element to an element list associated with this element, value of type double
  YAML_Element* add(const std::string& key_arg, double value_arg);
  //! Add a child element to an element list associated with this element, value of type int
  YAML_Element* add(const std::string& key_arg, int value_arg);
#ifndef MINIFE_NO_LONG_LONG
  //! Add a child element to an element list associated with this element, value of type long long
  YAML_Element* add(const std::string& key_arg, long long value_arg);
#endif
  //! Add a child element to an element list associated with this element, value of type size_t
  YAML_Element* add(const std::string& key_arg, size_t value_arg);
  //! Add a child element to an element list associated with this element, value of type string
  YAML_Element* add(const std::string& key_arg, const std::string& value_arg);
  //! get the element in the list with the given key
  YAML_Element* get(const std::string& key_arg);
  std::string printYAML(std::string space);
  
protected:
  std::string key;
  std::string value;
  std::vector<YAML_Element*> children;

private:
  std::string convert_double_to_string(double value_arg);
  std::string convert_int_to_string(int value_arg);
#ifndef MINIFE_NO_LONG_LONG
  std::string convert_long_long_to_string(long long value_arg);
#endif
  std::string convert_size_t_to_string(size_t value_arg);
};
#endif /* YAML_ELEMENT_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 109/138: assemble_FE_data.hpp
// RELATIVE PATH: src/assemble_FE_data.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _assemble_FE_data_hpp_
#define _assemble_FE_data_hpp_

//@HEADER
// ************************************************************************
// 
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <box_utils.hpp>
#include <simple_mesh_description.hpp>

#include <perform_element_loop.hpp>

namespace miniFE {

template<typename MatrixType,
         typename VectorType>
void
assemble_FE_data(const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh,
                 MatrixType& A,
                 VectorType& b,
                 Parameters& params)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  Box local_elem_box;
  copy_box(mesh.local_box, local_elem_box);

  if (get_num_ids<GlobalOrdinal>(local_elem_box) < 1) {
    return;
  }

  //
  //We want the element-loop to loop over our (processor-local) domain plus a
  //ghost layer, so we can assemble the complete linear-system without doing
  //any communication.
  //
  int ghost = 1;
  if (local_elem_box[0][0] > 0) local_elem_box[0][0] -= ghost;
  if (local_elem_box[1][0] > 0) local_elem_box[1][0] -= ghost;
  if (local_elem_box[2][0] > 0) local_elem_box[2][0] -= ghost;
  if (local_elem_box[0][1] < global_elems_x) local_elem_box[0][1] += ghost;
  if (local_elem_box[1][1] < global_elems_y) local_elem_box[1][1] += ghost;
  if (local_elem_box[2][1] < global_elems_z) local_elem_box[2][1] += ghost;

  perform_element_loop(mesh, local_elem_box, A, b, params);
}
                      
}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 110/138: cg_solve.hpp
// RELATIVE PATH: src/cg_solve.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _cg_solve_hpp_
#define _cg_solve_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia  Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cmath>
#include <limits>

#include <Vector_functions.hpp>
#include <mytimer.hpp>

#include <outstream.hpp>


namespace miniFE {

  template<typename Scalar>
    void print_vec(const std::vector<Scalar>& vec, const std::string& name)
    {
      for(size_t i=0; i<vec.size(); ++i) {
        std::cout << name << "["<<i<<"]: " << vec[i] << std::endl;
      }
    }

  template<typename VectorType>
    bool breakdown(typename VectorType::ScalarType inner,
        const VectorType& v,
        const VectorType& w,
        typename VectorType::ScalarType *d_v,
        typename VectorType::ScalarType *d_w)
    {
      typedef typename VectorType::ScalarType Scalar;
      typedef typename TypeTraits<Scalar>::magnitude_type magnitude;

      //This is code that was copied from Aztec, and originally written
      //by my hero, Ray Tuminaro.
      //
      //Assuming that inner = <v,w> (inner product of v and w),
      //v and w are considered orthogonal if
      //  |inner| < 100 * ||v||_2 * ||w||_2 * epsilon

      magnitude vnorm = std::sqrt(dot(v,v, d_v, d_v));
      magnitude wnorm = std::sqrt(dot(w,w, d_w, d_w));
      return std::abs(inner) <= 100*vnorm*wnorm*std::numeric_limits<magnitude>::epsilon();
    }

  template<typename OperatorType,
    typename VectorType,
    typename Matvec>
      void cg_solve(OperatorType& A,
          const VectorType& b,
          VectorType& x,
          Matvec matvec,
          typename OperatorType::LocalOrdinalType max_iter,
          typename TypeTraits<typename OperatorType::ScalarType>::magnitude_type& tolerance,
          typename OperatorType::LocalOrdinalType& num_iters,
          typename TypeTraits<typename OperatorType::ScalarType>::magnitude_type& normr,
          timer_type* my_cg_times)
      {
        typedef typename OperatorType::ScalarType ScalarType;
        typedef typename OperatorType::GlobalOrdinalType GlobalOrdinalType;
        typedef typename OperatorType::LocalOrdinalType LocalOrdinalType;
        typedef typename TypeTraits<ScalarType>::magnitude_type magnitude_type;

        timer_type t0 = 0, tWAXPY = 0, tDOT = 0, tMATVEC = 0, tMATVECDOT = 0;
        timer_type total_time = mytimer();

        int myproc = 0;
#ifdef HAVE_MPI
        MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

        if (!A.has_local_indices) {
          std::cerr << "miniFE::cg_solve ERROR, A.has_local_indices is false, needs to be true. This probably means "
            << "miniFE::make_local_matrix(A) was not called prior to calling miniFE::cg_solve."
            << std::endl;
          return;
        }

        size_t nrows = A.rows.size();
        LocalOrdinalType ncols = A.num_cols;

        VectorType r(b.startIndex, nrows);
        VectorType p(0, ncols);
        VectorType Ap(b.startIndex, nrows);

        normr = 0;
        magnitude_type rtrans = 0;
        magnitude_type oldrtrans = 0;

        LocalOrdinalType print_freq = max_iter/10;
        if (print_freq>50) print_freq = 50;
        if (print_freq<1)  print_freq = 1;

        ScalarType one = 1.0;
        ScalarType zero = 0.0;

        MINIFE_SCALAR* MINIFE_RESTRICT r_ptr = &r.coefs[0];
        MINIFE_SCALAR* MINIFE_RESTRICT p_ptr = &p.coefs[0];
        MINIFE_SCALAR* MINIFE_RESTRICT Ap_ptr = &Ap.coefs[0];
        MINIFE_SCALAR* MINIFE_RESTRICT x_ptr = &x.coefs[0];
        const MINIFE_SCALAR* MINIFE_RESTRICT b_ptr = &b.coefs[0];

        const MINIFE_LOCAL_ORDINAL* MINIFE_RESTRICT const Arowoffsets = &A.row_offsets[0];
        const MINIFE_GLOBAL_ORDINAL* MINIFE_RESTRICT const Acols  = &A.packed_cols[0];
        const MINIFE_SCALAR* MINIFE_RESTRICT const Acoefs             = &A.packed_coefs[0];

        MINIFE_SCALAR *d_r;
        MINIFE_SCALAR *d_p;
        MINIFE_SCALAR *d_Ap;
        MINIFE_SCALAR *d_x;
        MINIFE_SCALAR *d_b;
        MINIFE_SCALAR *d_Acoefs;
        LocalOrdinalType *d_Arowoffsets;
        GlobalOrdinalType *d_Acols;

        cudaMalloc((void**)&d_r, sizeof(MINIFE_SCALAR) * r.coefs.size());
        cudaMalloc((void**)&d_p, sizeof(MINIFE_SCALAR) * p.coefs.size());
        cudaMalloc((void**)&d_Ap, sizeof(MINIFE_SCALAR) * Ap.coefs.size());
        cudaMalloc((void**)&d_x, sizeof(MINIFE_SCALAR) * x.coefs.size());
        cudaMalloc((void**)&d_b, sizeof(MINIFE_SCALAR) * b.coefs.size());
        cudaMalloc((void**)&d_Arowoffsets, sizeof(LocalOrdinalType) * A.row_offsets.size());
        cudaMalloc((void**)&d_Acols, sizeof(GlobalOrdinalType) * A.packed_cols.size());
        cudaMalloc((void**)&d_Acoefs, sizeof(MINIFE_SCALAR) * A.packed_coefs.size());
        cudaMemcpy(d_r, r_ptr, sizeof(MINIFE_SCALAR) * r.coefs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p, p_ptr, sizeof(MINIFE_SCALAR) * p.coefs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Ap, Ap_ptr, sizeof(MINIFE_SCALAR) * Ap.coefs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_x, x_ptr, sizeof(MINIFE_SCALAR) * x.coefs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_b, b_ptr, sizeof(MINIFE_SCALAR) * b.coefs.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Arowoffsets, Arowoffsets, sizeof(LocalOrdinalType) * A.row_offsets.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Acols, Acols, sizeof(GlobalOrdinalType) * A.packed_cols.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_Acoefs, Acoefs, sizeof(MINIFE_SCALAR) * A.packed_coefs.size(), cudaMemcpyHostToDevice);

        TICK(); waxpby(one, x, zero, x, p, d_x, d_x, d_p); TOCK(tWAXPY);

#ifdef MINIFE_DEBUG
        print_vec(p.coefs, "p");
#endif

        TICK();
        matvec(A, p, Ap, d_Arowoffsets, d_Acols, d_Acoefs, d_p, d_Ap);
        TOCK(tMATVEC);

        TICK(); 
        waxpby(one, b, -one, Ap, r, d_b, d_Ap, d_r); 
        TOCK(tWAXPY);

        TICK(); rtrans = dot_r2(r, d_r); TOCK(tDOT);

#ifdef MINIFE_DEBUG
        std::cout << "rtrans="<<rtrans<<std::endl;
#endif

        normr = std::sqrt(rtrans);

        if (myproc == 0) {
          std::cout << "Initial Residual = "<< normr << std::endl;
        }

        magnitude_type brkdown_tol = std::numeric_limits<magnitude_type>::epsilon();

#ifdef MINIFE_DEBUG
        std::ostream& os = outstream();
        os << "brkdown_tol = " << brkdown_tol << std::endl;

        std::cout << "Starting CG Solve Phase..." << std::endl;
#endif

        for(LocalOrdinalType k=1; k <= max_iter && normr > tolerance; ++k) {
          if (k == 1) {
            TICK(); 
            waxpby(one, r, zero, r, p, d_r, d_r, d_p); 
            TOCK(tWAXPY);
          }
          else {
            oldrtrans = rtrans;
            TICK(); rtrans = dot_r2(r, d_r); TOCK(tDOT);
            magnitude_type beta = rtrans/oldrtrans;
            TICK(); 
            daxpby(one, r, beta, p, d_r, d_p); 
            TOCK(tWAXPY);
          }

          normr = sqrt(rtrans);

          if (myproc == 0 && (k%print_freq==0 || k==max_iter)) {
            std::cout << "Iteration = "<<k<<"   Residual = "<<normr<<std::endl;
          }

          magnitude_type alpha = 0;
          magnitude_type p_ap_dot = 0;

          TICK(); 
          matvec(A, p, Ap, d_Arowoffsets, d_Acols, d_Acoefs, d_p, d_Ap);
          TOCK(tMATVEC);

          TICK(); p_ap_dot = dot(Ap, p, d_Ap, d_p); TOCK(tDOT);

#ifdef MINIFE_DEBUG
          os << "iter " << k << ", p_ap_dot = " << p_ap_dot;
          os.flush();
#endif
          if (p_ap_dot < brkdown_tol) {
            if (p_ap_dot < 0 || breakdown(p_ap_dot, Ap, p, d_Ap, d_p)) {
              std::cerr << "miniFE::cg_solve ERROR, numerical breakdown!"<<std::endl;
#ifdef MINIFE_DEBUG
              os << "ERROR, numerical breakdown!"<<std::endl;
#endif
              //update the timers before jumping out.
              my_cg_times[WAXPY] = tWAXPY;
              my_cg_times[DOT] = tDOT;
              my_cg_times[MATVEC] = tMATVEC;
              my_cg_times[TOTAL] = mytimer() - total_time;
              return;
            }
            else brkdown_tol = 0.1 * p_ap_dot;
          }
          alpha = rtrans/p_ap_dot;
#ifdef MINIFE_DEBUG
          os << ", rtrans = " << rtrans << ", alpha = " << alpha << std::endl;
#endif

          TICK(); 
          daxpby(alpha, p, one, x, d_p, d_x);
          daxpby(-alpha, Ap, one, r, d_Ap, d_r);
          TOCK(tWAXPY);

          num_iters = k;
        }

        cudaMemcpy(x_ptr, d_x, sizeof(MINIFE_SCALAR) * x.coefs.size(), cudaMemcpyDeviceToHost);

        my_cg_times[WAXPY] = tWAXPY;
        my_cg_times[DOT] = tDOT;
        my_cg_times[MATVEC] = tMATVEC;
        my_cg_times[MATVECDOT] = tMATVECDOT;
        my_cg_times[TOTAL] = mytimer() - total_time;

        cudaFree(d_r);
        cudaFree(d_p);
        cudaFree(d_Ap);
        cudaFree(d_x);
        cudaFree(d_b);
        cudaFree(d_Arowoffsets);
        cudaFree(d_Acols);
        cudaFree(d_Acoefs);
      }

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 111/138: driver.hpp
// RELATIVE PATH: src/driver.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _driver_hpp_
#define _driver_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia	Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <iomanip>

#include <box_utils.hpp>
#include <Vector.hpp>

#ifdef MINIFE_CSR_MATRIX
#include <CSRMatrix.hpp>
#elif defined(MINIFE_ELL_MATRIX)
#include <ELLMatrix.hpp>
#else
#include <CSRMatrix.hpp>
#endif

#include <simple_mesh_description.hpp>

#include <SparseMatrix_functions.hpp>

#include <generate_matrix_structure.hpp>
#include <assemble_FE_data.hpp>

#include <verify_solution.hpp>

#include <compute_matrix_stats.hpp>
#include <make_local_matrix.hpp>
#include <imbalance.hpp>
#include <cg_solve.hpp>
#if MINIFE_KERNELS != 0
#include <time_kernels.hpp>
#endif
#include <outstream.hpp>
#include <utils.hpp>
#include <mytimer.hpp>
#include <YAML_Doc.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#define RUN_TIMED_FUNCTION(msg, fn, time_inc, time_total) \
{                                   \
  if (myproc==0) {                  \
    std::cout.width(30);            \
    std::cout << msg;               \
    std::cout.flush();              \
  }                                 \
  timer_type rtf_t0 = mytimer();    \
  fn;                               \
  time_inc = mytimer() - rtf_t0;    \
  time_total += time_inc;           \
  if (myproc==0) {                  \
    std::cout << time_inc << "s, total time: " << time_total << std::endl; \
  }                                 \
}

//This program assembles finite-element matrices into a global matrix and
//vector, then solves the linear-system using Conjugate Gradients.
//Each finite-element is a hexahedron with 8 vertex-nodes.
//
//Notes:
//- In finite-element terms, the box dimensions are in elements, not nodes.
//  In other words, a 2x2x2 box describes 8 elements, each of which has 8 nodes,
//  so it is a 3x3x3 node domain (27 nodes).
//  The assembled linear system will have 1 equation for each finite element node.
//
//- The coordinate origin is at the corner of the global box where x=0,
//  y=0, z=0, and the box extends along the positive x-axis, positive y-axis,
//  and the positive z-axis.
//
//- Some aspects of matrix-structure generation and finite-element assembly
//  are convenient to do using global node identifiers.
//  A global identifier for each node is obtained from coordinates plus
//  global box dimensions. See the function 'get_id' in box_utils.hpp.
//
//- Each node corresponds to a row in the matrix. The RCB partitioning method
//  we use to split the global box among processors results in some
//  processors owning non-contiguous blocks of global node identifiers.
//  Since it is convenient for matrices and vectors to store contiguously-
//  numbered blocks of rows, we map global node identifiers to a separate
//  space of row numbers such that each processor's nodes correspond to a
//  contiguous block of row numbers.
//

namespace miniFE {

template<typename Scalar,
         typename LocalOrdinal,
         typename GlobalOrdinal>
int
driver(const Box& global_box, Box& my_box,
       Parameters& params, YAML_Doc& ydoc)
{
  int global_nx = global_box[0][1];
  int global_ny = global_box[1][1];
  int global_nz = global_box[2][1];

  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (params.load_imbalance > 0) {
    add_imbalance<GlobalOrdinal>(global_box, my_box, params.load_imbalance, ydoc);
  }

  float largest_imbalance = 0, std_dev = 0;
  compute_imbalance<GlobalOrdinal>(global_box, my_box, largest_imbalance,
                                   std_dev, ydoc, true);


  //Create a representation of the mesh:
  //Note that 'simple_mesh_description' is a virtual or conceptual
  //mesh that doesn't actually store mesh data.

  if (myproc==0) {
    std::cout.width(30);
    std::cout << "creating/filling mesh...";
    std::cout.flush();
  }

  timer_type t_start = mytimer();
  timer_type t0 = mytimer();

  simple_mesh_description<GlobalOrdinal> mesh(global_box, my_box);

  timer_type mesh_fill = mytimer() - t0;
  timer_type t_total = mytimer() - t_start;

  if (myproc==0) {
    std::cout << mesh_fill << "s, total time: " << t_total << std::endl;
  }

  //next we will generate the matrix structure.

  //Declare matrix object:

#if defined(MINIFE_ELL_MATRIX)
  typedef ELLMatrix<Scalar,LocalOrdinal,GlobalOrdinal> MatrixType;
#else
  typedef CSRMatrix<Scalar,LocalOrdinal,GlobalOrdinal> MatrixType;
#endif

  MatrixType A;

  timer_type gen_structure;
  RUN_TIMED_FUNCTION("generating matrix structure...",
                     generate_matrix_structure(mesh, A),
                     gen_structure, t_total);

  GlobalOrdinal local_nrows = A.rows.size();
  GlobalOrdinal my_first_row = local_nrows > 0 ? A.rows[0] : -1;

  Vector<Scalar,LocalOrdinal,GlobalOrdinal> b(my_first_row, local_nrows);
  Vector<Scalar,LocalOrdinal,GlobalOrdinal> x(my_first_row, local_nrows);

  //Assemble finite-element sub-matrices and sub-vectors into the global
  //linear system:

  timer_type fe_assembly;
  RUN_TIMED_FUNCTION("assembling FE data...",
                     assemble_FE_data(mesh, A, b, params),
                     fe_assembly, t_total);

  if (myproc == 0) {
    ydoc.add("Matrix structure generation","");
    ydoc.get("Matrix structure generation")->add("Mat-struc-gen Time",gen_structure);
    ydoc.add("FE assembly","");
    ydoc.get("FE assembly")->add("FE assembly Time",fe_assembly);
  }

#ifdef MINIFE_DEBUG
  write_matrix("A_prebc.mtx", A);
  write_vector("b_prebc.vec", b);
#endif

  //Now apply dirichlet boundary-conditions
  //(Apply the 0-valued surfaces first, then the 1-valued surface last.)

  timer_type dirbc_time;
  RUN_TIMED_FUNCTION("imposing Dirichlet BC...",
            impose_dirichlet(0.0, A, b, global_nx+1, global_ny+1, global_nz+1, mesh.bc_rows_0), dirbc_time, t_total);
  RUN_TIMED_FUNCTION("imposing Dirichlet BC...",
            impose_dirichlet(1.0, A, b, global_nx+1, global_ny+1, global_nz+1, mesh.bc_rows_1), dirbc_time, t_total);

#ifdef MINIFE_DEBUG
  write_matrix("A.mtx", A);
  write_vector("b.vec", b);
#endif

  //Transform global indices to local, set up communication information:

  timer_type make_local_time;
  RUN_TIMED_FUNCTION("making matrix indices local...",
                     make_local_matrix(A),
                     make_local_time, t_total);

#ifdef MINIFE_DEBUG
  write_matrix("A_local.mtx", A);
  write_vector("b_local.vec", b);
#endif

  size_t global_nnz = compute_matrix_stats(A, myproc, numprocs, ydoc);

  //Prepare to perform conjugate gradient solve:

  LocalOrdinal max_iters = 200;
  LocalOrdinal num_iters = 0;
  typedef typename TypeTraits<Scalar>::magnitude_type magnitude;
  magnitude rnorm = 0;
  magnitude tol = std::numeric_limits<magnitude>::epsilon();

  timer_type cg_times[NUM_TIMERS];

  typedef Vector<Scalar,LocalOrdinal,GlobalOrdinal> VectorType;

  t_total = mytimer() - t_start;

  bool matvec_with_comm_overlap = params.mv_overlap_comm_comp==1;

  int verify_result = 0;

#if MINIFE_KERNELS != 0
  if (myproc==0) {
    std::cout.width(30);
    std::cout << "Starting kernel timing loops ..." << std::endl;
  }

  max_iters = 500;
  x.coefs[0] = 0.9;
  if (matvec_with_comm_overlap) {
    time_kernels(A, b, x, matvec_overlap<MatrixType,VectorType>(), max_iters, rnorm, cg_times);
  }
  else {
    time_kernels(A, b, x, matvec_std<MatrixType,VectorType>(), max_iters, rnorm, cg_times);
  }
  num_iters = max_iters;
  std::string title("Kernel timings");
#else
  if (myproc==0) {
    std::cout << "Starting CG solver ... " << std::endl;
  }

  if (matvec_with_comm_overlap) {
#ifdef MINIFE_CSR_MATRIX
    rearrange_matrix_local_external(A);
    cg_solve(A, b, x, matvec_overlap<MatrixType,VectorType>(), max_iters, tol,
           num_iters, rnorm, cg_times);
#else
    std::cout << "ERROR, matvec with overlapping comm/comp only works with CSR matrix."<<std::endl;
#endif
  }
  else {
    cg_solve(A, b, x, matvec_std<MatrixType,VectorType>(), max_iters, tol,
           num_iters, rnorm, cg_times);
    if (myproc == 0) {
      std::cout << "Final Resid Norm: " << rnorm << std::endl;
    }

    //if (params.verify_solution > 0) {
      double tolerance = 0.06;
      bool verify_whole_domain = false;
  #ifdef MINIFE_DEBUG
      verify_whole_domain = true;
  #endif
      if (myproc == 0) {
        if (verify_whole_domain) std::cout << "verifying solution..." << std::endl;
        else std::cout << "verifying solution at ~ (0.5, 0.5, 0.5) ..." << std::endl;
      }
      verify_result = verify_solution(mesh, x, tolerance, verify_whole_domain);
    //}
  }

#ifdef MINIFE_DEBUG
  write_vector("x.vec", x);
#endif
  std::string title("CG solve");
#endif

  if (myproc == 0) {
    ydoc.get("Global Run Parameters")->add("ScalarType",TypeTraits<Scalar>::name());
    ydoc.get("Global Run Parameters")->add("GlobalOrdinalType",TypeTraits<GlobalOrdinal>::name());
    ydoc.get("Global Run Parameters")->add("LocalOrdinalType",TypeTraits<LocalOrdinal>::name());
    ydoc.add(title,"");
    ydoc.get(title)->add("Iterations",num_iters);
    ydoc.get(title)->add("Final Resid Norm",rnorm);

    GlobalOrdinal global_nrows = global_nx;
    global_nrows *= global_ny*global_nz;

    //flops-per-mv, flops-per-dot, flops-per-waxpy:
    double mv_flops = global_nnz*2.0;
    double dot_flops = global_nrows*2.0;
    double waxpy_flops = global_nrows*3.0;

#if MINIFE_KERNELS == 0
//if MINIFE_KERNELS == 0 then we did a CG solve, and in that case
//there were num_iters+1 matvecs, num_iters*2 dots, and num_iters*3+2 waxpys.
    mv_flops *= (num_iters+1);
    dot_flops *= (2*num_iters);
    waxpy_flops *= (3*num_iters+2);
#else
//if MINIFE_KERNELS then we did one of each operation per iteration.
    mv_flops *= num_iters;
    dot_flops *= num_iters;
    waxpy_flops *= num_iters;
#endif

    double total_flops = mv_flops + dot_flops + waxpy_flops;

    double mv_mflops = -1;
    if (cg_times[MATVEC] > 1.e-4)
      mv_mflops = 1.e-6 * (mv_flops/cg_times[MATVEC]);

    double dot_mflops = -1;
    if (cg_times[DOT] > 1.e-4)
      dot_mflops = 1.e-6 * (dot_flops/cg_times[DOT]);

    double waxpy_mflops = -1;
    if (cg_times[WAXPY] > 1.e-4)
      waxpy_mflops = 1.e-6 *  (waxpy_flops/cg_times[WAXPY]);

    double total_mflops = -1;
    if (cg_times[TOTAL] > 1.e-4)
      total_mflops = 1.e-6 * (total_flops/cg_times[TOTAL]);

    ydoc.get(title)->add("WAXPY Time",cg_times[WAXPY]);
    ydoc.get(title)->add("WAXPY Flops",waxpy_flops);
    if (waxpy_mflops >= 0)
      ydoc.get(title)->add("WAXPY Mflops",waxpy_mflops);
    else
      ydoc.get(title)->add("WAXPY Mflops","inf");

    ydoc.get(title)->add("DOT Time",cg_times[DOT]);
    ydoc.get(title)->add("DOT Flops",dot_flops);
    if (dot_mflops >= 0)
      ydoc.get(title)->add("DOT Mflops",dot_mflops);
    else
      ydoc.get(title)->add("DOT Mflops","inf");

    ydoc.get(title)->add("MATVEC Time",cg_times[MATVEC]);
    ydoc.get(title)->add("MATVEC Flops",mv_flops);
    if (mv_mflops >= 0)
      ydoc.get(title)->add("MATVEC Mflops",mv_mflops);
    else
      ydoc.get(title)->add("MATVEC Mflops","inf");

#ifdef MINIFE_FUSED
    ydoc.get(title)->add("MATVECDOT Time",cg_times[MATVECDOT]);
    ydoc.get(title)->add("MATVECDOT Flops",mv_flops);
    if (mv_mflops >= 0)
      ydoc.get(title)->add("MATVECDOT Mflops",mv_mflops);
    else
      ydoc.get(title)->add("MATVECDOT Mflops","inf");
#endif

#if MINIFE_KERNELS == 0
    ydoc.get(title)->add("Total","");
    ydoc.get(title)->get("Total")->add("Total CG Time",cg_times[TOTAL]);
    ydoc.get(title)->get("Total")->add("Total CG Flops",total_flops);
    if (total_mflops >= 0)
      ydoc.get(title)->get("Total")->add("Total CG Mflops",total_mflops);
    else
      ydoc.get(title)->get("Total")->add("Total CG Mflops","inf");
    ydoc.get(title)->add("Time per iteration",cg_times[TOTAL]/num_iters);
#endif
  }

  return verify_result;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 112/138: exchange_externals.hpp
// RELATIVE PATH: src/exchange_externals.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _exchange_externals_hpp_
#define _exchange_externals_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstdlib>
#include <iostream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <outstream.hpp>

#include <TypeTraits.hpp>

namespace miniFE {

template<typename MatrixType,
         typename VectorType>
void
exchange_externals(MatrixType& A,
                   VectorType& x)
{
#ifdef HAVE_MPI
#ifdef MINIFE_DEBUG
  std::ostream& os = outstream();
  os << "entering exchange_externals\n";
#endif

  int numprocs = 1;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

  if (numprocs < 2) return;

  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  // Extract Matrix pieces

  int local_nrow = A.rows.size();
  int num_neighbors = A.neighbors.size();
  const std::vector<LocalOrdinal>& recv_length = A.recv_length;
  const std::vector<LocalOrdinal>& send_length = A.send_length;
  const std::vector<int>& neighbors = A.neighbors;
  const std::vector<GlobalOrdinal>& elements_to_send = A.elements_to_send;

  std::vector<Scalar>& send_buffer = A.send_buffer;

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //

  int MPI_MY_TAG = 99;

  std::vector<MPI_Request>& request = A.request;

  //
  // Externals are at end of locals
  //

  std::vector<Scalar>& x_coefs = x.coefs;
  Scalar* x_external = &(x_coefs[local_nrow]);

  MPI_Datatype mpi_dtype = TypeTraits<Scalar>::mpi_type();

  // Post receives first
  for(int i=0; i<num_neighbors; ++i) {
    int n_recv = recv_length[i];
    MPI_Irecv(x_external, n_recv, mpi_dtype, neighbors[i], MPI_MY_TAG,
              MPI_COMM_WORLD, &request[i]);
    x_external += n_recv;
  }

#ifdef MINIFE_DEBUG
  os << "launched recvs\n";
#endif

  //
  // Fill up send buffer
  //

  size_t total_to_be_sent = elements_to_send.size();
#ifdef MINIFE_DEBUG
  os << "total_to_be_sent: " << total_to_be_sent << std::endl;
#endif

#pragma omp parallel for
  for(size_t i=0; i<total_to_be_sent; ++i) {
#ifdef MINIFE_DEBUG
    //expensive index range-check:
    if (elements_to_send[i] < 0 || elements_to_send[i] > x.coefs.size()) {
      os << "error, out-of-range. x.coefs.size()=="<<x.coefs.size()<<", elements_to_send[i]=="<<elements_to_send[i]<<std::endl;
    }
#endif
    send_buffer[i] = x.coefs[elements_to_send[i]];
  }

  //
  // Send to each neighbor
  //

  Scalar* s_buffer = &send_buffer[0];

  for(int i=0; i<num_neighbors; ++i) {
    int n_send = send_length[i];
    MPI_Send(s_buffer, n_send, mpi_dtype, neighbors[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
    s_buffer += n_send;
  }

#ifdef MINIFE_DEBUG
  os << "send to " << num_neighbors << std::endl;
#endif

  //
  // Complete the reads issued above
  //

  MPI_Status status;
  for(int i=0; i<num_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

#ifdef MINIFE_DEBUG
  os << "leaving exchange_externals"<<std::endl;
#endif

//endif HAVE_MPI
#endif
}

#ifdef HAVE_MPI
static std::vector<MPI_Request> exch_ext_requests;
#endif

template<typename MatrixType,
         typename VectorType>
void
begin_exchange_externals(MatrixType& A,
                         VectorType& x)
{
#ifdef HAVE_MPI

  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  if (numprocs < 2) return;

  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

  // Extract Matrix pieces

  int local_nrow = A.rows.size();
  int num_neighbors = A.neighbors.size();
  const std::vector<LocalOrdinal>& recv_length = A.recv_length;
  const std::vector<LocalOrdinal>& send_length = A.send_length;
  const std::vector<int>& neighbors = A.neighbors;
  const std::vector<GlobalOrdinal>& elements_to_send = A.elements_to_send;

  std::vector<Scalar> send_buffer(elements_to_send.size(), 0);

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //

  int MPI_MY_TAG = 99;

  exch_ext_requests.resize(num_neighbors);

  //
  // Externals are at end of locals
  //

  std::vector<Scalar>& x_coefs = x.coefs;
  Scalar* x_external = &(x_coefs[local_nrow]);

  MPI_Datatype mpi_dtype = TypeTraits<Scalar>::mpi_type();

  // Post receives first
  for(int i=0; i<num_neighbors; ++i) {
    int n_recv = recv_length[i];
    MPI_Irecv(x_external, n_recv, mpi_dtype, neighbors[i], MPI_MY_TAG,
              MPI_COMM_WORLD, &exch_ext_requests[i]);
    x_external += n_recv;
  }

  //
  // Fill up send buffer
  //

  size_t total_to_be_sent = elements_to_send.size();
  for(size_t i=0; i<total_to_be_sent; ++i) send_buffer[i] = x.coefs[elements_to_send[i]];

  //
  // Send to each neighbor
  //

  Scalar* s_buffer = &send_buffer[0];

  for(int i=0; i<num_neighbors; ++i) {
    int n_send = send_length[i];
    MPI_Send(s_buffer, n_send, mpi_dtype, neighbors[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
    s_buffer += n_send;
  }
#endif
}

inline
void
finish_exchange_externals(int num_neighbors)
{
#ifdef HAVE_MPI
  //
  // Complete the reads issued above
  //

  MPI_Status status;
  for(int i=0; i<num_neighbors; ++i) {
    if (MPI_Wait(&exch_ext_requests[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

//endif HAVE_MPI
#endif
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 113/138: generate_matrix_structure.hpp
// RELATIVE PATH: src/generate_matrix_structure.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _generate_matrix_structure_hpp_
#define _generate_matrix_structure_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <sstream>
#include <stdexcept>
#include <map>
#include <algorithm>

#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <box_utils.hpp>
#include <utils.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
int
generate_matrix_structure(const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh,
                          MatrixType& A)
{
  int myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  int threw_exc = 0;
  try {

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;

  const int global_nodes_x = mesh.global_box[0][1]+1;
  const int global_nodes_y = mesh.global_box[1][1]+1;
  const int global_nodes_z = mesh.global_box[2][1]+1;
  Box box;
  copy_box(mesh.local_box, box);

  //num-owned-nodes in each dimension is num-elems+1
  //only if num-elems > 0 in that dimension *and*
  //we are at the high end of the global range in that dimension:
  if (box[0][1] > box[0][0] && box[0][1] == mesh.global_box[0][1]) ++box[0][1];
  if (box[1][1] > box[1][0] && box[1][1] == mesh.global_box[1][1]) ++box[1][1];
  if (box[2][1] > box[2][0] && box[2][1] == mesh.global_box[2][1]) ++box[2][1];

  GlobalOrdinal global_nrows = global_nodes_x;
  global_nrows *= global_nodes_y*global_nodes_z;

  GlobalOrdinal nrows = get_num_ids<GlobalOrdinal>(box);
  try {
    A.reserve_space(nrows, 27);
  }
  catch(std::exception& exc) {
    std::ostringstream osstr;
    osstr << "One of A.rows.resize, A.row_offsets.resize, A.packed_cols.reserve or A.packed_coefs.reserve: nrows=" <<nrows<<": ";
    osstr << exc.what();
    std::string str1 = osstr.str();
    throw std::runtime_error(str1);
  }

  std::vector<GlobalOrdinal> rows(nrows);
  std::vector<LocalOrdinal> row_offsets(nrows+1);
  std::vector<LocalOrdinal> row_coords(nrows*3);

  const MINIFE_GLOBAL_ORDINAL z_width = box[2][1] - box[2][0];
  const MINIFE_GLOBAL_ORDINAL y_width = box[1][1] - box[1][0];
  const MINIFE_GLOBAL_ORDINAL x_width = box[0][1] - box[0][0];
  const MINIFE_GLOBAL_ORDINAL r_n = (box[2][1] - box[2][0]) *
					(box[1][1] - box[1][0]) *
					(box[0][1] - box[0][0]);
  const MINIFE_GLOBAL_ORDINAL xy_width = x_width * y_width;
        MINIFE_GLOBAL_ORDINAL* const row_ptr = &rows[0];
        MINIFE_LOCAL_ORDINAL* const row_offset_ptr = &row_offsets[0];
        MINIFE_LOCAL_ORDINAL* const row_coords_ptr = &row_coords[0];

	#pragma omp parallel for
	for(int r = 0; r < r_n; ++r) {
		int iz = r / (xy_width) + box[2][0];
		int iy = (r / x_width) % y_width + box[1][0];
		int ix = r % x_width + box[0][0];

        	GlobalOrdinal row_id =
                           	get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
                               	ix, iy, iz);
                       	row_ptr[r] = mesh.map_id_to_row(row_id);
                       	row_coords_ptr[r*3] = ix;
                       	row_coords_ptr[r*3+1] = iy;
                        row_coords_ptr[r*3+2] = iz;

			MINIFE_LOCAL_ORDINAL nnz = 0;
                        for(int sz=-1; sz<=1; ++sz) {
                               	for(int sy=-1; sy<=1; ++sy) {
                                       	for(int sx=-1; sx<=1; ++sx) {
                                               	GlobalOrdinal col_id =
get_id<GlobalOrdinal>(global_nodes_x, global_nodes_y, global_nodes_z,
	                                   ix+sx, iy+sy, iz+sz);

                                               	if (col_id >= 0 && col_id < global_nrows) {
                                               	++nnz;
                                               	}
                                       	}
                               	}
                       	}
                       	row_offset_ptr[r+1] = nnz;

	}

  const MINIFE_GLOBAL_ORDINAL n = row_offsets.size() - 1;
  for(int i = 0; i < n; ++i) {
  	row_offset_ptr[i+1] += row_offset_ptr[i];
  }

  init_matrix(A, rows, row_offsets, row_coords,
              global_nodes_x, global_nodes_y, global_nodes_z, global_nrows, mesh);
  }
  catch(...) {
    std::cout << "proc " << myproc << " threw an exception in generate_matrix_structure, probably due to running out of memory." << std::endl;
    threw_exc = 1;
  }
#ifdef HAVE_MPI
  int global_throw = 0;
  MPI_Allreduce(&threw_exc, &global_throw, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
  threw_exc = global_throw;
#endif
  if (threw_exc) {
    return 1;
  }

  return 0;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 114/138: main.cpp
// RELATIVE PATH: src/main.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <iostream>
#include <ctime>
#include <cstdlib>
#include <vector>

#include <miniFE_version.h>

#include <outstream.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef MINIFE_REPORT_RUSAGE
#include <sys/time.h>
#include <sys/resource.h>
#endif

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <Box.hpp>
#include <BoxPartition.hpp>
#include <box_utils.hpp>
#include <Parameters.hpp>
#include <utils.hpp>
#include <driver.hpp>
#include <YAML_Doc.hpp>

#if MINIFE_INFO != 0
#include <miniFE_info.hpp>
#else
#include <miniFE_no_info.hpp>
#endif

//The following macros should be specified as compile-macros in the
//makefile. They are defaulted here just in case...
#ifndef MINIFE_SCALAR
#define MINIFE_SCALAR double
#endif
#ifndef MINIFE_LOCAL_ORDINAL
#define MINIFE_LOCAL_ORDINAL int
#endif
#ifndef MINIFE_GLOBAL_ORDINAL
#define MINIFE_GLOBAL_ORDINAL int
#endif

// ************************************************************************

void add_params_to_yaml(YAML_Doc& doc, miniFE::Parameters& params);
void add_configuration_to_yaml(YAML_Doc& doc, int numprocs, int numthreads);
void add_timestring_to_yaml(YAML_Doc& doc);

//
//We will create a 'box' of size nx X ny X nz, partition it among processors,
//then call miniFE::driver which will use the partitioned box as the domain
//from which to assemble finite-element matrices into a global matrix and
//vector, then solve the linear-system using Conjugate Gradients.
//

int main(int argc, char** argv) {
  miniFE::Parameters params;
  miniFE::get_parameters(argc, argv, params);

  int numprocs = 1, myproc = 0;
  miniFE::initialize_mpi(argc, argv, numprocs, myproc);

  miniFE::timer_type start_time = miniFE::mytimer();

#ifdef MINIFE_DEBUG
  outstream(numprocs, myproc);
#endif

  if(myproc==0) {
    std::cout << "MiniFE Mini-App, OpenMP Peer Implementation" << std::endl;
    std::cout << "Creating OpenMP Thread Pool..." << std::endl;
  }
  int value = 0;
  const int thread_count = 8; //omp_get_max_threads();
#pragma omp parallel for reduction(+:value)
  for(int i = 0; i < thread_count; ++i) {
	value += 1;
  }
  double global_threadcount;
  double local_threadcount = value;

#ifdef HAVE_MPI
  MPI_Allreduce(&local_threadcount,&global_threadcount,1,MPI_DOUBLE,MPI_SUM,MPI_COMM_WORLD);
#else
  global_threadcount = local_threadcount;
#endif
  if(myproc==0) {
    std::cout << "Counted: " << global_threadcount << " threads." << std::endl;
    std::cout << "Running MiniFE Mini-App..." << std::endl;
  }

  //make sure each processor has the same parameters:
  miniFE::broadcast_parameters(params);


  Box global_box = { 0, params.nx, 0, params.ny, 0, params.nz };
  std::vector<Box> local_boxes(numprocs);

  box_partition(0, numprocs, 2, global_box, &local_boxes[0]);

  Box& my_box = local_boxes[myproc];

  MINIFE_GLOBAL_ORDINAL num_my_ids = miniFE::get_num_ids<MINIFE_GLOBAL_ORDINAL>(my_box);
  MINIFE_GLOBAL_ORDINAL min_ids = num_my_ids;

#ifdef HAVE_MPI
  MPI_Datatype mpi_dtype = miniFE::TypeTraits<MINIFE_GLOBAL_ORDINAL>::mpi_type();
  MPI_Allreduce(&num_my_ids, &min_ids, 1, mpi_dtype, MPI_MIN, MPI_COMM_WORLD);
#endif

  if (min_ids == 0) {
    std::cout<<"One or more processors have 0 equations. Not currently supported. Exiting."<<std::endl;

    miniFE::finalize_mpi();

    return 1;
  }

  std::ostringstream osstr;
  osstr << "miniFE." << params.nx << "x" << params.ny << "x" << params.nz;
#ifdef HAVE_MPI
  osstr << ".P" << numprocs;
#endif
#ifdef _OPENMP
  osstr << ".T" << omp_get_max_threads();
#endif
  osstr << ".";
  if (params.name != "") osstr << params.name << ".";

  YAML_Doc doc("miniFE", MINIFE_VERSION, ".", osstr.str());
  if (myproc == 0) {
    add_params_to_yaml(doc, params);
    add_configuration_to_yaml(doc, numprocs, params.numthreads);
    add_timestring_to_yaml(doc);
  }

  //Most of the program is performed in the 'driver' function, which is
  //templated on < Scalar, LocalOrdinal, GlobalOrdinal >.
  //To run miniFE with float instead of double, or 'long long' instead of int,
  //etc., change these template-parameters by changing the macro definitions in
  //the makefile or on the make command-line.

  int return_code =
     miniFE::driver< MINIFE_SCALAR, MINIFE_LOCAL_ORDINAL, MINIFE_GLOBAL_ORDINAL>(global_box, my_box, params, doc);

  miniFE::timer_type total_time = miniFE::mytimer() - start_time;

#ifdef MINIFE_REPORT_RUSAGE
   struct rusage get_mem;
   getrusage(RUSAGE_SELF, &get_mem);

   long long int rank_rss = get_mem.ru_maxrss;
   long long int global_rss = 0;
   long long int max_rss = 0;

#ifdef HAVE_MPI
   MPI_Reduce(&rank_rss, &global_rss, 1, 
	MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
   MPI_Reduce(&rank_rss, &max_rss, 1, 
	MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
   if (myproc == 0) {
	doc.add("Global All-RSS (kB)", global_rss);
	doc.add("Global Max-RSS (kB)", max_rss);
   }
#else
   doc.add("RSS (kB)", rank_rss);
#endif
#endif

  if (myproc == 0) {
    doc.add("Total Program Time",total_time);
    doc.generateYAML();
  }


  miniFE::finalize_mpi();

  return return_code;
}

void add_params_to_yaml(YAML_Doc& doc, miniFE::Parameters& params)
{
  doc.add("Global Run Parameters","");
  doc.get("Global Run Parameters")->add("dimensions","");
  doc.get("Global Run Parameters")->get("dimensions")->add("nx",params.nx);
  doc.get("Global Run Parameters")->get("dimensions")->add("ny",params.ny);
  doc.get("Global Run Parameters")->get("dimensions")->add("nz",params.nz);
  doc.get("Global Run Parameters")->add("load_imbalance", params.load_imbalance);
  if (params.mv_overlap_comm_comp == 1) {
    std::string val("1 (yes)");
    doc.get("Global Run Parameters")->add("mv_overlap_comm_comp", val);
  }
  else {
    std::string val("0 (no)");
    doc.get("Global Run Parameters")->add("mv_overlap_comm_comp", val);
  }
#ifdef _OPENMP
  doc.get("Global Run Parameters")->add("OpenMP Max Threads:", omp_get_max_threads());
#endif
}

void add_configuration_to_yaml(YAML_Doc& doc, int numprocs, int numthreads)
{
  doc.get("Global Run Parameters")->add("number of processors", numprocs);

  doc.add("Platform","");
  doc.get("Platform")->add("hostname",MINIFE_HOSTNAME);
  doc.get("Platform")->add("kernel name",MINIFE_KERNEL_NAME);
  doc.get("Platform")->add("kernel release",MINIFE_KERNEL_RELEASE);
  doc.get("Platform")->add("processor",MINIFE_PROCESSOR);

  doc.add("Build","");
  doc.get("Build")->add("CXX",MINIFE_CXX);
#if MINIFE_INFO != 0
  doc.get("Build")->add("compiler version",MINIFE_CXX_VERSION);
#endif
  doc.get("Build")->add("CXXFLAGS",MINIFE_CXXFLAGS);
  std::string using_mpi("no");
#ifdef HAVE_MPI
  using_mpi = "yes";
#endif
  doc.get("Build")->add("using MPI",using_mpi);
}

void add_timestring_to_yaml(YAML_Doc& doc)
{
  std::time_t rawtime;
  struct tm * timeinfo;
  std::time(&rawtime);
  timeinfo = std::localtime(&rawtime);
  std::ostringstream osstr;
  osstr.fill('0');
  osstr << timeinfo->tm_year+1900 << "-";
  osstr.width(2); osstr << timeinfo->tm_mon+1 << "-";
  osstr.width(2); osstr << timeinfo->tm_mday << ", ";
  osstr.width(2); osstr << timeinfo->tm_hour << "-";
  osstr.width(2); osstr << timeinfo->tm_min << "-";
  osstr.width(2); osstr << timeinfo->tm_sec;
  std::string timestring = osstr.str();
  doc.add("Run Date/Time",timestring);
}




////////////////////////////////////////////////////////////////////////////////
// FILE 115/138: make_local_matrix.hpp
// RELATIVE PATH: src/make_local_matrix.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _make_local_matrix_hpp_
#define _make_local_matrix_hpp_
#include <assert.h>

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <utils.hpp>

#include <map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
void
make_local_matrix(MatrixType& A)
{
#ifdef HAVE_MPI
  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  if (numprocs < 2) {
    A.num_cols = A.rows.size();
    A.has_local_indices = true;
    return;
  }

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  std::map<GlobalOrdinal,GlobalOrdinal> externals;
  LocalOrdinal num_external = 0;

  //Extract Matrix pieces

  size_t local_nrow = A.rows.size();
  GlobalOrdinal start_row = local_nrow>0 ? A.rows[0] : -1;
  GlobalOrdinal stop_row  = local_nrow>0 ? A.rows[local_nrow-1] : -1;

  // We need to convert the index values for the rows on this processor
  // to a local index space. We need to:
  // - Determine if each index reaches to a local value or external value
  // - If local, subtract start_row from index value to get local index
  // - If external, find out if it is already accounted for.
  //   - If so, then do nothing,
  //   - otherwise
  //     - add it to the list of external indices,
  //     - find out which processor owns the value.
  //     - Set up communication for sparse MV operation

  ///////////////////////////////////////////
  // Scan the indices and transform to local
  ///////////////////////////////////////////

  std::vector<GlobalOrdinal>& external_index = A.external_index;

  for(size_t i=0; i<A.rows.size(); ++i) {
    GlobalOrdinal* Acols = NULL;
    Scalar* Acoefs = NULL;
    size_t row_len = 0;
    A.get_row_pointers(A.rows[i], row_len, Acols, Acoefs);

    for(size_t j=0; j<row_len; ++j) {
      GlobalOrdinal cur_ind = Acols[j];
      if (start_row <= cur_ind && cur_ind <= stop_row) {
        Acols[j] -= start_row;
      }
      else { // Must find out if we have already set up this point
        if (externals.find(cur_ind) == externals.end()) {
          externals[cur_ind] = num_external++;
          external_index.push_back(cur_ind);
        }
        // Mark index as external by adding 1 and negating it
        Acols[j] = -(Acols[j] + 1);
      }
    }
  }

  ////////////////////////////////////////////////////////////////////////
  // Go through list of externals to find out which processors must be accessed.
  ////////////////////////////////////////////////////////////////////////

  std::vector<GlobalOrdinal> tmp_buffer(numprocs, 0); // Temp buffer space needed below

  // Build list of global index offset

  std::vector<GlobalOrdinal> global_index_offsets(numprocs, 0);

  tmp_buffer[myproc] = start_row; // This is my start row

  // This call sends the start_row of each ith processor to the ith
  // entry of global_index_offsets on all processors.
  // Thus, each processor knows the range of indices owned by all
  // other processors.
  // Note: There might be a better algorithm for doing this, but this
  //       will work...

  MPI_Datatype mpi_dtype = TypeTraits<GlobalOrdinal>::mpi_type();
  MPI_Allreduce(&tmp_buffer[0], &global_index_offsets[0], numprocs, mpi_dtype,
                MPI_SUM, MPI_COMM_WORLD);

  // Go through list of externals and find the processor that owns each
  std::vector<int> external_processor(num_external);

  for(LocalOrdinal i=0; i<num_external; ++i) {
    GlobalOrdinal cur_ind = external_index[i];
    for(int j=numprocs-1; j>=0; --j) {
      if (global_index_offsets[j] <= cur_ind && global_index_offsets[j] >= 0) {
        external_processor[i] = j;
        break;
      }
    }
  }

  /////////////////////////////////////////////////////////////////////////
  // Sift through the external elements. For each newly encountered external
  // point assign it the next index in the sequence. Then look for other
  // external elements who are updated by the same node and assign them the next
  // set of index numbers in the sequence (ie. elements updated by the same node
  // have consecutive indices).
  /////////////////////////////////////////////////////////////////////////

  size_t count = local_nrow;
  std::vector<GlobalOrdinal>& external_local_index = A.external_local_index;
  external_local_index.assign(num_external, -1);

  for(LocalOrdinal i=0; i<num_external; ++i) {
    if (external_local_index[i] == -1) {
      external_local_index[i] = count++;

      for(LocalOrdinal j=i+1; j<num_external; ++j) {
        if (external_processor[j] == external_processor[i])
          external_local_index[j] = count++;
      }
    }
  }

  for(size_t i=0; i<local_nrow; ++i) {
    GlobalOrdinal* Acols = NULL;
    Scalar* Acoefs = NULL;
    size_t row_len = 0;
    A.get_row_pointers(A.rows[i], row_len, Acols, Acoefs);

    for(size_t j=0; j<row_len; ++j) {
      if (Acols[j] < 0) { // Change index values of externals
        GlobalOrdinal cur_ind = -Acols[j] - 1;
        Acols[j] = external_local_index[externals[cur_ind]];
      }
    }
  }

  std::vector<int> new_external_processor(num_external, 0);

  for(int i=0; i<num_external; ++i) {
    new_external_processor[external_local_index[i]-local_nrow] =
      external_processor[i];
  }

  ////////////////////////////////////////////////////////////////////////
  ///
  // Count the number of neighbors from which we receive information to update
  // our external elements. Additionally, fill the array tmp_neighbors in the
  // following way:
  //      tmp_neighbors[i] = 0   ==>  No external elements are updated by
  //                              processor i.
  //      tmp_neighbors[i] = x   ==>  (x-1)/numprocs elements are updated from
  //                              processor i.
  ///
  ////////////////////////////////////////////////////////////////////////

  std::vector<GlobalOrdinal> tmp_neighbors(numprocs, 0);

  int num_recv_neighbors = 0;
  int length             = 1;

  for(LocalOrdinal i=0; i<num_external; ++i) {
    if (tmp_neighbors[new_external_processor[i]] == 0) {
      ++num_recv_neighbors;
      tmp_neighbors[new_external_processor[i]] = 1;
    }
    tmp_neighbors[new_external_processor[i]] += numprocs;
  }

  /// sum over all processor all the tmp_neighbors arrays ///

  MPI_Allreduce(&tmp_neighbors[0], &tmp_buffer[0], numprocs, mpi_dtype,
                MPI_SUM, MPI_COMM_WORLD);

  // decode the combined 'tmp_neighbors' (stored in tmp_buffer)
  // array from all the processors

  GlobalOrdinal num_send_neighbors = tmp_buffer[myproc] % numprocs;

  /// decode 'tmp_buffer[myproc] to deduce total number of elements
  //  we must send

  GlobalOrdinal total_to_be_sent = (tmp_buffer[myproc] - num_send_neighbors) / numprocs;

  ///////////////////////////////////////////////////////////////////////
  ///
  // Make a list of the neighbors that will send information to update our
  // external elements (in the order that we will receive this information).
  ///
  ///////////////////////////////////////////////////////////////////////

  std::vector<int> recv_list;
  recv_list.push_back(new_external_processor[0]);
  for(LocalOrdinal i=1; i<num_external; ++i) {
    if (new_external_processor[i-1] != new_external_processor[i]) {
      recv_list.push_back(new_external_processor[i]);
    }
  }

  //
  // Send a 0 length message to each of our recv neighbors
  //

  std::vector<int> send_list(num_send_neighbors, 0);

  //
  // first post receives, these are immediate receives
  // Do not wait for result to come, will do that at the
  // wait call below.
  //
  int MPI_MY_TAG = 99;

  std::vector<MPI_Request> request(num_send_neighbors);
  for(int i=0; i<num_send_neighbors; ++i) {
    MPI_Irecv(&tmp_buffer[i], 1, mpi_dtype, MPI_ANY_SOURCE, MPI_MY_TAG,
              MPI_COMM_WORLD, &request[i]);
  }

  // send messages

  for(int i=0; i<num_recv_neighbors; ++i) {
    MPI_Send(&tmp_buffer[i], 1, mpi_dtype, recv_list[i], MPI_MY_TAG,
             MPI_COMM_WORLD);
  }

  ///
  // Receive message from each send neighbor to construct 'send_list'.
  ///

  MPI_Status status;
  for(int i=0; i<num_send_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
    send_list[i] = status.MPI_SOURCE;
  }

  //////////////////////////////////////////////////////////////////////
  ///
  // Compare the two lists. In most cases they should be the same.
  // However, if they are not then add new entries to the recv list
  // that are in the send list (but not already in the recv list).
  ///
  //////////////////////////////////////////////////////////////////////

  for(int j=0; j<num_send_neighbors; ++j) {
    int found = 0;
    for(int i=0; i<num_recv_neighbors; ++i) {
      if (recv_list[i] == send_list[j]) found = 1;
    }

    if (found == 0) {
      recv_list.push_back(send_list[j]);
      ++num_recv_neighbors;
    }
  }

  num_send_neighbors = num_recv_neighbors;
  request.resize(num_send_neighbors);

  A.elements_to_send.assign(total_to_be_sent, 0);
  A.send_buffer.assign(total_to_be_sent, 0);

  //
  // Create 'new_external' which explicitly put the external elements in the
  // order given by 'external_local_index'
  //

  std::vector<GlobalOrdinal> new_external(num_external);
  for(LocalOrdinal i=0; i<num_external; ++i) {
    new_external[external_local_index[i] - local_nrow] = external_index[i];
  }

  /////////////////////////////////////////////////////////////////////////
  //
  // Send each processor the global index list of the external elements in the
  // order that I will want to receive them when updating my external elements.
  //
  /////////////////////////////////////////////////////////////////////////

  std::vector<int> lengths(num_recv_neighbors);

  ++MPI_MY_TAG;

  // First post receives

  for(int i=0; i<num_recv_neighbors; ++i) {
    int partner = recv_list[i];
    MPI_Irecv(&lengths[i], 1, MPI_INT, partner, MPI_MY_TAG, MPI_COMM_WORLD,
              &request[i]);
  }

  std::vector<int>& neighbors = A.neighbors;
  std::vector<int>& recv_length = A.recv_length;
  std::vector<int>& send_length = A.send_length;

  neighbors.resize(num_recv_neighbors, 0);
  A.request.resize(num_recv_neighbors);
  recv_length.resize(num_recv_neighbors, 0);
  send_length.resize(num_recv_neighbors, 0);

  LocalOrdinal j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    int start = j;
    int newlength = 0;

    //go through list of external elements until updating
    //processor changes

    while((j < num_external) &&
          (new_external_processor[j] == recv_list[i])) {
      ++newlength;
      ++j;
      if (j == num_external) break;
    }

    recv_length[i] = newlength;
    neighbors[i] = recv_list[i];

    length = j - start;
    MPI_Send(&length, 1, MPI_INT, recv_list[i], MPI_MY_TAG, MPI_COMM_WORLD);
  }

  // Complete the receives of the number of externals

  for(int i=0; i<num_recv_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
    send_length[i] = lengths[i];
  }

  ////////////////////////////////////////////////////////////////////////
  // Build "elements_to_send" list. These are the x elements I own
  // that need to be sent to other processors.
  ////////////////////////////////////////////////////////////////////////

  ++MPI_MY_TAG;

  j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    MPI_Irecv(&A.elements_to_send[j], send_length[i], mpi_dtype, neighbors[i],
              MPI_MY_TAG, MPI_COMM_WORLD, &request[i]);
    j += send_length[i];
  }

  j = 0;
  for(int i=0; i<num_recv_neighbors; ++i) {
    LocalOrdinal start = j;
    LocalOrdinal newlength = 0;

    // Go through list of external elements
    // until updating processor changes. This is redundant, but
    // saves us from recording this information.

    while((j < num_external) &&
          (new_external_processor[j] == recv_list[i])) {
      ++newlength;
      ++j;
      if (j == num_external) break;
    }
    MPI_Send(&new_external[start], j-start, mpi_dtype, recv_list[i],
             MPI_MY_TAG, MPI_COMM_WORLD);
  }

  // receive from each neighbor the global index list of external elements

  for(int i=0; i<num_recv_neighbors; ++i) {
    if (MPI_Wait(&request[i], &status) != MPI_SUCCESS) {
      std::cerr << "MPI_Wait error\n"<<std::endl;
      MPI_Abort(MPI_COMM_WORLD, -1);
    }
  }

  /// replace global indices by local indices ///

  for(GlobalOrdinal i=0; i<total_to_be_sent; ++i) {
    A.elements_to_send[i] -= start_row;
    if (A.elements_to_send[i] >= A.rows.size()) {
//std::cout<<"start_row: "<<start_row<<", A.elements_to_send[i]: "<<A.elements_to_send[i]<<", A.rows.size(): "<<A.rows.size()<<std::endl;
    assert(A.elements_to_send[i] < A.rows.size());
    }
  }

  //////////////////
  // Finish up !!
  //////////////////

  A.num_cols = local_nrow + num_external;

#else
  A.num_cols = A.rows.size();
#endif

  A.has_local_indices = true;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 116/138: omp-SparseMatrix_functions.hpp
// RELATIVE PATH: src/omp-SparseMatrix_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _SparseMatrix_functions_hpp_
#define _SparseMatrix_functions_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <vector>
#include <set>
#include <algorithm>
#include <sstream>
#include <fstream>

#include <Vector.hpp>
#include <Vector_functions.hpp>
#include <ElemData.hpp>
#include <MatrixInitOp.hpp>
#include <MatrixCopyOp.hpp>
#include <exchange_externals.hpp>
#include <mytimer.hpp>

#ifdef MINIFE_HAVE_TBB
#include <LockingMatrix.hpp>
#endif

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename MatrixType>
void init_matrix(MatrixType& M,
                 const std::vector<typename MatrixType::GlobalOrdinalType>& rows,
                 const std::vector<typename MatrixType::LocalOrdinalType>& row_offsets,
                 const std::vector<int>& row_coords,
                 int global_nodes_x,
                 int global_nodes_y,
                 int global_nodes_z,
                 typename MatrixType::GlobalOrdinalType global_nrows,
                 const simple_mesh_description<typename MatrixType::GlobalOrdinalType>& mesh)
{
  MatrixInitOp<MatrixType> mat_init(rows, row_offsets, row_coords,
                                 global_nodes_x, global_nodes_y, global_nodes_z,
                                 global_nrows, mesh, M);

  for(int i=0; i<mat_init.n; ++i) {
    mat_init(i);
  }
}

template<typename T,
         typename U>
void sort_with_companions(ptrdiff_t len, T* array, U* companions)
{
  ptrdiff_t i, j, index;
  U companion;

  for (i=1; i < len; i++) {
    index = array[i];
    companion = companions[i];
    j = i;
    while ((j > 0) && (array[j-1] > index))
    {
      array[j] = array[j-1];
      companions[j] = companions[j-1];
      j = j - 1;
    }
    array[j] = index;
    companions[j] = companion;
  }
}

template<typename MatrixType>
void write_matrix(const std::string& filename, 
                  MatrixType& mat)
{
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::ScalarType ScalarType;

  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  std::ostringstream osstr;
  osstr << filename << "." << numprocs << "." << myproc;
  std::string full_name = osstr.str();
  std::ofstream ofs(full_name.c_str());

  size_t nrows = mat.rows.size();
  size_t nnz = mat.num_nonzeros();

  for(int p=0; p<numprocs; ++p) {
    if (p == myproc) {
      if (p == 0) {
        ofs << nrows << " " << nnz << std::endl;
      }
      for(size_t i=0; i<nrows; ++i) {
        size_t row_len = 0;
        GlobalOrdinalType* cols = NULL;
        ScalarType* coefs = NULL;
        mat.get_row_pointers(mat.rows[i], row_len, cols, coefs);

        for(size_t j=0; j<row_len; ++j) {
          ofs << mat.rows[i] << " " << cols[j] << " " << coefs[j] << std::endl;
        }
      }
    }
#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
}

template<typename GlobalOrdinal,typename Scalar>
void
sum_into_row(int row_len,
             GlobalOrdinal* row_indices,
             Scalar* row_coefs,
             int num_inputs,
             const GlobalOrdinal* input_indices,
             const Scalar* input_coefs)
{
  for(size_t i=0; i<num_inputs; ++i) {
    GlobalOrdinal* loc = std::lower_bound(row_indices, row_indices+row_len,
                                          input_indices[i]);
    if (loc-row_indices < row_len && *loc == input_indices[i]) {
//if(flag && *loc==6)
//std::cout<<"  ("<<*loc<<":"<<row_coefs[loc-row_indices]<<" += "<<input_coefs[i]<<")"<<std::endl;
      #pragma omp atomic
      row_coefs[loc-row_indices] += input_coefs[i];
    }
  }
}

template<typename MatrixType>
void
sum_into_row(typename MatrixType::GlobalOrdinalType row,
             size_t num_indices,
             const typename MatrixType::GlobalOrdinalType* col_inds,
             const typename MatrixType::ScalarType* coefs,
             MatrixType& mat)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t row_len = 0;
  GlobalOrdinal* mat_row_cols = NULL;
  Scalar* mat_row_coefs = NULL;

  mat.get_row_pointers(row, row_len, mat_row_cols, mat_row_coefs);
  if (row_len == 0) return;

  sum_into_row(row_len, mat_row_cols, mat_row_coefs, num_indices, col_inds, coefs);
}

template<typename MatrixType>
void
sum_in_symm_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   MatrixType& mat)
{
  typedef typename MatrixType::ScalarType Scalar;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;

//indices is length num (which should be nodes-per-elem)
//coefs is the upper triangle of the element diffusion matrix
//which should be length num*(num+1)/2
//std::cout<<std::endl;

  int row_offset = 0;
  bool flag = false;
  for(size_t i=0; i<num; ++i) {
    GlobalOrdinal row = indices[i];
 
    const Scalar* row_coefs = &coefs[row_offset];
    const GlobalOrdinal* row_col_inds = &indices[i];
    size_t row_len = num - i;
    row_offset += row_len;

    size_t mat_row_len = 0;
    GlobalOrdinal* mat_row_cols = NULL;
    Scalar* mat_row_coefs = NULL;
  
    mat.get_row_pointers(row, mat_row_len, mat_row_cols, mat_row_coefs);
    if (mat_row_len == 0) continue;

    sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
                 row_len, row_col_inds, row_coefs);

    int offset = i;
    for(size_t j=0; j<i; ++j) {
      Scalar coef = coefs[offset];
//std::cout<<"i: "<<i<<", j: "<<j<<", offset: "<<offset<<std::endl;
      sum_into_row(mat_row_len, mat_row_cols, mat_row_coefs,
                   1, &indices[j], &coef);
      offset += num - (j+1);
    }
  }
}

template<typename MatrixType>
void
sum_in_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   MatrixType& mat)
{
  size_t offset = 0;

  for(size_t i=0; i<num; ++i) {
    sum_into_row(indices[i], num,
                 &indices[0], &coefs[offset], mat);
    offset += num;
  }
}

template<typename GlobalOrdinal, typename Scalar,
         typename MatrixType, typename VectorType>
void
sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
                              MatrixType& A, VectorType& b)
{
  sum_in_symm_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                     elem_data.elem_diffusion_matrix, A);
  sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                  elem_data.elem_source_vector, b);
}

#ifdef MINIFE_HAVE_TBB
template<typename MatrixType>
void
sum_in_elem_matrix(size_t num,
                   const typename MatrixType::GlobalOrdinalType* indices,
                   const typename MatrixType::ScalarType* coefs,
                   LockingMatrix<MatrixType>& mat)
{
  size_t offset = 0;

  for(size_t i=0; i<num; ++i) {
    mat.sum_in(indices[i], num, &indices[0], &coefs[offset]);
    offset += num;
  }
}

template<typename GlobalOrdinal, typename Scalar,
         typename MatrixType, typename VectorType>
void
sum_into_global_linear_system(ElemData<GlobalOrdinal,Scalar>& elem_data,
                              LockingMatrix<MatrixType>& A, LockingVector<VectorType>& b)
{
  sum_in_elem_matrix(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                     elem_data.elem_diffusion_matrix, A);
  sum_into_vector(elem_data.nodes_per_elem, elem_data.elem_node_ids,
                  elem_data.elem_source_vector, b);
}
#endif

template<typename MatrixType>
void
add_to_diagonal(typename MatrixType::ScalarType value, MatrixType& mat)
{
  for(size_t i=0; i<mat.rows.size(); ++i) {
    sum_into_row(mat.rows[i], 1, &mat.rows[i], &value, mat);
  }
}

template<typename MatrixType>
double
parallel_memory_overhead_MB(const MatrixType& A)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  double mem_MB = 0;

#ifdef HAVE_MPI
  double invMB = 1.0/(1024*1024);
  mem_MB = invMB*A.external_index.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.external_local_index.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.elements_to_send.size()*sizeof(GlobalOrdinal);
  mem_MB += invMB*A.neighbors.size()*sizeof(int);
  mem_MB += invMB*A.recv_length.size()*sizeof(LocalOrdinal);
  mem_MB += invMB*A.send_length.size()*sizeof(LocalOrdinal);

  double tmp = mem_MB;
  MPI_Allreduce(&tmp, &mem_MB, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
#endif

  return mem_MB;
}

template<typename MatrixType>
void rearrange_matrix_local_external(MatrixType& A)
{
  //This function will rearrange A so that local entries are contiguous at the front
  //of A's memory, and external entries are contiguous at the back of A's memory.
  //
  //A.row_offsets will describe where the local entries occur, and
  //A.row_offsets_external will describe where the external entries occur.

  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t nrows = A.rows.size();
  std::vector<LocalOrdinal> tmp_row_offsets(nrows*2);
  std::vector<LocalOrdinal> tmp_row_offsets_external(nrows*2);

  LocalOrdinal num_local_nz = 0;
  LocalOrdinal num_extern_nz = 0;

  //First sort within each row of A, so that local entries come
  //before external entries within each row.
  //tmp_row_offsets describe the locations of the local entries, and
  //tmp_row_offsets_external describe the locations of the external entries.
  //
  for(size_t i=0; i<nrows; ++i) {
    GlobalOrdinal* row_begin = &A.packed_cols[A.row_offsets[i]];
    GlobalOrdinal* row_end = &A.packed_cols[A.row_offsets[i+1]];

    Scalar* coef_row_begin = &A.packed_coefs[A.row_offsets[i]];

    tmp_row_offsets[i*2] = A.row_offsets[i];
    tmp_row_offsets[i*2+1] = A.row_offsets[i+1];
    tmp_row_offsets_external[i*2] = A.row_offsets[i+1];
    tmp_row_offsets_external[i*2+1] = A.row_offsets[i+1];

    ptrdiff_t row_len = row_end - row_begin;

    sort_with_companions(row_len, row_begin, coef_row_begin);

    GlobalOrdinal* row_iter = std::lower_bound(row_begin, row_end, nrows);

    LocalOrdinal offset = A.row_offsets[i] + row_iter-row_begin;
    tmp_row_offsets[i*2+1] = offset;
    tmp_row_offsets_external[i*2] = offset;

    num_local_nz += tmp_row_offsets[i*2+1]-tmp_row_offsets[i*2];
    num_extern_nz += tmp_row_offsets_external[i*2+1]-tmp_row_offsets_external[i*2];
  }

  //Next, copy the external entries into separate arrays.

  std::vector<GlobalOrdinal> ext_cols(num_extern_nz);
  std::vector<Scalar> ext_coefs(num_extern_nz);
  std::vector<LocalOrdinal> ext_offsets(nrows+1);
  LocalOrdinal offset = 0;
  for(size_t i=0; i<nrows; ++i) {
    ext_offsets[i] = offset;
    for(LocalOrdinal j=tmp_row_offsets_external[i*2];
                     j<tmp_row_offsets_external[i*2+1]; ++j) {
      ext_cols[offset] = A.packed_cols[j];
      ext_coefs[offset++] = A.packed_coefs[j];
    }
  }
  ext_offsets[nrows] = offset;

  //Now slide all local entries down to the beginning of A's packed arrays

  A.row_offsets.resize(nrows+1);
  offset = 0;
  for(size_t i=0; i<nrows; ++i) {
    A.row_offsets[i] = offset;
    for(LocalOrdinal j=tmp_row_offsets[i*2]; j<tmp_row_offsets[i*2+1]; ++j) {
      A.packed_cols[offset] = A.packed_cols[j];
      A.packed_coefs[offset++] = A.packed_coefs[j];
    }
  }
  A.row_offsets[nrows] = offset;

  //Finally, copy the external entries back into A.packed_cols and
  //A.packed_coefs, starting at the end of the local entries.

  for(LocalOrdinal i=offset; i<offset+ext_cols.size(); ++i) {
    A.packed_cols[i] = ext_cols[i-offset];
    A.packed_coefs[i] = ext_coefs[i-offset];
  }

  A.row_offsets_external.resize(nrows+1);
  for(size_t i=0; i<=nrows; ++i) A.row_offsets_external[i] = ext_offsets[i] + offset;
}

//------------------------------------------------------------------------
template<typename MatrixType>
void
zero_row_and_put_1_on_diagonal(MatrixType& A, typename MatrixType::GlobalOrdinalType row)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  size_t row_len = 0;
  GlobalOrdinal* cols = NULL;
  Scalar* coefs = NULL;
  A.get_row_pointers(row, row_len, cols, coefs);
  
  for(size_t i=0; i<row_len; ++i) {
    if (cols[i] == row) coefs[i] = 1;
    else coefs[i] = 0;
  }
}

//------------------------------------------------------------------------
template<typename MatrixType,
         typename VectorType>
void
impose_dirichlet(typename MatrixType::ScalarType prescribed_value,
                    MatrixType& A,
                    VectorType& b,
                    int global_nx,
                    int global_ny,
                    int global_nz,
                    const std::set<typename MatrixType::GlobalOrdinalType>& bc_rows)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  GlobalOrdinal first_local_row = A.rows.size()>0 ? A.rows[0] : 0;
  GlobalOrdinal last_local_row  = A.rows.size()>0 ? A.rows[A.rows.size()-1] : -1;

  typename std::set<GlobalOrdinal>::const_iterator
    bc_iter = bc_rows.begin(), bc_end = bc_rows.end();
  for(; bc_iter!=bc_end; ++bc_iter) {
    GlobalOrdinal row = *bc_iter;
    if (row >= first_local_row && row <= last_local_row) {
      size_t local_row = row - first_local_row;
      b.coefs[local_row] = prescribed_value;
      zero_row_and_put_1_on_diagonal(A, row);
    }
  }

  const int ROW_COUNT = A.rows.size();

  #pragma omp parallel for
  for(MINIFE_GLOBAL_ORDINAL i=0; i < ROW_COUNT; ++i) {
    GlobalOrdinal row = A.rows[i];

    if (bc_rows.find(row) != bc_rows.end()) continue;

    size_t row_length = 0;
    GlobalOrdinal* cols = NULL;
    Scalar* coefs = NULL;
    A.get_row_pointers(row, row_length, cols, coefs);

    Scalar sum = 0;
    for(size_t j=0; j<row_length; ++j) {
      if (bc_rows.find(cols[j]) != bc_rows.end()) {
        sum += coefs[j];
        coefs[j] = 0;
      }
    }

    #pragma omp atomic
    b.coefs[i] -= sum*prescribed_value;
  }
}

static timer_type exchtime = 0;

//------------------------------------------------------------------------
//Compute matrix vector product y = A*x where:
//
// A - input matrix
// x - input vector
// y - result vector
//
#if defined(MINIFE_CSR_MATRIX)
template<typename MatrixType,
         typename VectorType>
struct matvec_std {
void operator()(MatrixType& A,
            VectorType& x,
            VectorType& y)
{
  	exchange_externals(A, x);

  	typedef typename MatrixType::ScalarType ScalarType;
  	typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  	typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;

        const MINIFE_LOCAL_ORDINAL rows_size     = (MINIFE_LOCAL_ORDINAL) A.rows.size();
        const LocalOrdinalType* MINIFE_RESTRICT const Arowoffsets = &A.row_offsets[0];
        const GlobalOrdinalType* MINIFE_RESTRICT const Acols      = &A.packed_cols[0];
        const ScalarType* MINIFE_RESTRICT const Acoefs            = &A.packed_coefs[0];
        const ScalarType* MINIFE_RESTRICT const xcoefs            = &x.coefs[0];
        ScalarType* MINIFE_RESTRICT ycoefs                        = &y.coefs[0];
        const ScalarType beta                     = 0;

	MINIFE_GLOBAL_ORDINAL row_start = 0;
	MINIFE_GLOBAL_ORDINAL row_end   = 0;

        #pragma omp target teams distribute parallel for firstprivate(row_start, row_end)
        for(MINIFE_LOCAL_ORDINAL row = 0; row < rows_size; ++row) {
                row_start = Arowoffsets[row];
                row_end   = Arowoffsets[row+1];

                MINIFE_SCALAR sum = 0;

		#pragma unroll(27)
                for(MINIFE_GLOBAL_ORDINAL i = row_start; i < row_end; ++i) {
                        sum += Acoefs[i] * xcoefs[Acols[i]];
                }

                ycoefs[row] = sum;
        }
}
};
#elif defined(MINIFE_ELL_MATRIX)
template<typename MatrixType,
         typename VectorType>
struct matvec_std {
void operator()(MatrixType& A,
            VectorType& x,
            VectorType& y)
{
  exchange_externals(A, x);

  typedef typename MatrixType::ScalarType ScalarType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;

  int row_len = A.num_cols_per_row;
  int n = A.rows.size();
  const GlobalOrdinalType* Acols      = &A.cols[0];
  const ScalarType* Acoefs            = &A.coefs[0];
  const ScalarType* xcoefs = &x.coefs[0];
        ScalarType* ycoefs = &y.coefs[0];
  ScalarType beta = 0;

  #pragma omp parallel for
  for(int row=0; row<n; ++row) {
    ScalarType sum = beta*ycoefs[row];

    int row_start=row*row_len;
    int row_end=row_start+row_len;

    for(LocalOrdinalType i=row_start; i<row_end; ++i) {
      sum += Acoefs[i]*xcoefs[Acols[i]];
    }

    ycoefs[row] = sum;
  }
}
};
#endif

template<typename MatrixType,
         typename VectorType>
void matvec(MatrixType& A, VectorType& x, VectorType& y)
{
  matvec_std<MatrixType,VectorType> mv;
  mv(A, x, y);
}

template<typename MatrixType,
         typename VectorType>
struct matvec_overlap {
void operator()(MatrixType& A,
                    VectorType& x,
                    VectorType& y)
{
#ifdef HAVE_MPI
  begin_exchange_externals(A, x);
#endif

  typedef typename MatrixType::ScalarType ScalarType;
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinalType;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinalType;


  int n = A.rows.size();
  const LocalOrdinalType* Arowoffsets = &A.row_offsets[0];
  const GlobalOrdinalType* Acols      = &A.packed_cols[0];
  const ScalarType* Acoefs            = &A.packed_coefs[0];
  const ScalarType* xcoefs = &x.coefs[0];
        ScalarType* ycoefs = &y.coefs[0];
  ScalarType beta = 0;

  for(int row=0; row<n; ++row) {
    ScalarType sum = beta*ycoefs[row];

    for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
      sum += Acoefs[i]*xcoefs[Acols[i]];
    }

    ycoefs[row] = sum;
  }

#ifdef HAVE_MPI
  finish_exchange_externals(A.neighbors.size());

  Arowoffsets = &A.row_offsets_external[0];
  beta = 1;

  for(int row=0; row<n; ++row) {
    ScalarType sum = beta*ycoefs[row];

    for(LocalOrdinalType i=Arowoffsets[row]; i<Arowoffsets[row+1]; ++i) {
      sum += Acoefs[i]*xcoefs[Acols[i]];
    }

    ycoefs[row] = sum;
  }
#endif
}
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 117/138: omp-Vector_functions.hpp
// RELATIVE PATH: src/omp-Vector_functions.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _Vector_functions_hpp_
#define _Vector_functions_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <vector>
#include <sstream>
#include <fstream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef MINIFE_HAVE_TBB
#include <LockingVector.hpp>
#endif

#include <TypeTraits.hpp>
#include <Vector.hpp>

#define MINIFE_MIN(X, Y)  ((X) < (Y) ? (X) : (Y))

namespace miniFE {


template<typename VectorType>
void write_vector(const std::string& filename,
                  const VectorType& vec)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  std::ostringstream osstr;
  osstr << filename << "." << numprocs << "." << myproc;
  std::string full_name = osstr.str();
  std::ofstream ofs(full_name.c_str());

  typedef typename VectorType::ScalarType ScalarType;

  const std::vector<ScalarType>& coefs = vec.coefs;
  for(int p=0; p<numprocs; ++p) {
    if (p == myproc) {
      if (p == 0) {
        ofs << vec.local_size << std::endl;
      }
  
      typename VectorType::GlobalOrdinalType first = vec.startIndex;
      for(size_t i=0; i<vec.local_size; ++i) {
        ofs << first+i << " " << coefs[i] << std::endl;
      }
    }
#ifdef HAVE_MPI
    MPI_Barrier(MPI_COMM_WORLD);
#endif
  }
}

template<typename VectorType>
void sum_into_vector(size_t num_indices,
                     const typename VectorType::GlobalOrdinalType* indices,
                     const typename VectorType::ScalarType* coefs,
                     VectorType& vec)
{
  typedef typename VectorType::GlobalOrdinalType GlobalOrdinal;
  typedef typename VectorType::ScalarType Scalar;

  GlobalOrdinal first = vec.startIndex;
  GlobalOrdinal last = first + vec.local_size - 1;

  std::vector<Scalar>& vec_coefs = vec.coefs;

  for(size_t i=0; i<num_indices; ++i) {
    if (indices[i] < first || indices[i] > last) continue;
    size_t idx = indices[i] - first;

    #pragma omp atomic
    vec_coefs[idx] += coefs[i];
  }
}

#ifdef MINIFE_HAVE_TBB
template<typename VectorType>
void sum_into_vector(size_t num_indices,
                     const typename VectorType::GlobalOrdinalType* indices,
                     const typename VectorType::ScalarType* coefs,
                     LockingVector<VectorType>& vec)
{
  vec.sum_in(num_indices, indices, coefs);
}
#endif

//------------------------------------------------------------
//Compute the update of a vector with the sum of two scaled vectors where:
//
// w = alpha*x + beta*y
//
// x,y - input vectors
//
// alpha,beta - scalars applied to x and y respectively
//
// w - output vector
//
template<typename VectorType>
void
  waxpby(typename VectorType::ScalarType alpha, const VectorType& x,
         typename VectorType::ScalarType beta, const VectorType& y,
         VectorType& w)
{
  typedef typename VectorType::ScalarType ScalarType;

#ifdef MINIFE_DEBUG_OPENMP
  std::cout << "Starting WAXPBY..." << std::endl;
#endif

#ifdef MINIFE_DEBUG
  if (y.local_size < x.local_size || w.local_size < x.local_size) {
    std::cerr << "miniFE::waxpby ERROR, y and w must be at least as long as x." << std::endl;
    return;
  }
#endif

  const int n = x.coefs.size();
  const ScalarType*  xcoefs = &x.coefs[0];
  const ScalarType*  ycoefs = &y.coefs[0];
        ScalarType*  wcoefs = &w.coefs[0];

  if(beta == 0.0) {
	if(alpha == 1.0) {
  		#pragma omp target teams distribute parallel for simd
  		for(int i=0; i<n; ++i) {
    			wcoefs[i] = xcoefs[i];
  		}
  	} else {
  		#pragma omp target teams distribute parallel for simd
  		for(int i=0; i<n; ++i) {
    			wcoefs[i] = alpha * xcoefs[i];
  		}
  	}
  } else {
	if(alpha == 1.0) {
  		#pragma omp target teams distribute parallel for simd
  		for(int i=0; i<n; ++i) {
    			wcoefs[i] = xcoefs[i] + beta * ycoefs[i];
  		}
  	} else {
//  		#pragma omp target teams distribute parallel for simd
		#pragma omp simd
  		for(int i=0; i<n; ++i) {
    			wcoefs[i] = alpha * xcoefs[i] + beta * ycoefs[i];
  		}
  	}
  }

#ifdef MINIFE_DEBUG_OPENMP
  std::cout << "Finished WAXPBY." << std::endl;
#endif
}

template<typename VectorType>
void
  daxpby(const MINIFE_SCALAR alpha, 
	const VectorType& x,
	const MINIFE_SCALAR beta, 
	VectorType& y)
{

  const MINIFE_LOCAL_ORDINAL n = MINIFE_MIN(x.coefs.size(), y.coefs.size());
  const MINIFE_SCALAR*  xcoefs = &x.coefs[0];
        MINIFE_SCALAR*  ycoefs = &y.coefs[0];

  if(alpha == 1.0 && beta == 1.0) {
  	  #pragma omp target teams distribute parallel for simd
	  for(int i = 0; i < n; ++i) {
	    ycoefs[i] += xcoefs[i];
  	  }
  } else if (beta == 1.0) {
  	  #pragma omp target teams distribute parallel for simd
	  for(int i = 0; i < n; ++i) {
	    ycoefs[i] += alpha * xcoefs[i];
  	  }
  } else if (alpha == 1.0) {
  	  #pragma omp target teams distribute parallel for simd
	  for(int i = 0; i < n; ++i) {
	    ycoefs[i] = xcoefs[i] + beta * ycoefs[i];
  	  }
  } else if (beta == 0.0) {
  	  #pragma omp target teams distribute parallel for simd
	  for(int i = 0; i < n; ++i) {
	    ycoefs[i] = alpha * xcoefs[i];
  	  }
  } else {
  	  #pragma omp target teams distribute parallel for simd
	  for(int i = 0; i < n; ++i) {
	    ycoefs[i] = alpha * xcoefs[i] + beta * ycoefs[i];
  	  }
  }

}

//-----------------------------------------------------------
//Compute the dot product of two vectors where:
//
// x,y - input vectors
//
// result - return-value
//
template<typename Vector>
typename TypeTraits<typename Vector::ScalarType>::magnitude_type
  dot(const Vector& x,
      const Vector& y)
{
  const MINIFE_LOCAL_ORDINAL n = x.coefs.size();

  typedef typename Vector::ScalarType Scalar;
  typedef typename TypeTraits<typename Vector::ScalarType>::magnitude_type magnitude;

  const Scalar*  xcoefs = &x.coefs[0];
  const Scalar*  ycoefs = &y.coefs[0];
  MINIFE_SCALAR result = 0;

  //#pragma omp target teams distribute parallel for reduction(+:result) \
	map(tofrom:result) num_teams(512)

  #pragma omp target data map(tofrom: result)
  {
  #pragma omp target teams distribute parallel for reduction(+:result) num_teams(512)
  for(int i=0; i<n; ++i) {
    result += xcoefs[i] * ycoefs[i];
  }
  }

#ifdef HAVE_MPI
  magnitude local_dot = result, global_dot = 0;
  MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
  MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);
  return global_dot;
#else
  return result;
#endif
}

template<typename Vector>
typename TypeTraits<typename Vector::ScalarType>::magnitude_type
  dot_r2(const Vector& x)
{
#ifdef MINIFE_DEBUG_OPENMP
 	int myrank;
	MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
	std::cout << "[" << myrank << "] Starting dot..." << std::endl;
#endif

  const MINIFE_LOCAL_ORDINAL n = x.coefs.size();

#ifdef MINIFE_DEBUG
  if (y.local_size < n) {
    std::cerr << "miniFE::dot ERROR, y must be at least as long as x."<<std::endl;
    n = y.local_size;
  }
#endif

  typedef typename Vector::ScalarType Scalar;
  typedef typename TypeTraits<typename Vector::ScalarType>::magnitude_type magnitude;

  const MINIFE_SCALAR*  xcoefs = &x.coefs[0];
  MINIFE_SCALAR result = 0;

  //#pragma omp target teams distribute parallel for reduction(+:result) \
	map(tofrom: result) num_teams(512)
  #pragma omp target data map(tofrom: result)
  {
  #pragma omp target teams distribute parallel for reduction(+:result) num_teams(512)
  for(int i=0; i<n; ++i) {
    result += xcoefs[i] * xcoefs[i];
  }
  }

#ifdef HAVE_MPI
  magnitude local_dot = result, global_dot = 0;
  MPI_Datatype mpi_dtype = TypeTraits<magnitude>::mpi_type();  
  MPI_Allreduce(&local_dot, &global_dot, 1, mpi_dtype, MPI_SUM, MPI_COMM_WORLD);

#ifdef MINIFE_DEBUG_OPENMP
 	std::cout << "[" << myrank << "] Completed dot." << std::endl;
#endif

  return global_dot;
#else
#ifdef MINIFE_DEBUG_OPENMP
 	std::cout << "[" << myrank << "] Completed dot." << std::endl;
#endif
  return result;
#endif
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 118/138: perform_element_loop.hpp
// RELATIVE PATH: src/perform_element_loop.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _perform_element_loop_hpp_
#define _perform_element_loop_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <BoxIterator.hpp>
#include <simple_mesh_description.hpp>
#include <SparseMatrix_functions.hpp>
#include <box_utils.hpp>
#include <Hex8_box_utils.hpp>
#include <Hex8_ElemData.hpp>

#ifdef _OPENMP
#include <omp.h>
#endif

//#include "advisor-annotate.h"

namespace miniFE {

template<typename GlobalOrdinal,
         typename MatrixType, typename VectorType>
void
perform_element_loop(const simple_mesh_description<GlobalOrdinal>& mesh,
                     const Box& local_elem_box,
                     MatrixType& A, VectorType& b,
                     Parameters& /*params*/)
{
  typedef typename MatrixType::ScalarType Scalar;

  int global_elems_x = mesh.global_box[0][1];
  int global_elems_y = mesh.global_box[1][1];
  int global_elems_z = mesh.global_box[2][1];

  //We will iterate the local-element-box (local portion of the mesh), and
  //get element-IDs in preparation for later assembling the FE operators
  //into the global sparse linear-system.

  GlobalOrdinal num_elems = get_num_ids<GlobalOrdinal>(local_elem_box);
  std::vector<GlobalOrdinal> elemIDs(num_elems);

  BoxIterator iter = BoxIterator::begin(local_elem_box);
  BoxIterator end  = BoxIterator::end(local_elem_box);

  for(size_t i=0; iter != end; ++iter, ++i) {
    elemIDs[i] = get_id<GlobalOrdinal>(global_elems_x, global_elems_y, global_elems_z,
                                       iter.x, iter.y, iter.z);
  }

  timer_type t_gn = 0, t_ce = 0, t_si = 0;
  timer_type t0 = 0;

  const MINIFE_GLOBAL_ORDINAL elemID_size = elemIDs.size();

  #pragma omp parallel for shared (elemIDs)
  for(MINIFE_GLOBAL_ORDINAL i=0; i < elemID_size; ++i) {
    ElemData<GlobalOrdinal,Scalar> elem_data;
    compute_gradient_values(elem_data.grad_vals);

    get_elem_nodes_and_coords(mesh, elemIDs[i], elem_data);
    compute_element_matrix_and_vector(elem_data);
    sum_into_global_linear_system(elem_data, A, b);
  }

}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 119/138: simple_mesh_description.hpp
// RELATIVE PATH: src/simple_mesh_description.hpp
////////////////////////////////////////////////////////////////////////////////


#ifndef _simple_mesh_description_hpp_
#define _simple_mesh_description_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <utils.hpp>
#include <set>
#include <map>

namespace miniFE {

template<typename GlobalOrdinal>
class simple_mesh_description {
public:
  simple_mesh_description(const Box& global_box_in, const Box& local_box_in)
  {
   Box local_node_box;
    for(int i=0; i<3; ++i) {
      global_box[i][0] = global_box_in[i][0];
      global_box[i][1] = global_box_in[i][1];
      local_box[i][0] = local_box_in[i][0];
      local_box[i][1] = local_box_in[i][1];
      local_node_box[i][0] = local_box_in[i][0];
      local_node_box[i][1] = local_box_in[i][1];
      //num-owned-nodes == num-elems+1 in this dimension if the elem box is not empty
      //and we are at the high end of the global range in that dimension:
      if (local_box_in[i][1] > local_box_in[i][0] && local_box_in[i][1] == global_box[i][1]) local_node_box[i][1] += 1;
    }

    int max_node_x = global_box[0][1]+1;
    int max_node_y = global_box[1][1]+1;
    int max_node_z = global_box[2][1]+1;
    create_map_id_to_row(max_node_x, max_node_y, max_node_z, local_node_box,
                         map_ids_to_rows);

    //As described in analytic_soln.hpp,
    //we will impose a 0 boundary-condition on faces x=0, y=0, z=0, y=1, z=1
    //we will impose a 1 boundary-condition on face x=1

#ifdef MINIFE_DEBUG
std::cout<<std::endl;
#endif
    const int X=0;
    const int Y=1;
    const int Z=2;

    const int x1 = max_node_x - 1;
    const int y1 = max_node_y - 1;
    const int z1 = max_node_z - 1;

    //if we're on the x=0 face:
    if (global_box[X][0] == local_box[X][0]) {
      int miny = local_node_box[Y][0];
      int minz = local_node_box[Z][0];
      int maxy = local_node_box[Y][1];
      int maxz = local_node_box[Z][1];
      //expand y and z dimensions to include ghost layer
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[Y][1] < max_node_y) ++maxy;
      if (local_node_box[Z][1] < max_node_z) ++maxz;

      for(int iz=minz; iz<maxz; ++iz) {
        for(int iy=miny; iy<maxy; ++iy) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             0, iy, iz);
#ifdef MINIFE_DEBUG
std::cout<<"x=0 BC, node "<<nodeID<<", (0,"<<iy<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the y=0 face:
    if (global_box[Y][0] == local_box[Y][0]) {
      int minx = local_node_box[X][0];
      int minz = local_node_box[Z][0];
      int maxx = local_node_box[X][1];
      int maxz = local_node_box[Z][1];
      //expand x and z dimensions to include ghost layer
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[X][1] < max_node_x) ++maxx;
      if (local_node_box[Z][1] < max_node_z) ++maxz;

      for(int iz=minz; iz<maxz; ++iz) {
        for(int ix=minx; ix<maxx; ++ix) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, 0, iz);
#ifdef MINIFE_DEBUG
std::cout<<"y=0 BC, node "<<nodeID<<", ("<<ix<<",0,"<<iz<<")"<<std::endl;
#endif
          GlobalOrdinal row = map_id_to_row(nodeID);
          if (row < 0) {
            std::cout<<"on the y==0 face (ix="<<ix<<", iz="<<iz<<"), ERROR: found negative row ("<<row<<") for nodeID="<<nodeID<<std::endl;
          }
          bc_rows_0.insert(row);
        }
      }
    }

    //if we're on the z=0 face:
    if (global_box[Z][0] == local_box[Z][0]) {
      int minx = local_node_box[X][0];
      int miny = local_node_box[Y][0];
      int maxx = local_node_box[X][1];
      int maxy = local_node_box[Y][1];
      //expand x and y dimensions to include ghost layer
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[X][1] < max_node_x) ++maxx;
      if (local_node_box[Y][1] < max_node_y) ++maxy;

      for(int iy=miny; iy<maxy; ++iy) {
        for(int ix=minx; ix<maxx; ++ix) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, iy, 0);
#ifdef MINIFE_DEBUG
std::cout<<"z=0 BC, node "<<nodeID<<", ("<<ix<<","<<iy<<",0)"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the x=1 face:
    if (global_box[X][1] == local_box[X][1]) {
      int minz = local_node_box[Z][0];
      int miny = local_node_box[Y][0];
      int maxz = local_node_box[Z][1];
      int maxy = local_node_box[Y][1];
      //expand z and y dimensions to include ghost layer
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[Z][1] < max_node_z) ++maxz;
      if (local_node_box[Y][1] < max_node_y) ++maxy;

      for(int iy=miny; iy<maxy; ++iy) {
        for(int iz=minz; iz<maxz; ++iz) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             x1, iy, iz);
          GlobalOrdinal row = map_id_to_row(nodeID);
#ifdef MINIFE_DEBUG
std::cout<<"x=1 BC, node "<<nodeID<<", row "<<row<<", ("<<x1<<","<<iy<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_1.insert(row);
        }
      }
    }

    //if we're on the y=1 face:
    if (global_box[Y][1] == local_box[Y][1]) {
      int minz = local_node_box[Z][0];
      int minx = local_node_box[X][0];
      int maxz = local_node_box[Z][1];
      int maxx = local_node_box[X][1];
      //expand z and x dimensions to include ghost layer
      if (local_node_box[Z][0] > 0) --minz;
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Z][1] < max_node_z) ++maxz;
      if (local_node_box[X][1] < max_node_x) ++maxx;

      for(int ix=minx; ix<maxx; ++ix) {
        for(int iz=minz; iz<maxz; ++iz) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, y1, iz);
#ifdef MINIFE_DEBUG
std::cout<<"y=1 BC, node "<<nodeID<<", ("<<ix<<","<<y1<<","<<iz<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

    //if we're on the z=1 face:
    if (global_box[Z][1] == local_box[Z][1]) {
      int miny = local_node_box[Y][0];
      int minx = local_node_box[X][0];
      int maxy = local_node_box[Y][1];
      int maxx = local_node_box[X][1];
      //expand x and y dimensions to include ghost layer
      if (local_node_box[Y][0] > 0) --miny;
      if (local_node_box[X][0] > 0) --minx;
      if (local_node_box[Y][1] < max_node_y) ++maxy;
      if (local_node_box[X][1] < max_node_x) ++maxx;

      for(int ix=minx; ix<maxx; ++ix) {
        for(int iy=miny; iy<maxy; ++iy) {
          GlobalOrdinal nodeID = get_id<GlobalOrdinal>(max_node_x, max_node_y, max_node_z,
             ix, iy, z1);
#ifdef MINIFE_DEBUG
std::cout<<"z=1 BC, node "<<nodeID<<", ("<<ix<<","<<iy<<","<<z1<<")"<<std::endl;
#endif
          bc_rows_0.insert(map_id_to_row(nodeID));
        }
      }
    }

  }

  GlobalOrdinal map_id_to_row(const GlobalOrdinal& id) const
  {
    return find_row_for_id(id, map_ids_to_rows);
  }

  GlobalOrdinal max_row_in_map() const {
    if (map_ids_to_rows.empty()) return 0;
    typename std::map<GlobalOrdinal,GlobalOrdinal>::const_iterator mend = map_ids_to_rows.end();
    --mend;
    return mend->second;
  }
  std::set<GlobalOrdinal> bc_rows_0;
  std::set<GlobalOrdinal> bc_rows_1;
  std::map<GlobalOrdinal,GlobalOrdinal> map_ids_to_rows;
  Box global_box;
  Box local_box;
};//class simple_mesh_description

}//namespace miniFE

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 120/138: time_kernels.hpp
// RELATIVE PATH: src/time_kernels.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _time_kernels_hpp_
#define _time_kernels_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cmath>

#include <Vector_functions.hpp>
#include <mytimer.hpp>

#ifdef MINIFE_HAVE_CUDA
#include <cuda.h>
#endif

namespace miniFE {

template<typename OperatorType,
         typename VectorType,
         typename Matvec>
void
time_kernels(OperatorType& A,
             const VectorType& b,
             VectorType& x,
             Matvec matvec,
             typename OperatorType::LocalOrdinalType max_iter,
             typename OperatorType::ScalarType& xdotp,
             timer_type* my_kern_times)
{
  typedef typename OperatorType::ScalarType ScalarType;
  typedef typename OperatorType::LocalOrdinalType OrdinalType;
  typedef typename TypeTraits<ScalarType>::magnitude_type magnitude_type;

  timer_type t0 = 0, tWAXPY = 0, tDOT = 0, tMATVEC = 0;

  int myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (!A.has_local_indices) {
    std::cerr << "miniFE::time_kernels ERROR, A.has_local_indices is false, needs to be true. This probably means "
       << "miniFE::make_local_matrix(A) was not called prior to calling miniFE::time_kernels."
       << std::endl;
    return;
  }

  OrdinalType nrows = A.rows.size();
  OrdinalType ncols = A.num_cols;

  VectorType p(0, ncols, b.compute_node);

  ScalarType one = 1.0;
  ScalarType zero = 0.0;

  typedef typename VectorType::ComputeNodeType ComputeNodeType;
  ComputeNodeType& compute_node = x.compute_node;

  //The following lines that create and initialize buffers are no-ops in many
  //cases, but perform actual allocations and copies if a off-cpu device such as
  //a GPU is being used by compute_node.

  //Do any required allocations for buffers that will be needed during CG:
  ScalarType* d_x = compute_node.get_buffer(&x.coefs[0], x.coefs.size());
  ScalarType* d_p = compute_node.get_buffer(&p.coefs[0], p.coefs.size());
  ScalarType* d_b = compute_node.get_buffer(&b.coefs[0], b.coefs.size());
  OrdinalType* d_Arowoff = compute_node.get_buffer(&A.row_offsets[0], A.row_offsets.size());
  OrdinalType* d_Acols   = compute_node.get_buffer(&A.packed_cols[0], A.packed_cols.size());
  ScalarType* d_Acoefs  = compute_node.get_buffer(&A.packed_coefs[0], A.packed_coefs.size());

  //Copy data to buffers that need to be initialized from input data:
  compute_node.copy_to_buffer(&x.coefs[0], x.coefs.size(), d_x);
  compute_node.copy_to_buffer(&b.coefs[0], b.coefs.size(), d_b);
  compute_node.copy_to_buffer(&A.row_offsets[0], A.row_offsets.size(), d_Arowoff);
  compute_node.copy_to_buffer(&A.packed_cols[0], A.packed_cols.size(), d_Acols);
  compute_node.copy_to_buffer(&A.packed_coefs[0], A.packed_coefs.size(), d_Acoefs);

  TICK();
  for(OrdinalType i=0; i<max_iter; ++i) {
    waxpby(one, x, zero, x, p);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tWAXPY);

  TICK();
  for(OrdinalType i=0; i<max_iter; ++i) {
    matvec(A, p, x);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tMATVEC);

  TICK();
  xdotp = 0;
  for(OrdinalType i=0; i<max_iter; ++i) {
    xdotp += dot(x, p);
  }
#ifdef MINIFE_HAVE_CUDA
  cudaThreadSynchronize();
#endif
  TOCK(tDOT);

  my_kern_times[WAXPY] = tWAXPY;
  my_kern_times[DOT] = tDOT;
  my_kern_times[MATVEC] = tMATVEC;
  my_kern_times[TOTAL] = 0;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 121/138: Box.hpp
// RELATIVE PATH: utils/Box.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _Box_hpp_
#define _Box_hpp_

/**
  * a 'Box' is 3 pairs of ints, where each pair specifies a lower
  * and upper bound for one of the 3 spatial dimensions.
  *
  * This struct stores the 3 pairs as a simple array of 6 ints,
  * but defines the bracket operator so that it can be referenced
  * using 2-dimensional array notation like this:
  * int xmin = box[0][0]; int xmax = box[0][1];
  * int ymin = box[1][0]; int ymax = box[1][1];
  * int zmin = box[2][0]; int zmax = box[2][1];
 */
struct Box {
  int ranges[6];
#ifdef __CUDACC__
__host__ __device__ __inline__
#endif
  int* operator[](int xyz) { return &ranges[xyz*2]; }
#ifdef __CUDACC__
__host__ __device__ __inline__
#endif
  const int* operator[](int xyz) const { return &ranges[xyz*2]; }
};

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 122/138: BoxIterator.hpp
// RELATIVE PATH: utils/BoxIterator.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _BoxTraverser_hpp_
#define _BoxTraverser_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

namespace miniFE {

/** Class for traversing a 3-dimensional 'box' of indices.

  //One way to traverse a 'box[3][2]' is to use a triply-nested for-loop:
  for(int z=box[2][0]; z<box[2][1]; ++z) {
    for(int y=box[1][0]; y<box[1][1]; ++y) {
      for(int x=box[0][0]; x<box[0][1]; ++x) {
        ...
      }
    }
  }

  //Another way is to use this BoxIterator class, like so:
  //BoxIterator iter = BoxIterator::begin(box);
  //BoxIterator end = BoxIterator::end(box);
  for(; iter != end; ++iter) {
    int x = iter.x;
    int y = iter.y;
    int z = iter.z;
    ...
  }
*/
class BoxIterator {
public:
  ~BoxIterator(){}

  static BoxIterator begin(const Box& box)
  {
    return BoxIterator(box);
  }

  static BoxIterator end(const Box& box)
  {
    return BoxIterator(box, true/*at_end==true*/);
  }

  BoxIterator& operator=(const BoxIterator& src)
  {
    box_[0][0] = src.box_[0][0]; box_[0][1] = src.box_[0][1];
    box_[1][0] = src.box_[1][0]; box_[1][1] = src.box_[1][1];
    box_[2][0] = src.box_[2][0]; box_[2][1] = src.box_[2][1];
    x = src.x;
    y = src.y;
    z = src.z;
    return *this;
  }

  BoxIterator& operator++()
  {
    ++x;
    if (x >= box_[0][1]) {
      x = box_[0][0];
      ++y;
      if (y >= box_[1][1]) {
        y = box_[1][0];
        ++z;
        if (z >= box_[2][1]) {
          z = box_[2][1];
          y = box_[1][1];
          x = box_[0][1];
        }
      }
    }
    return *this;
  }

  BoxIterator operator++(int)
  {
    BoxIterator temp = *this;
    ++(*this);
    return temp;
  }

  bool operator==(const BoxIterator& rhs) const
  {
    return x == rhs.x && y == rhs.y && z == rhs.z;
  }

  bool operator!=(const BoxIterator& rhs) const
  {
    return !(this->operator==(rhs));
  }

  int x;
  int y;
  int z;

private:
  BoxIterator(const Box& box, bool at_end = false)
   : x(box[0][0]),
     y(box[1][0]),
     z(box[2][0]),
     box_()
  {
    box_[0][0] = box[0][0]; box_[0][1] = box[0][1];
    box_[1][0] = box[1][0]; box_[1][1] = box[1][1];
    box_[2][0] = box[2][0]; box_[2][1] = box[2][1];
    if (at_end) {
      x = box[0][1];
      y = box[1][1];
      z = box[2][1];
    }
  }

  Box box_;
};//class BoxTraverser

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 123/138: BoxPartition.cpp
// RELATIVE PATH: utils/BoxPartition.cpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <stdio.h>
#include <stdlib.h>

#include <Box.hpp>
#include <BoxPartition.hpp>

/*--------------------------------------------------------------------*/

static int box_map_local_entry( const Box& box ,
                                const int ghost ,
                                int local_x ,
                                int local_y ,
                                int local_z )
{
  const int nx = 2 * ghost + box[0][1] - box[0][0] ;
  const int ny = 2 * ghost + box[1][1] - box[1][0] ;
  const int nz = 2 * ghost + box[2][1] - box[2][0] ;
  int result = -1 ;

  local_x += ghost ;
  local_y += ghost ;
  local_z += ghost ;

  if ( 0 <= local_x && local_x < nx &&
       0 <= local_y && local_y < ny &&
       0 <= local_z && local_z < nz ) {

    result = local_z * ny * nx + local_y * nx + local_x ;
  }
  return result ;
}

int box_map_local( const Box& box_local,
                   const int ghost ,
                   const int box_local_map[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z )
{
  int result = box_map_local_entry(box_local,ghost,local_x,local_y,local_z);

  if ( 0 <= result ) {
    result = box_local_map[ result ];
  }

  return result ;
}

/*--------------------------------------------------------------------*/
/* Recursively split a box into into (up-ip) sub-boxes */

void box_partition( int ip , int up , int axis ,
                    const Box& box,
                    Box* p_box )
{
  const int np = up - ip ;
  if ( 1 == np ) {
    p_box[ip][0][0] = box[0][0] ; p_box[ip][0][1] = box[0][1] ;
    p_box[ip][1][0] = box[1][0] ; p_box[ip][1][1] = box[1][1] ;
    p_box[ip][2][0] = box[2][0] ; p_box[ip][2][1] = box[2][1] ;
  }
  else {
    const int n = box[ axis ][1] - box[ axis ][0] ;
    const int np_low = np / 2 ;  /* Rounded down */
    const int np_upp = np - np_low ;

    const int n_upp = (int) (((double) n) * ( ((double)np_upp) / ((double)np)));
    const int n_low = n - n_upp ;
    const int next_axis = ( axis + 2 ) % 3 ;

    if ( np_low ) { /* P = [ip,ip+np_low) */
      Box dbox ;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      dbox[ axis ][1] = dbox[ axis ][0] + n_low ;

      box_partition( ip, ip + np_low, next_axis, dbox, p_box );
    }

    if ( np_upp ) { /* P = [ip+np_low,ip+np_low+np_upp) */
      Box dbox;
      dbox[0][0] = box[0][0] ; dbox[0][1] = box[0][1] ;
      dbox[1][0] = box[1][0] ; dbox[1][1] = box[1][1] ;
      dbox[2][0] = box[2][0] ; dbox[2][1] = box[2][1] ;

      ip += np_low ;
      dbox[ axis ][0] += n_low ;
      dbox[ axis ][1]  = dbox[ axis ][0] + n_upp ;

      box_partition( ip, ip + np_upp, next_axis, dbox, p_box );
    }
  }
}

/*--------------------------------------------------------------------*/

static int box_disjoint( const Box& a , const Box& b)
{
  return a[0][1] <= b[0][0] || b[0][1] <= a[0][0] ||
         a[1][1] <= b[1][0] || b[1][1] <= a[1][0] ||
         a[2][1] <= b[2][0] || b[2][1] <= a[2][0] ;
}

static void resize_int( int ** a , int * allocLen , int newLen )
{
  int k = 32;
  while ( k < newLen ) { k <<= 1 ; }
  if ( NULL == *a )
    { *a = (int*)malloc( sizeof(int)*(*allocLen = k) ); }
  else if ( *allocLen < k ) 
    { *a = (int*)realloc(*a , sizeof(int)*(*allocLen = k)); }
}

static void box_partition_maps( 
  const int np ,
  const int my_p ,
  const Box* pbox,
  const int ghost ,
  int ** map_local_id ,
  int ** map_recv_pc ,
  int ** map_send_pc ,
  int ** map_send_id )
{
  const Box& my_box = pbox[my_p] ;

  const int my_ix = my_box[0][0] ;
  const int my_iy = my_box[1][0] ;
  const int my_iz = my_box[2][0] ;
  const int my_nx = my_box[0][1] - my_box[0][0] ;
  const int my_ny = my_box[1][1] - my_box[1][0] ;
  const int my_nz = my_box[2][1] - my_box[2][0] ;

  const int my_use_nx = 2 * ghost + my_nx ;
  const int my_use_ny = 2 * ghost + my_ny ;
  const int my_use_nz = 2 * ghost + my_nz ;

  const int id_length = my_use_nx * my_use_ny * my_use_nz ;

  int * local_id  = (int *) malloc( id_length * sizeof(int) );
  int * recv_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );
  int * send_pc   = (int *) malloc( ( np + 1 ) * sizeof(int) );

  int * send_id  = NULL ;
  int   send_id_size = 0 ;

  int iLocal , iSend ;
  int i ;

  Box my_use_box;

  my_use_box[0][0] = my_box[0][0] - ghost ;
  my_use_box[0][1] = my_box[0][1] + ghost ;
  my_use_box[1][0] = my_box[1][0] - ghost ;
  my_use_box[1][1] = my_box[1][1] + ghost ;
  my_use_box[2][0] = my_box[2][0] - ghost ;
  my_use_box[2][1] = my_box[2][1] + ghost ;

  for ( i = 0 ; i < id_length ; ++i ) { local_id[i] = -1 ; }

  iSend = 0 ;
  iLocal = 0 ;

  /* The vector space is partitioned by processors */

  for ( i = 0 ; i < np ; ++i ) {
    const int ip = ( i + my_p ) % np ;
    recv_pc[i] = iLocal ;
    send_pc[i] = iSend ;

    if ( ! box_disjoint( my_use_box , pbox[ip] ) ) {
      const int p_ix = pbox[ip][0][0] ;
      const int p_iy = pbox[ip][1][0] ;
      const int p_iz = pbox[ip][2][0] ;
      const int p_ex = pbox[ip][0][1] ;
      const int p_ey = pbox[ip][1][1] ;
      const int p_ez = pbox[ip][2][1] ;

      int local_x , local_y , local_z ;

      /* Run the span of global cells that my processor uses */

      for ( local_z = -ghost ; local_z < my_nz + ghost ; ++local_z ) {
      for ( local_y = -ghost ; local_y < my_ny + ghost ; ++local_y ) {
      for ( local_x = -ghost ; local_x < my_nx + ghost ; ++local_x ) {

        const int global_z = local_z + my_iz ;
        const int global_y = local_y + my_iy ;
        const int global_x = local_x + my_ix ;

        const int entry = 
          box_map_local_entry(my_box,ghost,local_x,local_y,local_z);

        if ( entry < 0 ) { abort(); }

        if ( p_iz <= global_z && global_z < p_ez &&
             p_iy <= global_y && global_y < p_ey &&
             p_ix <= global_x && global_x < p_ex ) {

          /* This ordinal is owned by processor 'ip' */

          local_id[ entry ] = iLocal++ ;

#if defined(DEBUG_PRINT)
if ( my_p != ip ) {
  fprintf(stdout,"  (%d,%d,%d) : P%d recv at local %d from P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }

        /* If in my ownership and used by the other processor */
        if ( my_p != ip &&
             /* In my ownership: */
             ( 0 <= local_z && local_z < my_nz &&
               0 <= local_y && local_y < my_ny &&
               0 <= local_x && local_x < my_nx ) &&
             /* In other processors usage: */
             ( p_iz - ghost <= global_z && global_z < p_ez + ghost &&
               p_iy - ghost <= global_y && global_y < p_ey + ghost &&
               p_ix - ghost <= global_x && global_x < p_ex + ghost ) ) {

          resize_int( & send_id , & send_id_size , (iSend + 1) );
          send_id[ iSend ] = local_id[ entry ] ;
          ++iSend ;

#if defined(DEBUG_PRINT)
{
  fprintf(stdout,"  (%d,%d,%d) : P%d send at local %d to P%d\n",
                  global_x,global_y,global_z,my_p,local_id[entry],ip);
  fflush(stdout);
}
#endif
        }
      }
    }
    }
    }
  }
  recv_pc[np] = iLocal ;
  send_pc[np] = iSend ;

  *map_local_id  = local_id ;
  *map_recv_pc   = recv_pc ;
  *map_send_pc   = send_pc ;
  *map_send_id   = send_id ;
}

void box_partition_rcb( const int np , 
                        const int my_p ,
                        const Box& root_box,
                        const int ghost ,
                        Box** pbox,
                        int ** map_local_id ,
                        int ** map_recv_pc ,
                        int ** map_send_pc ,
                        int ** map_send_id )
{
  *pbox = new Box[ np ];

  box_partition( 0 , np , 2 , root_box , *pbox );

  box_partition_maps( np , my_p , *pbox , ghost ,
                      map_local_id , map_recv_pc , 
                      map_send_pc , map_send_id );
}

/*--------------------------------------------------------------------*/

#ifdef UNIT_TEST

static int box_contain( const Box& a , const Box& b )
{
  return a[0][0] <= b[0][0] && b[0][1] <= a[0][1] &&
         a[1][0] <= b[1][0] && b[1][1] <= a[1][1] &&
         a[2][0] <= b[2][0] && b[2][1] <= a[2][1] ;
}

static void box_print( FILE * fp , const Box& a )
{
  fprintf(fp,"{ [ %d , %d ) , [ %d , %d ) , [ %d , %d ) }",
                a[0][0] , a[0][1] ,  
                a[1][0] , a[1][1] ,  
                a[2][0] , a[2][1] );
}

static void test_box( const Box& box , const int np )
{
  const int ncell_box = box[0][1] * box[1][1] * box[2][1] ;
  int ncell_total = 0 ;
  int ncell_min = ncell_box ;
  int ncell_max = 0 ;
  std::vector<Box> pbox(np);
  int i , j ;

  box_partition( 0 , np , 2 , box , &pbox[0] );

  for ( i = 0 ; i < np ; ++i ) {
    const int ncell = ( pbox[i][0][1] - pbox[i][0][0] ) *
                      ( pbox[i][1][1] - pbox[i][1][0] ) *
                      ( pbox[i][2][1] - pbox[i][2][0] );

    if ( ! box_contain( box , pbox[i] ) ) {
      fprintf(stdout,"  OUT OF BOUNDS pbox[%d/%d] = ",i,np);
      box_print(stdout,pbox[i]);
      fprintf(stdout,"\n");
      abort();
    }

    for ( j = i + 1 ; j < np ; ++j ) {
      if ( ! box_disjoint( pbox[i] , pbox[j] ) ) {
        fprintf(stdout,"  NOT DISJOINT pbox[%d/%d] = ",i,np);
        box_print(stdout, pbox[i]);
        fprintf(stdout,"\n");
        fprintf(stdout,"               pbox[%d/%d] = ",j,np);
        box_print(stdout, pbox[j]);
        fprintf(stdout,"\n");
        abort();
      }
    }
    ncell_total += ncell ;

    if ( ncell_max < ncell ) { ncell_max = ncell ; }
    if ( ncell < ncell_min ) { ncell_min = ncell ; }
  }

  if ( ncell_total != ncell_box ) {
    fprintf(stdout,"  WRONG CELL COUNT NP = %d\n",np);
    abort();
  }
  fprintf(stdout,"NP = %d, total = %d, avg = %d, min = %d, max = %d\n",
          np,ncell_box,ncell_box/np,ncell_min,ncell_max);
}

/*--------------------------------------------------------------------*/

static void test_maps( const Box& root_box , const int np )
{
  const int ghost = 1 ;
  const int nx_global = root_box[0][1] - root_box[0][0] ;
  const int ny_global = root_box[1][1] - root_box[1][0] ;
  int ieq , i , j ;
  std::vector<Box> pbox(np);
  int **local_values ;
  int **map_local_id ;
  int **map_recv_pc ;
  int **map_send_pc ;
  int **map_send_id ;

  box_partition( 0 , np , 2 , root_box , &pbox[0] );

  local_values = (int **) malloc( sizeof(int*) * np );
  map_local_id = (int **) malloc( sizeof(int*) * np );
  map_recv_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_pc  = (int **) malloc( sizeof(int*) * np );
  map_send_id  = (int **) malloc( sizeof(int*) * np );

  /* Set each local value to the global equation number */

  for ( ieq = i = 0 ; i < np ; ++i ) {
    const Box& mybox = pbox[i] ;
    const int nx = mybox[0][1] - mybox[0][0] ;
    const int ny = mybox[1][1] - mybox[1][0] ;
    const int nz = mybox[2][1] - mybox[2][0] ;
    int ix , iy , iz ;

    /* Generate the partition maps for this rank */
    box_partition_maps( np , i , &pbox[0] , ghost ,
                        & map_local_id[i] , & map_recv_pc[i] , 
                        & map_send_pc[i] , & map_send_id[i] );

    local_values[i] = (int *) malloc( sizeof(int) * map_recv_pc[i][np] );

    for ( iz = -ghost ; iz < nz + ghost ; ++iz ) {
    for ( iy = -ghost ; iy < ny + ghost ; ++iy ) {
    for ( ix = -ghost ; ix < nx + ghost ; ++ix ) {
      const int ieq = box_map_local(mybox,ghost,map_local_id[i],ix,iy,iz);

      if ( 0 <= ieq ) {
        const int ix_global = ix + mybox[0][0] ;
        const int iy_global = iy + mybox[1][0] ;
        const int iz_global = iz + mybox[2][0] ;

        if ( root_box[0][0] <= ix_global && ix_global < root_box[0][1] &&
             root_box[1][0] <= iy_global && iy_global < root_box[1][1] &&
             root_box[2][0] <= iz_global && iz_global < root_box[2][1] ) {

          local_values[i][ ieq ] = ix_global +
                                   iy_global * nx_global +
                                   iz_global * nx_global * ny_global ;
        }
        else {
          local_values[i][ ieq ] = -1 ;
        }
      }
    }
    }
    }
  }

  /* Pair-wise compare the local values */
  /* i  == receiving processor rank */
  /* ip == sending   processor rank */
  /* j  == receiving processor data entry for message from 'ip' */
  /* jp == sending   processor data entry for message to   'i' */

  for ( i = 0 ; i < np ; ++i ) {
    for ( j = 1 ; j < np ; ++j ) {
      const int ip = ( i + j ) % np ;
      const int jp = ( i + np - ip ) % np ;
      const int nrecv = map_recv_pc[i] [j+1]  - map_recv_pc[i] [j] ;
      const int nsend = map_send_pc[ip][jp+1] - map_send_pc[ip][jp] ;
      int k ;
      if ( nrecv != nsend ) {
        fprintf(stderr,"P%d recv %d from P%d\n",i,nrecv,ip);
        fprintf(stderr,"P%d send %d to   P%d\n",ip,nsend,i);
        abort();
      }
      for ( k = 0 ; k < nrecv ; ++k ) {
        const int irecv = map_recv_pc[i][j] + k ;
        const int isend = map_send_pc[ip][jp] + k ;
        const int val_irecv = local_values[i][irecv] ;
        const int val_isend = local_values[ip][ map_send_id[ip][isend] ] ;
        if ( val_irecv != val_isend ) {
          fprintf(stderr,"P%d recv[%d] = %d , from P%d\n",i,k,val_irecv,ip);
          fprintf(stderr,"P%d send[%d] = %d , to   P%d\n",ip,k,val_isend,i);
          abort();
        }
      }
    }
  }

  for ( i = 0 ; i < np ; ++i ) {
    free( map_local_id[i] );
    free( map_recv_pc[i] );
    free( map_send_pc[i] );
    free( map_send_id[i] );
    free( local_values[i] );
  }
  free( map_send_id );
  free( map_send_pc );
  free( map_recv_pc );
  free( map_local_id );
  free( local_values );
}

/*--------------------------------------------------------------------*/

int main( int argc , char * argv[] )
{
  int np_max = 256 ;
  Box box = { 0 , 64 , 0 , 64 , 0 , 64 };
  int np = 0 ;

  switch( argc ) {
  case 3:
    sscanf(argv[1],"%d",&np);
    sscanf(argv[2],"%dx%dx%d",& box[0][1] , & box[1][1] , & box[2][1] );
    if ( 0 < np ) { test_box( box , np ); }
    if ( 0 < np ) { test_maps( box , np ); }
    break ;
  default:
    for ( np = 1 ; np <= np_max ; ++np ) {
      test_box( box , np );
      test_maps( box , np );
    }
    break ;
  }
  return 0 ;
}

#endif





////////////////////////////////////////////////////////////////////////////////
// FILE 124/138: BoxPartition.hpp
// RELATIVE PATH: utils/BoxPartition.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _BoxPartition_hpp_
#define _BoxPartition_hpp_

#include <Box.hpp>

/** \brief Recursively split a box into (up-ip) sub-boxes
 */
void box_partition( int ip , int up , int axis ,
                    const Box& box ,
                    Box* p_box );

/** \brief  Partition a { [ix,jx) X [iy,jy) X [iz,jz) } box.
 *
 *  Use recursive coordinate bisection to partition a box 
 *  into np disjoint sub-boxes.  Allocate (via malloc) and
 *  populate the sub-boxes, mapping the local (x,y,z) to
 *  a local ordinal, and mappings for the send-recv messages
 *  to update the ghost cells.
 *
 *  usage:
 *
 *  my_nx = pbox[my_p][0][1] - pbox[my_p][0][0] ;
 *  my_ny = pbox[my_p][1][1] - pbox[my_p][1][0] ;
 *  my_nz = pbox[my_p][2][1] - pbox[my_p][2][0] ;
 *
 *  for ( x = -ghost ; x < my_nx + ghost ; ++x ) {
 *  for ( y = -ghost ; y < my_ny + ghost ; ++y ) {
 *  for ( z = -ghost ; z < my_nz + ghost ; ++z ) {
 *    const int x_global = x + pbox[my_p][0][0] ;
 *    const int y_global = y + pbox[my_p][1][0] ;
 *    const int z_global = z + pbox[my_p][2][0] ;
 *
 *    const int local_ordinal =
 *      box_map_local( pbox[my_p], ghost, map_local_id, x, y, z );
 *
 *    if ( 0 <= local_ordinal ) {
 *    }
 *  }
 *  
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int recv_processor = ( my_p + i ) % np ;
 *    const int recv_ordinal_begin = map_recv_pc[i];
 *    const int recv_ordinal_end   = map_recv_pc[i+1];
 *  }
 *
 *  for ( i = 1 ; i < np ; ++i ) {
 *    const int send_processor = ( my_p + i ) % np ;
 *    const int send_map_begin = map_send_pc[i];
 *    const int send_map_end   = map_send_pc[i+1];
 *    for ( j = send_map_begin ; j < send_map_end ; ++j ) {
 *      send_ordinal = map_send_id[j] ;
 *    }
 *  }
 */
void box_partition_rcb( 
  const int np            /**< [in]  Number of partitions */ ,
  const int my_p          /**< [in]  My partition rank    */ ,
  const Box& root_box     /**< [in]  3D Box to partition  */ ,
  const int ghost         /**< [in]  Ghost cell boundary  */ ,
  Box* pbox               /**< [out] Partition's 3D boxes */ ,
  int ** map_local_id     /**< [out] Map local cells */ ,
  int ** map_recv_pc      /**< [out] Receive spans per processor */ ,
  int ** map_send_pc      /**< [out] Send prefix counts per processor */ ,
  int ** map_send_id      /**< [out] Send message ordinals */ );

/* \brief  Map a local (x,y,z) to a local ordinal.
 */
int box_map_local( const Box& box_local ,
                   const int ghost ,
                   const int map_local_id[] ,
                   const int local_x ,
                   const int local_y ,
                   const int local_z );

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 125/138: Parameters.hpp
// RELATIVE PATH: utils/Parameters.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _parameters_hpp_
#define _parameters_hpp_

#include <string>

namespace miniFE {

struct Parameters {
  Parameters()
   : nx(5), ny(nx), nz(nx), numthreads(1),
     mv_overlap_comm_comp(0), use_locking(0),
     load_imbalance(0), name(), elem_group_size(1),
     use_elem_mat_fields(1), verify_solution(0),
     device(0),num_devices(2),skip_device(9999),numa(1)
  {}

  int nx;
  int ny;
  int nz;
  int numthreads;
  int mv_overlap_comm_comp;
  int use_locking;
  float load_imbalance;
  std::string name;
  int elem_group_size;
  int use_elem_mat_fields;
  int verify_solution;
  int device;
  int num_devices;
  int skip_device;
  int numa;
};//struct Parameters

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 126/138: TypeTraits.hpp
// RELATIVE PATH: utils/TypeTraits.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _TypeTraits_hpp_
#define _TypeTraits_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <complex>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

template<typename T> struct TypeTraits {};

template<>
struct TypeTraits<float> {
  typedef float magnitude_type;

  static const char* name() {return "float";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_FLOAT;}
#endif
};

template<>
struct TypeTraits<double> {
  typedef double magnitude_type;

  static const char* name() {return "double";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_DOUBLE;}
#endif
};

template<>
struct TypeTraits<int> {
  typedef int magnitude_type;

  static const char* name() {return "int";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_INT;}
#endif
};

template<>
struct TypeTraits<long int> {
  typedef long int magnitude_type;

  static const char* name() {return "long int";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_LONG;}
#endif
};

#ifndef MINIFE_NO_LONG_LONG

template<>
struct TypeTraits<long long> {
  typedef long long magnitude_type;

  static const char* name() {return "long long";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_LONG_LONG;}
#endif
};

#endif

template<>
struct TypeTraits<unsigned> {
  typedef unsigned magnitude_type;

  static const char* name() {return "unsigned";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_UNSIGNED;}
#endif
};

template<>
struct TypeTraits<std::complex<float> > {
  typedef float magnitude_type;

  static const char* name() {return "std::complex<float>";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_COMPLEX;}
#endif
};

template<>
struct TypeTraits<std::complex<double> > {
  typedef double magnitude_type;

  static const char* name() {return "std::complex<double>";}

#ifdef HAVE_MPI
  static MPI_Datatype mpi_type() {return MPI_DOUBLE_COMPLEX;}
#endif
};

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 127/138: box_utils.hpp
// RELATIVE PATH: utils/box_utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _box_utils_hpp_
#define _box_utils_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <vector>
#include <set>
#include <map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <TypeTraits.hpp>
#include <Box.hpp>

namespace miniFE {

inline void copy_box(const Box& from_box, Box& to_box)
{
  for(int i=0; i<3; ++i) {
    to_box[i][0] = from_box[i][0];
    to_box[i][1] = from_box[i][1];
  }
}

template<typename GlobalOrdinal>
#ifdef __CUDACC__
__host__ __device__ __inline__
#endif
void get_int_coords(GlobalOrdinal ID, int nx, int ny, int nz,
                int& x, int& y, int& z)
{
  z = ID/(nx*ny);
  y = (ID%(nx*ny))/nx;
  x = ID%nx;
}

template<typename GlobalOrdinal,typename Scalar>
#ifdef __CUDACC__
__host__ __device__ __inline__
#endif
void get_coords(GlobalOrdinal ID, int nx, int ny, int nz,
                Scalar& x, Scalar& y, Scalar& z)
{
  const int xdiv = nx>1 ? nx-1 : 1;
  const int ydiv = ny>1 ? ny-1 : 1;
  const int zdiv = nz>1 ? nz-1 : 1;

//This code assumes that ID is 0-based.
//
//compute coordinates that lie on (or in) the unit cube.
//that's why we're dividing by nz,ny,nx:
  z = (1.0*(ID/(nx*ny)))/zdiv;
  y = 1.0*((ID%(nx*ny))/nx)/ydiv;
  x = 1.0*(ID%nx)/xdiv;
}

template<typename GlobalOrdinal>
GlobalOrdinal get_num_ids(const Box& box)
{
  int nx = box[0][1] - box[0][0];
  int ny = box[1][1] - box[1][0];
  int nz = box[2][1] - box[2][0];
  GlobalOrdinal tmp = nx*ny;
  tmp *= nz;
  return tmp;
}

template<typename GlobalOrdinal>
#ifdef __CUDACC__
__host__ __device__ __inline__
#endif
GlobalOrdinal get_id(int nx, int ny, int nz,
                     int x, int y, int z)
{
  if (x<0 || y<0 || z<0) return -1;
  if (x>=nx || y>=ny || z>=nz) return -1;

  //form x + nx*y + nx*ny*z:

  GlobalOrdinal tmp = nx*ny;
  tmp *= z;
  tmp = x + nx * y + tmp;
  return tmp;
}

template<typename GlobalOrdinal>
void get_ids(int nx, int ny, int nz,
             const Box& box,
             std::vector<GlobalOrdinal>& ids,
             bool include_ghost_layer=false)
{
  ids.clear();
  int minz = box[2][0];
  int maxz = box[2][1];
  int miny = box[1][0];
  int maxy = box[1][1];
  int minx = box[0][0];
  int maxx = box[0][1];

  if (include_ghost_layer) {
    if (minz > 0) minz--;
    if (miny > 0) miny--;
    if (minx > 0) minx--;
    if (maxz < nz) maxz++;
    if (maxy < ny) maxy++;
    if (maxx < nx) maxx++;
  }

  size_t ids_size = ((maxz - minz) * (maxy - miny)) * (maxx - minx);
  ids.reserve(ids_size);

  for(int z=minz; z<maxz; ++z) {
    for(int y=miny; y<maxy; ++y) {
      for(int x=minx; x<maxx; ++x) {
        ids.push_back(get_id<GlobalOrdinal>(nx, ny, nz, x, y, z));
      }
    }
  }
}

template<typename GlobalOrdinal>
void get_ghost_ids(int nx, int ny, int nz,
             const Box& box,
             std::vector<GlobalOrdinal>& ids)
{
  ids.clear();
  int minz,maxz,miny,maxy,minx,maxx;
  int orig_minz = minz = box[2][0];
  int orig_maxz = maxz = box[2][1];
  int orig_miny = miny = box[1][0];
  int orig_maxy = maxy = box[1][1];
  int orig_minx = minx = box[0][0];
  int orig_maxx = maxx = box[0][1];

  if (minz > 0) minz--;
  if (miny > 0) miny--;
  if (minx > 0) minx--;
  if (maxz < nz) maxz++;
  if (maxy < ny) maxy++;
  if (maxx < nx) maxx++;

  for(int z=minz; z<maxz; ++z) {
    for(int y=miny; y<maxy; ++y) {
      for(int x=minx; x<maxx; ++x) {
        bool x_in_ghost_layer = (x < orig_minx) || (x >= orig_maxx);
        bool y_in_ghost_layer = (y < orig_miny) || (y >= orig_maxy);
        bool z_in_ghost_layer = (z < orig_minz) || (z >= orig_maxz);
        //we are in the ghost layer if any one of x,y,z are in the ghost layer
        if (!x_in_ghost_layer && !y_in_ghost_layer && !z_in_ghost_layer) continue;
        ids.push_back(get_id<GlobalOrdinal>(nx, ny, nz, x, y, z));
      }
    }
  }
}

 inline void print_box(int myproc, const char* name, const Box& box,
                      const char* name2, const Box& box2)
{
  std::cout << "proc " << myproc << " "<<name
      <<" ("<<box[0][0]<<","<<box[0][1]<<") "
      <<" ("<<box[1][0]<<","<<box[1][1]<<") "
      <<" ("<<box[2][0]<<","<<box[2][1]<<") "
      <<name2
      <<" ("<<box2[0][0]<<","<<box2[0][1]<<") "
      <<" ("<<box2[1][0]<<","<<box2[1][1]<<") "
      <<" ("<<box2[2][0]<<","<<box2[2][1]<<") "<<std::endl;
}

bool is_neighbor(const Box& box1, const Box& box2)
{
  //neighbors in the x dimension if:
  bool x_neighbor = (box1[0][1] == box2[0][0]) || (box1[0][0] == box2[0][1]) || // min matches max
                    (box1[0][0] == box2[0][0]) || (box1[0][1] == box2[0][1]) || // mins or maxs match
                    (box1[0][0] >  box2[0][0]  &&  box1[0][1] <  box2[0][1]) || // range contains other
                    (box2[0][0] >  box1[0][0]  &&  box2[0][1] <  box1[0][1]) || // range contains other
                    (box1[0][0] >  box2[0][0]  &&  box1[0][0] <  box2[0][1]) || // min contained in rng
                    (box2[0][0] >  box1[0][0]  &&  box2[0][0] <  box1[0][1]);   // min contained in rng
  if (!x_neighbor) {
    x_neighbor = (box1[0][1] == box2[0][0]-1) || (box1[0][0] == box2[0][1]+1);
  }

  bool y_neighbor = (box1[1][1] == box2[1][0]) || (box1[1][0] == box2[1][1]) || // min matches max
                    (box1[1][0] == box2[1][0]) || (box1[1][1] == box2[1][1]) || // mins or maxs match
                    (box1[1][0] >  box2[1][0]  &&  box1[1][1] <  box2[1][1]) || // range contains other
                    (box2[1][0] >  box1[1][0]  &&  box2[1][1] <  box1[1][1]) || // range contains other
                    (box1[1][0] >  box2[1][0]  &&  box1[1][0] <  box2[1][1]) || // min contained in rng
                    (box2[1][0] >  box1[1][0]  &&  box2[1][0] <  box1[1][1]);   // min contained in rng
  if (!y_neighbor) {
    y_neighbor = (box1[1][1] == box2[1][0]-1) || (box1[1][0] == box2[1][1]+1);
  }

  bool z_neighbor = (box1[2][1] == box2[2][0]) || (box1[2][0] == box2[2][1]) || // min matches max
                    (box1[2][0] == box2[2][0]) || (box1[2][1] == box2[2][1]) || // mins or maxs match
                    (box1[2][0] >  box2[2][0]  &&  box1[2][1] <  box2[2][1]) || // range contains other
                    (box2[2][0] >  box1[2][0]  &&  box2[2][1] <  box1[2][1]) || // range contains other
                    (box1[2][0] >  box2[2][0]  &&  box1[2][0] <  box2[2][1]) || // min contained in rng
                    (box2[2][0] >  box1[2][0]  &&  box2[2][0] <  box1[2][1]);   // min contained in rng
  if (!z_neighbor) {
    z_neighbor = (box1[2][1] == box2[2][0]-1) || (box1[2][0] == box2[2][1]+1);
  }

  return x_neighbor && y_neighbor && z_neighbor;
}

template<typename GlobalOrdinal>
void create_map_id_to_row(int global_nx, int global_ny, int global_nz,
                     const Box& box,
                     std::map<GlobalOrdinal,GlobalOrdinal>& id_to_row)
{
  GlobalOrdinal num_my_ids = get_num_ids<GlobalOrdinal>(box);

  typename std::vector<GlobalOrdinal> all_ids;
  bool include_ghost_layer = false;
  get_ids(global_nx, global_ny, global_nz, box, all_ids, include_ghost_layer);

  GlobalOrdinal my_first_row = 0;
  typename std::vector<GlobalOrdinal> global_offsets;
  std::vector<int> all_boxes;
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);

  GlobalOrdinal local_num_ids = num_my_ids;
  global_offsets.resize(numprocs);
  MPI_Datatype mpi_dtype = TypeTraits<GlobalOrdinal>::mpi_type();
  MPI_Allgather(&local_num_ids, 1, mpi_dtype, &global_offsets[0], 1, mpi_dtype, MPI_COMM_WORLD);
  GlobalOrdinal offset = 0;
  for(int i=0; i<numprocs; ++i) {
    GlobalOrdinal tmp = global_offsets[i];
    global_offsets[i] = offset;
    offset += tmp;
  }

  my_first_row = global_offsets[myproc];

  all_boxes.resize(6*numprocs);
  int* local_box_ranges = const_cast<int*>(&box.ranges[0]);
  MPI_Allgather(local_box_ranges, 6, MPI_INT, &all_boxes[0], 6, MPI_INT, MPI_COMM_WORLD);
#endif

  if (all_ids.size() > 0) {
    id_to_row.insert(std::make_pair(all_ids[0], my_first_row));
  }

  for(size_t i=1; i<all_ids.size(); ++i) {
    if (all_ids[i] != all_ids[i-1]+1) {
      id_to_row.insert(std::make_pair(all_ids[i], my_first_row+i));
    }
  }

//  int num_neighbors = 0;
  for(int i=0; i<numprocs; ++i) {
    if (i == myproc) continue;
    Box box_i;
    for(int r=0; r<6; ++r) box_i.ranges[r] = all_boxes[i*6 + r];
//    bool neighbor= is_neighbor(box, box_i);
//if(myproc==2) {
//  std::cout<<"i: "<<i<<" "<<neighbor<<" ";
//  print_box(myproc, " ", box, " ", box_i);
//}
    if (!is_neighbor(box, box_i)) {
//      if (myproc==50) {
//        std::cout<<"box ("<<box[0][0]<<","<<box[0][1]<<" - "<<box[1][0]<<","<<box[1][1]<<" - "<<box[2][0]<<","<<box[2][1]<<")"<<std::endl<<" and ("<<box_i[0][0]<<","<<box_i[0][1]<<" - "<<box_i[1][0]<<","<<box_i[1][1]<<" - "<<box_i[2][0]<<","<<box_i[2][1]<<") not neighbors."<<std::endl;
//      }
      continue;
    }
//    ++num_neighbors;

    get_ids(global_nx, global_ny, global_nz, box_i, all_ids, include_ghost_layer);

    GlobalOrdinal first_row = global_offsets[i];
    if (all_ids.size() > 0) {
      id_to_row.insert(std::make_pair(all_ids[0], first_row));
    }
    for(size_t j=1; j<all_ids.size(); ++j) {
      if (all_ids[j] != all_ids[j-1]+1) {
        id_to_row.insert(std::make_pair(all_ids[j], first_row+j));
      }
    }
  }

//std::cout<<"proc "<<myproc<<": num_neighbors: "<<num_neighbors<<", id_to_row.size(): "<<id_to_row.size()<<std::endl;
//typename std::map<GlobalOrdinal,GlobalOrdinal>::iterator iter = id_to_row.begin(), end = id_to_row.end();
//for(; iter!=end; ++iter) {
//  std::cout<<"proc "<<myproc<<": "<<iter->first<<" :: "<<iter->second<<std::endl;
//}
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 128/138: compute_matrix_stats.hpp
// RELATIVE PATH: utils/compute_matrix_stats.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _compute_matrix_stats_hpp_
#define _compute_matrix_stats_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <iomanip>

#include <outstream.hpp>
#include <utils.hpp>
#include <YAML_Doc.hpp>

namespace miniFE {

template<typename MatrixType>
size_t
compute_matrix_stats(const MatrixType& A, int myproc, int numprocs, YAML_Doc& ydoc)
{
  typedef typename MatrixType::GlobalOrdinalType GlobalOrdinal;
  typedef typename MatrixType::LocalOrdinalType LocalOrdinal;
  typedef typename MatrixType::ScalarType Scalar;

  GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
  int min_proc = 0, max_proc = 0;

  GlobalOrdinal local_nrows = A.rows.size();

  get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                     max_nrows, max_proc);

  //Gather stats on global, min/max matrix num-nonzeros:

  double local_nnz = A.num_nonzeros();
  double dglobal_nnz = 0, dmin_nnz = 0, dmax_nnz = 0;

  get_global_min_max(local_nnz, dglobal_nnz, dmin_nnz, min_proc,
                     dmax_nnz, max_proc);

  double avg_nrows = global_nrows;
  avg_nrows /= numprocs;
  double avg_nnz = dglobal_nnz;
  avg_nnz /= numprocs;

  double mem_overhead_MB = parallel_memory_overhead_MB(A);

  size_t global_nnz = static_cast<size_t>(std::ceil(dglobal_nnz));
  size_t min_nnz = static_cast<size_t>(std::ceil(dmin_nnz));
  size_t max_nnz = static_cast<size_t>(std::ceil(dmax_nnz));
  size_t global_num_rows = global_nrows;

  if (myproc == 0) {
    ydoc.add("Matrix attributes","");
    ydoc.get("Matrix attributes")->add("Global Nrows",global_num_rows);
    ydoc.get("Matrix attributes")->add("Global NNZ",global_nnz);

    //compute how much memory the matrix occupies:
    //num-bytes = sizeof(GlobalOrdinal)*global_nrows   for A.rows
    //          + sizeof(LocalOrdinal)*global_nrows    for A.rows_offsets
    //          + sizeof(GlobalOrdinal)*global_nnz     for A.packed_cols
    //          + sizeof(Scalar)*global_nnz            for A.packed_coefs

    double invGB = 1.0/(1024*1024*1024);
    double memGB = invGB*global_nrows*sizeof(GlobalOrdinal);
    memGB += invGB*global_nrows*sizeof(LocalOrdinal);
    memGB += invGB*global_nnz*sizeof(GlobalOrdinal);
    memGB += invGB*global_nnz*sizeof(Scalar);
    ydoc.get("Matrix attributes")->add("Global Memory (GB)",memGB);

    ydoc.get("Matrix attributes")->add("Pll Memory Overhead (MB)",mem_overhead_MB);

    size_t min_num_rows = min_nrows;
    size_t max_num_rows = max_nrows;
    ydoc.get("Matrix attributes")->add("Rows per proc MIN",min_num_rows);
    ydoc.get("Matrix attributes")->add("Rows per proc MAX",max_num_rows);
    ydoc.get("Matrix attributes")->add("Rows per proc AVG",avg_nrows);
    ydoc.get("Matrix attributes")->add("NNZ per proc MIN",min_nnz);
    ydoc.get("Matrix attributes")->add("NNZ per proc MAX",max_nnz);
    ydoc.get("Matrix attributes")->add("NNZ per proc AVG",avg_nnz);
  }

  return global_nnz;
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 129/138: imbalance.hpp
// RELATIVE PATH: utils/imbalance.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _imbalance_hpp_
#define _imbalance_hpp_

#include <cmath>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <box_utils.hpp>
#include <utils.hpp>
#include <YAML_Doc.hpp>

namespace miniFE {

const int X = 0;
const int Y = 1;
const int Z = 2;
const int NONE = 3;

const int LOWER = 0;
const int UPPER = 1;

template<typename GlobalOrdinal>
void
compute_imbalance(const Box& global_box,
                  const Box& local_box,
                  float& largest_imbalance,
                  float& std_dev,
                  YAML_Doc& doc,
                  bool record_in_doc)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  GlobalOrdinal local_nrows = get_num_ids<GlobalOrdinal>(local_box);
  GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
  int min_proc = myproc, max_proc = myproc;
  get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                     max_nrows, max_proc);

  float avg_nrows = global_nrows;
  avg_nrows /= numprocs;

  //largest_imbalance will be the difference between the min (or max)
  //rows-per-processor and avg_nrows, represented as a percentage:
  largest_imbalance = percentage_difference<float>(min_nrows, avg_nrows);

  float tmp = percentage_difference<float>(max_nrows, avg_nrows);
  if (tmp > largest_imbalance) largest_imbalance = tmp;

  std_dev = compute_std_dev_as_percentage<float>(local_nrows, avg_nrows);

  if (myproc == 0 && record_in_doc) {
    doc.add("Rows-per-proc Load Imbalance","");
    doc.get("Rows-per-proc Load Imbalance")->add("Largest (from avg, %)",largest_imbalance);
    doc.get("Rows-per-proc Load Imbalance")->add("Std Dev (%)",std_dev);
  }
}

std::pair<int,int>
decide_how_to_grow(const Box& global_box, const Box& local_box)
{
  std::pair<int,int> result(NONE,UPPER);

  if (local_box[Z][UPPER] < global_box[Z][UPPER]) {
    result.first = Z;
    result.second = UPPER;
    return result;
  }
  if (local_box[Z][LOWER] > global_box[Z][LOWER]) {
    result.first = Z;
    result.second = LOWER;
    return result;
  }
  if (local_box[Y][UPPER] < global_box[Y][UPPER]) {
    result.first = Y;
    result.second = UPPER;
    return result;
  }
  if (local_box[Y][LOWER] > global_box[Y][LOWER]) {
    result.first = Y;
    result.second = LOWER;
    return result;
  }
  if (local_box[X][UPPER] < global_box[X][UPPER]) {
    result.first = X;
    result.second = UPPER;
    return result;
  }
  if (local_box[X][LOWER] > global_box[X][LOWER]) {
    result.first = X;
    result.second = LOWER;
    return result;
  }
  return result;
}

std::pair<int,int>
decide_how_to_shrink(const Box& global_box, const Box& local_box)
{
  std::pair<int,int> result(NONE,UPPER);

  if (local_box[Z][UPPER] < global_box[Z][UPPER] && local_box[Z][UPPER]-local_box[Z][LOWER] > 2) {
    result.first = Z;
    result.second = UPPER;
    return result;
  }
  if (local_box[Z][LOWER] > global_box[Z][LOWER] && local_box[Z][UPPER]-local_box[Z][LOWER] > 2) {
    result.first = Z;
    result.second = LOWER;
    return result;
  }
  if (local_box[Y][UPPER] < global_box[Y][UPPER] && local_box[Y][UPPER]-local_box[Y][LOWER] > 2) {
    result.first = Y;
    result.second = UPPER;
    return result;
  }
  if (local_box[Y][LOWER] > global_box[Y][LOWER] && local_box[Y][UPPER]-local_box[Y][LOWER] > 2) {
    result.first = Y;
    result.second = LOWER;
    return result;
  }
  if (local_box[X][UPPER] < global_box[X][UPPER] && local_box[X][UPPER]-local_box[X][LOWER] > 2) {
    result.first = X;
    result.second = UPPER;
    return result;
  }
  if (local_box[X][LOWER] > global_box[X][LOWER] && local_box[X][UPPER]-local_box[X][LOWER] > 2) {
    result.first = X;
    result.second = LOWER;
    return result;
  }
  return result;
}

template<typename GlobalOrdinal>
void
add_imbalance(const Box& global_box,
              Box& local_box,
              float imbalance,
              YAML_Doc& doc)
{
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  if (numprocs == 1) {
    return;
  }

  float cur_imbalance = 0, cur_std_dev = 0;
  compute_imbalance<GlobalOrdinal>(global_box, local_box,
                                  cur_imbalance, cur_std_dev, doc, false);

  while (cur_imbalance < imbalance) {
    GlobalOrdinal local_nrows = get_num_ids<GlobalOrdinal>(local_box);
    GlobalOrdinal min_nrows = 0, max_nrows = 0, global_nrows = 0;
    int min_proc = myproc, max_proc = myproc;
    get_global_min_max(local_nrows, global_nrows, min_nrows, min_proc,
                       max_nrows, max_proc);

    std::pair<int,int> grow(NONE,UPPER);
    int grow_axis_val = -1;
    std::pair<int,int> shrink(NONE,UPPER);
    int shrink_axis_val = -1;

    if (myproc == max_proc) {
      grow = decide_how_to_grow(global_box, local_box);
      if (grow.first != NONE) {
        grow_axis_val = local_box[grow.first][grow.second];
      }
    }
    if (myproc == min_proc) {
      shrink = decide_how_to_shrink(global_box, local_box);
      if (shrink.first != NONE) {
        shrink_axis_val = local_box[shrink.first][shrink.second];
      }
    }

    int grow_info[8] = {grow.first, grow.second,
                        local_box[X][0], local_box[X][1],
                        local_box[Y][0], local_box[Y][1],
                        local_box[Z][0], local_box[Z][1]};

    int shrink_info[8] = {shrink.first, shrink.second,
                        local_box[X][0], local_box[X][1],
                        local_box[Y][0], local_box[Y][1],
                        local_box[Z][0], local_box[Z][1]};
#ifdef HAVE_MPI
    MPI_Bcast(&grow_info[0], 8, MPI_INT, max_proc, MPI_COMM_WORLD);
    MPI_Bcast(&shrink_info[0], 8, MPI_INT, min_proc, MPI_COMM_WORLD);
#endif

    int grow_axis = grow_info[0];
    int grow_end = grow_info[1];
    int shrink_axis = shrink_info[0];
    int shrink_end = shrink_info[1];
    int grow_incr = 1;
    if (grow_end == LOWER) grow_incr = -1;
    int shrink_incr = -1;
    if (shrink_end == LOWER) shrink_incr = 1;
    if (grow_axis != NONE) grow_axis_val = grow_info[2+grow_axis*2+grow_end];
    if (shrink_axis != NONE) shrink_axis_val = shrink_info[2+shrink_axis*2+shrink_end];

    if (grow_axis == NONE && shrink_axis == NONE) break;

    bool grow_status = grow_axis==NONE ? false : true;
    if (grow_axis != NONE) {
      if ((grow_incr ==  1 && local_box[grow_axis][0] == grow_axis_val) ||
          (grow_incr == -1 && local_box[grow_axis][1] == grow_axis_val)) {
        if (local_box[grow_axis][1] - local_box[grow_axis][0] < 2) {
          grow_status = false;
        }
      }
    }

    bool shrink_status = shrink_axis==NONE ? false : true;
    if (shrink_axis != NONE) {
      if ((shrink_incr ==  1 && local_box[shrink_axis][0] == shrink_axis_val) ||
          (shrink_incr == -1 && local_box[shrink_axis][1] == shrink_axis_val)) {
        if (local_box[shrink_axis][1] - local_box[shrink_axis][0] < 2) {
          shrink_status = false;
        }
      }
    }

#ifdef HAVE_MPI
    int statusints[2] = { grow_status ? 0 : 1, shrink_status ? 0 : 1 };
    int globalstatus[2] = { 0, 0 };
    MPI_Allreduce(&statusints, &globalstatus, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    grow_status = globalstatus[0]>0 ? false : true;
    shrink_status = globalstatus[1]>0 ? false : true;
#endif

    if (grow_status == false && shrink_status == false) break;

    if (grow_status && grow_axis != NONE) {
      if (local_box[grow_axis][0] == grow_axis_val) {
        local_box[grow_axis][0] += grow_incr;
      }

      if (local_box[grow_axis][1] == grow_axis_val) {
        local_box[grow_axis][1] += grow_incr;
      }
    }

    if (shrink_status && shrink_axis != NONE) {
      if (local_box[shrink_axis][0] == shrink_axis_val) {
        local_box[shrink_axis][0] += shrink_incr;
      }

      if (local_box[shrink_axis][1] == shrink_axis_val) {
        local_box[shrink_axis][1] += shrink_incr;
      }
    }

    compute_imbalance<GlobalOrdinal>(global_box, local_box,
                                    cur_imbalance, cur_std_dev, doc, false);
  }
}

}//namespace miniFE

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 130/138: miniFE_no_info.hpp
// RELATIVE PATH: utils/miniFE_no_info.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef miniFE_no_info_hpp
#define miniFE_no_info_hpp

#define MINIFE_HOSTNAME "unknown"
#define MINIFE_KERNEL_NAME "unknown"
#define MINIFE_KERNEL_RELEASE "unknown"
#define MINIFE_PROCESSOR "unknown"

#define MINIFE_CXX "unknown"
#define MINIFE_CXXFLAGS "unknown"

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 131/138: miniFE_version.h
// RELATIVE PATH: utils/miniFE_version.h
////////////////////////////////////////////////////////////////////////////////

#ifndef _minife_version_h_
#define _minife_version_h_

//@HEADER
// ************************************************************************
// 
//               miniFE: simple finite-element assembly and linear-solve
//                 Copyright (2006) Sandia Corporation
// 
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
// 
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//  
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//  
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
// Questions? Contact Michael A. Heroux (maherou@sandia.gov) 
// 
// ************************************************************************
//@HEADER

#define MINIFE_VERSION "2.0"

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 132/138: mytimer.cpp
// RELATIVE PATH: utils/mytimer.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstddef>
#include <cstdlib>
#include <mytimer.hpp>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

namespace miniFE {

/////////////////////////////////////////////////////////////////////////

// Function to return time in seconds.
// If compiled with no flags, return CPU time (user and system).
// If compiled with -DWALL, returns elapsed time.

/////////////////////////////////////////////////////////////////////////

#if defined(HAVE_MPI) && defined(USE_MPI_WTIME)

timer_type mytimer()
{
  return((timer_type) MPI_Wtime());
}


#elif defined(UseClock)

#include <time.hpp>
timer_type mytimer(void)
{
   clock_t t1;
   static clock_t t0=0;
   static timer_type CPS = CLOCKS_PER_SEC;
   timer_type d;

   if (t0 == 0) t0 = clock();
   t1 = clock() - t0;
   d = t1 / CPS;
   return(d);
}

#elif defined(WALL)

#include <cstdlib>
#include <sys/time.h>
#include <sys/resource.h>
timer_type mytimer(void)
{
   struct timeval tp;
   static long start=0, startu;
   if (!start)
   {
      gettimeofday(&tp, NULL);
      start = tp.tv_sec;
      startu = tp.tv_usec;
      return(0.0);
   }
   gettimeofday(&tp, NULL);
   return( ((timer_type) (tp.tv_sec - start)) + (tp.tv_usec-startu)/1000000.0 );
}

#elif defined(UseTimes)

#include <cstdlib>
#include <sys/times.h>
#include <unistd.h>
timer_type mytimer(void)
{
   struct tms ts;
   static timer_type ClockTick=0.0;

   if (ClockTick == 0.0) ClockTick = (timer_type) sysconf(_SC_CLK_TCK);
   times(&ts);
   return( (timer_type) ts.tms_utime / ClockTick );
}

#else

#include <cstdlib>
#include <sys/time.h>
#include <sys/resource.h>
timer_type mytimer(void)
{
//This function now uses gettimeofday instead of getrusage. See note below.
//
  struct timeval tv;
  struct timezone tz;
  gettimeofday(&tv, &tz);
  return ( (timer_type)tv.tv_sec + tv.tv_usec/1000000.0 );

//The below use of 'getrusage' is not used because it doesn't do the right thing
//for the case of using threads. It adds up the time spent in multiple threads,
//rather than giving elapsed time.
//
//   struct rusage ruse;
//   getrusage(RUSAGE_SELF, &ruse);
//   return( (timer_type)(ruse.ru_utime.tv_sec+ruse.ru_utime.tv_usec / 1000000.0) );
}

#endif

}//namespace miniFE




////////////////////////////////////////////////////////////////////////////////
// FILE 133/138: mytimer.hpp
// RELATIVE PATH: utils/mytimer.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _mytimer_hpp_
#define _mytimer_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

namespace miniFE {

typedef double timer_type;

timer_type mytimer();

enum CG_TIMES {
  WAXPY = 0,
  DOT = 1,
  MATVEC = 2,
  MATVECDOT = 3,
  TOTAL = 4,
  NUM_TIMERS = 5
};

//Use TICK and TOCK to time a code section
#define TICK() t0 = mytimer();
#define TOCK(t) t += mytimer() - t0;

}//namespace miniFE

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 134/138: outstream.hpp
// RELATIVE PATH: utils/outstream.hpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#ifndef _outstream_hpp_
#define _outstream_hpp_

#include <fstream>
#include <sstream>

inline
std::ostream& outstream(int np=1, int p=0)
{
  static bool first = true;
  static std::ostringstream oss;
  if (first) oss << "minife_debug."<<np<<"."<<p;
  static std::ofstream ofs(oss.str().c_str(), std::ios::out);
  first = false;
  return ofs;
}

#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 135/138: param_utils.cpp
// RELATIVE PATH: utils/param_utils.cpp
////////////////////////////////////////////////////////////////////////////////

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <param_utils.hpp>

#include <sstream>
#include <fstream>

namespace Mantevo {

//-------------------------------------------------------------
void read_args_into_string(int argc, char** argv, std::string& arg_string)
{
  arg_string = argv[0];
  for(int i=1; i<argc; ++i) {
    arg_string += " " + std::string(argv[i]);
  }
}

//-------------------------------------------------------------
void read_file_into_string(const std::string& filename,
                           std::string& file_contents)
{
  file_contents.clear();
  std::ifstream ifs(filename.c_str());
  char line[256];
  while(!ifs.eof()) {
    ifs.getline(line, 256);
    file_contents += " " + std::string(line);
  }
}

}//namespace Mantevo




////////////////////////////////////////////////////////////////////////////////
// FILE 136/138: param_utils.hpp
// RELATIVE PATH: utils/param_utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _param_utils_hpp_
#define _param_utils_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <string>
#include <sstream>

//Parameter-parsing Utilities:
//
//The functions declared below are intended to assist with parsing
//input-parameters which may be command-line arguments and/or lines in a
//text file.
//
// Scenario: You want your program to accept parameters that are specified
// as command-line arguments and/or as lines in a text file (such
// as a YAML output file). i.e., your program can be run like this:
// % program.exe foo=3.14159 bar: 42
// or
// % program.exe input_file=params.txt
// or
// % program.exe foo=3.14159 input_file = params.txt
//
//Example:
// Here is example code to obtain parameters using the 3 functions
// 'read_args_into_string', 'read_file_into_string' and 'parse_parameter':
//
//   std::string arg_string;
//
//   //put command-line-arguments into 'arg_string':
//   read_args_into_string(argc, argv, arg_string);
//
//   //do the command-line-arguments specify an 'input_file'?
//   std::string filename =
//      parse_parameter<std::string>(arg_string,"input_file","none-specified");
//
//   if (filename != "none-specified") {
//     std::string tmp;
//     read_file_into_string(filename, tmp);
//     arg_string += tmp;
//   }
//
//  //now parse the parameters:
//  float foo = parse_parameter<float>(arg_string, "foo", -9.9);
//  int bar   = parse_parameter<int>(arg_string, "bar", -1);
//
//See the comments below for parse_parameter, for formatting requirements of
//named parameter-value pairs.
//

namespace Mantevo {

/**
 * Concatenate command-line arguments into a single string.
 *
 * Note: this function is purely serial. If argc and argv have different
 * values on different MPI processes, then you need to resolve that by
 * broadcasting arg_string's contents.
 */
void read_args_into_string(int argc, char** argv, std::string& arg_string);

/**
 * Read the contents of a text-file into a single string.
 *
 * Note: this function is purely serial. If you want file_contents on multiple
 * MPI processes, you need to broadcast it (or call this function on each
 * MPI process...).
 */
void read_file_into_string(const std::string& filename,
                           std::string& file_contents);

/**
 * Parse a named parameter value from input 'arg_string'.
 *
 * Search 'arg_string' for an occurrence of param_name and attempt to parse
 * a value into the return-type. If param_name is not found, then default_value
 * is returned.
 *
 * Example:
 * arg_string = "foo = 3.14159";
 * float foo = parse_parameter<float>(arg_string, "foo", -999.9);
 * //foo should now contain the value 3.14159; if 'foo' was not found in
 * //arg_string, then -999.9 would have been returned.
 *
 * Other legal name-value separators are ':' and ' '. Extra spaces are also ok,
 * e.g. "foo : 3.114159".
 *
 * Note that if a YAML file is read into a string, that would be a valid input
 * string for this function.
 */
template<typename T>
T parse_parameter(const std::string& arg_string,
                const std::string& param_name,
                const T& default_value)
{
  std::string::size_type pos = arg_string.find(param_name);
  if (pos == std::string::npos) {
    //if param_name is not found in arg_string, return default_value:
    return default_value;
  }

  pos += param_name.size();

  if (arg_string.size() <= pos) return default_value;

  //skip past ' ', '=' or ':':
  while(pos < arg_string.size() &&
        (arg_string[pos] == ' ' ||
         arg_string[pos] == '=' ||
         arg_string[pos] == ':'))
  {
    ++pos;
  }

  if (arg_string[pos] == '=' || arg_string[pos] == ':') ++pos;

  std::string str = arg_string.substr(pos);

  std::istringstream isstr(str);

  T return_val = default_value;

  //parse value into return_val:
  isstr >> return_val;

  //if parse failed, return default_value:
  if (!isstr) return default_value;

  return return_val;
}

}//namespace Mantevo

#endif




////////////////////////////////////////////////////////////////////////////////
// FILE 137/138: utils.cpp
// RELATIVE PATH: utils/utils.cpp
////////////////////////////////////////////////////////////////////////////////


//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <string>
#include <iostream>
#include <sstream>
#include <fstream>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#ifdef MINIFE_HAVE_TPI
#include <TPI.h>
#endif

#ifdef MINIFE_HAVE_TBB
#include <tbb/task_scheduler_init.h>
#endif

#include <param_utils.hpp>
#include <Parameters.hpp>
#include <utils.hpp>

namespace miniFE {

//-------------------------------------------------------------
void get_parameters(int argc, char** argv, Parameters& params)
{
  std::string argstring;
  Mantevo::read_args_into_string(argc, argv, argstring);

  std::string garbage("garbage");
  std::string filename =
      Mantevo::parse_parameter<std::string>(argstring, "input_file", garbage);

  if (filename != garbage) {
    Mantevo::read_file_into_string(filename, argstring);
  }

  params.nx = Mantevo::parse_parameter<int>(argstring, "nx", 10);
  params.ny = Mantevo::parse_parameter<int>(argstring, "ny", params.nx);
  params.nz = Mantevo::parse_parameter<int>(argstring, "nz", params.ny);
  params.load_imbalance =
      Mantevo::parse_parameter<float>(argstring, "load_imbalance", 0);
  params.numthreads = Mantevo::parse_parameter<int>(argstring, "numthreads", 1);
  params.mv_overlap_comm_comp = Mantevo::parse_parameter<int>(argstring, "mv_overlap_comm_comp", 0);
  params.use_locking = Mantevo::parse_parameter<int>(argstring, "use_locking", 0);
  params.name = Mantevo::parse_parameter<std::string>(argstring, "name","");
  params.elem_group_size = Mantevo::parse_parameter<int>(argstring, "elem_group_size", 1);
  params.use_elem_mat_fields = Mantevo::parse_parameter<int>(argstring, "use_elem_mat_fields", 1);
  params.verify_solution = Mantevo::parse_parameter<int>(argstring, "verify_solution", 0);
  params.device = Mantevo::parse_parameter<int>(argstring, "device", 0);
  params.num_devices = Mantevo::parse_parameter<int>(argstring, "num_devices", 2);
  params.skip_device = Mantevo::parse_parameter<int>(argstring, "skip_device", 9999);
  params.numa = Mantevo::parse_parameter<int>(argstring, "numa", 1);
}

//-------------------------------------------------------------
void broadcast_parameters(Parameters& params)
{
#ifdef HAVE_MPI
  const int num_int_params = 13;
  int iparams[num_int_params] = {params.nx, params.ny, params.nz, params.numthreads, params.mv_overlap_comm_comp, params.use_locking,
		     params.elem_group_size, params.use_elem_mat_fields, params.verify_solution,
		     params.device, params.num_devices,params.skip_device,params.numa};
  MPI_Bcast(&iparams[0], num_int_params, MPI_INT, 0, MPI_COMM_WORLD);
  params.nx = iparams[0];
  params.ny = iparams[1];
  params.nz = iparams[2];
  params.numthreads = iparams[3];
  params.mv_overlap_comm_comp = iparams[4];
  params.use_locking = iparams[5];
  params.elem_group_size = iparams[6];
  params.use_elem_mat_fields = iparams[7];
  params.verify_solution = iparams[8];
  params.device = iparams[9];
  params.num_devices = iparams[10];
  params.skip_device = iparams[11];
  params.numa = iparams[12];

  float fparams[1] = {params.load_imbalance};
  MPI_Bcast(&fparams[0], 1, MPI_FLOAT, 0, MPI_COMM_WORLD);
  params.load_imbalance = fparams[0];

#endif
}

//-------------------------------------------------------------
void initialize_mpi(int argc, char** argv, int& numprocs, int& myproc)
{
#ifdef HAVE_MPI
  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#else
  numprocs = 1;
  myproc = 0;
#endif
}

//-------------------------------------------------------------
void finalize_mpi()
{
#ifdef HAVE_MPI
  MPI_Finalize();
#endif
}

}//namespace miniFE




////////////////////////////////////////////////////////////////////////////////
// FILE 138/138: utils.hpp
// RELATIVE PATH: utils/utils.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef _utils_hpp_
#define _utils_hpp_

//@HEADER
// ************************************************************************
//
// MiniFE: Simple Finite Element Assembly and Solve
// Copyright (2006-2013) Sandia Corporation
//
// Under terms of Contract DE-AC04-94AL85000, there is a non-exclusive
// license for use of this work by or on behalf of the U.S. Government.
//
// This library is free software; you can redistribute it and/or modify
// it under the terms of the GNU Lesser General Public License as
// published by the Free Software Foundation; either version 2.1 of the
// License, or (at your option) any later version.
//
// This library is distributed in the hope that it will be useful, but
// WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
// Lesser General Public License for more details.
//
// You should have received a copy of the GNU Lesser General Public
// License along with this library; if not, write to the Free Software
// Foundation, Inc., 59 Temple Place, Suite 330, Boston, MA 02111-1307
// USA
//
// ************************************************************************
//@HEADER

#include <cstdlib>
#include <cmath>
#include <vector>
#include <map>

#ifdef HAVE_MPI
#include <mpi.h>
#endif

#include <TypeTraits.hpp>
#include <Parameters.hpp>

namespace miniFE {

void get_parameters(int argc, char** argv, Parameters& params);

void broadcast_parameters(Parameters& params);

void initialize_mpi(int argc, char** argv, int& numprocs, int& myproc);

void finalize_mpi();

template<typename Scalar>
Scalar percentage_difference(Scalar value, Scalar average)
{
  //result will be the difference between value and average, represented as
  //a percentage of average.
  //Examples:
  //  if value=100 and average=50, result is 100%
  //  if value=500 and average=400, result is 25%

  //Note: if average is 0, result is undefined. We'll return -1.0;

  Scalar result = std::abs(value-average);
  if (std::abs(average) > 1.e-5) {
    result /= average;
    result *= 100;
  }
  else result = -1;

  return result;
}

template<typename GlobalOrdinal>
void get_global_min_max(GlobalOrdinal local_n,
                        GlobalOrdinal& global_n,
                        GlobalOrdinal& min_n,
                        int& min_proc,
                        GlobalOrdinal& max_n,
                        int& max_proc)
{
//Given a local_n, compute global_n, min/max, etc. All computed results
//will be returned on all processors.
//
  int numprocs = 1, myproc = 0;
#ifdef HAVE_MPI
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
#endif

  std::vector<GlobalOrdinal> all_n(numprocs, 0);
  all_n[myproc] = local_n;
#ifdef HAVE_MPI
  std::vector<GlobalOrdinal> tmp(all_n);
  MPI_Datatype mpi_dtype = TypeTraits<GlobalOrdinal>::mpi_type();
  MPI_Allreduce(&tmp[0], &all_n[0], numprocs, mpi_dtype, MPI_MAX, MPI_COMM_WORLD);
#endif

  global_n = 0;
  min_n= 5*local_n;
  min_proc = 0;
  max_n= 0;
  max_proc = 0;

  for(int i=0; i<numprocs; ++i) {
    global_n += all_n[i];
    //min_proc will be the lowest-numbered proc with n = min_n
    if (all_n[i] < min_n) {
      min_n = all_n[i];
      min_proc = i;
    }
    //max_proc will be the highest-numbered proc with n = max_n
    if (all_n[i] >= max_n) {
      max_n = all_n[i];
      max_proc = i;
    }
  }
}

template<typename Scalar>
Scalar compute_std_dev_as_percentage(Scalar local_nrows,
                                     Scalar avg_nrows)
{
//compute and return a standard deviation for the deviation of local_nrows from the average.
//the std. dev. will be expressed as a percentage of avg_nrows.
//
//Input argument local_nrows is really a integer, but taking it as a floating-point scalar is
//harmless.
//
#ifdef HAVE_MPI
  int numprocs = 1, myproc = 0;
  MPI_Comm_size(MPI_COMM_WORLD, &numprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &myproc);
  MPI_Datatype mpi_dtype = TypeTraits<Scalar>::mpi_type();

//If it's significantly more efficient, we may consider using MPI_Gather below instead of
//MPI_Allgather. We really only need to compute std.dev. on proc 0...
//
//(But for now, use MPI_Allgather and compute on all procs.)

  std::vector<Scalar> all_nrows(numprocs, 0);
  MPI_Allgather(&local_nrows, 1, mpi_dtype, &all_nrows[0], 1, mpi_dtype, MPI_COMM_WORLD);

  //turn all_nrows contents into deviations, add to sum-of-squares-of-deviations:
  Scalar sum_sqr_dev = 0;
  for(size_t i=0; i<all_nrows.size(); ++i) {
    all_nrows[i] -= avg_nrows;
    all_nrows[i] *= all_nrows[i];
    sum_sqr_dev += all_nrows[i];
  }
  Scalar tmp1 = sum_sqr_dev;
  Scalar std_dev = numprocs>1 ? std::sqrt(tmp1/(numprocs-1)) : 0;

  //std_dev is now the standard deviation of rows-per-processor with respect
  //to avg_nrows.
  //Next turn std_dev into a percentage of avg_nrows:
  std_dev /= avg_nrows;
  std_dev *= 100;
  return std_dev;
#else
  return 0;
#endif
}

template<typename GlobalOrdinal>
GlobalOrdinal find_row_for_id(GlobalOrdinal id,
                              const std::map<GlobalOrdinal,GlobalOrdinal>& ids_to_rows)
{
  typename std::map<GlobalOrdinal,GlobalOrdinal>::const_iterator
    iter = ids_to_rows.lower_bound(id);

  if (iter == ids_to_rows.end() || iter->first != id) {
    if (ids_to_rows.size() > 0) {
      --iter;
    }
    else {
      std::cout << "ERROR, failed to map id to row."<<std::endl;
      return -99;
    }
  }

  if (iter->first == id) {
    return iter->second;
  }

  if (iter == ids_to_rows.begin() && iter->first > id) {
    std::cout << "ERROR, id:" << id << ", ids_to_rows.begin(): " << iter->first<<std::endl;
    return -99;
  }

  GlobalOrdinal offset = id - iter->first;

  if (offset < 0) {
    std::cout << "ERROR, negative offset in find_row_for_id for id="<<id<<std::endl;
    return -99;
  }

  return iter->second + offset;
}

}//namespace miniFE

#endif



