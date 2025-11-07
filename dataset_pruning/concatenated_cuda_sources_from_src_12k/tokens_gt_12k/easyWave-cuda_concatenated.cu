================================================================================
PROGRAM: easyWave-cuda
SOURCE FILES: 14
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/14: cOgrd.cpp
// RELATIVE PATH: easyWave-cuda/cOgrd.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#include <stdio.h>
#include <string.h>
#include <math.h>
#include "utilits.h"
#include "cOgrd.h"

#define DEFAULT_NOVAL 0.0
#define ROWWISE 1
#define COLWISE 2
#define TOP2BOT -1
#define BOT2TOP 1


int iabs( int i )
{
  return( (i<0) ? (-i) : i );
}


//=========================================================================
// Zero Constructor
cOgrd::cOgrd( )
{
  xmin = xmax = dx = 0.;
  nx = 0;
  ymin = ymax = dy = 0.;
  ny = 0;
  nnod = 0;
  noval = DEFAULT_NOVAL;
  val = NULL;
}


//=========================================================================
// Copy constructor similar to operator =
cOgrd::cOgrd( const cOgrd& grd )
{
  xmin=grd.xmin; xmax=grd.xmax; dx=grd.dx; nx=grd.nx;
  ymin=grd.ymin; ymax=grd.ymax; dy=grd.dy; ny=grd.ny;
  nnod=grd.nnod;
  noval=grd.noval;

  val = new double[nnod];
  memcpy( val, grd.val, nnod*sizeof(double) );
}


//=========================================================================
cOgrd::cOgrd( double xmin0, double xmax0, int nx0, double ymin0, double ymax0, int ny0 )
{
  noval = DEFAULT_NOVAL;
  val = NULL;
  initialize( xmin0, xmax0, nx0, ymin0, ymax0, ny0 );
}


//=========================================================================
cOgrd::cOgrd( double xmin0, double xmax0, double dx0, double ymin0, double ymax0, double dy0 )
{
  noval = DEFAULT_NOVAL;
  val = NULL;
  initialize( xmin0, xmax0, dx0, ymin0, ymax0, dy0 );
}


//=========================================================================
// Destructor
cOgrd::~cOgrd()
{
  if(val) delete [] val;
}


//=========================================================================
// Initialize with number of nodes
int cOgrd::initialize( double xmin0, double xmax0, int nx0, double ymin0, double ymax0, int ny0 )
{

  xmin = xmin0;
  xmax = xmax0;
  nx = nx0;
  dx = (xmax-xmin)/(nx-1);

  ymin = ymin0;
  ymax = ymax0;
  ny = ny0;
  dy = (ymax-ymin)/(ny-1);

  nnod = nx*ny;

  if( val ) delete [] val;

  val = new double[nnod];
  for( int l=0; l<nnod; l++ ) val[l]=noval;

  return 0;
}


//=========================================================================
// Initialize with grid step
int cOgrd::initialize( double xmin0, double xmax0, double dx0, double ymin0, double ymax0, double dy0 )
{

  xmin = xmin0;
  xmax = xmax0;
  dx = dx0;
  nx = (int)((xmax-xmin)/dx + 1.e-10) + 1;

  ymin = ymin0;
  ymax = ymax0;
  dy = dy0;
  ny = (int)((ymax-ymin)/dy + 1.e-10) + 1;

  nnod = nx*ny;

  if( val ) delete [] val;

  val = new double[nnod];
  for( int l=0; l<nnod; l++ ) val[l]=noval;

  return 0;
}


//=========================================================================
void cOgrd::setNoval( double val )
{
  noval = val;
}


//=========================================================================
double cOgrd::getNoval()
{
  return noval;
}


//=========================================================================
// only read header from GRD-file
int cOgrd::readHeader( const char *grdfile )
{
  FILE *fp;
  char dsaa_label[8];
  int ierr,isBin;
  short shval;
  float fval;
  double dval;

  if( (fp = fopen( grdfile, "rb" )) == NULL ) return Err.post(Err.msgOpenFile(grdfile));
  memset( dsaa_label, 0, 5 );
  ierr = fread( dsaa_label, 4, 1, fp );
  if( !strcmp( dsaa_label,"DSAA" ) )
    isBin = 0;
  else if( !strcmp( dsaa_label,"DSBB" ) )
    isBin = 1;
  else {
    fclose(fp);
    return Err.post(Err.msgReadFile( grdfile, 1, "not a GRD-file" ));
  }
  fclose(fp);

  if( isBin ) {
    fp = fopen( grdfile, "rb" );
    ierr = fread( dsaa_label, 4, 1, fp );
    ierr = fread( &shval, sizeof(short), 1, fp ); nx = shval;
    ierr = fread( &shval, sizeof(short), 1, fp ); ny = shval;
    ierr = fread( &xmin, sizeof(double), 1, fp ); ierr = fread( &xmax, sizeof(double), 1, fp );
    ierr = fread( &ymin, sizeof(double), 1, fp ); ierr = fread( &ymax, sizeof(double), 1, fp );
    ierr = fread( &dval, sizeof(double), 1, fp ); ierr = fread( &dval, sizeof(double), 1, fp ); // zmin zmax
  }
  else {
    fp = fopen( grdfile, "rt" );
    ierr = fscanf( fp, "%s", dsaa_label );
    ierr = fscanf( fp, " %d %d ", &nx, &ny );
    ierr = fscanf( fp, " %lf %lf ", &xmin, &xmax );
    ierr = fscanf( fp, " %lf %lf ", &ymin, &ymax );
    ierr = fscanf( fp, " %*s %*s " );   // zmin, zmax
  }

  fclose( fp );

  nnod = nx*ny;
  dx = (xmax-xmin)/(nx-1);
  dy = (ymax-ymin)/(ny-1);

  return 0;
}


//=========================================================================
// read shape from GRD-file, reset values to zero
int cOgrd::readShape( const char *grdfile )
{

  int ierr = readGRD( grdfile ); if(ierr) return ierr;

  for( int l=0; l<nnod; l++ ) val[l]=noval;

  return 0;
}


//=========================================================================
// Grid initialization from Golden Software GRD-file
int cOgrd::readGRD( const char *grdfile )
{
  FILE *fp;
  char dsaa_label[8];
  int i,j,ierr,isBin;
  short shval;
  float fval;
  double dval;


  // check if bathymetry file is in ascii or binary format
  if( (fp = fopen( grdfile, "rb" )) == NULL ) return Err.post(Err.msgOpenFile(grdfile));
  memset( dsaa_label, 0, 5 );
  ierr = fread( dsaa_label, 4, 1, fp );
  if( !strcmp( dsaa_label,"DSAA" ) )
    isBin = 0;
  else if( !strcmp( dsaa_label,"DSBB" ) )
    isBin = 1;
  else {
    fclose(fp);
    return Err.post(Err.msgReadFile( grdfile, 1, "not GRD-file" ));
  }
  fclose(fp);


  // Read Surfer GRD-file
  if( isBin ) {
    fp = fopen( grdfile, "rb" );
    ierr = fread( dsaa_label, 4, 1, fp );
    ierr = fread( &shval, sizeof(short), 1, fp ); nx = shval;
    ierr = fread( &shval, sizeof(short), 1, fp ); ny = shval;
  }
  else {
    fp = fopen( grdfile, "rt" );
    ierr = fscanf( fp, "%s", dsaa_label );
    ierr = fscanf( fp, " %d %d ", &nx, &ny );
  }

  nnod = nx*ny;

  if( val ) delete [] val;
  val = new double[nnod];
  for( int l=0; l<nnod; l++ ) val[l]=noval;

  if( isBin ) {
    ierr = fread( &xmin, sizeof(double), 1, fp ); ierr = fread( &xmax, sizeof(double), 1, fp );
    ierr = fread( &ymin, sizeof(double), 1, fp ); ierr = fread( &ymax, sizeof(double), 1, fp );
    ierr = fread( &dval, sizeof(double), 1, fp ); ierr = fread( &dval, sizeof(double), 1, fp ); // zmin zmax
  }
  else {
    ierr = fscanf( fp, " %lf %lf ", &xmin, &xmax );
    ierr = fscanf( fp, " %lf %lf ", &ymin, &ymax );
    ierr = fscanf( fp, " %*s %*s " );   // zmin, zmax
  }

  dx = (xmax-xmin)/(nx-1);
  dy = (ymax-ymin)/(ny-1);

  for( j=0; j<ny; j++ ) {
    for( i=0; i<nx; i++ ) {

      if( isBin )
        ierr = fread( &fval, sizeof(float), 1, fp );
      else
        ierr = fscanf( fp, " %f ", &fval );

      val[get_idx(i,j)] = (double)fval;
    }
  }

  fclose( fp );

  return 0;
}



//=========================================================================
// Grid initialization from XYZ-file
int cOgrd::readXYZ( const char *fname )
{
  #define MAXRECLEN 254
  FILE *fp;
  char record[254];
  int i,j,line;
  int ordering,ydirection;
  int nxny;
  double x0,x,y0,y,z;


  // Open plain XYZ-file
  if( (fp = fopen( fname, "rt" )) == NULL )
    return utlPostError( utlErrMsgOpenFile(fname) );

  // Check xyz-file format, define number of nodes and min-max
  rewind( fp );
  for( line=0,nxny=0,xmin=ymin=RealMax,xmax=ymax=-RealMax; utlReadNextDataRecord( fp, record, &line ) != EOF; ) {
    if( sscanf( record, "%lf %lf %lf", &x, &y, &z ) != 3 ) return Err.post(Err.msgReadFile( fname, line, "X Y Z" ));
    nxny++;
    if( x < xmin ) xmin = x;
    if( x > xmax ) xmax = x;
    if( y < ymin ) ymin = y;
    if( y > ymax ) ymax = y;
  }

  // Read first two lines and define if file is row- or column-wise
  rewind( fp );
  line = 0;
  utlReadNextDataRecord( fp, record, &line );
  sscanf( record, "%lf %lf %lf", &x0, &y0, &z );
  utlReadNextDataRecord( fp, record, &line );
  sscanf( record, "%lf %lf %lf", &x, &y, &z );
  if( x0==x && y0!=y )
    ordering = COLWISE;
  else if( x0!=x && y0==y )
    ordering = ROWWISE;
  else
    return Err.post(Err.msgReadFile( fname, line, "Cannot recognise data ordering" ));

  // Define nx and ny
  rewind( fp );
  line = 0;
  utlReadNextDataRecord( fp, record, &line );
  sscanf( record, "%lf %lf %lf", &x0, &y0, &z );
  if( ordering == ROWWISE ) {
    nx = 1;
    while( utlReadNextDataRecord( fp, record, &line ) != EOF ) {
      sscanf( record, "%lf %lf %lf", &x, &y, &z );
      if( y != y0 ) break;
      nx++;
    }
    ny = nxny / nx;
    if( y > y0 )
      ydirection = BOT2TOP;
    else
      ydirection = TOP2BOT;

  }
  else if( ordering == COLWISE ) {
    ny = 1;
    while( utlReadNextDataRecord( fp, record, &line ) != EOF ) {
      sscanf( record, "%lf %lf %lf", &x, &y, &z );
      if( x != x0 ) break;
      if( ny == 1 ) {
        if( y > y0 )
          ydirection = BOT2TOP;
        else
          ydirection = TOP2BOT;
      }
      ny++;
    }
    nx = nxny / ny;
  }

  if( nx*ny != nxny )
    return Err.post( "cOgrd::readXYZ -> nx*ny != nxny" );

  // Other grid parameters
  dx = (xmax-xmin)/(nx-1);
  dy = (ymax-ymin)/(ny-1);

  nnod = nx*ny;

  // Allocate memory for z-values
  if( val ) delete [] val;
  val = new double[nnod];
  for( int l=0; l<nnod; l++ ) val[l]=noval;

  // Read z-values
  rewind( fp );
  line = 0;
  if( ordering == ROWWISE ) {
    if( ydirection == BOT2TOP ) {
      for( j=0; j<ny; j++ ) {
        for( i=0; i<nx; i++ ) {
          utlReadNextDataRecord( fp, record, &line );
          sscanf( record, "%*s %*s %lf", &val[get_idx(i,j)] );
        }
      }
    }
    else if( ydirection == TOP2BOT ) {
      for( j=ny-1; j>=0; j-- ) {
        for( i=0; i<nx; i++ ) {
          utlReadNextDataRecord( fp, record, &line );
          sscanf( record, "%*s %*s %lf", &val[get_idx(i,j)] );
        }
      }
    }
  }
  else if( ordering == COLWISE ) {
    if( ydirection == BOT2TOP ) {
      for( i=0; i<nx; i++ ) {
        for( j=0; j<ny; j++ ) {
          utlReadNextDataRecord( fp, record, &line );
          sscanf( record, "%*s %*s %lf", &val[get_idx(i,j)] );
        }
      }
    }
    else if( ydirection == TOP2BOT ) {
      for( i=0; i<nx; i++ ) {
        for( j=ny-1; j>=0; j-- ) {
          utlReadNextDataRecord( fp, record, &line );
          sscanf( record, "%*s %*s %lf", &val[get_idx(i,j)] );
        }
      }
    }
  }


  fclose( fp );

  return 0;
}


//=========================================================================
// Read grid from ASCII-raster file
int cOgrd::readRasterStream( FILE *fp, int ordering, int ydirection )
{
  int i,j;
  double x0,x,y0,y,z;


  if( ordering == ROWWISE ) {
    if( ydirection == BOT2TOP ) {
      for( j=0; j<ny; j++ )
        for( i=0; i<nx; i++ )
          if( fscanf( fp, "%lf", &val[get_idx(i,j)] ) != 1 ) return Err.post("Unexpected EOF");
    }
    else if( ydirection == TOP2BOT ) {
      for( j=ny-1; j>=0; j-- )
        for( i=0; i<nx; i++ )
          if( fscanf( fp, "%lf", &val[get_idx(i,j)] ) != 1 ) return Err.post("Unexpected EOF");
    }
    else return Err.post("Unexpected direction");
  }
  else if( ordering == COLWISE ) {
    if( ydirection == BOT2TOP ) {
      for( i=0; i<nx; i++ )
        for( j=0; j<ny; j++ )
          if( fscanf( fp, "%lf", &val[get_idx(i,j)] ) != 1 ) return Err.post("Unexpected EOF");
    }
    else if( ydirection == TOP2BOT ) {
      for( i=0; i<nx; i++ )
        for( j=ny-1; j>=0; j-- )
          if( fscanf( fp, "%lf", &val[get_idx(i,j)] ) != 1 ) return Err.post("Unexpected EOF");
    }
    else return Err.post("Unexpected direction");
  }
  else return Err.post("Unexpected Ordering");

  return 0;
}


//=========================================================================
// Cut-off a subgrid
cOgrd* cOgrd::extract( int i1, int i2, int j1, int j2 )
{
  cOgrd *grd;

  if( i1 < 0 || i2 > (nx-1) || j1 < 0 || j2 > (ny-1) ) { Err.post("subGrid: bad ranges"); return NULL; }

  grd = new cOgrd( getX(i1,0), getX(i2,0), (i2-i1+1), getY(0,j1), getY(0,j2), (j2-j1+1) );

  for( int i=i1; i<=i2; i++ ) {
    for( int j=j1; j<=j2; j++ ) {
      (*grd).setVal( getVal(i,j), (i-i1), (j-j1) );
    }
  }

  return grd;
}


//=========================================================================
// Cut-off a subgrid
cOgrd* cOgrd::extract( double x1, double x2, double y1, double y2 )
{
  int i1,i2,j1,j2;

  i1 = (int)((x1-xmin)/dx); if( i1 < 0 ) i1 = 0;
  i2 = (int)((x2-xmin)/dx); if( i2 > (nx-1) ) i2 = nx-1;
  j1 = (int)((y1-ymin)/dy); if( j1 < 0 ) j1 = 0;
  j2 = (int)((y2-ymin)/dy); if( j2 > (ny-1) ) j2 = ny-1;

  return extract( i1, i2, j1, j2 );
}

//=========================================================================
// Total reset
void cOgrd::reset()
{
  xmin = xmax = dx = 0.;
  nx = 0;
  ymin = ymax = dy = 0.;
  ny = 0;

  nnod = 0;
  noval = DEFAULT_NOVAL;

  if( val != NULL ) delete [] val;
  val = NULL;
}


//=========================================================================
// Reset values to zero
void cOgrd::resetVal()
{
  for( int l=0; l<nnod; l++ ) val[l]=noval;
}


//=========================================================================
cOgrd& cOgrd::operator= ( const cOgrd& grd )
{
  xmin=grd.xmin; xmax=grd.xmax; dx=grd.dx; nx=grd.nx;
  ymin=grd.ymin; ymax=grd.ymax; dy=grd.dy; ny=grd.ny;
  nnod=grd.nnod;

  if( val ) delete [] val;
  val = new double[nnod];
  memcpy( val, grd.val, nnod*sizeof(double) );

  return *this;
}


//=========================================================================
cOgrd& cOgrd::operator*= ( double coeff )
{

  for( int l=0; l<nnod; l++ )
    val[l] *= coeff;

  return *this;
}


//=========================================================================
cOgrd& cOgrd::operator+= ( cOgrd& grd )
{
  int l;
  int i,j,i1,i2,j1,j2;


  // if the two grids have the same shape
  if( xmin==grd.xmin && xmax==grd.xmax && nx==grd.nx && ymin==grd.ymin && ymax==grd.ymax && ny==grd.ny ) {

    for( l=0; l<nnod; l++ )
      val[l] += grd.val[l];
  }
  else { // the two grids have different shapes. Do bi-linear interpolation

    // straightforward but somewhat slow variant
    //for( l=0; l<nnod; l++ )
      //val[l] += grd.getVal( getX(l), getY(l) );

    // accelerate: use only the actual part of the grid
    i1 = (int)((grd.xmin-xmin)/dx);
    if( i1 < 0 ) i1 = 0;
    i2 = (int)((grd.xmax-xmin)/dx) + 1;
    if( i2 > nx-1 ) i2 = nx-1;
    j1 = (int)((grd.ymin-ymin)/dy);
    if( j1 < 0 ) j1 = 0;
    j2 = (int)((grd.ymax-ymin)/dy) + 1;
    if( j2 > ny-1 ) j2 = ny-1;
    for( i=i1; i<=i2; i++ ) {
      for( j=j1; j<=j2; j++ ) {
        val[get_idx(i,j)] += grd.getVal( getX(i,j), getY(i,j) );
      }
    }
  }

  return *this;
}


//=========================================================================
double& cOgrd::operator() ( int i, int j )
{
  return( val[get_idx(i,j)] );
}


//=========================================================================
double& cOgrd::operator() ( int l )
{
  return( val[l] );
}


//=========================================================================
// Get IJ-indices from the offset
void cOgrd::getIJ( int idx, int& i, int& j )
{

  // J is the inner loop (increments faster than I)
  i = idx/ny;
  j = idx - i*ny;

}


//=========================================================================
// Get IJ-indices from coordinates
int cOgrd::getIJ( double x, double y, int& i, int& j )
{
  i = (int)( (x-xmin)/(xmax-xmin)*nx );
  if( i<0 || i>(nx-1) ) return -1;
  j = (int)( (y-ymin)/(ymax-ymin)*ny );
  if( j<0 || j>(ny-1) ) return -1;

  return 0;
}


//=========================================================================
// Get offset from IJ-indices
int cOgrd::get_idx( int i, int j )
{

  // J is the inner loop (increments faster than I)
  return( int( (int)ny*i + j ) );

}


//=========================================================================
// Get value at given node
double cOgrd::getVal( int i, int j )
{

  return( val[get_idx(i,j)] );

}


//=========================================================================
// Get value at given node
double cOgrd::getVal( int idx )
{

  return( val[idx] );

}


//=========================================================================
// Set value at given node
void cOgrd::setVal( double value, int i, int j )
{

  val[get_idx(i,j)] = value;

}


//=========================================================================
// Set value at given node
void cOgrd::setVal( double value, int idx )
{

  val[idx] = value;

}


//=========================================================================
// Get maximal value on a grid
double cOgrd::getMaxVal()
{
  int l;
  double vmax;


  for( vmax=-RealMax, l=0; l<nnod; l++ )
    if( val[l] > vmax )
      vmax = val[l];

  return vmax;
}


//=========================================================================
// Get maximal value and its position on a grid
double cOgrd::getMaxVal( int& i, int& j )
{
  int l,lmax;
  double vmax;


  for( lmax=0,vmax=-RealMax, l=0; l<nnod; l++ ) {
    if( val[l] > vmax ) {
      vmax = val[l];
      lmax = l;
    }
  }

  getIJ( lmax, i, j );

  return vmax;
}


//=========================================================================
// Get minimal value on a grid
double cOgrd::getMinVal()
{
  int l;
  double vmin;


  for( vmin=RealMax, l=0; l<nnod; l++ )
    if( val[l] < vmin )
      vmin = val[l];

  return vmin;
}


//=========================================================================
// Get minimal value and its position on a grid
double cOgrd::getMinVal( int& i, int& j )
{
  int l,lmin;
  double vmin;


  for( lmin=0,vmin=RealMax, l=0; l<nnod; l++ ) {
    if( val[l] < vmin ) {
      vmin = val[l];
      lmin = l;
    }
  }

  getIJ( lmin, i, j );

  return vmin;
}


//=========================================================================
// Get maximal absolute value on a grid
double cOgrd::getMaxAbsVal()
{
  int l;
  double vmax;


  for( vmax=-RealMax, l=0; l<nnod; l++ )
    if( fabs(val[l]) > vmax )
      vmax = fabs(val[l]);

  return vmax;
}


//=========================================================================
// Get maximal absolute value and its position on a grid
double cOgrd::getMaxAbsVal( int& i, int& j )
{
  int l,lmax;
  double vmax;


  for( lmax=0,vmax=-RealMax, l=0; l<nnod; l++ ) {
    if( fabs(val[l]) > vmax ) {
      vmax = fabs(val[l]);
      lmax = l;
    }
  }

  getIJ( lmax, i, j );

  return vmax;
}


//=========================================================================
// Get maximal absolute value along grid boundaries
double cOgrd::getMaxAbsValBnd()
{
  int i,j;
  double vmax=-RealMax;

  for( i=0; i<nx; i++ ) {
    if( fabs(val[get_idx(i,0)]) > vmax ) vmax = fabs(val[get_idx(i,0)]);
    if( fabs(val[get_idx(i,ny-1)]) > vmax ) vmax = fabs(val[get_idx(i,ny-1)]);
  }

  for( j=0; j<ny; j++ ) {
    if( fabs(val[get_idx(0,j)]) > vmax ) vmax = fabs(val[get_idx(0,j)]);
    if( fabs(val[get_idx(nx-1,j)]) > vmax ) vmax = fabs(val[get_idx(nx-1,j)]);
  }

  return vmax;
}


//=========================================================================
// Get value with interpolation (bi-linear)
double cOgrd::getVal( double x, double y )
{
  int i0,j0;
  double fx,fy,val_l,val_r,result;


  i0 = (int)((x-xmin)/dx);
  if( i0<0 || (i0+1)>=nx ) return(noval);
  j0 = (int)((y-ymin)/dy);
  if( j0<0 || (j0+1)>=ny ) return(noval);

  fx = (x - (xmin+dx*i0))/dx;
  fy = (y - (ymin+dy*j0))/dy;

  val_l = (1-fy)*getVal(i0,j0) + fy*getVal(i0,j0+1);
  val_r = (1-fy)*getVal(i0+1,j0) + fy*getVal(i0+1,j0+1);

  result = (1-fx)*val_l + fx*val_r;

  return( result );
}


//=========================================================================
// Get longitude from IJ-indeces
double cOgrd::getX( int i, int j )
{
  return( xmin + i*dx );
}


//=========================================================================
// Get longitude from the offset
double cOgrd::getX( int idx )
{
  int i,j;

  getIJ( idx, i, j );
  return( xmin + i*dx );
}


//=========================================================================
// Get lattitude from IJ-indeces
double cOgrd::getY( int i, int j )
{
  return( ymin + j*dy );
}


//=========================================================================
// Get lattitude from the offset
double cOgrd::getY( int idx )
{
  int i,j;

  getIJ( idx, i, j );
  return( ymin + j*dy );
}


//=========================================================================
// Check if the shapes are equal
int cOgrd::isSameShapeTo( cOgrd& grd )
{
  if( xmin != grd.xmin ) return 0;
  if( xmax != grd.xmax ) return 0;
  if( nx != grd.nx ) return 0;
  if( ymin != grd.ymin ) return 0;
  if( ymax != grd.ymax ) return 0;
  if( ny != grd.ny ) return 0;

  return 1;
}


//=========================================================================
// INtersection region with another grid
int cOgrd::getIntersectionRegion( const cOgrd &grd, int& imin, int& imax, int& jmin, int& jmax )
{

  if( xmin < grd.xmin ) {
    if( xmax < grd.xmin ) return -1;
    imin = (int)((grd.xmin-xmin)/dx);
  }
  else if( xmin <= grd.xmax ) {
    imin = 0;
  }
  else
    return -1;

  if( xmax < grd.xmin )
    return -1;
  else if( xmax <= grd.xmax ) {
    imax = nx-1;
  }
  else {
    imax = (int)((grd.xmax-xmin)/dx);
  }

  if( ymin < grd.ymin ) {
    if( ymax < grd.ymin ) return -1;
    jmin = (int)((grd.ymin-ymin)/dy);
  }
  else if( ymin <= grd.ymax ) {
    jmin = 0;
  }
  else
    return -1;

  if( ymax < grd.ymin )
    return -1;
  else if( ymax <= grd.ymax ) {
    jmax = ny-1;
  }
  else {
    jmax = (int)((grd.ymax-ymin)/dy);
  }

  return 0;
}


//=========================================================================
// Interpolate grid values from another O-grid (bi-linear)
int cOgrd::interpolateFrom( cOgrd &grd, int resetValues )
{
  int ierr,imin,imax,jmin,jmax;
  double value;

  if( resetValues ) resetVal();

  ierr = getIntersectionRegion( grd, imin, imax, jmin, jmax );
  if(ierr) return 0;

  for( int i=imin; i<=imax; i++ ) {
    for( int j=jmin; j<=jmax; j++ ) {
      value = grd.getVal( getX(i,j), getY(i,j) );
      if( value != grd.noval ) val[get_idx(i,j)] = value;
    }
  }

  return( 0 );
}


//=========================================================================
// Get nearest node
int cOgrd::getNearestIdx( double x0, double y0 )
{
  int i0,j0;
  int l,lmin;
  double dist2,dist2min;


  if( x0<xmin || x0>xmax || y0<ymin || y0>ymax )
    return -1;

  i0 = (int)((x0-xmin)/dx);
  j0 = (int)((y0-ymin)/dy);

  l = get_idx(i0,j0);
  dist2min = (x0-getX(l))*(x0-getX(l)) + (y0-getY(l))*(y0-getY(l));
  lmin = l;

  l = get_idx(i0+1,j0);
  dist2 = (x0-getX(l))*(x0-getX(l)) + (y0-getY(l))*(y0-getY(l));
  if( dist2 < dist2min ) { dist2min = dist2; lmin = l; }

  l = get_idx(i0,j0+1);
  dist2 = (x0-getX(l))*(x0-getX(l)) + (y0-getY(l))*(y0-getY(l));
  if( dist2 < dist2min ) { dist2min = dist2; lmin = l; }

  l = get_idx(i0+1,j0+1);
  dist2 = (x0-getX(l))*(x0-getX(l)) + (y0-getY(l))*(y0-getY(l));
  if( dist2 < dist2min ) { dist2min = dist2; lmin = l; }

  return lmin;
}


//=========================================================================
// Get nearest conditioned node
int cOgrd::getNearestIdx( double x0, double y0, double rangemin, double rangemax )
{
  int i,j,i0,j0,rad;
  int l,lmin;
  double dist2,dist2min;


  lmin = getNearestIdx( x0, y0 );
  if( lmin == -1 )
    return lmin;

  if( val[lmin] >= rangemin && val[lmin] <= rangemax )
    return lmin;

  getIJ( lmin, i0,j0 );

  for( lmin=-1,rad=1; rad<nx && rad<ny; rad++ ) {

    dist2min = RealMax;

    for( i=i0-rad; i<=i0+rad; i++ )
      for( j=j0-rad; j<=j0+rad; j++ ) {
        if( iabs(i-i0) != rad && iabs(j-j0) != rad ) continue;
        if( i<0 || i>nx-1 || j<0 || j>ny-1 ) continue;
        l = get_idx(i,j);
        if( val[l] < rangemin || val[l] > rangemax ) continue;
        dist2 = (x0-getX(l))*(x0-getX(l)) + (y0-getY(l))*(y0-getY(l));
        if( dist2 < dist2min ) { dist2min = dist2; lmin = l; }
      }

    if( lmin > 0 ) break;
  }

  return lmin;
}


//=========================================================================
// Smooth data on grid
void cOgrd::smooth( int radius )
{
  int i,j,k,ik,jk;
  int l;
  double sumwt;
  double wt[10] = { 1.0, 0.5, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25 };

  if( radius == 0 ) return;

  cOgrd tmp( *this );

  for( i=0; i<nx; i++ ) {
    for( j=0; j<ny; j++ ) {

      l = get_idx(i,j);

      for( sumwt=tmp(l)=0, k=0; k<=radius; k++ ) {
        for( ik=i-k; ik<=i+k; ik++ ) {
          if( ik<0 || ik>=nx ) continue;
          for( jk=j-k; jk<=j+k; jk++ ) {
            if( jk<0 || jk>=ny ) continue;
            if( iabs(ik-i)==k || iabs(jk-j)==k ) {
              tmp(l) += wt[k] * ((*this)(ik,jk));
              sumwt += wt[k];
            }
          }
        }
      }
      tmp(l) /= sumwt;
    }
  }

  *this = tmp;
}



//=========================================================================
// write to GRD-file
int cOgrd::writeGRD( const char *fname )
{
  FILE *fp;
  int i,j,cnt;


  fp = fopen( fname, "wt" );

  fprintf( fp, "DSAA\n" );
  fprintf( fp, "%d %d\n", nx, ny );
  fprintf( fp, "%f %f\n", xmin, xmax );
  fprintf( fp, "%f %f\n", ymin, ymax );
  fprintf( fp, "%f %f\n", getMinVal(), getMaxVal() );

  for( cnt=0, j=0; j<ny; j++ ) {
    for( i=0; i<nx; i++ ) {
      cnt++;
      fprintf( fp, " %g", val[get_idx(i,j)] );
      if( cnt == 10 ) {
        fprintf( fp, "\n" );
        cnt = 0;
      }
    }
    fprintf( fp, "\n\n" );
    cnt = 0;
  }

  fclose( fp );

  return 0;
}


//=========================================================================
// write to GRD-file: binary version
int cOgrd::writeGRDbin( const char *fname )
{
  FILE *fp;
  short i2buf;
  float r4buf;
  double r8buf;
  int i,j;


  fp = fopen( fname, "wb" );

  fwrite( "DSBB", 4,1, fp );
  i2buf = (short)nx; fwrite( &i2buf, sizeof(short), 1, fp );
  i2buf = (short)ny; fwrite( &i2buf, sizeof(short), 1, fp );
  fwrite( &xmin, sizeof(double), 1, fp );
  fwrite( &xmax, sizeof(double), 1, fp );
  fwrite( &ymin, sizeof(double), 1, fp );
  fwrite( &ymax, sizeof(double), 1, fp );
  r8buf = (double)getMinVal(); fwrite( &r8buf, sizeof(double), 1, fp );
  r8buf = (double)getMaxVal(); fwrite( &r8buf, sizeof(double), 1, fp );

  for( j=0; j<ny; j++ ) {
    for( i=0; i<nx; i++ ) {
      r4buf = (float)val[get_idx(i,j)];
      fwrite( &r4buf, sizeof(float), 1, fp );
    }
  }

  fclose( fp );

  return 0;
}


//=========================================================================
// write in ascii 3 column-format
int cOgrd::writeXYZ( const char *xyzfile )
{
  FILE *fp;
  int i,j,l;

  fp = fopen( xyzfile, "wt" );

  for( j=0; j<ny; j++ ) {
    for( i=0; i<nx; i++ ) {
      l = get_idx(i,j);
      fprintf( fp, " %g %g %g\n", getX(l), getY(l), val[l] );
    }
  }

  fclose( fp );

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/14: cOgrd.h
// RELATIVE PATH: easyWave-cuda/cOgrd.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#ifndef OGRD_H
#define OGRD_H

class cOgrd
{

protected:


public:
  int nx,ny;
  int nnod;
  double noval;
  double xmin,xmax;
  double ymin,ymax;
  double dx,dy;
  double *val;

  cOgrd();
  cOgrd( const cOgrd& );
  cOgrd( double xmin0, double xmax0, int nx0, double ymin0, double ymax0, int ny0 );
  cOgrd( double xmin0, double xmax0, double dx0, double ymin0, double ymax0, double dy0 );
  ~cOgrd();

  void setNoval( double val );
  double getNoval();
  int initialize( double xmin0, double xmax0, int nx0, double ymin0, double ymax0, int ny0 );
  int initialize( double xmin0, double xmax0, double dx0, double ymin0, double ymax0, double dy0 );
  int readShape( const char *grdfile );
  int readHeader( const char *grdfile );
  int readGRD( const char *grdfile );
  int readXYZ( const char *xyzfile );
  int readRasterStream( FILE *fp, int ordering, int ydirection );
  cOgrd* extract( int i1, int i2, int j1, int j2 );
  cOgrd* extract( double x1, double x2, double y1, double y2 );
  int get_idx( int i, int j );
  double& operator() ( int i, int j );
  double& operator() ( int idx );
  cOgrd& operator= ( const cOgrd& grd );
  cOgrd& operator*= ( double coeff );
  cOgrd& operator+= ( cOgrd& grd );
  void getIJ( int idx, int& i, int& j );
  int getIJ( double x, double y, int& i, int& j );
  double getX( int i, int j );
  double getX( int idx );
  double getY( int i, int j );
  double getY( int idx );
  double getVal( int idx );
  double getVal( int i, int j );
  double getVal( double x, double y );
  double getMaxVal();
  double getMaxVal( int& i, int& j );
  double getMinVal();
  double getMinVal( int& i, int& j );
  double getMaxAbsVal();
  double getMaxAbsVal( int& i, int& j );
  double getMaxAbsValBnd();
  void setVal( double value, int i, int j );
  void setVal( double value, int idx );
  void reset();
  void resetVal();
  int getIntersectionRegion( const cOgrd &grd, int& imin, int& imax, int& jmin, int& jmax );
  int interpolateFrom( cOgrd &grd, int resetValues );
  int getNearestIdx( double x, double y );
  int getNearestIdx( double x, double y, double rangemin, double rangemax );
  int equalTo( cOgrd& grd );
  int isSameShapeTo( cOgrd& grd );
  void smooth( int radius );
  int writeGRD( const char *fname );
  int writeGRDbin( const char *fname );
  int writeXYZ( const char *fname );
};


#endif  // OGRD_H



////////////////////////////////////////////////////////////////////////////////
// FILE 3/14: cOkadaEarthquake.cpp
// RELATIVE PATH: easyWave-cuda/cOkadaEarthquake.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

// cOkadaEarthquake.cpp: implementation of the cOkadaEarthquake class
//
//=========================================================================
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "utilits.h"
#include "cOkadaEarthquake.h"



//=========================================================================
cOkadaEarthquake::cOkadaEarthquake()
{
  finalized = 0;
  m0 = 0;
  nfault = 1;
  fault = new cOkadaFault [1];
}


//=========================================================================
cOkadaEarthquake::~cOkadaEarthquake()
{
  if( fault != NULL ) delete [] fault;
}


//=========================================================================
// Read fault(s) from a file
int cOkadaEarthquake::read( char *fname )
{
  FILE *fp;
  char record[256];
  int ierr;

  nfault = utlGetNumberOfRecords( fname );
  if( fault != NULL ) delete [] fault;
  fault = new cOkadaFault [nfault];

  if( (fp = fopen(fname,"rt")) == NULL ) return Err.post(Err.msgOpenFile(fname));

  for( int n=0, line=0; n<nfault; n++ ) {
    ierr = utlReadNextRecord(fp, record, &line); if( ierr == EOF ) return Err.post(Err.msgReadFile(fname, line, "Unexpected EOF"));
    ierr = fault[n].read( record ); if(ierr) return ierr;
  }

  fclose( fp );

  return 0;
}


//=========================================================================
// check all ruptures for parameter integrity
int cOkadaEarthquake::finalizeInput()
{
  char msg[32];
  int ierr,n;


  for( m0=0., n=0; n<nfault; n++ ) {

    ierr = fault[n].check();

    if( ierr ) {
      Err.post( "Fault number: %d", n+1 );
      return( 10*n + ierr );
    }

    m0 += fault[n].getM0();

  }

  finalized = 1;

  return 0;
}


//=========================================================================
double cOkadaEarthquake::getM0()
{
  if( !finalized ) { Err.post( "cOkadaEarthquake::getM0: eq not finalized" ); return -RealMax; }

  return m0;
}

//=========================================================================
double cOkadaEarthquake::getMw()
{
  if( !finalized ) { Err.post( "cOkadaEarthquake::getMw: eq not finalized" ); return -RealMax; }

  return( 2./3.*(log10(m0)-9.1) );
}


//=========================================================================
// get ruptured area to calculate surface displacement
int cOkadaEarthquake::getDeformArea( int round, double& lonmin, double& lonmax, double& latmin, double& latmax )
{
  int ierr;
  double xmin,xmax,ymin,ymax;


  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");

  lonmin = latmin = RealMax;
  lonmax = latmax = -RealMax;

  for( int n=0; n<nfault; n++ ) {

    ierr = fault[n].getDeformArea( xmin, xmax, ymin, ymax ); if(ierr) return ierr;

    if( xmin < lonmin ) lonmin = xmin; if( xmax > lonmax ) lonmax = xmax;
    if( ymin < latmin ) latmin = ymin; if( ymax > latmax ) latmax = ymax;
  }

  if( round ) {
    lonmin = floor( lonmin ); lonmax = ceil( lonmax );
    latmin = floor( latmin ); latmax = ceil( latmax );
  }

  return 0;
}


//=========================================================================
// Calculate surface displacements by summing effect from all ruptures
int cOkadaEarthquake::calculate( double lon, double lat, double& uz, double& ulon, double &ulat )
{
  int n,ierr;
  double uzf,ulonf,ulatf;


  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");

  for( ulon=ulat=uz=0, n=0; n<nfault; n++ ) {
    ierr = fault[n].calculate( lon, lat, uzf, ulonf, ulatf ); if(ierr) return ierr;
    uz+= uzf; ulon += ulonf; ulat += ulatf;
  }

  return 0;
}


//=========================================================================
// Calculate surface displacements by summing effect from all ruptures
int cOkadaEarthquake::calculate( double lon, double lat, double& uz )
{
  int n,ierr;
  double uzf;


  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");

  for( uz=0, n=0; n<nfault; n++ ) {
    ierr = fault[n].calculate( lon, lat, uzf ); if(ierr) return ierr;
    uz += uzf;
  }

  return 0;
}


//=========================================================================
// Calculate surface displacements by summing effect from all ruptures
int cOkadaEarthquake::calculate( cOgrd& uZ )
{
  int i,j,n,ierr;
  double uzf;


  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");
  ierr = setGrid( uZ ); if( ierr ) return ierr;

  // calculate displacenents on a grid
  for( i=0; i<uZ.nx; i++ ) {
    for( j=0; j<uZ.ny; j++ ) {

      for( n=0; n<nfault; n++ ) {
        ierr = fault[n].calculate( uZ.getX(i,j), uZ.getY(i,j), uzf ); if(ierr) return ierr;
        uZ(i,j) = uZ(i,j) + uzf;
      }

    }
  }

  return 0;
}


//=========================================================================
// Calculate surface displacements by summing effect from all ruptures
int cOkadaEarthquake::calculate( cOgrd& uZ, cOgrd& uLon, cOgrd& uLat )
{
  int i,j,n,ierr;
  double uzf,ulonf,ulatf;

  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");
  ierr = setGrid( uZ ); if(ierr) return ierr;

  uLon = uZ;
  uLat = uZ;

  // calculate displacenents on a grid
  for( i=0; i<uZ.nx; i++ ) {
    for( j=0; j<uZ.ny; j++ ) {

      for( n=0; n<nfault; n++ ) {
        ierr = fault[n].calculate( uZ.getX(i,j), uZ.getY(i,j), uzf, ulonf, ulatf ); if(ierr) return ierr;
        uZ(i,j) = uZ(i,j) + uzf;
        uLon(i,j) = uLon(i,j) + ulonf;
        uLat(i,j) = uLat(i,j) + ulatf;
      }

    }
  }

  return 0;
}


//=========================================================================
// Check and prepare grid for calculations
int cOkadaEarthquake::setGrid( cOgrd& u )
{
  int ierr;


  if( u.xmin == u.xmax || u.ymin == u.ymax ) {
    ierr = getDeformArea( 1, u.xmin, u.xmax, u.ymin, u.ymax ); if(ierr) return ierr;
  }

  if( u.nx*u.ny != 0 && u.dx*u.dy != 0 )
    u.resetVal();
  else if( u.nx*u.ny != 0 )
    u.initialize( u.xmin, u.xmax, u.nx, u.ymin, u.ymax, u.ny );
  else if( u.dx*u.dy != 0 )
    u.initialize( u.xmin, u.xmax, u.dx, u.ymin, u.ymax, u.dy );
  else {
    u.dx = u.dy = 0.02; // a bit more than 1 arc minute (0.0166667)
    u.initialize( u.xmin, u.xmax, u.dx, u.ymin, u.ymax, u.dy );
  }

  return 0;
}


//=========================================================================
int cOkadaEarthquake::calculate( cObsArray& arr )
{
  int k,n,ierr;
  double uzf,ulonf,ulatf;


  if( !finalized ) return Err.post("cOkadaEarthquake::calculate: eq not finalized");

  for( k=0; k<arr.nPos; k++ ) {
    for( arr.obs[k][0]=arr.obs[k][1]=arr.obs[k][2]=0., n=0; n<nfault; n++ ) {
      ierr = fault[n].calculate( arr.lon[k], arr.lat[k], uzf, ulonf, ulatf ); if(ierr) return ierr;
      arr.obs[k][0] += ulonf;
      arr.obs[k][1] += ulatf;
      arr.obs[k][2] += uzf;
    }
  }

  return 0;
}


//=========================================================================
// print earthquake parameter data into a new string
char* cOkadaEarthquake::sprint()
{
  char *info,buf[256];
  int n,bufsize;


  bufsize = 64 + nfault*128;
  info = new char[bufsize];

  sprintf( info, "Mw=%.2f M0=%-g", getMw(), getM0() );
  sprintf( buf, "\nNumber of faults: %-3d", nfault ); strcat( info, buf );
  for( n=0; n<nfault; n++ ) {
    sprintf( buf, "\n  Fault %d(%d): length=%-.1f  width=%-.1f  slip=%-.2f  top=%-.2f",
             n+1, nfault, fault[n].length/1000, fault[n].width/1000, fault[n].slip, fault[n].getZtop()/1000 );
    strcat( info, buf );
  }

  return info;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/14: cOkadaEarthquake.h
// RELATIVE PATH: easyWave-cuda/cOkadaEarthquake.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#ifndef OKADAEARTHQUAKE_H
#define OKADAEARTHQUAKE_H

#include "cOgrd.h"
#include "cSphere.h"
#include "cOkadaFault.h"


class cOkadaEarthquake
{
protected:

  int finalized;
  int getDeformArea( int round, double& lonmin, double& lonmax, double& latmin, double& latmax );
  int setGrid( cOgrd& u );

public:

  int nfault;            // total nuber of Okada faults
  double m0;             // total earthquake moment
  cOkadaFault *fault;    // array of composing faults

  cOkadaEarthquake();
  ~cOkadaEarthquake();
  int read( char *fname );
  int finalizeInput();
  double getM0();
  double getMw();
  int calculate( double lon, double lat, double& uz );
  int calculate( double lon, double lat, double& uz, double& ulon, double &ulat );
  int calculate( cObsArray& arr );
  int calculate( cOgrd& uZ );
  int calculate( cOgrd& uZ, cOgrd& uLon, cOgrd& uLat );
  char *sprint();

};

#endif // OKADAEARTHQUAKE_H



////////////////////////////////////////////////////////////////////////////////
// FILE 5/14: cOkadaFault.cpp
// RELATIVE PATH: easyWave-cuda/cOkadaFault.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#include <stdio.h>
#include <string.h>
#include "utilits.h"
#include "cOkadaFault.h"

static const double Rearth=6384.e+3;

//=========================================================================
// Constructor
cOkadaFault::cOkadaFault()
{
  // obligatory user parameters
  lat = lon = depth = strike = dip = rake = RealMax;
  // optional user parameters
  mw = slip = length = width = 0.;
  adjust_depth = 0;
  // default values
  refpos = FLT_POS_C;
  mu = 3.5e+10;
  // derivative parameters
  zbot = sind = cosd = sins = coss = tand = coslat = wp = dslip = sslip = 0;
  // flags
  checked = 0;
}



//=========================================================================
// Destructor
cOkadaFault::~cOkadaFault()
{
}



//=========================================================================
// read fault parameters from input string. read only. consistency check in separate method
int cOkadaFault::read( char *faultparam )
{
  char *cp,buf[64];
  int ierr;


  // origin location
  cp = strstr( faultparam, "-location" );
  if( cp ) {
    if( sscanf( cp, "%*s %lf %lf %lf", &lon, &lat, &depth ) != 3 ) return Err.post( "cOkadaFault::read: position" );
    depth *= 1000;
  }

  // adjust depth if fault breaks through surface
  cp = strstr( faultparam, "-adjust_depth" );
  if( cp ) adjust_depth = 1;

  // reference point
  cp = strstr( faultparam, "-refpos" );
  if( cp  ) {
    if( sscanf( cp, "%*s %s", buf ) != 1 ) return Err.post( "cOkadaFault::read: refpos" );
    if( !strcmp( buf, "C" ) || !strcmp( buf, "c" ) )
      refpos = FLT_POS_C;
    else if( !strcmp( buf, "MT" ) || !strcmp( buf, "mt" ) )
      refpos = FLT_POS_MT;
    else if( !strcmp( buf, "BT" ) || !strcmp( buf, "bt" ) )
      refpos = FLT_POS_BT;
    else if( !strcmp( buf, "BB" ) || !strcmp( buf, "bb" ) )
      refpos = FLT_POS_BB;
    else if( !strcmp( buf, "MB" ) || !strcmp( buf, "mb" ) )
      refpos = FLT_POS_MB;
    else
      return Err.post( "cOkadaFault::read: refpos" );
  }

  // magnitude
  cp = strstr( faultparam, "-mw" );
  if( cp ) if( sscanf( cp, "%*s %lf", &mw ) != 1 ) return Err.post( "cOkadaFault::read: mw" );

  // slip
  cp = strstr( faultparam, "-slip" );
  if( cp ) {
    if( sscanf( cp, "%*s %lf", &slip ) != 1 ) return Err.post( "cOkadaFault::read: slip" );
    if( slip < 1.e-6 ) slip = 1.e-6;
  }

  // strike
  cp = strstr( faultparam, "-strike" );
  if( cp ) if( sscanf( cp, "%*s %lf", &strike ) != 1 ) return Err.post( "cOkadaFault::read: strike" );

  // dip
  cp = strstr( faultparam, "-dip" );
  if( cp ) if( sscanf( cp, "%*s %lf", &dip ) != 1 ) return Err.post( "cOkadaFault::read: dip" );

  // rake
  cp = strstr( faultparam, "-rake" );
  if( cp ) if( sscanf( cp, "%*s %lf", &rake ) != 1 ) return Err.post( "cOkadaFault::read: rake" );

  // length and width
  cp = strstr( faultparam, "-size" );
  if( cp ) {
    if( sscanf( cp, "%*s %lf %lf", &length, &width ) != 2 ) return Err.post( "cOkadaFault::read: size" );
    length *= 1000;
    width *= 1000;
  }

  // rigidity
  cp = strstr( faultparam, "-rigidity" );
  if( cp ) if( sscanf( cp, "%*s %lf", &mu ) != 1 ) return Err.post( "cOkadaFault::read: rigidity" );


  // check fault data for integrity
  //ierr = check(); if(ierr) return ierr;

  return 0;
}



//================================================================================
int cOkadaFault::check()
// Check readed fault parameters for consistency and calculate secondary parameters
{

  // check necessary parameters
  if( lon == RealMax ) { Err.post( "cOkadaFault::check: lon" ); return FLT_ERR_DATA; }
  if( lat == RealMax ) { Err.post( "cOkadaFault::check: lat" ); return FLT_ERR_DATA; }
  if( depth == RealMax ) { Err.post( "cOkadaFault::check: depth" ); return FLT_ERR_DATA; }
  if( strike == RealMax ) { Err.post( "cOkadaFault::check: strike" ); return FLT_ERR_STRIKE; }
  if( rake == RealMax ) { Err.post( "cOkadaFault::check: rake" ); return FLT_ERR_DATA; }
  if( dip == RealMax ) { Err.post( "cOkadaFault::check: dip" ); return FLT_ERR_DATA; }

  // cache trigonometric expressions
  sind = sindeg( dip );
  cosd = cosdeg( dip );
  sins = sindeg( 90-strike );
  coss = cosdeg( 90-strike );
  tand = tandeg( dip );
  coslat = cosdeg( lat );

  // branching through given parameters (the full solution table see end of file)
  if( !mw && !slip ) {
    Err.post( "cOkadaFault::check: not enough data" ); return FLT_ERR_DATA;
  }
  else if( !mw && slip ) {
    if( !length && !width ) {
      Err.post( "cOkadaFault::check: not enough data" ); return FLT_ERR_DATA;
    }
    else if( length && !width ) {
      width = length/2;
    }
    else if( !length && width ) {
      length = 2*width;
    }
    else if( length && width ) {
    }
    else {
      Err.post( "cOkadaFault::check: internal error" ); return FLT_ERR_INTERNAL;
    }

    mw = 2./3. * (log10(mu*length*width*slip) - 9.1);
  }
  else if( mw && !slip ) {
    if( !length && !width ) {
      // scaling relations used by JMA
      length = pow( 10., -1.80 + 0.5*mw ) * 1000;
      width = length/2;
    }
    else if( length && !width ) {
      width = length/2;
    }
    else if( !length && width ) {
      length = 2*width;
    }
    else if( length && width ) {
    }
    else {
      Err.post( "cOkadaFault::check: internal error" ); return FLT_ERR_INTERNAL;
    }
    slip = mw2m0() / mu / length / width;
  }
  else if( mw && slip ) {
    if( !length && !width ) {
      double area = mw2m0() / mu / slip;
      length = sqrt( 2 * area );
      width = length/2;
    }
    else if( length && !width ) {
      width = mw2m0() / mu / slip / length;
    }
    else if( !length && width ) {
      length = mw2m0() / mu / slip / width;
    }
    else if( length && width ) {
      if( fabs( 1 - mu*slip*length*width/mw2m0() ) > 0.01 ) {
        Err.post( "cOkadaFault::check: data inconsistency" ); return FLT_ERR_DATA;
      }
    }
    else {
      Err.post( "cOkadaFault::check: internal error" ); return FLT_ERR_INTERNAL;
    }
  }

  // calculate bottom of the fault
  switch( refpos ) {
    double ztop;
  case FLT_POS_C:
    ztop = depth - width/2*sind;
    if( ztop < 0 ) {
      if( adjust_depth ) {
        ztop = 0.;
        depth = ztop + width/2*sind;
      }
      else {
        Err.post( "cOkadaFault::check: negative ztop" ); 
        return FLT_ERR_ZTOP;
      } 
    }
    zbot = depth + width/2*sind;
    break;
  case FLT_POS_MT:
  case FLT_POS_BT:
    zbot = depth + width*sind;
    break;
  case FLT_POS_BB:
  case FLT_POS_MB:
    ztop = depth - width*sind;
    if( ztop < 0 ) {
      if( adjust_depth ) {
        ztop = 0.;
        depth = ztop + width*sind;
      }
      else {
        Err.post( "cOkadaFault::check: negative ztop" ); 
        return FLT_ERR_ZTOP;
      } 
    }
    zbot = depth;
    break;
  }

  // slip components
  dslip = slip*sindeg(rake);
  sslip = slip*cosdeg(rake);

  // surface projection of width
  wp = width*cosd;

  checked = 1;

  return 0;
}


//=========================================================================
double cOkadaFault::mw2m0()
{
  return pow(10., 3.*mw/2 + 9.1);
}


//=========================================================================
double cOkadaFault::getM0()
{
  if( !checked ) { Err.post( "cOkadaFault::getM0: fault not checked" ); return -RealMax; }

  return mw2m0();
}

//=========================================================================
double cOkadaFault::getMw()
{
  if( !checked ) { Err.post( "cOkadaFault::getMw: fault not checked" ); return -RealMax; }

  return mw;
}


//=========================================================================
double cOkadaFault::getZtop()
{
  return( zbot - width*sind );
}


//=========================================================================
int cOkadaFault::global2local( double glon, double glat, double& lx, double& ly )
// from global geographical coordinates into local Okada's coordinates
{
  double x,y;

  // center coordinate system to refpos (lon/lat), convert to meters
  y = Rearth * g2r(glat - lat);
  x = Rearth * coslat * g2r(glon - lon);

  // rotate according to strike
  lx =  x*coss + y*sins;
  ly = -x*sins + y*coss;

  // finally shift to Okada's origin point (BB)
  switch( refpos ) {
  case FLT_POS_C:  lx = lx + length/2; ly = ly + wp/2; break;
  case FLT_POS_MT: lx = lx + length/2; ly = ly + wp  ; break;
  case FLT_POS_BT: lx = lx           ; ly = ly + wp  ; break;
  case FLT_POS_BB: lx = lx           ; ly = ly       ; break;
  case FLT_POS_MB: lx = lx + length/2; ly = ly       ; break;
  }

  return 0;
}



//=========================================================================
int cOkadaFault::local2global( double lx, double ly, double& glon, double& glat )
// from local Okada's coordinates to global geographical
{
  double x,y,gx,gy;


  // define local coordinates relative to the fault refpos
  switch( refpos ) {
  case FLT_POS_C:  x = lx - length/2; y = ly - wp/2; break;
  case FLT_POS_MT: x = lx - length/2; y = ly - wp  ; break;
  case FLT_POS_BT: x = lx           ; y = ly - wp  ; break;
  case FLT_POS_BB: x = lx           ; y = ly       ; break;
  case FLT_POS_MB: x = lx - length/2; y = ly       ; break;
  }

  // back-rotate to geographical axes (negative strike!). Values are still in meters!
  gx =  x*coss + y*(-sins);
  gy = -x*(-sins) + y*coss;

  // convert meters to degrees. This is offset in degrees relative to refpos. Add refpos coordinates for absolute values
  glat = r2g(gy/Rearth) + lat;
  glon = r2g(gx/Rearth/cosdeg(lat)) + lon;

  return 0;
}



//=========================================================================
// get ruptured area to calculate surface displacement
// parameter rand accounts for lateral enlargement at rands of rupture surface projection
int cOkadaFault::getDeformArea( double& lonmin, double& lonmax, double& latmin, double& latmax )
{
  #define FLT_NL 2    // significant deformation area along length (in length units)
  #define FLT_NW 5    // significant deformation area along width (in width units)
  int ierr;
  double dxC,dyC,l2,w2,glon,glat;


  if( !checked ) { Err.post( "cOkadaFault::getDeformArea: attempt with non-checked fault" ); return FLT_ERR_INTERNAL; }

  // follow rectangle around the fault
  dxC = FLT_NL * length;
  l2 = length/2;
  dyC = FLT_NW * wp;
  w2 = wp/2;

  local2global( dxC+l2, dyC+w2, glon, glat );
  lonmin = lonmax = glon;
  latmin = latmax = glat;

  local2global( -dxC+l2, dyC+w2, glon, glat );
  if( glon<lonmin ) lonmin = glon; if( glon>lonmax ) lonmax = glon;
  if( glat<latmin ) latmin = glat; if( glat>latmax ) latmax = glat;

  local2global( -dxC+l2, -dyC+w2, glon, glat );
  if( glon<lonmin ) lonmin = glon; if( glon>lonmax ) lonmax = glon;
  if( glat<latmin ) latmin = glat; if( glat>latmax ) latmax = glat;

  local2global( dxC+l2, -dyC+w2, glon, glat );
  if( glon<lonmin ) lonmin = glon; if( glon>lonmax ) lonmax = glon;
  if( glat<latmin ) latmin = glat; if( glat>latmax ) latmax = glat;

  return 0;
}



//=========================================================================
int cOkadaFault::calculate( double lon0, double lat0, double& uz, double& ulon, double &ulat )
{
  int ierr;
  double x,y,ux,uy;


  if( !checked ) { Err.post( "cOkadaFault::calculate: attempt with non-checked fault" ); return FLT_ERR_INTERNAL; }

  global2local( lon0, lat0, x, y );

  // Okada model
  okada( length, width, zbot, sind, cosd, sslip, dslip, x, y, 1, &ux,&uy,&uz );

  // back-rotate horizontal deformations to global coordinates (negative strike!)
  ulon =  ux*coss + uy*(-sins);
  ulat = -ux*(-sins) + uy*coss;

  return 0;
}



//=========================================================================
int cOkadaFault::calculate( double lon0, double lat0, double &uz )
{
  int ierr;
  double x,y,ux,uy;


  if( !checked ) { Err.post( "cOkadaFault::calculate: attempt with non-checked fault" ); return FLT_ERR_INTERNAL; }

  global2local( lon0, lat0, x, y );

  // Okada model
  okada( length, width, zbot, sind, cosd, sslip, dslip, x, y, 0, &ux,&uy,&uz );

  return 0;
}


//======================================================================================
// Input parameter selection: Solution table
// if given:
// mw slip L W  action
// -  -  -  -  err_data
// -  -  -  +  err_data
// -  -  +  -  err_data
// -  -  +  +  err_data
// -  +  -  -  err_data
// -  +  -  +  L=2W, Mw
// -  +  +  -  W=L/2, Mw
// -  +  +  +  Mw
// +  -  -  -  W&C96(L,W), S
// +  -  -  +  L=2W, S
// +  -  +  -  W=L/2, S
// +  -  +  +  S
// +  +  -  -  area(Mw), L=2W
// +  +  -  +  L
// +  +  +  -  W
// +  +  +  +  check Mw=muSLW



////////////////////////////////////////////////////////////////////////////////
// FILE 6/14: cOkadaFault.h
// RELATIVE PATH: easyWave-cuda/cOkadaFault.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#ifndef OKADAFAULT_H
#define OKADAFAULT_H

// Position of the fault reference point (to which lon/lat/depth are related)
#define FLT_POS_C  0      // center of the fault, Okada's coordinates: (L/2;W/2)
#define FLT_POS_MT 1      // middle of the top edge: (L/2;W)
#define FLT_POS_BT 2      // beginning of the top edge: (0;W)
#define FLT_POS_BB 3      // beginning of the bottom edge: (0;0)
#define FLT_POS_MB 4      // middle of the bottom edge: (L/2;0)

#define FLT_ERR_DATA      1
#define FLT_ERR_ZTOP      3
#define FLT_ERR_INTERNAL  4
#define FLT_ERR_STRIKE    6

class cOkadaFault
{

protected:

  int checked;
  int adjust_depth;
  double sind;
  double cosd;
  double sins;
  double coss;
  double tand;
  double coslat;
  double zbot;
  double wp;
  double dslip;
  double sslip;

  double mw2m0();

public:

  int refpos;                 // 0- one of POS_XX (see above definitions)
  double mw;
  double slip;
  double lon,lat,depth;
  double strike;
  double dip;
  double rake;
  double length,width;
  double mu;

  cOkadaFault();
  ~cOkadaFault();
  int read( char *faultparam );
  int check();
  double getMw();
  double getM0();
  double getZtop();
  int global2local( double glon, double glat, double& lx, double& ly );
  int local2global( double lx, double ly, double& glon, double& glat );
  int getDeformArea( double& lonmin, double& lonmax, double& latmin, double& latmax );
  int calculate( double lon, double lat, double& uz, double& ulon, double &ulat );
  int calculate( double lon, double lat, double& uz );
};

int okada( double L,double W,double D,double sinD,double cosD,double U1,double U2,double x,double y,int flag_xy, double *Ux,double *Uy,double *Uz );

#endif // OKADAFAULT_H



////////////////////////////////////////////////////////////////////////////////
// FILE 7/14: cSphere.cpp
// RELATIVE PATH: easyWave-cuda/cSphere.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#include <stdio.h>
#include <ctype.h>
#include <string.h>
#include "utilits.h"
#include "cSphere.h"


//=========================================================================
// Constructor
cObsArray::cObsArray()
{
  nPos = 0;
  nObs = 0;
  id = NULL;
  lon = NULL;
  lat = NULL;
  obs = NULL;
}


//=========================================================================
// Destructor
cObsArray::~cObsArray()
{
  if( lon ) delete [] lon;
  if( lat ) delete [] lat;
  if( obs ) {
    for( int n=0; n<nPos; n++ )
      delete [] obs[n];
    delete [] obs;
  }
  if( id ) {
    for( int n=0; n<nPos; n++ )
      delete [] id[n];
    delete [] id;
  }

}


//=========================================================================
// Reset observation array
int cObsArray::resetObs()
{
  if( !obs ) return 0;

  for( int n=0; n<nPos; n++ ) {
    memset( obs[n], 0, nObs*sizeof(double) );
  }

  return 0;
}


//=========================================================================
// Fully reset observation array to a new number of observations
int cObsArray::resetObs( int newnobs )
{

  if( obs ) {
    for( int n=0; n<nPos; n++ )
      delete [] obs[n];
    delete [] obs;
  }

  nObs = newnobs;
  obs = new double* [nPos];
  for( int n=0; n<nPos; n++ ) {
    obs[n] = new double [nObs];
    memset( obs[n], 0, nObs*sizeof(double) );
  }

  return 0;
}


//=========================================================================
// Find poi
int cObsArray::findById( char *id0 )
{
  int n;

  for( n=0; n<nPos; n++ )
    if( !strcmp( id0, id[n] ) ) return n;

  return -1;
}


//=========================================================================
// Read observations from text file
int cObsArray::read( char *fname )
{
  FILE *fp;
  char record[256], buf[64];
  int n,k,idPresent,line=0;
  double lonr,latr;


  fp = fopen(fname,"rt");
  if( fp == NULL ) return Err.post(Err.msgOpenFile(fname));

  // Get number of values per location
  line = 0;
  if( utlReadNextRecord( fp, record,  &line ) == EOF ) return Err.post("Unexpected EOF: %s", fname);
  fclose(fp);
  // check if site ID's are available in the first column. Criterium: first character is not digit
  sscanf( record, "%s", buf );
  if( isalpha( buf[0] ) )
    idPresent = 1;
  else
    idPresent = 0;
  // nObs = number of columns minus 2 (lon lat) minus 1 (if idPresent)
  nObs = utlCountWordsInString( record ) - 2 - idPresent;
  if( nObs < 0 ) return Err.post(Err.msgReadFile( fname, line, "expected: [id lon lat [obs...]" ));

  // Get number of positions
  nPos = utlGetNumberOfRecords( fname );

  // Allocate memory
  lon = new double [nPos];
  lat = new double [nPos];
  if( idPresent ) {
    id = new char* [nPos];
    for( n=0; n<nPos; n++ )
      id[n] = NULL;
  }
  if( nObs > 0 ) {
    obs = new double* [nPos];
    for( n=0; n<nPos; n++ ) {
      obs[n] = new double [nObs];
      memset( obs[n], 0, nObs*sizeof(double) );
    }
  }

  // Read data
  fp = fopen(fname,"rt");
  line = 0;
  for( n=0; n<nPos; n++ ) {
    if( utlReadNextRecord( fp, record,  &line ) == EOF ) return Err.post("Unexpected EOF: %s", fname);

    if( utlCountWordsInString( record ) != (2+idPresent+nObs) ) return Err.post(Err.msgReadFile( fname, line, "invalid number of values" ));

    if( idPresent ) {
      if( sscanf( record, "%s %lf %lf", buf, &lon[n], &lat[n] ) != 3 ) return Err.post(Err.msgReadFile( fname, line, "expected: id lon lat obs..." ));
      id[n] = strdup(buf);
    }
    else {
      if( sscanf( record, "%lf %lf", &lon[n], &lat[n] ) != 2 ) return Err.post(Err.msgReadFile( fname, line, "expected: lon lat obs..." ));
    }

    for( k=0; k<nObs; k++ ) {
      if( utlPickUpWordFromString( record, 3+idPresent+k, buf ) != 0 ) return Err.post(Err.msgReadFile( fname, line, "expected: id lon lat obs..." ));
      if( sscanf( buf, "%lf", &obs[n][k] ) != 1 ) return Err.post(Err.msgReadFile( fname, line, "expected: id lon lat obs..." ));
    }
  }
  fclose( fp );

  return 0;
}


//=========================================================================
// Write to simple text file
int cObsArray::write( char *fname )
{
  FILE *fp;
  int n,k;


  fp = fopen(fname,"wt");

  for( n=0; n<nPos; n++ ) {

    if( id )
      fprintf( fp, "%s %g %g", id[n], lon[n],lat[n] );
    else
      fprintf( fp, "%g %g", lon[n],lat[n] );

    for( k=0; k<nObs; k++ )
      fprintf( fp, " %g", obs[n][k] );

    fprintf( fp, "\n" );
  }

  fclose( fp );

  return 0;
}


//=========================================================================
// Write to binary stream
long cObsArray::writeBin( FILE *fp )
{
  long bytes_written;
  float fbuf;


  bytes_written = 0;
  for( int n=0; n<nPos; n++ ) {
    for( int k=0; k<nObs; k++ ) {
      fbuf = (float)obs[n][k];
      fwrite( &fbuf, sizeof(float), 1, fp );
      bytes_written += sizeof(float);
    }
  }

  return bytes_written;
}



//=========================================================================
// Read from binary stream
long cObsArray::readBin( FILE *fp )
{
  long bytes_read;
  float fbuf;


  bytes_read = 0;
  for( int n=0; n<nPos; n++ ) {
    for( int k=0; k<nObs; k++ ) {
      if( fread( &fbuf, sizeof(float), 1, fp ) != 1 )
        return utlPostError("Unexpected EOF");
      obs[n][k] = (double)fbuf;
      bytes_read += sizeof(float);
    }
  }

  return bytes_read;
}



//=========================================================================
// Calculate observation residual
double cObsArray::residual( cObsArray& ref )
{
  double resid=0.;

  for( int n=0; n<nPos; n++ ) {
    for( int k=0; k<nObs; k++ ) {
      resid += pow( (obs[n][k] - ref.obs[n][k]), 2. );
    }
  }

  resid = sqrt( resid )/nPos/nObs;

  return resid;
}



//=========================================================================
// Calculate norm of observations
double cObsArray::norm()
{
  double norm=0.;

  for( int n=0; n<nPos; n++ ) {
    for( int k=0; k<nObs; k++ ) {
      norm += obs[n][k]*obs[n][k];
    }
  }

  norm = sqrt( norm )/nPos/nObs;

  return norm;
}


// Haversine formula for distance between any two points on the Earth surface
double GeoDistOnSphere( const double lon1, const double lat1, const double lon2, const double lat2 )
{
  const double G2R = 3.14159265358979/180.;  // multiplyer to convert from degrees into radians
  const double REARTH = 6378.137;  // Earth radius in km along equator
  double a,c,dist,rad;

  a = pow( sin(G2R*(lat2-lat1)/2), 2. ) + cos(G2R*lat1)*cos(G2R*lat2)*pow( sin(G2R*(lon2-lon1)/2), 2. );
  rad = sqrt(a);
  if( rad > 1 ) rad = 1;
  c = 2 * asin(rad);
  dist = REARTH*c;

  return dist;
}

double GeoStrikeOnSphere( double lon1, double lat1, double lon2, double lat2 )
{
  const double G2R = 3.14159265358979/180.;  // multiplyer to convert from degrees into radians
  const double R2G = 180./3.14159265358979;  // multiplyer to convert from radians into degrees
  const double REARTH = 6378.137;  // Earth radius in km along equator
  double strike, distRad;


  if( (lat1 == lat2) && (lon1 == lon2) ) {
    strike = 0.;
  }
  else if( lon1 == lon2 ) {
    if( lat1 > lat2 )
      strike = 180.;
    else
      strike = 0.;
  }
  else {
    distRad = GeoDistOnSphere( lon1,lat1,lon2,lat2 ) / REARTH;
    strike = R2G * asin( cos(G2R*lat2)*sin(G2R*(lon2-lon1)) / sin(distRad) );

    if( (lat2 > lat1) && (lon2 > lon1) ) {
    }
    else if( (lat2 < lat1) && (lon2 < lon1) ) {
      strike = 180.0 - strike;
    }
    else if( (lat2 < lat1) && (lon2 > lon1) ) {
      strike = 180.0 - strike;
    }
    else if( (lat2 > lat1) && (lon2 < lon1) ) {
      strike += 360.0;
    }

  }

//  if( strike > 180.0 ) strike -= 180.0;

  return strike;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/14: cSphere.h
// RELATIVE PATH: easyWave-cuda/cSphere.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#ifndef ONSPHERE_H
#define ONSPHERE_H

#define Re 6384.e+3          // Earth radius

class cObsArray
{

public:

  int nPos;
  int nObs;
  char **id;
  double *lon;
  double *lat;
  double **obs;

  cObsArray();
  ~cObsArray();
  int read( char *fname );
  int write( char *fname );
  int resetObs();
  int resetObs( int newnobs );
  int findById( char *id0 );
  long writeBin( FILE *fp );
  long readBin( FILE *fp );
  double residual( cObsArray& ref );
  double norm();

};


double GeoDistOnSphere( double lon1, double lat1, double lon2, double lat2 );
double GeoStrikeOnSphere( double lon1, double lat1, double lon2, double lat2 );

#endif  // ONSPHERE_H



////////////////////////////////////////////////////////////////////////////////
// FILE 9/14: easywave.h
// RELATIVE PATH: easyWave-cuda/easywave.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#ifndef EASYWAVE_H
#define EASYWAVE_H

#define Re 6384.e+3          // Earth radius
#define Gravity 9.81         // gravity acceleration
#define Omega 7.29e-5        // Earth rotation period [1/sec]

#define MAX_VARS_PER_NODE 12

#define iD    0
#define iH    1
#define iHmax 2
#define iM    3
#define iN    4
#define iR1   5
#define iR2   6
#define iR3   7
#define iR4   8
#define iR5   9
#define iTime 10
#define iTopo 11

#define Node(idx1, idx2) node[(idx1)*MAX_VARS_PER_NODE+idx2] 

// Global data
struct EWPARAMS {
  char *modelName;
  char *modelSubset;
  char *fileBathymetry;
  char *fileSource;
  char *filePOIs;
  int dt;
  int time;
  int timeMax;
  int poiDt;
  int poiReport;
  int outDump;
  int outProgress;
  int outPropagation;
  int coriolis;
  float dmin;
  float poiDistMax;
  float poiDepthMin;
  float poiDepthMax;
  float ssh0ThresholdRel;
  float ssh0ThresholdAbs;
  float sshClipThreshold;
  float sshZeroThreshold;
  float sshTransparencyThreshold;
  float sshArrivalThreshold;
  bool gpu;
  bool adjustZtop;
  bool verbose;
};


#define idx(j,i) ((i-1)*NLat+j-1)
#define getLon(i) (LonMin+(i-1)*DLon)
#define getLat(j) (LatMin+(j-1)*DLat)


/* verbose printf: only executed if -verbose was set */
#define printf_v( Args, ... )	if( Par.verbose ) printf( Args, ##__VA_ARGS__);

#endif /* EASYWAVE_H */



////////////////////////////////////////////////////////////////////////////////
// FILE 10/14: kernels.cuh
// RELATIVE PATH: easyWave-cuda/kernels.cuh
////////////////////////////////////////////////////////////////////////////////

__global__ void
kernel(float* node, 
    float* R6, 
    const int Imin,
    const int Jmin,
    const int Imax,
    const int Jmax,
    const int NLat,
    const float Par_sshZeroThreshold,
    const float Par_sshArrivalThreshold,
    const int Par_time)
{
  int j = blockDim.x*blockIdx.x+threadIdx.x + Jmin;
  int i = blockDim.y*blockIdx.y+threadIdx.y + Imin;
  if (i <= Imax && j <= Jmax) {
    int m = idx(j,i);
    if( Node(m, iD) == 0 ) return;
    Node(m, iH) = Node(m, iH) - Node(m, iR1)*( Node(m, iM) - Node(m-NLat, iM) + Node(m, iN)*R6[j] - Node(m-1, iN)*R6[j-1] );

    float absH = fabs(Node(m, iH));

    if( absH < Par_sshZeroThreshold ) Node(m, iH) = 0.;

    if( Node(m, iH) > Node(m, iHmax) ) Node(m, iHmax) = Node(m, iH);

    if( Par_sshArrivalThreshold && Node(m, iTime) < 0 && absH > Par_sshArrivalThreshold ) 
      Node(m, iTime) = (float)Par_time;
  }
}

 __global__ void
kernel2(float* node, 
    const float* C1,
    const float* C2,
    const float* C3,
    const float* C4,
    const int Imin,
    const int Jmin,
    const int Imax,
    const int Jmax,
    const int NLat,
    const int NLon )
{
  int i, j, m;
  // open bondary conditions
  if( Jmin <= 2 ) {
    for( i=2; i<=(NLon-1); i++ ) {
      m = idx(1,i);
      Node(m, iH) = sqrt( pow(Node(m, iN), 2.0f) + 
          0.25f*pow((Node(m, iM)+Node(m-NLat, iM)),2.0f) )*C1[i];
      if( Node(m, iN) > 0 ) Node(m, iH) = - Node(m, iH);
    }
  }
  if( Imin <= 2 ) {
    for( j=2; j<=(NLat-1); j++ ) {
      m = idx(j,1);
      Node(m, iH) = sqrt( pow(Node(m, iM),2.0f) + 
          0.25f*pow((Node(m, iN)+Node(m-1, iN)),2.0f) )*C2[j];
      if( Node(m, iM) > 0 ) Node(m, iH) = - Node(m, iH);
    }
  }
  if( Jmax >= (NLat-1) ) {
    for( i=2; i<=(NLon-1); i++ ) {
      m = idx(NLat,i);
      Node(m, iH) = sqrt( pow(Node(m-1, iN),2.0f) + 0.25f*pow((Node(m, iM)+Node(m-1, iM)),2.0f) )*C3[i];
      if( Node(m-1, iN) < 0 ) Node(m, iH) = - Node(m, iH);
    }
  }
  if( Imax >= (NLon-1) ) {
    for( j=2; j<=(NLat-1); j++ ) {
      m = idx(j,NLon);
      Node(m, iH) = sqrt( pow(Node(m-NLat, iM),2.0f) + 0.25f*pow((Node(m, iN)+Node(m-1, iN)),2.0f) )*C4[j];
      if( Node(m-NLat, iM) < 0 ) Node(m, iH) = - Node(m, iH);
    }
  }
  if( Jmin <= 2 ) {
    m = idx(1,1);
    Node(m, iH) = sqrt( pow(Node(m, iM),2.0f) + pow(Node(m, iN),2.0f) )*C1[1];
    if( Node(m, iN) > 0 ) Node(m, iH) = - Node(m, iH);
    m = idx(1,NLon);
    Node(m, iH) = sqrt( pow(Node(m-NLat, iM),2.0f) + pow(Node(m, iN),2.0f) )*C1[NLon];
    if( Node(m, iN) > 0 ) Node(m, iH) = - Node(m, iH);
  }
  if( Jmin >= (NLat-1) ) {
    m = idx(NLat,1);
    Node(m, iH) = sqrt( pow(Node(m, iM),2.0f) + pow(Node(m-1, iN),2.0f) )*C3[1];
    if( Node(m-1, iN) < 0 ) Node(m, iH) = - Node(m, iH);
    m = idx(NLat,NLon);
    Node(m, iH) = sqrt( pow(Node(m-NLat, iM),2.0f) + pow(Node(m-1, iN),2.0f) )*C3[NLon];
    if( Node(m-1, iN) < 0 ) Node(m, iH) = - Node(m, iH);
  }
}

__global__ void
kernel3(float* node, 
    float* R6, 
    const int Imin,
    const int Jmin,
    const int Imax,
    const int Jmax,
    const int NLat)
{
  int j = blockDim.x*blockIdx.x+threadIdx.x + Jmin;
  int i = blockDim.y*blockIdx.y+threadIdx.y + Imin;
  if (i <= Imax && j <= Jmax) {
    int m = idx(j,i);
    if( (Node(m, iD)*Node(m+NLat, iD)) != 0 )
      Node(m, iM) = Node(m, iM) - Node(m, iR2)*(Node(m+NLat, iH)-Node(m, iH));

    if( (Node(m, iD)*Node(m+1, iD)) != 0 )
      Node(m, iN) = Node(m, iN) - Node(m, iR4)*(Node(m+1, iH)-Node(m, iH));
  }
}

__global__ void
kernel4(float* node, 
    const float* C1,
    const float* C2,
    const float* C3,
    const float* C4,
    int *Imin,
    int *Jmin,
    int *Imax,
    int *Jmax,
    const int NLat,
    const int NLon,
    const float Par_sshClipThreshold )
{
  int i, j, m;
  int enlarge;
  if( Jmin[0] <= 2 ) {
    for( i=1; i<=(NLon-1); i++ ) {
      m = idx(1,i);
      Node(m, iM) = Node(m, iM) - Node(m, iR2)*(Node(m+NLat, iH) - Node(m, iH));
    }
  }
  if( Imin[0] <= 2 ) {
    for( j=1; j<=NLat; j++ ) {
      m = idx(j,1);
      Node(m, iM) = Node(m, iM) - Node(m, iR2)*(Node(m+NLat, iH) - Node(m, iH));
    }
  }
  if( Jmax[0] >= (NLat-1) ) {
    for( i=1; i<=(NLon-1); i++ ) {
      m = idx(NLat,i);
      Node(m, iM) = Node(m, iM) - Node(m, iR2)*(Node(m+NLat, iH) - Node(m, iH));
    }
  }
  if( Imin[0] <= 2 ) {
    for( j=1; j<=(NLat-1); j++ ) {
      m = idx(j,1);
      Node(m, iN) = Node(m, iN) - Node(m, iR4)*(Node(m+1, iH) - Node(m, iH));
    }
  }
  if( Jmin[0] <= 2 ) {
    for( i=1; i<=NLon; i++ ) {
      m = idx(1,i);
      Node(m, iN) = Node(m, iN) - Node(m, iR4)*(Node(m+1, iH) - Node(m, iH));
    }
  }
  if( Imax[0] >= (NLon-1) ) {
    for( j=1; j<=(NLat-1); j++ ) {
      m = idx(j,NLon);
      Node(m, iN) = Node(m, iN) - Node(m, iR4)*(Node(m+1, iH) - Node(m, iH));
    }
  }

  // calculation area for the next step
  if( Imin[0] > 2 ) {
    for( enlarge=0, j=Jmin[0]; j<=Jmax[0]; j++ ) {
      if( fabs(Node(idx(j,Imin[0]+2), iH)) > Par_sshClipThreshold ) { enlarge = 1; break; }
    }
    if( enlarge ) { Imin[0]--; if( Imin[0] < 2 ) Imin[0] = 2; }
  }
  if( Imax[0] < (NLon-1) ) {
    for( enlarge=0, j=Jmin[0]; j<=Jmax[0]; j++ ) {
      if( fabs(Node(idx(j,Imax[0]-2), iH)) > Par_sshClipThreshold ) { enlarge = 1; break; }
    }
    if( enlarge ) { Imax[0]++; if( Imax[0] > (NLon-1) ) Imax[0] = NLon-1; }
  }
  if( Jmin[0] > 2 ) {
    for( enlarge=0, i=Imin[0]; i<=Imax[0]; i++ ) {
      if( fabs(Node(idx(Jmin[0]+2,i), iH)) > Par_sshClipThreshold ) { enlarge = 1; break; }
    }
    if( enlarge ) { Jmin[0]--; if( Jmin[0] < 2 ) Jmin[0] = 2; }
  }
  if( Jmax[0] < (NLat-1) ) {
    for( enlarge=0, i=Imin[0]; i<=Imax[0]; i++ ) {
      if( fabs(Node(idx(Jmax[0]-2,i), iH)) > Par_sshClipThreshold ) { enlarge = 1; break; }
    }
    if( enlarge ) { Jmax[0]++; if( Jmax[0] > (NLat-1) ) Jmax[0] = NLat-1; }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 11/14: main.cu
// RELATIVE PATH: easyWave-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

#define HEADER "\neasyWave ver.2013-04-11\n"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>
#include "utilits.h"
#include "easywave.h"
#include "cOgrd.h"
#include "cOkadaEarthquake.h"

// GPU kernels
#include "kernels.cuh"

double diff(timespec start, timespec end) {

  timespec temp;
  if ((end.tv_nsec-start.tv_nsec)<0) {
    temp.tv_sec = end.tv_sec-start.tv_sec-1;
    temp.tv_nsec = 1000000000+end.tv_nsec-start.tv_nsec;
  } else {
    temp.tv_sec = end.tv_sec-start.tv_sec;
    temp.tv_nsec = end.tv_nsec-start.tv_nsec;
  }

  return (double)((double)temp.tv_nsec / 1000000000.0 + (double)temp.tv_sec);
}

int commandLineHelp( void );

int main( int argc, char **argv )
{
  char buf[1024];
  int ierr = 0;
  int argn;
  long int elapsed;
  int lastProgress,lastPropagation;
  int loop;

  // reading parameters from a file
  FILE *fp;
  char fileLabel[5];
  unsigned short shval;
  int isBin,i,j,m,k;
  float fval;
  double dval;

  printf(HEADER);
  Err.setchannel(MSG_OUTFILE);

  // Read parameters from command line and use default
  struct EWPARAMS Par;

  // Bathymetry
  if( ( argn = utlCheckCommandLineOption( argc, argv, "grid", 4 ) ) != 0 ) {
    /* TODO: strdup not necessary here because all arguments in argv reside until program exit -> memory leak */
    Par.fileBathymetry = strdup( argv[argn+1] );
  }
  else return commandLineHelp();

  // Source: Okada faults or Surfer grid
  if( ( argn = utlCheckCommandLineOption( argc, argv, "source", 6 ) ) != 0 ) {
    Par.fileSource = strdup( argv[argn+1] );
  }
  else return commandLineHelp();

  // Simulation time, [sec]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "time", 4 ) ) != 0 ) {
    Par.timeMax = atoi( argv[argn+1] );
    Par.timeMax *= 60;
  }
  else return commandLineHelp();


  // Optional parameters or their default values

  // Model name
  if( ( argn = utlCheckCommandLineOption( argc, argv, "label", 3 ) ) != 0 ) {
    Par.modelName = strdup( argv[argn+1] );
  }
  else Par.modelName = strdup( "eWave" );

  // Deactivate logging
  if( ( argn = utlCheckCommandLineOption( argc, argv, "nolog", 5 ) ) != 0 )
    ;
  else {
    Log.start( "easywave.log" );
    Log.timestamp_disable();
  }

  // Use Coriolis force
  //if( ( argn = utlCheckCommandLineOption( argc, argv, "coriolis", 3 ) ) != 0 )
  // Par.coriolis = 1;
  //else Par.coriolis = 0;

  // Periodic dumping of mariograms and cumulative 2D-plots (wavemax, arrival times), [sec]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "dump", 4 ) ) != 0 )
    Par.outDump = atoi( argv[argn+1] );
  else Par.outDump = 0;

  // Reporting simulation progress, [sec model time]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "progress", 4 ) ) != 0 )
    Par.outProgress = (int)(atof(argv[argn+1])*60);
  else Par.outProgress = 600;

  // 2D-wave propagation output, [sec model time]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "propagation", 4 ) ) != 0 )
    Par.outPropagation = (int)(atof(argv[argn+1])*60);
  else Par.outPropagation = 300;

  // minimal calculation depth, [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "min_depth", 9 ) ) != 0 )
    Par.dmin = (float)atof(argv[argn+1]);
  else Par.dmin = 10.;

  // timestep, [sec]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "step", 4 ) ) != 0 )
    Par.dt = atoi(argv[argn+1]);
  else Par.dt = 0;  // will be estimated automatically

  // Initial uplift: relative threshold
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh0_rel", 8 ) ) != 0 )
    Par.ssh0ThresholdRel = (float)atof(argv[argn+1]);
  else Par.ssh0ThresholdRel = 0.01;

  // Initial uplift: absolute threshold, [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh0_abs", 8 ) ) != 0 )
    Par.ssh0ThresholdAbs = (float)atof(argv[argn+1]);
  else Par.ssh0ThresholdAbs = 0.0;

  // Threshold for 2-D arrival time (0 - do not calculate), [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh_arrival", 9 ) ) != 0 )
    Par.sshArrivalThreshold = (float)atof(argv[argn+1]);
  else Par.sshArrivalThreshold = 0.001;

  // Threshold for clipping of expanding computational area, [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh_clip", 8 ) ) != 0 )
    Par.sshClipThreshold = (float)atof(argv[argn+1]);
  else Par.sshClipThreshold = 1.e-4;

  // Threshold for resetting the small ssh (keep expanding area from unnesessary growing), [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh_zero", 8 ) ) != 0 )
    Par.sshZeroThreshold = (float)atof(argv[argn+1]);
  else Par.sshZeroThreshold = 1.e-5;

  // Threshold for transparency (for png-output), [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "ssh_transparency", 8 ) ) != 0 )
    Par.sshTransparencyThreshold = (float)atof(argv[argn+1]);
  else Par.sshTransparencyThreshold = 0.0;

  // Points Of Interest (POIs) input file
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi", 3 ) ) != 0 ) {
    Par.filePOIs = strdup( argv[argn+1] );
  }
  else Par.filePOIs = NULL;

  // POI fitting: max search distance, [km]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi_search_dist", 15 ) ) != 0 )
    Par.poiDistMax = (float)atof(argv[argn+1]);
  else Par.poiDistMax = 10.0;
  Par.poiDistMax *= 1000.;

  // POI fitting: min depth, [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi_min_depth", 13 ) ) != 0 )
    Par.poiDepthMin = (float)atof(argv[argn+1]);
  else Par.poiDepthMin = 1.0;

  // POI fitting: max depth, [m]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi_max_depth", 13 ) ) != 0 )
    Par.poiDepthMax = (float)atof(argv[argn+1]);
  else Par.poiDepthMax = 10000.0;

  // report of POI loading
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi_report", 7 ) ) != 0 )
    Par.poiReport = 1;
  else Par.poiReport = 0;

  // POI output interval, [sec]
  if( ( argn = utlCheckCommandLineOption( argc, argv, "poi_dt_out", 10 ) ) != 0 )
    Par.poiDt = atoi(argv[argn+1]);
  else Par.poiDt = 30;

  if( ( argn = utlCheckCommandLineOption( argc, argv, "gpu", 3 ) ) != 0 )
    Par.gpu = true;
  else
    Par.gpu = false;

  if( ( argn = utlCheckCommandLineOption( argc, argv, "adjust_ztop", 11 ) ) != 0 )
    Par.adjustZtop = true;
  else
    Par.adjustZtop = false;

  if( ( argn = utlCheckCommandLineOption( argc, argv, "verbose", 7 ) ) != 0 )
    Par.verbose = true;
  else
    Par.verbose = false;


  // Log command line
  sprintf( buf, "Command line: " );
  for( argn=1; argn<argc; argn++ ) {
    strcat( buf, " " );
    strcat( buf, argv[argn] );
  }
  Log.print( "%s", buf );

  Log.print( "Loading bathymetry from %s", Par.fileBathymetry );

  // check if bathymetry file is in ascii or binary format
  if( (fp=fopen(Par.fileBathymetry,"rb")) == NULL )
    return Err.post( Err.msgOpenFile(Par.fileBathymetry) );

  memset( fileLabel, 0, 5 );
  ierr = fread( fileLabel, 4, 1, fp );
  if( !strcmp( fileLabel,"DSAA" ) )
    isBin = 0;
  else if( !strcmp( fileLabel,"DSBB" ) )
    isBin = 1;
  else
    return Err.post( "%s: not GRD-file!", Par.fileBathymetry );

  fclose(fp);

  // set the values of NLon and NLat
  int NLon, NLat;
  double LonMin, LatMin;
  double LonMax, LatMax;
  double DLon, DLat;
  double Dx, Dy;
  if( isBin ) {
    fp = fopen( Par.fileBathymetry, "rb" );
    ierr = fread( fileLabel, 4, 1, fp );
    ierr = fread( &shval, sizeof(unsigned short), 1, fp ); 
    NLon = shval;
    ierr = fread( &shval, sizeof(unsigned short), 1, fp ); 
    NLat = shval;
  } else {
    fp = fopen( Par.fileBathymetry, "rt" );
    ierr = fscanf( fp, "%s", fileLabel );
    ierr = fscanf( fp, " %d %d ", &NLon, &NLat );
  }

  // set the values of min/max Lon and Lat
  if( isBin ) {
    ierr = fread( &LonMin, sizeof(double), 1, fp ); 
    ierr = fread( &LonMax, sizeof(double), 1, fp );
    ierr = fread( &LatMin, sizeof(double), 1, fp );
    ierr = fread( &LatMax, sizeof(double), 1, fp );
    ierr = fread( &dval, sizeof(double), 1, fp );
    ierr = fread( &dval, sizeof(double), 1, fp ); // zmin zmax
  } else {
    ierr = fscanf( fp, " %lf %lf ", &LonMin, &LonMax );
    ierr = fscanf( fp, " %lf %lf ", &LatMin, &LatMax );
    ierr = fscanf( fp, " %*s %*s " );   // zmin, zmax
  }

  DLon = (LonMax - LonMin)/(NLon - 1);   // in degrees
  DLat = (LatMax - LatMin)/(NLat - 1);

  Dx = Re * g2r( DLon );     // in m along the equator
  Dy = Re * g2r( DLat );

  const size_t grid_size = (size_t)NLat*NLon*MAX_VARS_PER_NODE;
  const size_t grid_size_bytes = grid_size * sizeof(float);

  // allocate memory for GRIDNODE structure and for caching arrays
  float* node = (float*) malloc(grid_size_bytes);
  if (node == NULL) return Err.post( Err.msgAllocateMem() );
  float* R6 = (float*) malloc( sizeof(float) * (NLat+1) );
  if (R6 == NULL) return Err.post( Err.msgAllocateMem() );
  float* C1 = (float*) malloc( sizeof(float) * (NLon+1) );
  if (C1 == NULL) return Err.post( Err.msgAllocateMem() );
  float* C3 = (float*) malloc( sizeof(float) * (NLon+1) );
  if (C3 == NULL) return Err.post( Err.msgAllocateMem() );
  float* C2 = (float*) malloc( sizeof(float) * (NLat+1) );
  if (C2 == NULL) return Err.post( Err.msgAllocateMem() );
  float* C4 = (float*) malloc( sizeof(float) * (NLat+1) );
  if (C4 == NULL) return Err.post( Err.msgAllocateMem() );


  if( isBin ) {

    /* NOTE: optimal would be reading everything in one step, but that does not work because rows and columns are transposed
     * (only possible with binary data at all) - use temporary buffer for now (consumes additional memory!) */
    float *buf = new float[ NLat*NLon ];
    ierr = fread( buf, sizeof(float), NLat*NLon, fp );

    for( i=1; i<=NLon; i++ ) {
      for( j=1; j<=NLat; j++ ) {

        m = idx(j,i);

        if( isBin )
          fval = buf[ (j-1) * NLon + (i-1) ];
        //ierr = fread( &fval, sizeof(float), 1, fp );

        Node(m, iTopo) = fval;
        Node(m, iTime) = -1;
        Node(m, iD) = -fval;

        if( Node(m, iD) < 0 ) {
          Node(m, iD) = 0.0f;
        } else if( Node(m, iD) < Par.dmin ) {
          Node(m, iD) = Par.dmin;
        }

      }
    }

    delete[] buf;

  } else {

    for( j=1; j<=NLat; j++ ) {
      for( i=1; i<=NLon; i++ ) {

        m = idx(j,i);
        ierr = fscanf( fp, " %f ", &fval );

        Node(m, iTopo) = fval;
        Node(m, iTime) = -1;
        Node(m, iD) = -fval;

        if( Node(m, iD) < 0 ) {
          Node(m, iD) = 0.0f;
        } else if( Node(m, iD) < Par.dmin ) {
          Node(m, iD) = Par.dmin;
        }

      }

    }
  }

  for( k=1; k<MAX_VARS_PER_NODE-2; k++ ) {
    for( int i=1; i<=NLon; i++ ) {
      for( int j=1; j<=NLat; j++ ) {
        Node(idx(j,i), k) = 0;
      }
    }
  }

  fclose( fp );

  if( !Par.dt ) { // time step not explicitly defined

    // Make bathymetry from topography. Compute stable time step.
    double dtLoc=RealMax;

    for( i=1; i<=NLon; i++ ) {
      for( j=1; j<=NLat; j++ ) {
        m = idx(j,i);
        if( Node(m, iD) == 0.0f ) continue;
        dtLoc = My_min( dtLoc, 0.8 * (Dx*cosdeg(getLat(j))) / sqrt(Gravity*Node(m, iD)) );
      }
    }

    if( dtLoc > 15 ) Par.dt = 15;
    else if( dtLoc > 10 ) Par.dt = 10;
    else if( dtLoc > 5 ) Par.dt = 5;
    else if( dtLoc > 2 ) Par.dt = 2;
    else if( dtLoc > 1 ) Par.dt = 1;
    else return Err.post("Bathymetry requires too small time step (<1sec)");
    Log.print("Stable CFL time step: %g sec", dtLoc);
  }

  // Correct bathymetry for edge artefacts
  for( i=1; i<=NLon; i++ ) {
    if( Node(idx(1,i), iD) != 0 && Node(idx(2,i), iD) == 0 ) Node(idx(1,i), iD) = 0.;
    if( Node(idx(NLat,i), iD) != 0 && Node(idx(NLat-1,i), iD) == 0 ) Node(idx(NLat,i), iD) = 0.;
  }
  for( j=1; j<=NLat; j++ ) {
    if( Node(idx(j,1), iD) != 0 && Node(idx(j,2), iD) == 0 ) Node(idx(j,1), iD) = 0.;
    if( Node(idx(j,NLon), iD) != 0 && Node(idx(j,NLon-1), iD) == 0 ) Node(idx(j,NLon), iD) = 0.;
  }


  // Calculate caching grid parameters for speedup
  for( j=1; j<=NLat; j++ ) {
    R6[j] = cosdeg( LatMin + (j-0.5)*DLat );
  }

  for( i=1; i<=NLon; i++ ) {
    for( j=1; j<=NLat; j++ ) {

      m = idx(j,i);

      if( Node(m, iD) == 0 ) continue;

      Node(m, iR1) = Par.dt/Dy/R6[j];

      if( i != NLon ) {
        if( Node(m+NLat, iD) != 0 ) {
          Node(m, iR2) = 0.5*Gravity*Par.dt/Dy/R6[j]*(Node(m, iD)+Node(m+NLat, iD));
          Node(m, iR3) = 0.5*Par.dt*Omega*sindeg( LatMin + (j-0.5)*DLat );
        }
      }
      else {
        Node(m, iR2) = 0.5*Gravity*Par.dt/Dy/R6[j]*Node(m, iD)*2;
        Node(m, iR3) = 0.5*Par.dt*Omega*sindeg( LatMin + (j-0.5)*DLat );
      }

      if( j != NLat ) {
        if( Node(m+1, iD) != 0 ) {
          Node(m, iR4) = 0.5*Gravity*Par.dt/Dy*(Node(m, iD)+Node(m+1, iD));
          Node(m, iR5) = 0.5*Par.dt*Omega*sindeg( LatMin + j*DLat );
        }
      }
      /* FIXME: Bug? */
      else {
        Node(m, iR2) = 0.5*Gravity*Par.dt/Dy*Node(m, iD)*2;
        Node(m, iR3) = 0.5*Par.dt*Omega*sindeg( LatMin + j*DLat );
      }

    }
  }

  for( i=1; i<=NLon; i++ ) {
    C1[i] = 0;
    if( Node(idx(1,i), iD) != 0 ) C1[i] = 1./sqrt(Gravity*Node(idx(1,i), iD));
    C3[i] = 0;
    if( Node(idx(NLat,i), iD) != 0 ) C3[i] = 1./sqrt(Gravity*Node(idx(NLat,i), iD));
  }

  for( j=1; j<=NLat; j++ ) {
    C2[j] = 0;
    if( Node(idx(j,1), iD) != 0 ) C2[j] = 1./sqrt(Gravity*Node(idx(j,1), iD));
    C4[j] = 0;
    if( Node(idx(j,NLon), iD) != 0 ) C4[j] = 1./sqrt(Gravity*Node(idx(j,NLon), iD));
  }

  int NPOIs = 0;

  // read first record and get idea about the input type
  char record[256], /*buf[256],*/id[64];
  FILE *fpAcc,*fpRej;
  int i0,j0,imin,imax,jmin,jmax,flag,it,n;
  int rad,nmin;
  double d2,d2min,lenLon,lenLat,depth;
  //double POIdistMax,POIdepthMin,POIdepthMax;
  double lon, lat;
  char **idPOI;
  long* idxPOI;
  int* flagRunupPOI;
  float **sshPOI;
  int* timePOI = NULL;
  int NtPOI;


  // Read points of interest
  if( Par.filePOIs != NULL ) {

    Log.print("Loading POIs from %s", Par.filePOIs );

    int MaxPOIs = utlGetNumberOfRecords( Par.filePOIs ); if( !MaxPOIs ) return Err.post( "Empty POIs file" );

    idPOI = new char*[MaxPOIs]; if( !idPOI ) return Err.post( Err.msgAllocateMem() );
    idxPOI = new long[MaxPOIs]; if( !idxPOI ) return Err.post( Err.msgAllocateMem() );
    flagRunupPOI = new int[MaxPOIs]; if( !flagRunupPOI ) return Err.post( Err.msgAllocateMem() );
    sshPOI = new float*[MaxPOIs]; if( !sshPOI ) return Err.post( Err.msgAllocateMem() );

    fp = fopen( Par.filePOIs, "rt" );
    int line = 0; 
    utlReadNextRecord( fp, record, &line );
    int itype = sscanf( record, "%s %s %s", buf, buf, buf );
    fclose( fp );

    if( itype == 2 ) { // poi-name and grid-index

      fp = fopen( Par.filePOIs, "rt" );
      line = NPOIs = 0;
      while( utlReadNextRecord( fp, record, &line ) != EOF ) {

        i = sscanf( record, "%s %d", id, &nmin );
        if( i != 2 ) {
          Log.print( "! Bad POI record: %s", record );
          continue;
        }
        idPOI[NPOIs] = strdup(id);
        idxPOI[NPOIs] = nmin;
        flagRunupPOI[NPOIs] = 1;
        NPOIs++;
      }

      fclose( fp );
      Log.print( "%d POIs of %d loaded successfully; %d POIs rejected", NPOIs, MaxPOIs, (MaxPOIs-NPOIs) );
    }
    else if( itype == 3 ) { // poi-name and coordinates

      if( Par.poiReport ) {
        fpAcc = fopen( "poi_accepted.lst", "wt" );
        fprintf( fpAcc, "ID lon lat   lonIJ latIJ depthIJ   dist[km]\n" );
        fpRej = fopen( "poi_rejected.lst", "wt" );
      }

      lenLat = My_PI*Re/180;

      fp = fopen( Par.filePOIs, "rt" );
      line = NPOIs = 0;
      while( utlReadNextRecord( fp, record, &line ) != EOF ) {

        i = sscanf( record, "%s %lf %lf %d", id, &lon, &lat, &flag );
        if( i == 3 )
          flag = 1;
        else if( i == 4 )
          ;
        else {
          Log.print( "! Bad POI record: %s", record );
          if( Par.poiReport ) fprintf( fpRej, "%s\n", record );
          continue;
        }

        // find the closest water grid node. Local distances could be 
        // treated as cartesian (2 min cell distortion at 60 degrees is only about 2 meters or 0.2%)
        i0 = (int)((lon - LonMin)/DLon) + 1;
        j0 = (int)((lat - LatMin)/DLat) + 1;
        if( i0<1 || i0>NLon || j0<1 || j0>NLat ) {
          Log.print( "!POI out of grid: %s", record );
          if( Par.poiReport ) fprintf( fpRej, "%s\n", record );
          continue;
        }
        lenLon = lenLat * R6[j0];

        for( nmin=-1,rad=0; rad<NLon && rad<NLat; rad++ ) {

          d2min = RealMax;

          imin = i0-rad; if( imin < 1 ) imin = 1;
          imax = i0+rad+1; if( imax > NLon ) imax = NLon;
          jmin = j0-rad; if( jmin < 1 ) jmin = 1;
          jmax = j0+rad+1; if( jmax > NLat ) jmax = NLat;
          for( i=imin; i<=imax; i++ )
            for( j=jmin; j<=jmax; j++ ) {
              if( i != imin && i != imax && j != jmin && j != jmax ) continue;
              n = idx(j,i);
              depth = Node(n, iD);
              if( depth < Par.poiDepthMin || depth > Par.poiDepthMax ) continue;
              d2 = pow( lenLon*(lon-getLon(i)), 2. ) + pow( lenLat*(lat-getLat(j)), 2. );
              if( d2 < d2min ) { d2min = d2; nmin = n; }
            }

          if( nmin > 0 ) break;
        }

        if( sqrt(d2min) > Par.poiDistMax ) {
          Log.print( "! Closest water node too far: %s", record );
          if( Par.poiReport ) fprintf( fpRej, "%s\n", record );
          continue;
        }

        idPOI[NPOIs] = strdup(id);
        idxPOI[NPOIs] = nmin;
        flagRunupPOI[NPOIs] = flag;
        NPOIs++;
        i = nmin/NLat + 1;
        j = nmin - (i-1)*NLat + 1;
        if( Par.poiReport )
          fprintf( fpAcc, "%s %.4f %.4f   %.4f %.4f %.1f   %.3f\n", 
              id, lon, lat, getLon(i), getLat(j), Node(nmin, iD), sqrt(d2min)/1000 );
      }

      fclose( fp );
      Log.print( "%d POIs of %d loaded successfully; %d POIs rejected", NPOIs, MaxPOIs, (MaxPOIs-NPOIs) );
      if( Par.poiReport ) {
        fclose( fpAcc );
        fclose( fpRej );
      }
    }

    // if mareograms
    if( Par.poiDt ) {
      NtPOI = Par.timeMax/Par.poiDt + 1;

      timePOI = new int[NtPOI];
      for( it=0; it<NtPOI; it++ ) timePOI[it] = -1;

      for( n=0; n<NPOIs; n++ ) {
        sshPOI[n] = new float[NtPOI];
        for( it=0; it<NtPOI; it++ ) sshPOI[n][it] = 0.;
      }
    }
  }

  // Init tsunami with faults or uplift-grid
  //ierr = ewSource(); if(ierr) return ierr;
  char dsaa_label[8];
  int srcType;
  double dz,absuzmax,absuzmin;
  cOkadaEarthquake eq;
  cOgrd uZ;

  // check input file type: GRD or fault
  if( (fp = fopen( Par.fileSource, "rb" )) == NULL ) return Err.post( Err.msgOpenFile(Par.fileSource) );
  memset( dsaa_label, 0, 5 );
  ierr = fread( dsaa_label, 4, 1, fp );
  if( !strcmp( dsaa_label,"DSAA" ) || !strcmp( dsaa_label,"DSBB" ) )
    srcType = 1;
  else
    srcType = 2;
  fclose(fp);


  // load GRD file
  if( srcType == 1) {
    ierr = uZ.readGRD( Par.fileSource ); if(ierr) return ierr;
  }

  // read fault(s) from file
  if( srcType == 2) {
    int effSymSource = 0;
    //long l;
    double dist,energy,factLat,effRad,effMax;

    ierr = eq.read( Par.fileSource ); if(ierr) return ierr;

    if( Par.adjustZtop ) {

      // check fault parameters
      Err.disable();
      ierr = eq.finalizeInput();
      while( ierr ) {
        i = ierr/10;
        ierr = ierr - 10*i;
        if( ierr == FLT_ERR_STRIKE ) {
          Log.print( "No strike on input: Employing effective symmetric source model" );
          if( eq.nfault > 1 ) { Err.enable(); return Err.post("Symmetric source assumes only 1 fault"); }
          eq.fault[0].strike = 0.;
          effSymSource = 1;
        }
        else if( ierr == FLT_ERR_ZTOP ) {
          Log.print( "Automatic depth correction to fault top @ 10 km" );
          eq.fault[i].depth = eq.fault[i].width/2 * sindeg(eq.fault[i].dip) + 10.e3;
        }
        else {
          Err.enable();
          return ierr;
        }
        ierr = eq.finalizeInput();
      }
      Err.enable();

    } else {

      // check fault parameters
      Err.disable();
      ierr = eq.finalizeInput();
      if( ierr ) {
        i = ierr/10;
        ierr = ierr - 10*i;
        if( ierr != FLT_ERR_STRIKE ) {
          Err.enable();
          ierr = eq.finalizeInput();
          return ierr;
        }
        Log.print( "No strike on input: Employing effective symmetric source model" );
        Err.enable();
        if( eq.nfault > 1 ) return Err.post("symmetric source assumes only 1 fault");
        eq.fault[0].strike = 0.;
        effSymSource = 1;
        ierr = eq.finalizeInput(); if(ierr) return ierr;
      }
      Err.enable();

    }

    // calculate uplift on a rectangular grid
    // set grid resolution, grid dimensions will be set automatically
    uZ.dx = DLon; uZ.dy = DLat;
    ierr = eq.calculate( uZ ); if(ierr) return ierr;

    if( effSymSource ) {
      // integrate for tsunami energy
      energy = 0.;
      for( j=0; j<uZ.ny; j++ ) {
        factLat = Dx*cosdeg(uZ.getY(0,j))*Dy;
        for( i=0; i<uZ.nx; i++ )
          energy += pow(uZ(i,j),2.)*factLat;
      }
      energy *= (1000*9.81/2);
      effRad = eq.fault[0].length/sqrt(2*M_PI);
      effMax = 1./effRad / sqrt(M_PI/2) / sqrt(1000*9.81/2) * sqrt(energy);
      Log.print( "Effective source radius: %g km,  max height: %g m", effRad/1000, effMax );

      // transfer uplift onto tsunami grid and define deformed area for acceleration
      for( i=0; i<uZ.nx; i++ ) {
        for( j=0; j<uZ.ny; j++ ) {
          dist = GeoDistOnSphere( uZ.getX(i,j),uZ.getY(i,j), eq.fault[0].lon,eq.fault[0].lat ) * 1000;
          if( dist < effRad ) 
            uZ(i,j) = effMax*cos(M_PI/2*dist/effRad);
          else
            uZ(i,j) = 0.;
        }
      }

    } // effective source

  } // src_type == fault

  // remove noise in the source
  absuzmax = uZ.getMaxAbsVal();

  if( (Par.ssh0ThresholdRel + Par.ssh0ThresholdAbs) != 0 ) {

    absuzmin = RealMax;
    if( Par.ssh0ThresholdRel != 0 ) absuzmin = Par.ssh0ThresholdRel*absuzmax;
    if( Par.ssh0ThresholdAbs != 0 && Par.ssh0ThresholdAbs < absuzmin ) absuzmin = Par.ssh0ThresholdAbs;

    for( i=0; i<uZ.nx; i++ ) {
      for( j=0; j<uZ.ny; j++ ) {
        if( fabs(uZ(i,j)) < absuzmin ) uZ(i,j) = 0;
      }
    }

  }

  // calculated (if needed) arrival threshold (negative value means it is relative)
  if( Par.sshArrivalThreshold < 0 ) Par.sshArrivalThreshold = absuzmax * fabs(Par.sshArrivalThreshold);

  // transfer uplift onto tsunami grid and define deformed area for acceleration

  // set initial min and max values
  int Imin = NLon; 
  int Imax = 1; 
  int Jmin = NLat; 
  int Jmax = 1;

  /* FIXME: change loops */
  for( i=1; i<=NLon; i++ ) {
    for( j=1; j<=NLat; j++ ) {

      lon = getLon(i);
      lat = getLat(j);

      if( Node(idx(j,i), iD) != 0. )
        dz = Node(idx(j,i), iH) = uZ.getVal( lon,lat );
      else
        dz = Node(idx(j,i), iH) = 0.;

      if( fabs(dz) > Par.sshClipThreshold ) {
        Imin = My_min( Imin, i );
        Imax = My_max( Imax, i );
        Jmin = My_min( Jmin, j );
        Jmax = My_max( Jmax, j );
      }

    }
  }

  if( Imin == NLon ) return Err.post( "Zero initial displacement" );

  Imin = My_max( Imin - 2, 2 );
  Imax = My_min( Imax + 2, NLon-1 );
  Jmin = My_max( Jmin - 2, 2 );
  Jmax = My_min( Jmax + 2, NLat-1 );


  Log.print( "Read source from %s", Par.fileSource );

  // Write model parameters into the log
  Log.print("\nModel parameters for this simulation:");
  Log.print("timestep: %d sec", Par.dt);
  Log.print("max time: %g min", (float)Par.timeMax/60);
  Log.print("poi_dt_out: %d sec", Par.poiDt);
  Log.print("poi_report: %s", (Par.poiReport ? "yes" : "no") );
  Log.print("poi_search_dist: %g km", Par.poiDistMax/1000.);
  Log.print("poi_min_depth: %g m", Par.poiDepthMin);
  Log.print("poi_max_depth: %g m", Par.poiDepthMax);
  //Log.print("coriolis: %s", (Par.coriolis ? "yes" : "no") );
  Log.print("min_depth: %g m", Par.dmin);
  Log.print("ssh0_rel: %g", Par.ssh0ThresholdRel);
  Log.print("ssh0_abs: %g m", Par.ssh0ThresholdAbs);
  Log.print("ssh_arrival: %g m", Par.sshArrivalThreshold);
  Log.print("ssh_clip: %g m", Par.sshClipThreshold);
  Log.print("ssh_zero: %g m", Par.sshZeroThreshold);
  Log.print("ssh_transparency: %g m\n", Par.sshTransparencyThreshold);

  int Nrec2DOutput;
  char* IndexFile;

  if( Par.outPropagation ) {
    // start index file
    sprintf( buf, "%s.2D.idx", Par.modelName );
    IndexFile = strdup(buf);

    fp = fopen( IndexFile, "wt" );

    fprintf( fp, "%g %g %d %g %g %d\n", LonMin, LonMax, NLon, LatMin, LatMax, NLat );

    fclose( fp );

    Nrec2DOutput = 0;
  }


  short nOutI;
  short nOutJ;
  double lonOutMin;
  double lonOutMax;
  double latOutMin;
  double latOutMax;
  double dtmp;
  float ftmp;

  Log.print("Starting main loop...");

  timespec start, inter, end;
  clock_gettime(CLOCK_MONOTONIC, &start);

  float* d_node;
  cudaMalloc((void**)&d_node, grid_size_bytes);
  cudaMemcpyAsync(d_node, node, grid_size_bytes, cudaMemcpyHostToDevice, 0);
  float* d_R6;
  cudaMalloc((void**)&d_R6, sizeof(float)*(NLat+1));
  cudaMemcpyAsync(d_R6, R6, sizeof(float)*(NLat+1), cudaMemcpyHostToDevice, 0);
  float* d_C2;
  cudaMalloc((void**)&d_C2, sizeof(float)*(NLat+1));
  cudaMemcpyAsync(d_C2, C2, sizeof(float)*(NLat+1), cudaMemcpyHostToDevice, 0);
  float* d_C4;
  cudaMalloc((void**)&d_C4, sizeof(float)*(NLat+1));
  cudaMemcpyAsync(d_C4, C4, sizeof(float)*(NLat+1), cudaMemcpyHostToDevice, 0);
  float* d_C1;
  cudaMalloc((void**)&d_C1, sizeof(float)*(NLon+1));
  cudaMemcpyAsync(d_C1, C1, sizeof(float)*(NLon+1), cudaMemcpyHostToDevice, 0);
  float* d_C3;
  cudaMalloc((void**)&d_C3, sizeof(float)*(NLon+1));
  cudaMemcpyAsync(d_C3, C3, sizeof(float)*(NLon+1), cudaMemcpyHostToDevice, 0);
  int* d_Imin;
  cudaMalloc((void**)&d_Imin, sizeof(int));
  int* d_Imax;
  cudaMalloc((void**)&d_Imax, sizeof(int));
  int* d_Jmin;
  cudaMalloc((void**)&d_Jmin, sizeof(int));
  int* d_Jmax;
  cudaMalloc((void**)&d_Jmax, sizeof(int));


  for( Par.time=0,loop=1,lastProgress=Par.outProgress,lastPropagation=Par.outPropagation;
      Par.time<=Par.timeMax; loop++,Par.time+=Par.dt,lastProgress+=Par.dt,lastPropagation+=Par.dt ) {

    /* FIXME: check if Par.poiDt can be used for those purposes */
    if( Par.filePOIs && Par.poiDt && ((Par.time/Par.poiDt)*Par.poiDt == Par.time) ) {
      // SavePOIs 
      cudaMemcpy(node, d_node, grid_size_bytes, cudaMemcpyDeviceToHost);
      it = Par.time / Par.poiDt;
      timePOI[it] = Par.time;
      for( n=0; n<NPOIs; n++ ) {
        float ampFactor = 1.;
        if( flagRunupPOI[n] )
          ampFactor = pow( Node(idxPOI[n], iD), 0.25 );
        sshPOI[n][it] = ampFactor * Node(idxPOI[n], iH);
      }
    }

    // sea floor topography (mass conservation)
    dim3 grids((Jmax-Jmin+16)/16, (Imax-Imin+16)/16);
    dim3 threads(16, 16);
    kernel<<<grids, threads>>>(d_node, d_R6, Imin, Jmin, Imax, Jmax, 
        NLat, Par.sshZeroThreshold, Par.sshArrivalThreshold, Par.time);

    kernel2<<<1, 1>>>(d_node, d_C1, d_C2, d_C3, d_C4, Imin, Jmin, Imax, Jmax, NLat, NLon);

    kernel3<<<grids, threads>>>(d_node, d_R6, Imin, Jmin, Imax, Jmax, NLat);

    cudaMemcpy(d_Imin, &Imin, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Imax, &Imax, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Jmin, &Jmin, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_Jmax, &Jmax, sizeof(int), cudaMemcpyHostToDevice);

    kernel4<<<1, 1>>>(d_node, d_C1, d_C2, d_C3, d_C4, d_Imin, d_Jmin, d_Imax, d_Jmax, NLat, NLon, Par.sshClipThreshold);

    cudaMemcpy(&Imin, d_Imin, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&Imax, d_Imax, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&Jmin, d_Jmin, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&Jmax, d_Jmax, sizeof(int), cudaMemcpyDeviceToHost);

    clock_gettime(CLOCK_MONOTONIC, &inter);
    elapsed = diff(start, inter) * 1000;

    if( Par.outProgress ) {
      if( lastProgress >= Par.outProgress ) {
        printf( "Model time = %s,   elapsed: %ld msec\n", utlTimeSplitString(Par.time), elapsed );
        Log.print( "Model time = %s,   elapsed: %ld msec", utlTimeSplitString(Par.time), elapsed );
        lastProgress = 0;
      }
    }

    fflush(stdout);

    if( Par.outPropagation ) {
      if( lastPropagation >= Par.outPropagation ) {
        Nrec2DOutput++;
        fp = fopen( IndexFile, "at" );
        fprintf( fp, "%3.3d %s %d %d %d %d\n", Nrec2DOutput, utlTimeSplitString(Par.time), Imin, Imax, Jmin, Jmax );
        fclose( fp );
        lastPropagation = 0;
      }
    }
  } // main loop

  cudaMemcpy(node, d_node, grid_size_bytes, cudaMemcpyDeviceToHost);
  cudaFree(d_node);
  cudaFree(d_C1);
  cudaFree(d_C2);
  cudaFree(d_C3);
  cudaFree(d_C4);
  cudaFree(d_R6);
  cudaFree(d_Imin);
  cudaFree(d_Imax);
  cudaFree(d_Jmin);
  cudaFree(d_Jmax);
  clock_gettime(CLOCK_MONOTONIC, &end);
  Log.print("Finishing main loop");

  // Final output
  Log.print("Final dump...");

  if (NPOIs != 0) { // Dump POIs
    if( Par.poiDt ) {  // Time series
      sprintf( buf, "%s.poi.ssh", Par.modelName );
      fp = fopen( buf, "wt" );

      fprintf( fp, "Minute" );
      for( n=0; n<NPOIs; n++ )
        fprintf( fp, "   %s", idPOI[n] );
      fprintf( fp, "\n" );

      for( it=0; (timePOI[it] != -1 && it < NtPOI); it++ ) {
        fprintf( fp, "%6.2f", (double)timePOI[it]/60 );
        for( n=0; n<NPOIs; n++ )
          fprintf( fp, " %7.3f", sshPOI[n][it] );
        fprintf( fp, "\n" );
      }

      fclose( fp );
    }

    // EAT EWH
    sprintf( buf, "%s.poi.summary", Par.modelName );
    fp = fopen( buf, "wt" );

    fprintf( fp, "ID ETA EWH\n" );

    for( n=0; n<NPOIs; n++ ) {
      fprintf( fp, "%s", idPOI[n] );
      float dbuf = Node(idxPOI[n], iTime)/60;
      if( dbuf < 0. ) dbuf = -1.;
      fprintf( fp, " %6.2f", dbuf );

      float ampFactor = 1.;
      if( flagRunupPOI[n] )
        ampFactor = pow( Node(idxPOI[n], iD), 0.25 );

      fprintf( fp, " %6.3f\n", (ampFactor * Node(idxPOI[n], iHmax)) );
    }
    fclose( fp );
  }

  //ewDump2D();
  nOutI = Imax-Imin+1;
  lonOutMin = getLon(Imin); lonOutMax = getLon(Imax);
  nOutJ = Jmax-Jmin+1;
  latOutMin = getLat(Jmin); latOutMax = getLat(Jmax);

  // write ssh max
  sprintf( record, "%s.2D.sshmax", Par.modelName );
  fp = fopen( record, "wb" );
  fwrite( "DSBB", 4, 1, fp );
  fwrite( &nOutI, sizeof(short), 1, fp );
  fwrite( &nOutJ, sizeof(short), 1, fp );
  fwrite( &lonOutMin, sizeof(double), 1, fp );
  fwrite( &lonOutMax, sizeof(double), 1, fp );
  fwrite( &latOutMin, sizeof(double), 1, fp );
  fwrite( &latOutMax, sizeof(double), 1, fp );
  dtmp = 0.; fwrite( &dtmp, sizeof(double), 1, fp );
  dtmp = 1.; fwrite( &dtmp, sizeof(double), 1, fp );
  for( j=Jmin; j<=Jmax; j++ ) {
    for( i=Imin; i<=Imax; i++ ) {
      ftmp = (float)Node(idx(j,i), iHmax);
      fwrite( &ftmp, sizeof(float), 1, fp );
    }
  }
  fclose( fp );

  // write arrival times
  sprintf( record, "%s.2D.time", Par.modelName );
  fp = fopen( record, "wb" );
  fwrite( "DSBB", 4, 1, fp );
  fwrite( &nOutI, sizeof(short), 1, fp );
  fwrite( &nOutJ, sizeof(short), 1, fp );
  fwrite( &lonOutMin, sizeof(double), 1, fp );
  fwrite( &lonOutMax, sizeof(double), 1, fp );
  fwrite( &latOutMin, sizeof(double), 1, fp );
  fwrite( &latOutMax, sizeof(double), 1, fp );
  dtmp = 0.; fwrite( &dtmp, sizeof(double), 1, fp );
  dtmp = 1.; fwrite( &dtmp, sizeof(double), 1, fp );
  for( j=Jmin; j<=Jmax; j++ ) {
    for( i=Imin; i<=Imax; i++ ) {
      ftmp = (float)Node(idx(j,i), iTime) / 60;  // -1/60
      //printf("%f\n", ftmp);
      fwrite( &ftmp, sizeof(float), 1, fp );
    }
  }
  fclose( fp );

  free( node );
  free( R6 );
  free( C1 );
  free( C2 );
  free( C3 );
  free( C4 );

  printf_v("Runtime: %.3lf\n", diff(start, end) * 1000.0);
  return 0;
}


//========================================================================
int commandLineHelp( void )
{
  printf( "Usage: easywave  -grid ...  -source ...  -time ... [optional parameters]\n" );
  printf( "-grid ...         bathymetry in GoldenSoftware(C) GRD format (text or binary)\n" );
  printf( "-source ...       input wave either als GRD-file or file with Okada faults\n" );
  printf( "-time ...         simulation time in [min]\n" );
  printf( "Optional parameters:\n" );
  printf( "-step ...         simulation time step, default- estimated from bathymetry\n" );
  printf( "-coriolis         use Coriolis force, default- no\n" );
  printf( "-poi ...          POIs file\n" );
  printf( "-label ...        model name, default- 'eWave'\n" );
  printf( "-progress ...     show simulation progress each ... minutes, default- 10\n" );
  printf( "-propagation ...  write wave propagation grid each ... minutes, default- 5\n" );
  printf( "-dump ...         make solution dump each ... physical seconds, default- 0\n" );
  printf( "-nolog            deactivate logging\n" );
  printf( "-poi_dt_out ...   output time step for mariograms in [sec], default- 30\n" );
  printf( "-poi_search_dist ...  in [km], default- 10\n" );
  printf( "-poi_min_depth ...    in [m], default- 1\n" );
  printf( "-poi_max_depth ...    in [m], default- 10 000\n" );
  printf( "-poi_report       enable POIs loading report, default- disabled\n" );
  printf( "-ssh0_rel ...     relative threshold for initial wave, default- 0.01\n" );
  printf( "-ssh0_abs ...     absolute threshold for initial wave in [m], default- 0\n" );
  printf( "-ssh_arrival ...  threshold for arrival times in [m], default- 0.001\n" );
  printf( "                  negative value considered as relative threshold\n" );
  printf( "-gpu              start GPU version of EasyWave\n" );
  printf( "-verbose          generate verbose output on stdout\n" );
  printf( "\nExample:\n" );
  printf( "\t easyWave -grid gebcoIndonesia.grd  -source fault.inp  -time 120\n\n" );

  return -1;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 12/14: okada.cpp
// RELATIVE PATH: easyWave-cuda/okada.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

// Y. Okada (1985) Surface deformation due to shear and tensile faults in a half-space:
// Bull.Seism.Soc.Am., v.75, p.1135-1154.
// okada@bosai.go.jp

#include <math.h>
#define My_PI 3.14159265358979
#define DISPLMAX 1000

double fun_Chinnery( double (*fun)(double ksi, double eta), double x, double y );
double f_ssUx(double ksi, double eta);
double f_ssUy(double ksi, double eta);
double f_ssUz(double ksi, double eta);
double f_dsUx(double ksi, double eta);
double f_dsUy(double ksi, double eta);
double f_dsUz(double ksi, double eta);
double fun_R(double ksi, double eta);
double fun_X(double ksi, double eta);
double fun_yp(double ksi, double eta);
double fun_dp(double ksi, double eta);
double fun_I1(double ksi, double eta);
double fun_I2(double ksi, double eta);
double fun_I3(double ksi, double eta);
double fun_I4(double ksi, double eta);
double fun_I5(double ksi, double eta);

static double sdip;
static double cdip;
static double p;
static double q;
static double width;
static double length;
static double elast;



//============================================================================
int okada( double L,double W,double D,double sinD,double cosD,double U1,double U2,
          double x,double y, int flag_xy, double *Ux,double *Uy,double *Uz )
{
  double U1x,U2x,U1y,U2y,U1z,U2z;

  sdip = sinD;
  if( fabs(sdip)<1.e-10 ) sdip = 0;
  cdip = cosD;
  if( fabs(cdip)<1.e-10 ) cdip = 0;
  p = y*cdip + D*sdip;
  q = y*sdip - D*cdip;
  width = W;
  length = L;
  elast = 0.5;   // mu/(lambda+mu)

  
  U1x=U2x=U1y=U2y=U1z=U2z=0;

  if( U1 != 0 ) {
    if( flag_xy ) {
      U1x = -U1/2/My_PI * fun_Chinnery( f_ssUx, x,y );
      if( fabs(U1x) > DISPLMAX ) U1x = 0;
      U1y = -U1/2/My_PI * fun_Chinnery( f_ssUy, x,y );
      if( fabs(U1y) > DISPLMAX ) U1y = 0;
    }
    U1z = -U1/2/My_PI * fun_Chinnery( f_ssUz, x,y );
    if( fabs(U1z) > DISPLMAX ) U1z = 0;
  }

  if( U2 != 0 ) {
    if( flag_xy ) {
      U2x = -U2/2/My_PI * fun_Chinnery( f_dsUx, x,y );
      if( fabs(U2x) > DISPLMAX ) U2x = 0;
      U2y = -U2/2/My_PI * fun_Chinnery( f_dsUy, x,y );
      if( fabs(U2y) > DISPLMAX ) U2y = 0;
    }
    U2z = -U2/2/My_PI * fun_Chinnery( f_dsUz, x,y );
    if( fabs(U2z) > DISPLMAX ) U2z = 0;
  }

  *Ux = U1x + U2x;
  *Uy = U1y + U2y;
  *Uz = U1z + U2z;

  return 0;
}


double fun_Chinnery( double (*fun)(double ksi, double eta), double x, double y )
{
  double value;

  value = fun(x,p) - fun(x,p-width) - fun(x-length,p) + fun(x-length,p-width);

  return value;
}


double f_ssUx(double ksi, double eta)
{
  double val,R,I1,term2;

  R = fun_R(ksi,eta);
  I1 = fun_I1(ksi,eta);

  if( q*R == 0 ) {
    if( ksi*eta == 0 ) {
      term2 = 0;
    } else {
      if( ksi*eta*q*R > 0 )
        term2 = My_PI;
      else
        term2 = -My_PI;
    }
  } else {
    term2 = atan(ksi*eta/q/R);
  }


  val = ksi*q/R/(R+eta) + term2 + I1*sdip;

  return val;

}


double f_ssUy(double ksi, double eta)
{
  double val,yp,R,I2;

  R = fun_R(ksi,eta);
  I2 = fun_I2(ksi,eta);
  yp = fun_yp(ksi,eta);

  
  val = yp*q/R/(R+eta) + q*cdip/(R+eta) + I2*sdip;

  return val;

}


double f_ssUz(double ksi, double eta)
{
  double val,dp,R,I4;

  R = fun_R(ksi,eta);
  I4 = fun_I4(ksi,eta);
  dp = fun_dp(ksi,eta);

  
  val = dp*q/R/(R+eta) + q*sdip/(R+eta) + I4*sdip;

  return val;

}


double f_dsUx(double ksi, double eta)
{
  double val,R,I3;

  R = fun_R(ksi,eta);
  I3 = fun_I3(ksi,eta);

  
  val = q/R - I3*sdip*cdip;

  return val;

}


double f_dsUy(double ksi, double eta)
{
  double val,yp,R,I1,term2;

  R = fun_R(ksi,eta);
  I1 = fun_I1(ksi,eta);
  yp = fun_yp(ksi,eta);

  if( q*R == 0 ) {
    if( ksi*eta == 0 ) {
      term2 = 0;
    } else {
      if( ksi*eta*q*R > 0 )
        term2 = My_PI;
      else
        term2 = -My_PI;
    }
  } else {
    term2 = atan(ksi*eta/q/R);
  }
  
  val = yp*q/R/(R+ksi) + cdip*term2 - I1*sdip*cdip;

  return val;

}


double f_dsUz(double ksi, double eta)
{
  double val,dp,R,I5,term2;

  R = fun_R(ksi,eta);
  I5 = fun_I5(ksi,eta);
  dp = fun_dp(ksi,eta);

  if( q*R == 0 ) {
    if( ksi*eta == 0 ) {
      term2 = 0;
    } else {
      if( ksi*eta*q*R > 0 )
        term2 = My_PI;
      else
        term2 = -My_PI;
    }
  } else {
    term2 = atan(ksi*eta/q/R);
  }
  
  val = dp*q/R/(R+ksi) + sdip*term2 - I5*sdip*cdip;

  return val;

}


double fun_R( double ksi, double eta )
{
  double val;

  val = sqrt(ksi*ksi + eta*eta + q*q);

  return val;
}


double fun_X( double ksi, double eta )
{
  double val;

  val = sqrt(ksi*ksi + q*q);

  return val;
}


double fun_dp( double ksi, double eta )
{
  double val;

  val = eta*sdip - q*cdip;

  return val;
}


double fun_yp( double ksi, double eta )
{
  double val;

  val = eta*cdip + q*sdip;

  return val;
}


double fun_I1( double ksi, double eta )
{
  double val,R,dp,I5;

  R = fun_R(ksi,eta);
  dp = fun_dp(ksi,eta);
  I5 = fun_I5(ksi,eta);

  if( cdip != 0 )
    val = elast*(-1./cdip*ksi/(R+dp)) - sdip/cdip*I5;
  else
    val = -elast/2*ksi*q/(R+dp)/(R+dp);

  return val;
}


double fun_I2( double ksi, double eta )
{
  double val,R,I3;

  R = fun_R(ksi,eta);
  I3 = fun_I3(ksi,eta);

  val = elast*(-log(R+eta)) - I3;

  return val;
}


double fun_I3( double ksi, double eta )
{
  double val,R,yp,dp,I4;

  R = fun_R(ksi,eta);
  yp = fun_yp(ksi,eta);
  dp = fun_dp(ksi,eta);
  I4 = fun_I4(ksi,eta);

  if( cdip != 0 )
    val = elast*(1./cdip*yp/(R+dp) - log(R+eta)) + sdip/cdip*I4;
  else
    val = elast/2*(eta/(R+dp) + yp*q/(R+dp)/(R+dp) - log(R+eta));

  return val;
}


double fun_I4( double ksi, double eta )
{
  double val,R,dp;

  R = fun_R(ksi,eta);
  dp = fun_dp(ksi,eta);

  if( cdip != 0 )
    val = elast/cdip*(log(R+dp)-sdip*log(R+eta));
  else
    val = -elast*q/(R+dp);

  return val;
}


double fun_I5( double ksi, double eta )
{
  double val,dp,X,R;

  if( ksi == 0 )
    return (double)0;


  R = fun_R(ksi,eta);
  X = fun_X(ksi,eta);
  dp = fun_dp(ksi,eta);

  if( cdip != 0 )
    val = elast*2/cdip * atan( ( eta*(X+q*cdip)+X*(R+X)*sdip ) / (ksi*(R+X)*cdip) );
  else
    val = -elast*ksi*sdip/(R+dp);

  return val;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 13/14: utilits.cpp
// RELATIVE PATH: easyWave-cuda/utilits.cpp
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

// last modified 11.07.2012

#include <stdio.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include <time.h>
#include "utilits.h"

#define ERRORFILE "error.msg"

int iscomment( int );


cMsg Msg;
cErrMsg Err;
cLog Log;

// ==========================  Class Message  =======================
cMsg::cMsg()
{
  enabled = 1;
  setchannel(MSG_OUTSCRN);
  setfilename( "default.msg" );
}

cMsg::~cMsg()
{

}

void cMsg::enable()
{
  enabled = 1;
}

void cMsg::disable()
{
  enabled = 0;
}

void cMsg::setfilename( const char* newfilename )
{
  sprintf( fname, "%s", newfilename );
}

void cMsg::setchannel( int newchannel )
{
  channel = newchannel;
}

int cMsg::print( const char* fmt, ... )
{
  if(!enabled) return 0;

  if( channel & MSG_OUTSCRN ) {
    va_list arglst;
    va_start(arglst, fmt);
    vprintf( fmt, arglst );
    va_end(arglst);
  }

  if( channel & MSG_OUTFILE ) {
    va_list arglst;
    va_start(arglst, fmt);
    FILE *fp = fopen( fname, "at" );
    vfprintf( fp, fmt, arglst );
    fclose( fp );
    va_end(arglst);
  }

  return 0;
}
// =================== END Class Message =================


// ==========================  Class Error Message  =======================
cErrMsg::cErrMsg()
{
  enabled = 1;
  setfilename( "error.msg" );
  setchannel(MSG_OUTSCRN|MSG_OUTFILE);
}

cErrMsg::~cErrMsg()
{

}

int cErrMsg::post( const char* fmt, ... )
{
  if(!enabled) return 0;

  if( channel & MSG_OUTSCRN ) {
    va_list arglst;
    va_start(arglst, fmt);
    vprintf( fmt, arglst );
    va_end(arglst);
    printf( "\n" );
  }

  if( channel & MSG_OUTFILE ) {
    va_list arglst;
    va_start(arglst, fmt);
    FILE *fp = fopen( fname, "at" );
    vfprintf( fp, fmt, arglst );
    fprintf( fp, "\n" );
    fclose( fp );
    va_end(arglst);
  }

  return -1;
}

char* cErrMsg::msgAllocateMem( void )
{
  char msg[256];

  sprintf( msg, "Error allocating memory" );

  return strdup(msg);
}

char* cErrMsg::msgOpenFile( const char *fname )
{
  char msg[256];

  sprintf( msg, "Cannot open file %s", fname );

  return strdup(msg);
}

char* cErrMsg::msgReadFile( const char *fname, int line, const char *expected )
{
  char msg[256];

  sprintf( msg, "Error reading file %s, line number %-d. Expected: %s", fname, line, expected );

  return strdup(msg);
}
// =================== END Class Message =================


// =======================  Class Log  =======================
cLog::cLog()
{
  enabled = 0;
  timestamp_enabled = 1;
  setfilename( "default.log" );
  setchannel(MSG_OUTFILE);
}

cLog::~cLog()
{

}

void cLog::start( const char* filename )
{
  int ifenabled=0;

  setfilename( filename );
  enabled = 1;
  if( timestamp_enabled ) {
    ifenabled = 1;
    timestamp_disable();
  }
  print(" =============  Starting new log at %s", utlCurrentTime() );
  if( ifenabled ) timestamp_enable();
}

void cLog::timestamp_enable()
{
  timestamp_enabled = 1;
}

void cLog::timestamp_disable()
{
  timestamp_enabled = 0;
}

int cLog::print( const char* fmt, ... )
{
  if(!enabled) return 0;

  va_list arglst;
  va_start(arglst, fmt);

  FILE *fp = fopen( fname, "at" );
  if( timestamp_enabled )fprintf( fp, "%s --> ", utlCurrentTime() );
  vfprintf( fp, fmt, arglst );
  fprintf( fp, "\n" );
  fclose( fp );

  va_end(arglst);

  return 0;
}
// =================== END Class Log =================



char *utlCurrentTime()
{
  time_t timer;
  char *cp;

  timer = time(NULL);
  cp = asctime(localtime(&timer));
  cp[strlen(cp)-1] = '\0';

  return cp;
}


int utlPostError( const char *message )
{
  FILE *fp = fopen( ERRORFILE, "at" );
  fprintf( fp, "%s", utlCurrentTime() );
  fprintf( fp, " -> %s\n", message );
  fclose( fp );

  return -1;
}


char *utlErrMsgMemory()
{
  return strdup("Cannot allocate memory");
}


char *utlErrMsgOpenFile( const char *fname )
{
  char msg[256];

  sprintf( msg, "Cannot open file %s", fname );

  return strdup(msg);
}


char *utlErrMsgEndOfFile( const char *fname )
{
  char msg[256];

  sprintf( msg, "Unexpected end of file: %s", fname );

  return strdup(msg);
}


char *utlErrMsgReadFile( const char *fname, int line, const char *expected )
{
  char msg[256];

  sprintf( msg, "Error reading file %s, line number %-d. Expected: %s", fname, line, expected );

  return strdup(msg);
}



/*** Command-line processing ***/

int utlCheckCommandLineOption( int argc, char **argv, const char *option, int letters_to_compare )
{
  int k;


  for( k=1; k<argc; k++ ) {
    if( argv[k][0] != '-' && argv[k][0] != '/' ) continue;
    if( !strncmp( argv[k]+1, option, letters_to_compare ) ) break;
  }

  if( k == argc )
    return 0;
  else
    return k;
}



/***************************************************************************/
/***                                                                     ***/
/***                    S T R I N G   H A N D L I N G                    ***/
/***                                                                     ***/
/***************************************************************************/

int utlStringReadOption( char *record, char *option_name, char *contents )
//  Reads specified option
//  Option-   [option-name]=contents
//  Returns 0 by success, otherwise -1
{
  int found, length;
  char *cp, *cpe, buf[64];


  cp = record;
  found = 0;
  contents[0] = '\0';

  while( *cp != '\0' ) {

    cp = strchr( cp, '[' );
    if( cp == NULL ) break;

    cpe = strchr( cp+1, ']' );
    if( cpe == NULL ) break;

    length = cpe - cp - 1;
    strncpy( buf, cp+1, length );
    buf[length] = '\0';

    if( !strcmp( buf, option_name ) ) {   // found option name

      // skip to option value
      cp = strchr( cpe+1, '=' );
      if( cp == NULL ) break;
      while( isspace( *(++cp) ) ) ;

      if( *cp == '\0' )  // no value assigned
        ;
      else if( *cp == '[' )  // no value assigned
        ;
      else if( *cp == '"' ) {  // quoted string
        cpe = strchr( cp+1, '"' );
        if( cpe == NULL ) break;
        length = cpe - cp - 1;
        strncpy( contents, cp+1, length );
        contents[length] = '\0';
      }
      else // string without quotation
        sscanf( cp, "%s", contents );

      found = 1;
      break;

    }  // found option name

    cp++;
  }

  if( found )
    return 0;
  else
    return -1;
}


int utlReadSequenceOfInt( char *line, int *value )
//   Reads sequence of integers from a string. Returns number of read
{
  #define MAX_Ints 100
  int N=0;
  int itmp;
  char *cp=line;

  while( 1 )
    {
    while( !isdigit(*cp) && *cp != '\0' && *cp != ';' ) cp++;
    if( *cp == '\0' || *cp == ';' )  return N;
    if( sscanf( cp, "%d", &itmp ) )
      value[N++] = itmp;
    if( N == MAX_Ints ) return -N;
    while( isdigit(*cp) ) cp++;
    }
}


int utlReadSequenceOfDouble( char *line, double *value )
//   Reads sequence of doubles from a string. Returns number of read
{
  #define MAX_Doubles 100
  int N=0;
  double dtmp;
  char *cp=line;

  while( 1 )
    {
    while( isspace( *cp ) ) cp++;
    if( *cp == '\0' || *cp == ';' )  return N;
    if( sscanf( cp, "%lf", &dtmp ) )
      value[N++] = dtmp;
    if( N == MAX_Doubles ) return -N;
    while( !isspace( *cp ) && *cp != '\0' ) cp++;
    }
}


int utlPickUpWordFromString( char *string, int n, char *word )
//   Picks up n-th word from string. By error (number words < n) returns -1
{
  char *cp;
  int i;

  for( cp = string, i = 1; 1; i++ )
    {
    while( isspace( *cp ) )
      cp++;
    if( *cp == '\0' )
      {
      word[0] = '\0';
      return -1;
      }
    if( i == n )
      break;
    while( !isspace( *cp ) && *cp != '\0' )
      cp++;
    }

  sscanf( cp, "%s", word );
  return 0;
}


char *utlPickUpWordFromString( char *string, int n )
//   Picks up n-th word from string. By error (number words < n) returns NULL
{
  char *cp,buf[64];
  int i;

  for( cp = string, i = 1; 1; i++ )
    {
    while( isspace( *cp ) )
      cp++;
    if( *cp == '\0' )
      return NULL;
    if( i == n )
      break;
    while( !isspace( *cp ) && *cp != '\0' )
      cp++;
    }

  sscanf( cp, "%s", buf );
  return strdup(buf);
}


char *utlPickUpWordFromString( char *string, char *pos, char *word )
// Picks up a word from string starting from position pos.
// Return value: pointer to next char after the word or NULL if failed
{
  char *cp;

  if( pos < string ) { word[0] = '\0'; return NULL; }
  if( pos > (string+strlen(string)) ) { word[0] = '\0'; return NULL; }

  for( cp = pos; isspace(*cp); cp++ ) ;
  if( *cp == '\0' ) { word[0] = '\0'; return NULL; }
  sscanf( cp, "%s", word );
  cp += strlen(word);

  return cp;
}


int utlCountWordsInString( char *line )
//   Count words in a string
{
  int nwords=0;
  char *cp=line;

  while( 1 )
    {
    while( isspace( *cp ) ) cp++;
    if( *cp == '\0' || *cp == ';' )  return nwords;
    nwords++;
    while( !isspace( *cp ) && *cp != '\0' ) cp++;
    }

}


/***************************************************************************/
/*   Write sequance of words into a string                                 */
/***************************************************************************/
char *utlWords2String( int nwords, char **word )
{
  char *buf;
  int k,lenstr;


  for( lenstr=0,k=0; k < nwords; k++ )
    lenstr += strlen( word[k] );

  lenstr += (nwords + 1);  // add separators plus final null character

  buf = new char[lenstr];

  memset( buf, 0, lenstr );

  for( k=0; k < nwords; k++ ) {
    if( k>0 ) strcat( buf, " " );
    strcat( buf, word[k] );
  }

  return buf;
}


int utlSubString( char *str, int p1, int p2, char *substr )
//  get substring from p1 to p2 into a buffer substr
{
  char *cp;
  int k;


  if( p1<0 || p2<0 || p1>p2 || (unsigned)p2 > (strlen(str)-1) ) return -1;

  for( k=0,cp = &str[p1]; cp <= &str[p2]; cp++ )
    substr[k++] = *cp;
  substr[k] = '\0';

  return 0;
}


void utlPrintToString( char *string, int position, char *insert )
//   Prints string to another starting from given position
{
  char *cp;
  int i;

  for( i = 0; i < position; i++ )
    if( string[i] == '\0' )  string[i] = ' ';
  for( cp = insert, i = 0; *cp != '\0'; i++, cp++ )
    string[position+i] = *cp;

}



/***************************************************************************/
/***                                                                     ***/
/***                      F I L E   H A N D L I N G                      ***/
/***                                                                     ***/
/***************************************************************************/

int iscomment( int ch )
{
  if( ch == ';' || ch == '!' )
    return 1;
  else
    return 0;
}


int utlFindNextInputField( FILE *fp )
//  Search for next input field in a file skipping blanks, tabs, empty lines, comments (from ';' to EOL)
//  Returns number of lines scanned until input field found
{
  int ch;
  int lines = 0;

L1: while( isspace( (ch=fgetc(fp)) ) )
    if( ch == '\n' )  lines++;

  if( iscomment(ch) )
    {
    while( ( ch = fgetc( fp ) ) != '\n' && ch != EOF ) ;
    if( ch == '\n' )
      {
      lines++;
      goto L1;
      }
    else if( ch == EOF )
      return EOF;
    }
  else if( ch == EOF )
    return EOF;

  ungetc( ch, fp );

  return( lines );
}


int utlReadNextRecord( FILE *fp, char *record, int *line )
{
  int found = 0;
  char *cp, firstchar;

  while( !found && fgets( record, MaxFileRecordLength, fp ) )
    {
    for( cp = record; *cp == ' ' || *cp == '\t'; cp++ )
      ;
    if( *cp != '\n' && *cp != '\r' && *cp != ';' )
      found = 1;
    (*line)++;
    }

  if( !found )
    return EOF;
  else
    {
    firstchar = *cp;
    while( *cp != '\n' && *cp != '\r' && *cp != '\0' )
      cp++;
    *cp = '\0';
    return( firstchar );
    }
}


int utlReadNextDataRecord( FILE *fp, char *record, int *line )
{
  int found = 0;
  char *cp, firstchar;

  while( !found && fgets( record, MaxFileRecordLength, fp ) )
    {
    for( cp = record; *cp == ' ' || *cp == '\t'; cp++ )
      ;
    if( isdigit(*cp) || (*cp=='-' && isdigit(*(cp+1))) )
      found = 1;
    (*line)++;
    }

  if( !found )
    return EOF;
  else
    {
    firstchar = *cp;
    while( *cp != '\n' && *cp != '\r' && *cp != '\0' )
      cp++;
    *cp = '\0';
    return( firstchar );
    }
}


char *utlFileFindRecord( char *fname, char *pattern, char *record )
{
  char *cp;
  int line;
  FILE *fp;


  if( (fp = fopen(fname,"rt")) == NULL ) { utlPostError( utlErrMsgOpenFile(fname) ); return NULL; }

  line = 0;
  cp = NULL;
  while( utlReadNextRecord( fp, record, &line ) != EOF ) {

    if( (cp = strstr(record, pattern) ) == NULL ) continue;

    break;
  }

  fclose(fp);

  return cp;
}


int utlFileParceToString( FILE *fp, char *pattern )
{
  int ch,pos=0,ierr=1;


  while( (ch=fgetc(fp)) != EOF ) {

    if( ch != pattern[pos] ) {
      pos = 0;
      continue;
    }

    pos++;

    if( pattern[pos] == '\0' ) {
      ierr = 0;
      break;
    }

  }

  return ierr;
}


int utlGetNumberOfRecords( const char *fname )
{
  FILE *fp;
  int nrec,line=0;
  char record[1024];


  fp = fopen( fname, "rt" );
  if( fp == NULL ) return 0;

  nrec = 0;
  while( utlReadNextRecord( fp, record, &line ) != EOF )
    nrec++;

  fclose( fp );

  return nrec;
}


int utlGetNumberOfDataRecords( const char *fname )
{
  FILE *fp;
  int nrec,line=0;
  char record[1024];


  fp = fopen( fname, "rt" );
  if( fp == NULL ) return 0;

  nrec = 0;
  while( utlReadNextDataRecord( fp, record, &line ) != EOF )
    nrec++;

  fclose( fp );

  return nrec;
}


int utlFileReadOption( char *fname, char *option_name, char *contents )
{
  FILE *fp;
  int found,line;
  char record[1024];


  fp = fopen( fname, "rt" );
  if( !fp ) return 0;

  for( line=0, found=0; utlReadNextRecord( fp, record, &line ) != EOF; ) {
    if( utlStringReadOption( record, option_name, contents ) == 0 ) {
      found = 1;
      break;
    }
  }
  fclose( fp );

  if( found )
    return 0;
  else
    return -1;
}


char *utlFileChangeExtension( const char *fname, const char *newext )
//   Change file extension. Return new file name
{
  char buf[256], *cp;
  int len,extlen;

  len = strlen(fname);
  extlen = strlen(newext);
  memset( buf, 0, len+extlen+1 );
  strcpy( buf, fname );

  for( cp=&buf[len-1]; *cp!='.' && cp>=&buf[0]; cp-- ) ;

  if( *cp=='.' )
    sprintf( cp+1, "%s", newext );
  else
    sprintf( &buf[len], ".%s", newext );

  return strdup( buf );
}


char *utlFileAddExtension( const char *fname, const char *addext )
//   Add new extension. Return new file name
{
  char buf[256], *cp;
  int len,extlen;

  len = strlen(fname);
  extlen = strlen(addext);
  memset( buf, 0, len+extlen+1 );
  sprintf( buf, "%s.%s", fname, addext );

  return strdup( buf );
}


char *utlFileRemoveExtension( const char *fname )
//   Remove file extension. Return file name without extension
{
  char buf[256], *cp;

  strcpy( buf, fname );
  for( cp=&buf[strlen(fname)-1]; *cp!='.' && cp>=&buf[0]; cp-- ) ;
  if( *cp=='.' ) *cp = '\0';

  return strdup( buf );
}


int utlFileRemoveExtension( char *newname, const char *fname )
//   Remove file extension
{
  char *cp;

  strcpy( newname, fname );
  for( cp=&newname[strlen(newname)-1]; *cp!='.' && cp>=&newname[0]; cp-- ) ;
  if( *cp=='.' ) *cp = '\0';

  return 0;
}


int utlReadXYdata( char *fname, double **x, double **y )
// Reads XY ASCII data file. Returns number of data points read
{
  FILE *fp;
  char record[256];
  int n,line=0;
  double xv,yv;


  fp = fopen( fname, "rt" );
  if( fp == NULL )
    return utlPostError( utlErrMsgOpenFile(fname) );

  // Calculate number of data lines
  for( n=0; utlReadNextDataRecord( fp, record, &line ) != EOF; ) {
    if( sscanf( record, "%lf %lf", &xv, &yv ) != 2 )
      return utlPostError( utlErrMsgReadFile( fname, line, "X Y" ) );
    n++;
  }

  // Allocate memory
  *x = new double [n];
  *y = new double [n];

  // Read data
  rewind( fp );
  line=0;
  for( int k=0; k<n; k++ ) {
    utlReadNextDataRecord( fp, record, &line );
    sscanf( record, "%lf %lf", &(*x)[k], &(*y)[k] );
  }

  return n;
}



/****************************************************************/
/***                                                          ***/
/***                        MATH & GEOMETRY                   ***/
/***                                                          ***/
/****************************************************************/

double utlRandom( int& seed )
//========================================================
// UNIFORM RANDOM NUMBER GENERATOR                         |
// (MIXED CONGRUENTIAL METHOD)                             |
//                                                         |
// <INPUT>                                                 |
//  x: initial seed for random number generator (integer)  |
//                                                         |
// <OUTPUT>                                                |
//  ru: normal random number                               |
//  x: seed for next call (integer)                        |
//                                                         |
// --------------------------------------------------------+
{

  seed = seed * 65539;
  if( seed < 0 ) seed = (seed + 2147483647) + 1;

  return( (double)seed * 0.4656613e-9 );
}


double utlRandom( double avg, double err )
// return value which randomly deviates from avg: value = avg +-err
// be sure to call srand() before calling this function
{
  return( avg + ( (double)rand()/RAND_MAX-0.5 )*2*err );
}

double utlNormal( int& seed, double avg, double stdev )
//========================================================
// NORMAL RANDOM NUMBER GENERATOR (BOX-MULLER METHOD)      |
//                                                         |
// <INPUT>                                                 |
//  x: initial seed for random number generator            |
//  av: average valuec  st: standard deviation             |
//                                                         |
// <OUTPUT>                                                |
//  rn: normal random numberc                              |
//                                                         |
// --------------------------------------------------------+
{
  double r1, r2, w1, w2;

  r1 = utlRandom( seed );
  r2 = utlRandom( seed );
  w1 = log10(r1);
  w1 = sqrt(-2*w1);
  w2 = sin(2*My_PI * r2);

  return ( avg + stdev*w1*w2 );
}


int utlPointInPolygon( int nvrtx, double *xvrtx, double *yvrtx, double x, double y )
// Check if point lies inside polygon
{
  int l,ln,nsec;
  double yside;


  for( nsec=0, l=0; l<nvrtx; l++ ) {

    ln = l + 1;
    if( ln == nvrtx) ln = 0;

    if( (xvrtx[l]-x)*(xvrtx[ln]-x) >= 0 )
      continue;

    yside = yvrtx[l] + (yvrtx[ln]-yvrtx[l])/(xvrtx[ln]-xvrtx[l])*(x-xvrtx[l]);

    if( yside > y )
      nsec++;
  }

  if( (nsec/2)*2 != nsec )
    return 1;
  else
    return 0;

}



/****************************************************************/
/***                                                          ***/
/***                      O T H E R S                         ***/
/***                                                          ***/
/****************************************************************/

void utlTimeSplit( double ctime, int& nHour, int& nMin, int& nSec, int& nMsec )
// ctime is time in seconds with milliseconds as fraction
{
  int fullSec;

  fullSec = (int)ctime;

  nMsec = (int)((ctime - fullSec)*1000 + 0.1);
  nHour = fullSec/3600;
  nMin = (fullSec - nHour*3600)/60;
  nSec = fullSec - nHour*3600 - nMin*60;

  return;
}


char *utlTimeSplitString( double ctime )
{
  int nHour,nMin,nSec,nMsec;
  static char buf[32];

  utlTimeSplit( ctime, nHour, nMin, nSec, nMsec );

  if( nMsec > 0 )
    sprintf( buf, "%2.2d:%2.2d:%2.2d.%3.3d", nHour,nMin,nSec,nMsec );
  else
    sprintf( buf, "%2.2d:%2.2d:%2.2d", nHour,nMin,nSec );

  return buf;
}
char *utlTimeSplitString( int ctime )
{
  int nHour,nMin,nSec,nMsec;
  static char buf[32];

  utlTimeSplit( (double)ctime, nHour, nMin, nSec, nMsec );

  sprintf( buf, "%2.2d:%2.2d:%2.2d", nHour,nMin,nSec );

  return buf;
}


int utlTimeHour( double ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( ctime, nHour, nMin, nSec, nMsec );

  return nHour;
}
int utlTimeHour( int ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( (double)ctime, nHour, nMin, nSec, nMsec );

  return nHour;
}


int utlTimeMin( double ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( ctime, nHour, nMin, nSec, nMsec );

  return nMin;
}
int utlTimeMin( int ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( (double)ctime, nHour, nMin, nSec, nMsec );

  return nMin;
}


int utlTimeSec( double ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( ctime, nHour, nMin, nSec, nMsec );

  return nSec;
}
int utlTimeSec( int ctime )
{
  int nHour,nMin,nSec,nMsec;

  utlTimeSplit( (double)ctime, nHour, nMin, nSec, nMsec );

  return nSec;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 14/14: utilits.h
// RELATIVE PATH: easyWave-cuda/utilits.h
////////////////////////////////////////////////////////////////////////////////

/*
 * EasyWave - A realtime tsunami simulation program with GPU support.
 * Copyright (C) 2014  Andrey Babeyko, Johannes Spazier
 * GFZ German Research Centre for Geosciences (http://www.gfz-potsdam.de)
 *
 * Parts of this program (especially the GPU extension) were developed
 * within the context of the following publicly funded project:
 * - TRIDEC, EU 7th Framework Programme, Grant Agreement 258723
 *   (http://www.tridec-online.eu)
 *
 * Licensed under the EUPL, Version 1.1 or - as soon they will be approved by
 * the European Commission - subsequent versions of the EUPL (the "Licence"),
 * complemented with the following provision: For the scientific transparency
 * and verification of results obtained and communicated to the public after
 * using a modified version of the work, You (as the recipient of the source
 * code and author of this modified version, used to produce the published
 * results in scientific communications) commit to make this modified source
 * code available in a repository that is easily and freely accessible for a
 * duration of five years after the communication of the obtained results.
 * 
 * You may not use this work except in compliance with the Licence.
 * 
 * You may obtain a copy of the Licence at:
 * https://joinup.ec.europa.eu/software/page/eupl
 * 
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the Licence is distributed on an "AS IS" basis,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the Licence for the specific language governing permissions and
 * limitations under the Licence.
 */

// last modified 11.07.2012
#ifndef UTIL_H
#define UTIL_H

#include <math.h>

#define MaxFileRecordLength 16384
#define RealMax 1.e+30
#define RealMin 1.e-30

#define My_PI  3.14159265358979
#define g2r(x)  (((double)(x))*My_PI/180)
#define r2g(x)  (((double)(x))/My_PI*180)
#define cosdeg(x) cos(g2r(x))
#define sindeg(x) sin(g2r(x))
#define tandeg(x) tan(g2r(x))

#define My_max(a,b)  (((a) > (b)) ? (a) : (b))
#define My_min(a,b)  (((a) < (b)) ? (a) : (b))

// Class Message
#define MSG_OUTSCRN 1
#define MSG_OUTFILE 2
class cMsg
{
protected:
  int enabled;
  int channel;
  char fname[64];

public:
  cMsg();
  ~cMsg();
  void enable();
  void disable();
  void setchannel( int newchannel );
  void setfilename( const char* newfilename );
  int print( const char* fmt, ... );
  };
extern cMsg Msg;


// Class Error message
class cErrMsg : public cMsg
{

public:
  cErrMsg();
  ~cErrMsg();
  int post( const char* fmt, ... );
  char* msgAllocateMem();
  char* msgOpenFile( const char *fname );
  char* msgReadFile( const char *fname, int line, const char *expected );
  };
extern cErrMsg Err;


// Class Log
class cLog : public cMsg
{
private:
  int timestamp_enabled;

public:
  cLog();
  ~cLog();
  void start( const char* filename );
  void timestamp_enable();
  void timestamp_disable();
  int print( const char* fmt, ... );
  };
extern cLog Log;


/***  Error messages and logging  ***/
char *utlCurrentTime();

// Following error functions are outdated. Use global Err object instead.
int utlPostError( const char* message );
char *utlErrMsgMemory();
char *utlErrMsgOpenFile( const char *fname );
char *utlErrMsgEndOfFile( const char *fname );
char *utlErrMsgReadFile( const char *fname, int line, const char *expected );

/*** Command-line processing ***/
int utlCheckCommandLineOption( int argc, char **argv, const char *option, int letters_to_compare );

/***  String handling  ***/
int utlStringReadOption( char *record, char *option_name, char *contents );
int utlReadSequenceOfInt( char *line, int *value );
int utlReadSequenceOfDouble( char *line, double *value );
int utlPickUpWordFromString( char *string, int n, char *word );
char *utlPickUpWordFromString( char *string, int n );
char *utlPickUpWordFromString( char *string, char *pos, char *word );
int utlCountWordsInString( char *record );
char *utlWords2String( int nwords, char **word );
int utlSubString( char *logstr, int p1, int p2, char *substr );
void utlPrintToString( char *string, int position, char *insert );

/***  File handling  ***/
int utlFindNextInputField( FILE *fp );
int utlReadNextRecord( FILE *fp, char *record, int *line );
int utlReadNextDataRecord( FILE *fp, char *record, int *line );
char *utlFileFindRecord( char *fname, char *pattern, char *record );
int utlFileParceToString( FILE *fp, char *pattern );
int utlGetNumberOfRecords( const char *fname );
int utlGetNumberOfDataRecords( const char *fname );
int utlFileReadOption( char *fname, char *option_name, char *contents );
char *utlFileChangeExtension( const char *fname, const char *newext );
char *utlFileRemoveExtension( const char *fname );
int utlFileRemoveExtension( char *newname, const char *fname );
char *utlFileAddExtension( const char *fname, const char *addext );
int utlReadXYdata( char *fname, double **x, double **y );

/***   MATH & GEOMETRY   ***/
double utlRandom( int& seed );
double utlRandom( double avg, double err );
double utlNormal( int& seed, double avg, double stdev );
int utlPointInPolygon( int nvrtx, double *xvrtx, double *yvrtx, double x, double y );

/***  O T H E R S    ***/
void utlTimeSplit( double ctime, int& nHour, int& nMin, int& nSec, int& nMsec );
char *utlTimeSplitString( double ctime );
char *utlTimeSplitString( int ctime );
int utlTimeHour( double timesec );
int utlTimeHour( int timesec );
int utlTimeMin( double timesec );
int utlTimeMin( int timesec );
int utlTimeSec( double timesec );
int utlTimeSec( int timesec );

#endif  // UTIL_H


