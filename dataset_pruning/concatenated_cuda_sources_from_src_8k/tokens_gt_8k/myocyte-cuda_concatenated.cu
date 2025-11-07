================================================================================
PROGRAM: myocyte-cuda
SOURCE FILES: 11
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/11: define.h
// RELATIVE PATH: myocyte-cuda/define.h
////////////////////////////////////////////////////////////////////////////////

//	DEFINE / INCLUDE

#define fp float

#define NUMBER_THREADS 32

#define EQUATIONS 91
#define PARAMETERS 18



////////////////////////////////////////////////////////////////////////////////
// FILE 2/11: embedded_fehlberg_7_8.cu
// RELATIVE PATH: myocyte-cuda/embedded_fehlberg_7_8.cu
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// File: embedded_fehlberg_7_8.c                                              //
// Routines:                                                                  //
//    Embedded_Fehlberg_7_8                                                   //
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
//                                                                            //
//  Description:                                                              //
//     The Runge-Kutta-Fehlberg method is an adaptive procedure for approxi-  //
//     mating the solution of the differential equation y'(x) = f(x,y) with   //
//     initial condition y(x0) = c.  This implementation evaluates f(x,y)     //
//     thirteen times per step using embedded seventh order and eight order   //
//     Runge-Kutta estimates to estimate the not only the solution but also   //
//     the error.                                                             //
//     The next step size is then calculated using the preassigned tolerance  //
//     and error estimate.                                                    //
//     For step i+1,                                                          //
//        y[i+1] = y[i] +  h * (41/840 * k1 + 34/105 * finavalu_temp[5] + 9/35 * finavalu_temp[6]         //
//                        + 9/35 * finavalu_temp[7] + 9/280 * finavalu_temp[8] + 9/280 finavalu_temp[9] + 41/840 finavalu_temp[10] ) //
//     where                                                                  //
//     k1 = f( x[i],y[i] ),                                                   //
//     finavalu_temp[1] = f( x[i]+2h/27, y[i] + 2h*k1/27),                                  //
//     finavalu_temp[2] = f( x[i]+h/9, y[i]+h/36*( k1 + 3 finavalu_temp[1]) ),                            //
//     finavalu_temp[3] = f( x[i]+h/6, y[i]+h/24*( k1 + 3 finavalu_temp[2]) ),                            //
//     finavalu_temp[4] = f( x[i]+5h/12, y[i]+h/48*(20 k1 - 75 finavalu_temp[2] + 75 finavalu_temp[3])),                //
//     finavalu_temp[5] = f( x[i]+h/2, y[i]+h/20*( k1 + 5 finavalu_temp[3] + 4 finavalu_temp[4] ) ),                    //
//     finavalu_temp[6] = f( x[i]+5h/6, y[i]+h/108*( -25 k1 + 125 finavalu_temp[3] - 260 finavalu_temp[4] + 250 finavalu_temp[5] ) ), //
//     finavalu_temp[7] = f( x[i]+h/6, y[i]+h*( 31/300 k1 + 61/225 finavalu_temp[4] - 2/9 finavalu_temp[5]              //
//                                                            + 13/900 finavalu_temp[6]) )  //
//     finavalu_temp[8] = f( x[i]+2h/3, y[i]+h*( 2 k1 - 53/6 finavalu_temp[3] + 704/45 finavalu_temp[4] - 107/9 finavalu_temp[5]      //
//                                                      + 67/90 finavalu_temp[6] + 3 finavalu_temp[7]) ), //
//     finavalu_temp[9] = f( x[i]+h/3, y[i]+h*( -91/108 k1 + 23/108 finavalu_temp[3] - 976/135 finavalu_temp[4]        //
//                             + 311/54 finavalu_temp[5] - 19/60 finavalu_temp[6] + 17/6 finavalu_temp[7] - 1/12 finavalu_temp[8]) ), //
//     finavalu_temp[10] = f( x[i]+h, y[i]+h*( 2383/4100 k1 - 341/164 finavalu_temp[3] + 4496/1025 finavalu_temp[4]     //
//          - 301/82 finavalu_temp[5] + 2133/4100 finavalu_temp[6] + 45/82 finavalu_temp[7] + 45/164 finavalu_temp[8] + 18/41 finavalu_temp[9]) )  //
//     finavalu_temp[11] = f( x[i], y[i]+h*( 3/205 k1 - 6/41 finavalu_temp[5] - 3/205 finavalu_temp[6] - 3/41 finavalu_temp[7]        //
//                                                   + 3/41 finavalu_temp[8] + 6/41 finavalu_temp[9]) )  //
//     finavalu_temp[12] = f( x[i]+h, y[i]+h*( -1777/4100 k1 - 341/164 finavalu_temp[3] + 4496/1025 finavalu_temp[4]    //
//                      - 289/82 finavalu_temp[5] + 2193/4100 finavalu_temp[6] + 51/82 finavalu_temp[7] + 33/164 finavalu_temp[8] +   //
//                                                        12/41 finavalu_temp[9] + finavalu_temp[11]) )  //
//     x[i+1] = x[i] + h.                                                     //
//                                                                            //
//     The error is estimated to be                                           //
//        err = -41/840 * h * ( k1 + finavalu_temp[10] - finavalu_temp[11] - finavalu_temp[12])                         //
//     The step size h is then scaled by the scale factor                     //
//         scale = 0.8 * | epsilon * y[i] / [err * (xmax - x[0])] | ^ 1/7     //
//     The scale factor is further constrained 0.125 < scale < 4.0.           //
//     The new step size is h := scale * h.                                   //
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
//  static fp Runge_Kutta(fp (*f)(fp,fp), fp *y,          //
//                                                       fp x0, fp h) //
//                                                                            //
//  Description:                                                              //
//     This routine uses Fehlberg's embedded 7th and 8th order methods to     //
//     approximate the solution of the differential equation y'=f(x,y) with   //
//     the initial condition y = y[0] at x = x0.  The value at x + h is       //
//     returned in y[1].  The function returns err / h ( the absolute error   //
//     per step size ).                                                       //
//                                                                            //
//  Arguments:                                                                //
//     fp *f  Pointer to the function which returns the slope at (x,y) of //
//                integral curve of the differential equation y' = f(x,y)     //
//                which passes through the point (x0,y[0]).                   //
//     fp y[] On input y[0] is the initial value of y at x, on output     //
//                y[1] is the solution at x + h.                              //
//     fp x   Initial value of x.                                         //
//     fp h   Step size                                                   //
//                                                                            //
//  Return Values:                                                            //
//     This routine returns the err / h.  The solution of y(x) at x + h is    //
//     returned in y[1].                                                      //
//                                                                            //
////////////////////////////////////////////////////////////////////////////////

double embedded_fehlberg_7_8(
    fp timeinst,
    fp h,
    fp* initvalu,
    fp* finavalu,
    fp* error,
    fp* parameter,
    fp* com,

    fp* d_initvalu,
    fp* d_finavalu,
    fp* d_params,
    fp* d_com)
{
  //  VARIABLES

  static const fp c_1_11 = 41.0 / 840.0;
  static const fp c6 = 34.0 / 105.0;
  static const fp c_7_8= 9.0 / 35.0;
  static const fp c_9_10 = 9.0 / 280.0;

  static const fp a2 = 2.0 / 27.0;
  static const fp a3 = 1.0 / 9.0;
  static const fp a4 = 1.0 / 6.0;
  static const fp a5 = 5.0 / 12.0;
  static const fp a6 = 1.0 / 2.0;
  static const fp a7 = 5.0 / 6.0;
  static const fp a8 = 1.0 / 6.0;
  static const fp a9 = 2.0 / 3.0;
  static const fp a10 = 1.0 / 3.0;

  static const fp b31 = 1.0 / 36.0;
  static const fp b32 = 3.0 / 36.0;
  static const fp b41 = 1.0 / 24.0;
  static const fp b43 = 3.0 / 24.0;
  static const fp b51 = 20.0 / 48.0;
  static const fp b53 = -75.0 / 48.0;
  static const fp b54 = 75.0 / 48.0;
  static const fp b61 = 1.0 / 20.0;
  static const fp b64 = 5.0 / 20.0;
  static const fp b65 = 4.0 / 20.0;
  static const fp b71 = -25.0 / 108.0;
  static const fp b74 =  125.0 / 108.0;
  static const fp b75 = -260.0 / 108.0;
  static const fp b76 =  250.0 / 108.0;
  static const fp b81 = 31.0/300.0;
  static const fp b85 = 61.0/225.0;
  static const fp b86 = -2.0/9.0;
  static const fp b87 = 13.0/900.0;
  static const fp b91 = 2.0;
  static const fp b94 = -53.0/6.0;
  static const fp b95 = 704.0 / 45.0;
  static const fp b96 = -107.0 / 9.0;
  static const fp b97 = 67.0 / 90.0;
  static const fp b98 = 3.0;
  static const fp b10_1 = -91.0 / 108.0;
  static const fp b10_4 = 23.0 / 108.0;
  static const fp b10_5 = -976.0 / 135.0;
  static const fp b10_6 = 311.0 / 54.0;
  static const fp b10_7 = -19.0 / 60.0;
  static const fp b10_8 = 17.0 / 6.0;
  static const fp b10_9 = -1.0 / 12.0;
  static const fp b11_1 = 2383.0 / 4100.0;
  static const fp b11_4 = -341.0 / 164.0;
  static const fp b11_5 = 4496.0 / 1025.0;
  static const fp b11_6 = -301.0 / 82.0;
  static const fp b11_7 = 2133.0 / 4100.0;
  static const fp b11_8 = 45.0 / 82.0;
  static const fp b11_9 = 45.0 / 164.0;
  static const fp b11_10 = 18.0 / 41.0;
  static const fp b12_1 = 3.0 / 205.0;
  static const fp b12_6 = - 6.0 / 41.0;
  static const fp b12_7 = - 3.0 / 205.0;
  static const fp b12_8 = - 3.0 / 41.0;
  static const fp b12_9 = 3.0 / 41.0;
  static const fp b12_10 = 6.0 / 41.0;
  static const fp b13_1 = -1777.0 / 4100.0;
  static const fp b13_4 = -341.0 / 164.0;
  static const fp b13_5 = 4496.0 / 1025.0;
  static const fp b13_6 = -289.0 / 82.0;
  static const fp b13_7 = 2193.0 / 4100.0;
  static const fp b13_8 = 51.0 / 82.0;
  static const fp b13_9 = 33.0 / 164.0;
  static const fp b13_10 = 12.0 / 41.0;

  static const fp err_factor  = -41.0 / 840.0;

  fp h2_7 = a2 * h;

  fp timeinst_temp;
  fp* initvalu_temp;
  fp** finavalu_temp;

  int i;
  double ktime = 0.0;

  //    TEMPORARY STORAGE ALLOCATION

  initvalu_temp= (fp *) malloc(EQUATIONS* sizeof(fp));

  finavalu_temp= (fp **) malloc(13* sizeof(fp *));
  for (i= 0; i<13; i++){
    finavalu_temp[i]= (fp *) malloc(EQUATIONS* sizeof(fp));
  }

  //    EVALUATIONS

  //===================================================================================================
  //    1
  //===================================================================================================

  timeinst_temp = timeinst;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] ;
    // printf("initvalu[%d] = %f\n", i, initvalu[i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[0],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    2
  //===================================================================================================

  timeinst_temp = timeinst+h2_7;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h2_7 * (finavalu_temp[0][i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[1],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    3
  //===================================================================================================

  timeinst_temp = timeinst+a3*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b31*finavalu_temp[0][i] + b32*finavalu_temp[1][i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[2],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    4
  //===================================================================================================

  timeinst_temp = timeinst+a4*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b41*finavalu_temp[0][i] + b43*finavalu_temp[2][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[3],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    5
  //===================================================================================================

  timeinst_temp = timeinst+a5*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b51*finavalu_temp[0][i] + b53*finavalu_temp[2][i] + b54*finavalu_temp[3][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[4],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    6
  //===================================================================================================

  timeinst_temp = timeinst+a6*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b61*finavalu_temp[0][i] + b64*finavalu_temp[3][i] + b65*finavalu_temp[4][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[5],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    7
  //===================================================================================================

  timeinst_temp = timeinst+a7*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b71*finavalu_temp[0][i] + b74*finavalu_temp[3][i] + b75*finavalu_temp[4][i] + b76*finavalu_temp[5][i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[6],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    8
  //===================================================================================================

  timeinst_temp = timeinst+a8*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b81*finavalu_temp[0][i] + b85*finavalu_temp[4][i] + b86*finavalu_temp[5][i] + b87*finavalu_temp[6][i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[7],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    9
  //===================================================================================================

  timeinst_temp = timeinst+a9*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b91*finavalu_temp[0][i] + b94*finavalu_temp[3][i] + b95*finavalu_temp[4][i] + b96*finavalu_temp[5][i] + b97*finavalu_temp[6][i]+ b98*finavalu_temp[7][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[8],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    10
  //===================================================================================================

  timeinst_temp = timeinst+a10*h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b10_1*finavalu_temp[0][i] + b10_4*finavalu_temp[3][i] + b10_5*finavalu_temp[4][i] + b10_6*finavalu_temp[5][i] + b10_7*finavalu_temp[6][i] + b10_8*finavalu_temp[7][i] + b10_9*finavalu_temp[8] [i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[9],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    11
  //===================================================================================================

  timeinst_temp = timeinst+h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b11_1*finavalu_temp[0][i] + b11_4*finavalu_temp[3][i] + b11_5*finavalu_temp[4][i] + b11_6*finavalu_temp[5][i] + b11_7*finavalu_temp[6][i] + b11_8*finavalu_temp[7][i] + b11_9*finavalu_temp[8][i]+ b11_10 * finavalu_temp[9][i]);
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[10],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    12
  //===================================================================================================

  timeinst_temp = timeinst;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b12_1*finavalu_temp[0][i] + b12_6*finavalu_temp[5][i] + b12_7*finavalu_temp[6][i] + b12_8*finavalu_temp[7][i] + b12_9*finavalu_temp[8][i] + b12_10 * finavalu_temp[9][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[11],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    13
  //===================================================================================================

  timeinst_temp = timeinst+h;
  for(i=0; i<EQUATIONS; i++){
    initvalu_temp[i] = initvalu[i] + h * ( b13_1*finavalu_temp[0][i] + b13_4*finavalu_temp[3][i] + b13_5*finavalu_temp[4][i] + b13_6*finavalu_temp[5][i] + b13_7*finavalu_temp[6][i] + b13_8*finavalu_temp[7][i] + b13_9*finavalu_temp[8][i] + b13_10*finavalu_temp[9][i] + finavalu_temp[11][i]) ;
  }

  ktime += master(timeinst_temp,
      initvalu_temp,
      parameter,
      finavalu_temp[12],
      com,

      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  //===================================================================================================
  //    FINAL VALUE
  //===================================================================================================

  for(i=0; i<EQUATIONS; i++){
    finavalu[i]= initvalu[i] +  h * (c_1_11 * (finavalu_temp[0][i] + finavalu_temp[10][i])  + c6 * finavalu_temp[5][i] + c_7_8 * (finavalu_temp[6][i] + finavalu_temp[7][i]) + c_9_10 * (finavalu_temp[8][i] + finavalu_temp[9][i]) );
  }

  //===================================================================================================
  //    RETURN
  //===================================================================================================

  for(i=0; i<EQUATIONS; i++){
    error[i] = fabs(err_factor * (finavalu_temp[0][i] + finavalu_temp[10][i] - finavalu_temp[11][i] - finavalu_temp[12][i]));
  }

  //===================================================================================================
  //    DEALLOCATION
  //===================================================================================================

  free(initvalu_temp);
  free(finavalu_temp);

  return ktime;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/11: file.c
// RELATIVE PATH: myocyte-cuda/file.c
////////////////////////////////////////////////////////////////////////////////

//========================================================================================================================
//  INCLUDE/DEFINE
//========================================================================================================================

#include <stdio.h>

//========================================================================================================================
//  WRITE FUNCTION
//========================================================================================================================

void write(
    const char* filename,
    fp* input, 
    int data_rows, 
    int data_cols, 
    int major,
    int data_range){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  FILE* fid;
  int i, j;

  //=====================================================================
  //  CREATE/OPEN FILE FOR WRITING
  //=====================================================================

  fid = fopen(filename, "w");
  if( fid == NULL ){
    printf( "ERROR: The file %s was not created/opened for writing\n", filename );
    return;
  }

  //=====================================================================
  //  WRITE VALUES TO THE FILE
  //=====================================================================

  // if matrix is saved row major in memory (C)
  if(major==0){
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%f ", (fp)input[i*data_cols+j]);
      }
      fprintf(fid, "\n");
    }
  }
  // if matrix is saved column major in memory (MATLAB)
  else{
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fprintf(fid, "%f ", (fp)input[j*data_rows+i]);
      }
      fprintf(fid, "\n");
    }
  }

  //=====================================================================
  //  CLOSE FILE
  //=====================================================================

  fclose(fid);

}

//========================================================================================================================
//  READ FUNCTION
//========================================================================================================================

void read(
    const char* filename,
    fp* input,
    int data_rows, 
    int data_cols,
    int major){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  FILE* fid;
  int i, j;
  fp temp;

  //=====================================================================
  //  OPEN FILE FOR READING
  //=====================================================================

  fid = fopen(filename, "r");
  if( fid == NULL ){
    printf( "ERROR: The file %s was not opened for reading\n", filename );
    return;
  }

  //=====================================================================
  //  READ VALUES FROM THE FILE
  //=====================================================================

  if(major==0){                                // if matrix is saved row major in memory (C)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fscanf(fid, "%f", &temp);
        input[i*data_cols+j] = (fp)temp;
      }
    }
  }
  else{                                        // if matrix is saved column major in memory (MATLAB)
    for(i=0; i<data_rows; i++){
      for(j=0; j<data_cols; j++){
        fscanf(fid, "%f", &temp);
        input[j*data_rows+i] = (fp)temp;
      }
    }
  }

  //=====================================================================
  //  CLOSE FILE
  //=====================================================================

  fclose(fid);

}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/11: kernel.cu
// RELATIVE PATH: myocyte-cuda/kernel.cu
////////////////////////////////////////////////////////////////////////////////

__global__ void kernel(
    int timeinst,
    fp*__restrict__ d_initvalu,
    fp*__restrict__ d_finavalu,
    fp*__restrict__ d_params,
    fp*__restrict__ d_com)
{
  //=====================================================================
  //   VARIABLES
  //====================================================================

  int bx;                                          // get current horizontal block index (0-n)
  int tx;                                          // get current horizontal thread index (0-n)

  // pointers
  int valu_offset;                                  // inivalu and finavalu offset
  int params_offset;                                // parameters offset
  int com_offset;                                  // kernel1-kernel2 communication offset

  // module parameters
  fp CaDyad;                                      // from ECC model, *** Converting from [mM] to [uM] ***
  fp CaSL;                                        // from ECC model, *** Converting from [mM] to [uM] ***
  fp CaCyt;                                      // from ECC model, *** Converting from [mM] to [uM] ***

  //======================================================================
  //   COMPUTATION
  //======================================================================

  bx = blockIdx.x;                                // get current horizontal block index (0-n)
  tx = threadIdx.x;                                // get current horizontal thread index (0-n)

  //=====================================================================
  //    ECC
  //=====================================================================

  // limit to useful threads
  if(bx == 0){                                    // first processor runs ECC
    if(tx == 0){                                  // only 1 thread runs it, since its a sequential code

      // thread offset
      valu_offset = 0;                              //
      // ecc function
      kernel_ecc(
          timeinst,
          d_initvalu,
          d_finavalu,
          valu_offset,
          d_params);
    }
  }

  //=====================================================================
  //    CAM x 3
  //=====================================================================

  // limit to useful threads
  else if(bx == 1){                                // second processor runs CAMs (in parallel with ECC)
    if(tx == 0){                                  // only 1 thread runs it, since its a sequential code

      // specific
      valu_offset = 46;
      params_offset = 0;
      com_offset = 0;
      CaDyad = d_initvalu[35]*1e3;                  // from ECC model, *** Converting from [mM] to [uM] ***
      // cam function for Dyad
      kernel_cam(
          timeinst,
          d_initvalu,
          d_finavalu,
          valu_offset,
          d_params,
          params_offset,
          d_com,
          com_offset,
          CaDyad);

      // specific
      valu_offset = 61;
      params_offset = 5;
      com_offset = 1;
      CaSL = d_initvalu[36]*1e3;                    // from ECC model, *** Converting from [mM] to [uM] ***
      // cam function for Dyad
      kernel_cam(
          timeinst,
          d_initvalu,
          d_finavalu,
          valu_offset,
          d_params,
          params_offset,
          d_com,
          com_offset,
          CaSL);

      // specific
      valu_offset = 76;
      params_offset = 10;
      com_offset = 2;
      CaCyt = d_initvalu[37]*1e3;                    // from ECC model, *** Converting from [mM] to [uM] ***
      // cam function for Dyad
      kernel_cam(
          timeinst,
          d_initvalu,
          d_finavalu,
          valu_offset,
          d_params,
          params_offset,
          d_com,
          com_offset,
          CaCyt);
    }
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/11: kernel_cam.cu
// RELATIVE PATH: myocyte-cuda/kernel_cam.cu
////////////////////////////////////////////////////////////////////////////////

//=====================================================================
//  MAIN FUNCTION
//=====================================================================
__device__ void kernel_cam(
    const fp timeinst,
    const fp* d_initvalu,
    fp *d_finavalu,
    const int valu_offset,
    const fp* d_params,
    const int params_offset,
    fp* d_com,
    const int com_offset,
    const fp Ca){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  // inputs
  // fp CaMtot;
  fp Btot;
  fp CaMKIItot;
  fp CaNtot;
  fp PP1tot;
  fp K;
  fp Mg;

  // variable references
  int offset_1;
  int offset_2;
  int offset_3;
  int offset_4;
  int offset_5;
  int offset_6;
  int offset_7;
  int offset_8;
  int offset_9;
  int offset_10;
  int offset_11;
  int offset_12;
  int offset_13;
  int offset_14;
  int offset_15;

  // decoding input array
  fp CaM;
  fp Ca2CaM;
  fp Ca4CaM;
  fp CaMB;
  fp Ca2CaMB;
  fp Ca4CaMB;           
  fp Pb2;
  fp Pb;
  fp Pt;
  fp Pt2;
  fp Pa;                            
  fp Ca4CaN;
  fp CaMCa4CaN;
  fp Ca2CaMCa4CaN;
  fp Ca4CaMCa4CaN;

  // Ca/CaM parameters
  fp Kd02;                                    // [uM^2]
  fp Kd24;                                    // [uM^2]
  fp k20;                                      // [s^-1]      
  fp k02;                                      // [uM^-2 s^-1]
  fp k42;                                      // [s^-1]      
  fp k24;                                      // [uM^-2 s^-1]

  // CaM buffering (B) parameters
  fp k0Boff;                                    // [s^-1] 
  fp k0Bon;                                    // [uM^-1 s^-1] kon = koff/Kd
  fp k2Boff;                                    // [s^-1] 
  fp k2Bon;                                    // [uM^-1 s^-1]
  fp k4Boff;                                    // [s^-1]
  fp k4Bon;                                    // [uM^-1 s^-1]

  // using thermodynamic constraints
  fp k20B;                                    // [s^-1] thermo constraint on loop 1
  fp k02B;                                    // [uM^-2 s^-1] 
  fp k42B;                                    // [s^-1] thermo constraint on loop 2
  fp k24B;                                    // [uM^-2 s^-1]

  // Wi Wa Wt Wp
  fp kbi;                                      // [s^-1] (Ca4CaM dissocation from Wb)
  fp kib;                                      // [uM^-1 s^-1]
  fp kpp1;                                    // [s^-1] (PP1-dep dephosphorylation rates)
  fp Kmpp1;                                    // [uM]
  fp kib2;
  fp kb2i;
  fp kb24;
  fp kb42;
  fp kta;                                      // [s^-1] (Ca4CaM dissociation from Wt)
  fp kat;                                      // [uM^-1 s^-1] (Ca4CaM reassociation with Wa)
  fp kt42;
  fp kt24;
  fp kat2;
  fp kt2a;

  // CaN parameters
  fp kcanCaoff;                                  // [s^-1] 
  fp kcanCaon;                                  // [uM^-1 s^-1] 
  fp kcanCaM4on;                                  // [uM^-1 s^-1]
  fp kcanCaM4off;                                  // [s^-1]
  fp kcanCaM2on;
  fp kcanCaM2off;
  fp kcanCaM0on;
  fp kcanCaM0off;
  fp k02can;
  fp k20can;
  fp k24can;
  fp k42can;

  // CaM Reaction fluxes
  fp rcn02;
  fp rcn24;

  // CaM buffer fluxes
  fp B;
  fp rcn02B;
  fp rcn24B;
  fp rcn0B;
  fp rcn2B;
  fp rcn4B;

  // CaN reaction fluxes 
  fp Ca2CaN;
  fp rcnCa4CaN;
  fp rcn02CaN; 
  fp rcn24CaN;
  fp rcn0CaN;
  fp rcn2CaN;
  fp rcn4CaN;

  // CaMKII reaction fluxes
  fp Pix;
  fp rcnCKib2;
  fp rcnCKb2b;
  fp rcnCKib;
  fp T;
  fp kbt;
  fp rcnCKbt;
  fp rcnCKtt2;
  fp rcnCKta;
  fp rcnCKt2a;
  fp rcnCKt2b2;
  fp rcnCKai;

  // CaM equations
  fp dCaM;
  fp dCa2CaM;
  fp dCa4CaM;
  fp dCaMB;
  fp dCa2CaMB;
  fp dCa4CaMB;

  // CaMKII equations
  fp dPb2;                                          // Pb2
  fp dPb;                                          // Pb
  fp dPt;                                          // Pt
  fp dPt2;                                          // Pt2
  fp dPa;                                          // Pa

  // CaN equations
  fp dCa4CaN;                                      // Ca4CaN
  fp dCaMCa4CaN;                                  // CaMCa4CaN
  fp dCa2CaMCa4CaN;                                // Ca2CaMCa4CaN
  fp dCa4CaMCa4CaN;                                // Ca4CaMCa4CaN

  //=====================================================================
  //  EXECUTION                          
  //=====================================================================

  // inputs
  // CaMtot = d_params[params_offset];
  Btot = d_params[params_offset+1];
  CaMKIItot = d_params[params_offset+2];
  CaNtot = d_params[params_offset+3];
  PP1tot = d_params[params_offset+4];
  K = d_params[16];
  Mg = d_params[17];

  // variable references
  offset_1 = valu_offset;
  offset_2 = valu_offset+1;
  offset_3 = valu_offset+2;
  offset_4 = valu_offset+3;
  offset_5 = valu_offset+4;
  offset_6 = valu_offset+5;
  offset_7 = valu_offset+6;
  offset_8 = valu_offset+7;
  offset_9 = valu_offset+8;
  offset_10 = valu_offset+9;
  offset_11 = valu_offset+10;
  offset_12 = valu_offset+11;
  offset_13 = valu_offset+12;
  offset_14 = valu_offset+13;
  offset_15 = valu_offset+14;

  // decoding input array
  CaM        = d_initvalu[offset_1];
  Ca2CaM      = d_initvalu[offset_2];
  Ca4CaM      = d_initvalu[offset_3];
  CaMB      = d_initvalu[offset_4];
  Ca2CaMB      = d_initvalu[offset_5];
  Ca4CaMB      = d_initvalu[offset_6];           
  Pb2        = d_initvalu[offset_7];
  Pb        = d_initvalu[offset_8];
  Pt        = d_initvalu[offset_9];
  Pt2        = d_initvalu[offset_10];
  Pa        = d_initvalu[offset_11];                            
  Ca4CaN      = d_initvalu[offset_12];
  CaMCa4CaN    = d_initvalu[offset_13];
  Ca2CaMCa4CaN  = d_initvalu[offset_14];
  Ca4CaMCa4CaN  = d_initvalu[offset_15];

  // Ca/CaM parameters
  if (Mg <= 1){
    Kd02 = 0.0025*(1+K/0.94-Mg/0.012)*(1+K/8.1+Mg/0.022);              // [uM^2]
    Kd24 = 0.128*(1+K/0.64+Mg/0.0014)*(1+K/13.0-Mg/0.153);              // [uM^2]
  }
  else{
    Kd02 = 0.0025*(1+K/0.94-1/0.012+(Mg-1)/0.060)*(1+K/8.1+1/0.022+(Mg-1)/0.068);   // [uM^2]
    Kd24 = 0.128*(1+K/0.64+1/0.0014+(Mg-1)/0.005)*(1+K/13.0-1/0.153+(Mg-1)/0.150);  // [uM^2]
  }
  k20 = 10;                                      // [s^-1]      
  k02 = k20/Kd02;                                    // [uM^-2 s^-1]
  k42 = 500;                                      // [s^-1]      
  k24 = k42/Kd24;                                    // [uM^-2 s^-1]

  // CaM buffering (B) parameters
  k0Boff = 0.0014;                                  // [s^-1] 
  k0Bon = k0Boff/0.2;                                  // [uM^-1 s^-1] kon = koff/Kd
  k2Boff = k0Boff/100;                                // [s^-1] 
  k2Bon = k0Bon;                                    // [uM^-1 s^-1]
  k4Boff = k2Boff;                                  // [s^-1]
  k4Bon = k0Bon;                                    // [uM^-1 s^-1]

  // using thermodynamic constraints
  k20B = k20/100;                                    // [s^-1] thermo constraint on loop 1
  k02B = k02;                                      // [uM^-2 s^-1] 
  k42B = k42;                                      // [s^-1] thermo constraint on loop 2
  k24B = k24;                                      // [uM^-2 s^-1]

  // Wi Wa Wt Wp
  kbi = 2.2;                                      // [s^-1] (Ca4CaM dissocation from Wb)
  kib = kbi/33.5e-3;                                  // [uM^-1 s^-1]
  kpp1 = 1.72;                                    // [s^-1] (PP1-dep dephosphorylation rates)
  Kmpp1 = 11.5;                                    // [uM]
  kib2 = kib;
  kb2i = kib2*5;
  kb24 = k24;
  kb42 = k42*33.5e-3/5;
  kta = kbi/1000;                                    // [s^-1] (Ca4CaM dissociation from Wt)
  kat = kib;                                      // [uM^-1 s^-1] (Ca4CaM reassociation with Wa)
  kt42 = k42*33.5e-6/5;
  kt24 = k24;
  kat2 = kib;
  kt2a = kib*5;

  // CaN parameters
  kcanCaoff = 1;                                    // [s^-1] 
  kcanCaon = kcanCaoff/0.5;                              // [uM^-1 s^-1] 
  kcanCaM4on = 46;                                  // [uM^-1 s^-1]
  kcanCaM4off = 0.0013;                                // [s^-1]
  kcanCaM2on = kcanCaM4on;
  kcanCaM2off = 2508*kcanCaM4off;
  kcanCaM0on = kcanCaM4on;
  kcanCaM0off = 165*kcanCaM2off;
  k02can = k02;
  k20can = k20/165;
  k24can = k24;
  k42can = k20/2508;

  // CaM Reaction fluxes
  rcn02 = k02*pow(Ca,2)*CaM - k20*Ca2CaM;
  rcn24 = k24*pow(Ca,2)*Ca2CaM - k42*Ca4CaM;

  // CaM buffer fluxes
  B = Btot - CaMB - Ca2CaMB - Ca4CaMB;
  rcn02B = k02B*pow(Ca,2)*CaMB - k20B*Ca2CaMB;
  rcn24B = k24B*pow(Ca,2)*Ca2CaMB - k42B*Ca4CaMB;
  rcn0B = k0Bon*CaM*B - k0Boff*CaMB;
  rcn2B = k2Bon*Ca2CaM*B - k2Boff*Ca2CaMB;
  rcn4B = k4Bon*Ca4CaM*B - k4Boff*Ca4CaMB;

  // CaN reaction fluxes 
  Ca2CaN = CaNtot - Ca4CaN - CaMCa4CaN - Ca2CaMCa4CaN - Ca4CaMCa4CaN;
  rcnCa4CaN = kcanCaon*pow(Ca,2)*Ca2CaN - kcanCaoff*Ca4CaN;
  rcn02CaN = k02can*pow(Ca,2)*CaMCa4CaN - k20can*Ca2CaMCa4CaN; 
  rcn24CaN = k24can*pow(Ca,2)*Ca2CaMCa4CaN - k42can*Ca4CaMCa4CaN;
  rcn0CaN = kcanCaM0on*CaM*Ca4CaN - kcanCaM0off*CaMCa4CaN;
  rcn2CaN = kcanCaM2on*Ca2CaM*Ca4CaN - kcanCaM2off*Ca2CaMCa4CaN;
  rcn4CaN = kcanCaM4on*Ca4CaM*Ca4CaN - kcanCaM4off*Ca4CaMCa4CaN;

  // CaMKII reaction fluxes
  Pix = 1 - Pb2 - Pb - Pt - Pt2 - Pa;
  rcnCKib2 = kib2*Ca2CaM*Pix - kb2i*Pb2;
  rcnCKb2b = kb24*pow(Ca,2)*Pb2 - kb42*Pb;
  rcnCKib = kib*Ca4CaM*Pix - kbi*Pb;
  T = Pb + Pt + Pt2 + Pa;
  kbt = 0.055*T + 0.0074*pow(T,2) + 0.015*pow(T,3);
  rcnCKbt = kbt*Pb - kpp1*PP1tot*Pt/(Kmpp1+CaMKIItot*Pt);
  rcnCKtt2 = kt42*Pt - kt24*pow(Ca,2)*Pt2;
  rcnCKta = kta*Pt - kat*Ca4CaM*Pa;
  rcnCKt2a = kt2a*Pt2 - kat2*Ca2CaM*Pa;
  rcnCKt2b2 = kpp1*PP1tot*Pt2/(Kmpp1+CaMKIItot*Pt2);
  rcnCKai = kpp1*PP1tot*Pa/(Kmpp1+CaMKIItot*Pa);

  // CaM equations
  dCaM = 1e-3*(-rcn02 - rcn0B - rcn0CaN);
  dCa2CaM = 1e-3*(rcn02 - rcn24 - rcn2B - rcn2CaN + CaMKIItot*(-rcnCKib2 + rcnCKt2a) );
  dCa4CaM = 1e-3*(rcn24 - rcn4B - rcn4CaN + CaMKIItot*(-rcnCKib+rcnCKta) );
  dCaMB = 1e-3*(rcn0B-rcn02B);
  dCa2CaMB = 1e-3*(rcn02B + rcn2B - rcn24B);
  dCa4CaMB = 1e-3*(rcn24B + rcn4B);

  // CaMKII equations
  dPb2 = 1e-3*(rcnCKib2 - rcnCKb2b + rcnCKt2b2);                    // Pb2
  dPb = 1e-3*(rcnCKib + rcnCKb2b - rcnCKbt);                      // Pb
  dPt = 1e-3*(rcnCKbt-rcnCKta-rcnCKtt2);                        // Pt
  dPt2 = 1e-3*(rcnCKtt2-rcnCKt2a-rcnCKt2b2);                      // Pt2
  dPa = 1e-3*(rcnCKta+rcnCKt2a-rcnCKai);                        // Pa

  // CaN equations
  dCa4CaN = 1e-3*(rcnCa4CaN - rcn0CaN - rcn2CaN - rcn4CaN);              // Ca4CaN
  dCaMCa4CaN = 1e-3*(rcn0CaN - rcn02CaN);                        // CaMCa4CaN
  dCa2CaMCa4CaN = 1e-3*(rcn2CaN+rcn02CaN-rcn24CaN);                  // Ca2CaMCa4CaN
  dCa4CaMCa4CaN = 1e-3*(rcn4CaN+rcn24CaN);                      // Ca4CaMCa4CaN

  // encode output array
  d_finavalu[offset_1] = dCaM;
  d_finavalu[offset_2] = dCa2CaM;
  d_finavalu[offset_3] = dCa4CaM;
  d_finavalu[offset_4] = dCaMB;
  d_finavalu[offset_5] = dCa2CaMB;
  d_finavalu[offset_6] = dCa4CaMB;
  d_finavalu[offset_7] = dPb2;
  d_finavalu[offset_8] = dPb;
  d_finavalu[offset_9] = dPt;
  d_finavalu[offset_10] = dPt2;
  d_finavalu[offset_11] = dPa;
  d_finavalu[offset_12] = dCa4CaN;
  d_finavalu[offset_13] = dCaMCa4CaN;
  d_finavalu[offset_14] = dCa2CaMCa4CaN;
  d_finavalu[offset_15] = dCa4CaMCa4CaN;

  // write to global variables for adjusting Ca buffering in EC coupling model
  d_finavalu[com_offset] = 1e-3*(2*CaMKIItot*(rcnCKtt2-rcnCKb2b) - 2*(rcn02+rcn24+rcn02B+rcn24B+rcnCa4CaN+rcn02CaN+rcn24CaN)); // [uM/msec]
  //d_finavalu[JCa] = 1; // [uM/msec]

}



////////////////////////////////////////////////////////////////////////////////
// FILE 6/11: kernel_ecc.cu
// RELATIVE PATH: myocyte-cuda/kernel_ecc.cu
////////////////////////////////////////////////////////////////////////////////

//=====================================================================
//  MAIN FUNCTION                            
//=====================================================================
__device__ void kernel_ecc(  const fp timeinst,
    const fp* d_initvalu,
    fp *d_finavalu,
    const int valu_offset,
    const fp* d_params){

  //=====================================================================
  //  VARIABLES                            
  //=====================================================================

  // input parameters
  fp cycleLength;

  // variable references        // GET VARIABLES FROM MEMORY AND SAVE LOCALLY !!!!!!!!!!!!!!!!!!
  int offset_1;
  int offset_2;
  int offset_3;
  int offset_4;
  int offset_5;
  int offset_6;
  int offset_7;
  int offset_8;
  int offset_9;
  int offset_10;
  int offset_11;
  int offset_12;
  int offset_13;
  int offset_14;
  int offset_15;
  int offset_16;
  int offset_17;
  int offset_18;
  int offset_19;
  int offset_20;
  int offset_21;
  int offset_22;
  int offset_23;
  int offset_24;
  int offset_25;
  int offset_26;
  int offset_27;
  int offset_28;
  int offset_29;
  int offset_30;
  int offset_31;
  int offset_32;
  int offset_33;
  int offset_34;
  int offset_35;
  int offset_36;
  int offset_37;
  int offset_38;
  int offset_39;
  int offset_40;
  int offset_41;
  int offset_42;
  int offset_43;
  int offset_44;
  int offset_45;
  int offset_46;

  // stored input array
  fp d_initvalu_1;
  fp d_initvalu_2;
  fp d_initvalu_3;
  fp d_initvalu_4;
  fp d_initvalu_5;
  fp d_initvalu_6;
  fp d_initvalu_7;
  fp d_initvalu_8;
  fp d_initvalu_9;
  fp d_initvalu_10;
  fp d_initvalu_11;
  fp d_initvalu_12;
  fp d_initvalu_13;
  fp d_initvalu_14;
  fp d_initvalu_15;
  fp d_initvalu_16;
  fp d_initvalu_17;
  fp d_initvalu_18;
  fp d_initvalu_19;
  fp d_initvalu_20;
  fp d_initvalu_21;
  // fp d_initvalu_22;
  fp d_initvalu_23;
  fp d_initvalu_24;
  fp d_initvalu_25;
  fp d_initvalu_26;
  fp d_initvalu_27;
  fp d_initvalu_28;
  fp d_initvalu_29;
  fp d_initvalu_30;
  fp d_initvalu_31;
  fp d_initvalu_32;
  fp d_initvalu_33;
  fp d_initvalu_34;
  fp d_initvalu_35;
  fp d_initvalu_36;
  fp d_initvalu_37;
  fp d_initvalu_38;
  fp d_initvalu_39;
  fp d_initvalu_40;
  // fp d_initvalu_41;
  // fp d_initvalu_42;
  // fp d_initvalu_43;
  // fp d_initvalu_44;
  // fp d_initvalu_45;
  // fp d_initvalu_46;

  // matlab constants undefined in c
  fp pi;

  // Constants
  fp R;                                      // [J/kmol*K]  
  fp Frdy;                                    // [C/mol]  
  fp Temp;                                    // [K] 310
  fp FoRT;                                    //
  fp Cmem;                                    // [F] membrane capacitance
  fp Qpow;

  // Cell geometry
  fp cellLength;                                  // cell length [um]
  fp cellRadius;                                  // cell radius [um]
  // fp junctionLength;                                // junc length [um]
  // fp junctionRadius;                                // junc radius [um]
  // fp distSLcyto;                                  // dist. SL to cytosol [um]
  // fp distJuncSL;                                  // dist. junc to SL [um]
  // fp DcaJuncSL;                                  // Dca junc to SL [cm^2/sec]
  // fp DcaSLcyto;                                  // Dca SL to cyto [cm^2/sec]
  // fp DnaJuncSL;                                  // Dna junc to SL [cm^2/sec]
  // fp DnaSLcyto;                                  // Dna SL to cyto [cm^2/sec] 
  fp Vcell;                                    // [L]
  fp Vmyo; 
  fp Vsr; 
  fp Vsl; 
  fp Vjunc; 
  // fp SAjunc;                                    // [um^2]
  // fp SAsl;                                    // [um^2]
  fp J_ca_juncsl;                                  // [L/msec]
  fp J_ca_slmyo;                                  // [L/msec]
  fp J_na_juncsl;                                  // [L/msec] 
  fp J_na_slmyo;                                  // [L/msec] 

  // Fractional currents in compartments
  fp Fjunc;   
  fp Fsl;
  fp Fjunc_CaL; 
  fp Fsl_CaL;

  // Fixed ion concentrations     
  fp Cli;                                      // Intracellular Cl  [mM]
  fp Clo;                                      // Extracellular Cl  [mM]
  fp Ko;                                      // Extracellular K   [mM]
  fp Nao;                                      // Extracellular Na  [mM]
  fp Cao;                                      // Extracellular Ca  [mM]
  fp Mgi;                                      // Intracellular Mg  [mM]

  // Nernst Potentials
  fp ena_junc;                                  // [mV]
  fp ena_sl;                                    // [mV]
  fp ek;                                      // [mV]
  fp eca_junc;                                  // [mV]
  fp eca_sl;                                    // [mV]
  fp ecl;                                      // [mV]

  // Na transport parameters
  fp GNa;                                      // [mS/uF]
  fp GNaB;                                    // [mS/uF] 
  fp IbarNaK;                                    // [uA/uF]
  fp KmNaip;                                    // [mM]
  fp KmKo;                                    // [mM]
  // fp Q10NaK;  
  // fp Q10KmNai;

  // K current parameters
  fp pNaK;      
  fp GtoSlow;                                    // [mS/uF] 
  fp GtoFast;                                    // [mS/uF] 
  fp gkp;

  // Cl current parameters
  fp GClCa;                                    // [mS/uF]
  fp GClB;                                    // [mS/uF]
  fp KdClCa;                                    // [mM]                                // [mM]

  // I_Ca parameters
  fp pNa;                                      // [cm/sec]
  fp pCa;                                      // [cm/sec]
  fp pK;                                      // [cm/sec]
  // fp KmCa;                                    // [mM]
  fp Q10CaL;       

  // Ca transport parameters
  fp IbarNCX;                                    // [uA/uF]
  fp KmCai;                                    // [mM]
  fp KmCao;                                    // [mM]
  fp KmNai;                                    // [mM]
  fp KmNao;                                    // [mM]
  fp ksat;                                      // [none]  
  fp nu;                                      // [none]
  fp Kdact;                                    // [mM] 
  fp Q10NCX;                                    // [none]
  fp IbarSLCaP;                                  // [uA/uF]
  fp KmPCa;                                    // [mM] 
  fp GCaB;                                    // [uA/uF] 
  fp Q10SLCaP;                                  // [none]                                  // [none]

  // SR flux parameters
  fp Q10SRCaP;                                  // [none]
  fp Vmax_SRCaP;                                  // [mM/msec] (mmol/L cytosol/msec)
  fp Kmf;                                      // [mM]
  fp Kmr;                                      // [mM]L cytosol
  fp hillSRCaP;                                  // [mM]
  fp ks;                                      // [1/ms]      
  fp koCa;                                    // [mM^-2 1/ms]      
  fp kom;                                      // [1/ms]     
  fp kiCa;                                    // [1/mM/ms]
  fp kim;                                      // [1/ms]
  fp ec50SR;                                    // [mM]

  // Buffering parameters
  fp Bmax_Naj;                                  // [mM] 
  fp Bmax_Nasl;                                  // [mM]
  fp koff_na;                                    // [1/ms]
  fp kon_na;                                    // [1/mM/ms]
  fp Bmax_TnClow;                                  // [mM], TnC low affinity
  fp koff_tncl;                                  // [1/ms] 
  fp kon_tncl;                                  // [1/mM/ms]
  fp Bmax_TnChigh;                                // [mM], TnC high affinity 
  fp koff_tnchca;                                  // [1/ms] 
  fp kon_tnchca;                                  // [1/mM/ms]
  fp koff_tnchmg;                                  // [1/ms] 
  fp kon_tnchmg;                                  // [1/mM/ms]
  // fp Bmax_CaM;                                  // [mM], CaM buffering
  // fp koff_cam;                                  // [1/ms] 
  // fp kon_cam;                                    // [1/mM/ms]
  fp Bmax_myosin;                                  // [mM], Myosin buffering
  fp koff_myoca;                                  // [1/ms]
  fp kon_myoca;                                  // [1/mM/ms]
  fp koff_myomg;                                  // [1/ms]
  fp kon_myomg;                                  // [1/mM/ms]
  fp Bmax_SR;                                    // [mM] 
  fp koff_sr;                                    // [1/ms]
  fp kon_sr;                                    // [1/mM/ms]
  fp Bmax_SLlowsl;                                // [mM], SL buffering
  fp Bmax_SLlowj;                                  // [mM]    
  fp koff_sll;                                  // [1/ms]
  fp kon_sll;                                    // [1/mM/ms]
  fp Bmax_SLhighsl;                                // [mM] 
  fp Bmax_SLhighj;                                // [mM] 
  fp koff_slh;                                  // [1/ms]
  fp kon_slh;                                    // [1/mM/ms]
  fp Bmax_Csqn;                                  // 140e-3*Vmyo/Vsr; [mM] 
  fp koff_csqn;                                  // [1/ms] 
  fp kon_csqn;                                  // [1/mM/ms] 

  // I_Na: Fast Na Current
  fp am;
  fp bm;
  fp ah;
  fp bh;
  fp aj;
  fp bj;
  fp I_Na_junc;
  fp I_Na_sl;
  // fp I_Na;

  // I_nabk: Na Background Current
  fp I_nabk_junc;
  fp I_nabk_sl;
  // fp I_nabk;

  // I_nak: Na/K Pump Current
  fp sigma;
  fp fnak;
  fp I_nak_junc;
  fp I_nak_sl;
  fp I_nak;

  // I_kr: Rapidly Activating K Current
  fp gkr;
  fp xrss;
  fp tauxr;
  fp rkr;
  fp I_kr;

  // I_ks: Slowly Activating K Current
  fp pcaks_junc; 
  fp pcaks_sl;  
  fp gks_junc;
  fp gks_sl; 
  fp eks;  
  fp xsss;
  fp tauxs; 
  fp I_ks_junc;
  fp I_ks_sl;
  fp I_ks;

  // I_kp: Plateau K current
  fp kp_kp;
  fp I_kp_junc;
  fp I_kp_sl;
  fp I_kp;

  // I_to: Transient Outward K Current (slow and fast components)
  fp xtoss;
  fp ytoss;
  fp rtoss;
  fp tauxtos;
  fp tauytos;
  fp taurtos; 
  fp I_tos;  

  //
  fp tauxtof;
  fp tauytof;
  fp I_tof;
  fp I_to;

  // I_ki: Time-Independent K Current
  fp aki;
  fp bki;
  fp kiss;
  fp I_ki;

  // I_ClCa: Ca-activated Cl Current, I_Clbk: background Cl Current
  fp I_ClCa_junc;
  fp I_ClCa_sl;
  fp I_ClCa;
  fp I_Clbk;

  // I_Ca: L-type Calcium Current
  fp dss;
  fp taud;
  fp fss;
  fp tauf;

  //
  fp ibarca_j;
  fp ibarca_sl;
  fp ibark;
  fp ibarna_j;
  fp ibarna_sl;
  fp I_Ca_junc;
  fp I_Ca_sl;
  fp I_Ca;
  fp I_CaK;
  fp I_CaNa_junc;
  fp I_CaNa_sl;
  // fp I_CaNa;
  // fp I_Catot;

  // I_ncx: Na/Ca Exchanger flux
  fp Ka_junc;
  fp Ka_sl;
  fp s1_junc;
  fp s1_sl;
  fp s2_junc;
  fp s3_junc;
  fp s2_sl;
  fp s3_sl;
  fp I_ncx_junc;
  fp I_ncx_sl;
  fp I_ncx;

  // I_pca: Sarcolemmal Ca Pump Current
  fp I_pca_junc;
  fp I_pca_sl;
  fp I_pca;

  // I_cabk: Ca Background Current
  fp I_cabk_junc;
  fp I_cabk_sl;
  fp I_cabk;

  // SR fluxes: Calcium Release, SR Ca pump, SR Ca leak                            
  fp MaxSR;
  fp MinSR;
  fp kCaSR;
  fp koSRCa;
  fp kiSRCa;
  fp RI;
  fp J_SRCarel;                                  // [mM/ms]
  fp J_serca;
  fp J_SRleak;                                    //   [mM/ms]

  // Cytosolic Ca Buffers
  fp J_CaB_cytosol;

  // Junctional and SL Ca Buffers
  fp J_CaB_junction;
  fp J_CaB_sl;

  // SR Ca Concentrations
  fp oneovervsr;

  // Sodium Concentrations
  fp I_Na_tot_junc;                                // [uA/uF]
  fp I_Na_tot_sl;                                  // [uA/uF]
  fp oneovervsl;

  // Potassium Concentration
  fp I_K_tot;

  // Calcium Concentrations
  fp I_Ca_tot_junc;                                // [uA/uF]
  fp I_Ca_tot_sl;                                  // [uA/uF]
  // fp junc_sl;
  // fp sl_junc;
  // fp sl_myo;
  // fp myo_sl;

  //  Simulation type                          
  int state;                                      // 0-none; 1-pace; 2-vclamp
  fp I_app;
  fp V_hold;
  fp V_test;
  fp V_clamp;
  fp R_clamp;

  //  Membrane Potential                        
  fp I_Na_tot;                                    // [uA/uF]
  fp I_Cl_tot;                                    // [uA/uF]
  fp I_Ca_tot;
  fp I_tot;

  //=====================================================================
  //  EXECUTION                            
  //=====================================================================

  // input parameters
  cycleLength = d_params[15];

  // variable references
  offset_1 = valu_offset;
  offset_2 = valu_offset+1;
  offset_3 = valu_offset+2;
  offset_4 = valu_offset+3;
  offset_5 = valu_offset+4;
  offset_6 = valu_offset+5;
  offset_7 = valu_offset+6;
  offset_8 = valu_offset+7;
  offset_9 = valu_offset+8;
  offset_10 = valu_offset+9;
  offset_11 = valu_offset+10;
  offset_12 = valu_offset+11;
  offset_13 = valu_offset+12;
  offset_14 = valu_offset+13;
  offset_15 = valu_offset+14;
  offset_16 = valu_offset+15;
  offset_17 = valu_offset+16;
  offset_18 = valu_offset+17;
  offset_19 = valu_offset+18;
  offset_20 = valu_offset+19;
  offset_21 = valu_offset+20;
  offset_22 = valu_offset+21;
  offset_23 = valu_offset+22;
  offset_24 = valu_offset+23;
  offset_25 = valu_offset+24;
  offset_26 = valu_offset+25;
  offset_27 = valu_offset+26;
  offset_28 = valu_offset+27;
  offset_29 = valu_offset+28;
  offset_30 = valu_offset+29;
  offset_31 = valu_offset+30;
  offset_32 = valu_offset+31;
  offset_33 = valu_offset+32;
  offset_34 = valu_offset+33;
  offset_35 = valu_offset+34;
  offset_36 = valu_offset+35;
  offset_37 = valu_offset+36;
  offset_38 = valu_offset+37;
  offset_39 = valu_offset+38;
  offset_40 = valu_offset+39;
  offset_41 = valu_offset+40;
  offset_42 = valu_offset+41;
  offset_43 = valu_offset+42;
  offset_44 = valu_offset+43;
  offset_45 = valu_offset+44;
  offset_46 = valu_offset+45;

  // stored input array
  d_initvalu_1 = d_initvalu[offset_1];
  d_initvalu_2 = d_initvalu[offset_2];
  d_initvalu_3 = d_initvalu[offset_3];
  d_initvalu_4 = d_initvalu[offset_4];
  d_initvalu_5 = d_initvalu[offset_5];
  d_initvalu_6 = d_initvalu[offset_6];
  d_initvalu_7 = d_initvalu[offset_7];
  d_initvalu_8 = d_initvalu[offset_8];
  d_initvalu_9 = d_initvalu[offset_9];
  d_initvalu_10 = d_initvalu[offset_10];
  d_initvalu_11 = d_initvalu[offset_11];
  d_initvalu_12 = d_initvalu[offset_12];
  d_initvalu_13 = d_initvalu[offset_13];
  d_initvalu_14 = d_initvalu[offset_14];
  d_initvalu_15 = d_initvalu[offset_15];
  d_initvalu_16 = d_initvalu[offset_16];
  d_initvalu_17 = d_initvalu[offset_17];
  d_initvalu_18 = d_initvalu[offset_18];
  d_initvalu_19 = d_initvalu[offset_19];
  d_initvalu_20 = d_initvalu[offset_20];
  d_initvalu_21 = d_initvalu[offset_21];
  // d_initvalu_22 = d_initvalu[offset_22];
  d_initvalu_23 = d_initvalu[offset_23];
  d_initvalu_24 = d_initvalu[offset_24];
  d_initvalu_25 = d_initvalu[offset_25];
  d_initvalu_26 = d_initvalu[offset_26];
  d_initvalu_27 = d_initvalu[offset_27];
  d_initvalu_28 = d_initvalu[offset_28];
  d_initvalu_29 = d_initvalu[offset_29];
  d_initvalu_30 = d_initvalu[offset_30];
  d_initvalu_31 = d_initvalu[offset_31];
  d_initvalu_32 = d_initvalu[offset_32];
  d_initvalu_33 = d_initvalu[offset_33];
  d_initvalu_34 = d_initvalu[offset_34];
  d_initvalu_35 = d_initvalu[offset_35];
  d_initvalu_36 = d_initvalu[offset_36];
  d_initvalu_37 = d_initvalu[offset_37];
  d_initvalu_38 = d_initvalu[offset_38];
  d_initvalu_39 = d_initvalu[offset_39];
  d_initvalu_40 = d_initvalu[offset_40];
  // d_initvalu_41 = d_initvalu[offset_41];
  // d_initvalu_42 = d_initvalu[offset_42];
  // d_initvalu_43 = d_initvalu[offset_43];
  // d_initvalu_44 = d_initvalu[offset_44];
  // d_initvalu_45 = d_initvalu[offset_45];
  // d_initvalu_46 = d_initvalu[offset_46];

  // matlab constants undefined in c
  pi = 3.1416;

  // Constants
  R = 8314;                                      // [J/kmol*K]  
  Frdy = 96485;                                    // [C/mol]  
  Temp = 310;                                      // [K] 310
  FoRT = Frdy/R/Temp;                                  //
  Cmem = 1.3810e-10;                                  // [F] membrane capacitance
  Qpow = (Temp-310)/10;

  // Cell geometry
  cellLength = 100;                                  // cell length [um]
  cellRadius = 10.25;                                  // cell radius [um]
  // junctionLength = 160e-3;                              // junc length [um]
  // junctionRadius = 15e-3;                                // junc radius [um]
  // distSLcyto = 0.45;                                  // dist. SL to cytosol [um]
  // distJuncSL = 0.5;                                  // dist. junc to SL [um]
  // DcaJuncSL = 1.64e-6;                                // Dca junc to SL [cm^2/sec]
  // DcaSLcyto = 1.22e-6;                                // Dca SL to cyto [cm^2/sec]
  // DnaJuncSL = 1.09e-5;                                // Dna junc to SL [cm^2/sec]
  // DnaSLcyto = 1.79e-5;                                // Dna SL to cyto [cm^2/sec] 
  Vcell = pi*pow(cellRadius,2)*cellLength*1e-15;                      // [L]
  Vmyo = 0.65*Vcell; 
  Vsr = 0.035*Vcell; 
  Vsl = 0.02*Vcell; 
  Vjunc = 0.0539*0.01*Vcell; 
  // SAjunc = 20150*pi*2*junctionLength*junctionRadius;                  // [um^2]
  // SAsl = pi*2*cellRadius*cellLength;                          // [um^2]
  J_ca_juncsl = 1/1.2134e12;                              // [L/msec]
  J_ca_slmyo = 1/2.68510e11;                              // [L/msec]
  J_na_juncsl = 1/(1.6382e12/3*100);                          // [L/msec] 
  J_na_slmyo = 1/(1.8308e10/3*100);                          // [L/msec] 

  // Fractional currents in compartments
  Fjunc = 0.11;   
  Fsl = 1-Fjunc;
  Fjunc_CaL = 0.9; 
  Fsl_CaL = 1-Fjunc_CaL;

  // Fixed ion concentrations     
  Cli = 15;                                      // Intracellular Cl  [mM]
  Clo = 150;                                      // Extracellular Cl  [mM]
  Ko = 5.4;                                      // Extracellular K   [mM]
  Nao = 140;                                      // Extracellular Na  [mM]
  Cao = 1.8;                                      // Extracellular Ca  [mM]
  Mgi = 1;                                      // Intracellular Mg  [mM]

  // Nernst Potentials
  ena_junc = (1/FoRT)*log(Nao/d_initvalu_32);                          // [mV]
  ena_sl = (1/FoRT)*log(Nao/d_initvalu_33);                          // [mV]
  ek = (1/FoRT)*log(Ko/d_initvalu_35);                            // [mV]
  eca_junc = (1/FoRT/2)*log(Cao/d_initvalu_36);                        // [mV]
  eca_sl = (1/FoRT/2)*log(Cao/d_initvalu_37);                          // [mV]
  ecl = (1/FoRT)*log(Cli/Clo);                            // [mV]

  // Na transport parameters
  GNa =  16.0;                                    // [mS/uF]
  GNaB = 0.297e-3;                                  // [mS/uF] 
  IbarNaK = 1.90719;                                  // [uA/uF]
  KmNaip = 11;                                    // [mM]
  KmKo = 1.5;                                      // [mM]
  // Q10NaK = 1.63;  
  // Q10KmNai = 1.39;

  // K current parameters
  pNaK = 0.01833;      
  GtoSlow = 0.06;                                    // [mS/uF] 
  GtoFast = 0.02;                                    // [mS/uF] 
  gkp = 0.001;

  // Cl current parameters
  GClCa = 0.109625;                                  // [mS/uF]
  GClB = 9e-3;                                    // [mS/uF]
  KdClCa = 100e-3;                                  // [mM]

  // I_Ca parameters
  pNa = 1.5e-8;                                    // [cm/sec]
  pCa = 5.4e-4;                                    // [cm/sec]
  pK = 2.7e-7;                                    // [cm/sec]
  // KmCa = 0.6e-3;                                    // [mM]
  Q10CaL = 1.8;       

  // Ca transport parameters
  IbarNCX = 9.0;                                    // [uA/uF]
  KmCai = 3.59e-3;                                  // [mM]
  KmCao = 1.3;                                    // [mM]
  KmNai = 12.29;                                    // [mM]
  KmNao = 87.5;                                    // [mM]
  ksat = 0.27;                                    // [none]  
  nu = 0.35;                                      // [none]
  Kdact = 0.256e-3;                                  // [mM] 
  Q10NCX = 1.57;                                    // [none]
  IbarSLCaP = 0.0673;                                  // [uA/uF]
  KmPCa = 0.5e-3;                                    // [mM] 
  GCaB = 2.513e-4;                                  // [uA/uF] 
  Q10SLCaP = 2.35;                                  // [none]

  // SR flux parameters
  Q10SRCaP = 2.6;                                    // [none]
  Vmax_SRCaP = 2.86e-4;                                // [mM/msec] (mmol/L cytosol/msec)
  Kmf = 0.246e-3;                                    // [mM]
  Kmr = 1.7;                                      // [mM]L cytosol
  hillSRCaP = 1.787;                                  // [mM]
  ks = 25;                                      // [1/ms]      
  koCa = 10;                                      // [mM^-2 1/ms]      
  kom = 0.06;                                      // [1/ms]     
  kiCa = 0.5;                                      // [1/mM/ms]
  kim = 0.005;                                    // [1/ms]
  ec50SR = 0.45;                                    // [mM]

  // Buffering parameters
  Bmax_Naj = 7.561;                                  // [mM] 
  Bmax_Nasl = 1.65;                                  // [mM]
  koff_na = 1e-3;                                    // [1/ms]
  kon_na = 0.1e-3;                                  // [1/mM/ms]
  Bmax_TnClow = 70e-3;                                // [mM], TnC low affinity
  koff_tncl = 19.6e-3;                                // [1/ms] 
  kon_tncl = 32.7;                                  // [1/mM/ms]
  Bmax_TnChigh = 140e-3;                                // [mM], TnC high affinity 
  koff_tnchca = 0.032e-3;                                // [1/ms] 
  kon_tnchca = 2.37;                                  // [1/mM/ms]
  koff_tnchmg = 3.33e-3;                                // [1/ms] 
  kon_tnchmg = 3e-3;                                  // [1/mM/ms]
  // Bmax_CaM = 24e-3;                                  // [mM], CaM buffering
  // koff_cam = 238e-3;                                  // [1/ms] 
  // kon_cam = 34;                                    // [1/mM/ms]
  Bmax_myosin = 140e-3;                                // [mM], Myosin buffering
  koff_myoca = 0.46e-3;                                // [1/ms]
  kon_myoca = 13.8;                                  // [1/mM/ms]
  koff_myomg = 0.057e-3;                                // [1/ms]
  kon_myomg = 0.0157;                                  // [1/mM/ms]
  Bmax_SR = 19*0.9e-3;                                  // [mM] 
  koff_sr = 60e-3;                                  // [1/ms]
  kon_sr = 100;                                    // [1/mM/ms]
  Bmax_SLlowsl = 37.38e-3*Vmyo/Vsl;                          // [mM], SL buffering
  Bmax_SLlowj = 4.62e-3*Vmyo/Vjunc*0.1;                        // [mM]    
  koff_sll = 1300e-3;                                  // [1/ms]
  kon_sll = 100;                                    // [1/mM/ms]
  Bmax_SLhighsl = 13.35e-3*Vmyo/Vsl;                          // [mM] 
  Bmax_SLhighj = 1.65e-3*Vmyo/Vjunc*0.1;                        // [mM] 
  koff_slh = 30e-3;                                  // [1/ms]
  kon_slh = 100;                                    // [1/mM/ms]
  Bmax_Csqn = 2.7;                                  // 140e-3*Vmyo/Vsr; [mM] 
  koff_csqn = 65;                                    // [1/ms] 
  kon_csqn = 100;                                    // [1/mM/ms] 

  // I_Na: Fast Na Current
  am = 0.32*(d_initvalu_39+47.13)/(1-exp(-0.1*(d_initvalu_39+47.13)));
  bm = 0.08*exp(-d_initvalu_39/11);
  if(d_initvalu_39 >= -40){
    ah = 0; aj = 0;
    bh = 1/(0.13*(1+exp(-(d_initvalu_39+10.66)/11.1)));
    bj = 0.3*exp(-2.535e-7*d_initvalu_39)/(1+exp(-0.1*(d_initvalu_39+32)));
  }
  else{
    ah = 0.135*exp((80+d_initvalu_39)/-6.8);
    bh = 3.56*exp(0.079*d_initvalu_39)+3.1e5*exp(0.35*d_initvalu_39);
    aj = (-127140*exp(0.2444*d_initvalu_39)-3.474e-5*exp(-0.04391*d_initvalu_39))*(d_initvalu_39+37.78)/(1+exp(0.311*(d_initvalu_39+79.23)));
    bj = 0.1212*exp(-0.01052*d_initvalu_39)/(1+exp(-0.1378*(d_initvalu_39+40.14)));
  }
  d_finavalu[offset_1] = am*(1-d_initvalu_1)-bm*d_initvalu_1;
  d_finavalu[offset_2] = ah*(1-d_initvalu_2)-bh*d_initvalu_2;
  d_finavalu[offset_3] = aj*(1-d_initvalu_3)-bj*d_initvalu_3;
  I_Na_junc = Fjunc*GNa*pow(d_initvalu_1,3)*d_initvalu_2*d_initvalu_3*(d_initvalu_39-ena_junc);
  I_Na_sl = Fsl*GNa*pow(d_initvalu_1,3)*d_initvalu_2*d_initvalu_3*(d_initvalu_39-ena_sl);
  // I_Na = I_Na_junc+I_Na_sl;

  // I_nabk: Na Background Current
  I_nabk_junc = Fjunc*GNaB*(d_initvalu_39-ena_junc);
  I_nabk_sl = Fsl*GNaB*(d_initvalu_39-ena_sl);
  // I_nabk = I_nabk_junc+I_nabk_sl;

  // I_nak: Na/K Pump Current
  sigma = (exp(Nao/67.3)-1)/7;
  fnak = 1/(1+0.1245*exp(-0.1*d_initvalu_39*FoRT)+0.0365*sigma*exp(-d_initvalu_39*FoRT));
  I_nak_junc = Fjunc*IbarNaK*fnak*Ko /(1+pow((KmNaip/d_initvalu_32),4)) /(Ko+KmKo);
  I_nak_sl = Fsl*IbarNaK*fnak*Ko /(1+pow((KmNaip/d_initvalu_33),4)) /(Ko+KmKo);
  I_nak = I_nak_junc+I_nak_sl;

  // I_kr: Rapidly Activating K Current
  gkr = 0.03*sqrt(Ko/5.4);
  xrss = 1/(1+exp(-(d_initvalu_39+50)/7.5));
  tauxr = 1/(0.00138*(d_initvalu_39+7)/(1-exp(-0.123*(d_initvalu_39+7)))+6.1e-4*(d_initvalu_39+10)/(exp(0.145*(d_initvalu_39+10))-1));
  d_finavalu[offset_12] = (xrss-d_initvalu_12)/tauxr;
  rkr = 1/(1+exp((d_initvalu_39+33)/22.4));
  I_kr = gkr*d_initvalu_12*rkr*(d_initvalu_39-ek);

  // I_ks: Slowly Activating K Current
  pcaks_junc = -log10(d_initvalu_36)+3.0; 
  pcaks_sl = -log10(d_initvalu_37)+3.0;  
  gks_junc = 0.07*(0.057 +0.19/(1+ exp((-7.2+pcaks_junc)/0.6)));
  gks_sl = 0.07*(0.057 +0.19/(1+ exp((-7.2+pcaks_sl)/0.6))); 
  eks = (1/FoRT)*log((Ko+pNaK*Nao)/(d_initvalu_35+pNaK*d_initvalu_34));  
  xsss = 1/(1+exp(-(d_initvalu_39-1.5)/16.7));
  tauxs = 1/(7.19e-5*(d_initvalu_39+30)/(1-exp(-0.148*(d_initvalu_39+30)))+1.31e-4*(d_initvalu_39+30)/(exp(0.0687*(d_initvalu_39+30))-1)); 
  d_finavalu[offset_13] = (xsss-d_initvalu_13)/tauxs;
  I_ks_junc = Fjunc*gks_junc*pow(d_initvalu_12,2)*(d_initvalu_39-eks);
  I_ks_sl = Fsl*gks_sl*pow(d_initvalu_13,2)*(d_initvalu_39-eks);
  I_ks = I_ks_junc+I_ks_sl;

  // I_kp: Plateau K current
  kp_kp = 1/(1+exp(7.488-d_initvalu_39/5.98));
  I_kp_junc = Fjunc*gkp*kp_kp*(d_initvalu_39-ek);
  I_kp_sl = Fsl*gkp*kp_kp*(d_initvalu_39-ek);
  I_kp = I_kp_junc+I_kp_sl;

  // I_to: Transient Outward K Current (slow and fast components)
  xtoss = 1/(1+exp(-(d_initvalu_39+3.0)/15));
  ytoss = 1/(1+exp((d_initvalu_39+33.5)/10));
  rtoss = 1/(1+exp((d_initvalu_39+33.5)/10));
  tauxtos = 9/(1+exp((d_initvalu_39+3.0)/15))+0.5;
  tauytos = 3e3/(1+exp((d_initvalu_39+60.0)/10))+30;
  taurtos = 2800/(1+exp((d_initvalu_39+60.0)/10))+220; 
  d_finavalu[offset_8] = (xtoss-d_initvalu_8)/tauxtos;
  d_finavalu[offset_9] = (ytoss-d_initvalu_9)/tauytos;
  d_finavalu[offset_40]= (rtoss-d_initvalu_40)/taurtos; 
  I_tos = GtoSlow*d_initvalu_8*(d_initvalu_9+0.5*d_initvalu_40)*(d_initvalu_39-ek);                  // [uA/uF]

  //
  tauxtof = 3.5*exp(-d_initvalu_39*d_initvalu_39/30/30)+1.5;
  tauytof = 20.0/(1+exp((d_initvalu_39+33.5)/10))+20.0;
  d_finavalu[offset_10] = (xtoss-d_initvalu_10)/tauxtof;
  d_finavalu[offset_11] = (ytoss-d_initvalu_11)/tauytof;
  I_tof = GtoFast*d_initvalu_10*d_initvalu_11*(d_initvalu_39-ek);
  I_to = I_tos + I_tof;

  // I_ki: Time-Independent K Current
  aki = 1.02/(1+exp(0.2385*(d_initvalu_39-ek-59.215)));
  bki =(0.49124*exp(0.08032*(d_initvalu_39+5.476-ek)) + exp(0.06175*(d_initvalu_39-ek-594.31))) /(1 + exp(-0.5143*(d_initvalu_39-ek+4.753)));
  kiss = aki/(aki+bki);
  I_ki = 0.9*sqrt(Ko/5.4)*kiss*(d_initvalu_39-ek);

  // I_ClCa: Ca-activated Cl Current, I_Clbk: background Cl Current
  I_ClCa_junc = Fjunc*GClCa/(1+KdClCa/d_initvalu_36)*(d_initvalu_39-ecl);
  I_ClCa_sl = Fsl*GClCa/(1+KdClCa/d_initvalu_37)*(d_initvalu_39-ecl);
  I_ClCa = I_ClCa_junc+I_ClCa_sl;
  I_Clbk = GClB*(d_initvalu_39-ecl);

  // I_Ca: L-type Calcium Current
  dss = 1/(1+exp(-(d_initvalu_39+14.5)/6.0));
  taud = dss*(1-exp(-(d_initvalu_39+14.5)/6.0))/(0.035*(d_initvalu_39+14.5));
  fss = 1/(1+exp((d_initvalu_39+35.06)/3.6))+0.6/(1+exp((50-d_initvalu_39)/20));
  tauf = 1/(0.0197*exp(-pow(0.0337*(d_initvalu_39+14.5),2))+0.02);
  d_finavalu[offset_4] = (dss-d_initvalu_4)/taud;
  d_finavalu[offset_5] = (fss-d_initvalu_5)/tauf;
  d_finavalu[offset_6] = 1.7*d_initvalu_36*(1-d_initvalu_6)-11.9e-3*d_initvalu_6;                      // fCa_junc  
  d_finavalu[offset_7] = 1.7*d_initvalu_37*(1-d_initvalu_7)-11.9e-3*d_initvalu_7;                      // fCa_sl

  //
  ibarca_j = pCa*4*(d_initvalu_39*Frdy*FoRT) * (0.341*d_initvalu_36*exp(2*d_initvalu_39*FoRT)-0.341*Cao) /(exp(2*d_initvalu_39*FoRT)-1);
  ibarca_sl = pCa*4*(d_initvalu_39*Frdy*FoRT) * (0.341*d_initvalu_37*exp(2*d_initvalu_39*FoRT)-0.341*Cao) /(exp(2*d_initvalu_39*FoRT)-1);
  ibark = pK*(d_initvalu_39*Frdy*FoRT)*(0.75*d_initvalu_35*exp(d_initvalu_39*FoRT)-0.75*Ko) /(exp(d_initvalu_39*FoRT)-1);
  ibarna_j = pNa*(d_initvalu_39*Frdy*FoRT) *(0.75*d_initvalu_32*exp(d_initvalu_39*FoRT)-0.75*Nao)  /(exp(d_initvalu_39*FoRT)-1);
  ibarna_sl = pNa*(d_initvalu_39*Frdy*FoRT) *(0.75*d_initvalu_33*exp(d_initvalu_39*FoRT)-0.75*Nao)  /(exp(d_initvalu_39*FoRT)-1);
  I_Ca_junc = (Fjunc_CaL*ibarca_j*d_initvalu_4*d_initvalu_5*(1-d_initvalu_6)*pow(Q10CaL,Qpow))*0.45;
  I_Ca_sl = (Fsl_CaL*ibarca_sl*d_initvalu_4*d_initvalu_5*(1-d_initvalu_7)*pow(Q10CaL,Qpow))*0.45;
  I_Ca = I_Ca_junc+I_Ca_sl;
  d_finavalu[offset_43]=-I_Ca*Cmem/(Vmyo*2*Frdy)*1e3;
  I_CaK = (ibark*d_initvalu_4*d_initvalu_5*(Fjunc_CaL*(1-d_initvalu_6)+Fsl_CaL*(1-d_initvalu_7))*pow(Q10CaL,Qpow))*0.45;
  I_CaNa_junc = (Fjunc_CaL*ibarna_j*d_initvalu_4*d_initvalu_5*(1-d_initvalu_6)*pow(Q10CaL,Qpow))*0.45;
  I_CaNa_sl = (Fsl_CaL*ibarna_sl*d_initvalu_4*d_initvalu_5*(1-d_initvalu_7)*pow(Q10CaL,Qpow))*0.45;
  // I_CaNa = I_CaNa_junc+I_CaNa_sl;
  // I_Catot = I_Ca+I_CaK+I_CaNa;

  // I_ncx: Na/Ca Exchanger flux
  Ka_junc = 1/(1+pow((Kdact/d_initvalu_36),3));
  Ka_sl = 1/(1+pow((Kdact/d_initvalu_37),3));
  s1_junc = exp(nu*d_initvalu_39*FoRT)*pow(d_initvalu_32,3)*Cao;
  s1_sl = exp(nu*d_initvalu_39*FoRT)*pow(d_initvalu_33,3)*Cao;
  s2_junc = exp((nu-1)*d_initvalu_39*FoRT)*pow(Nao,3)*d_initvalu_36;
  s3_junc = (KmCai*pow(Nao,3)*(1+pow((d_initvalu_32/KmNai),3))+pow(KmNao,3)*d_initvalu_36+ pow(KmNai,3)*Cao*(1+d_initvalu_36/KmCai)+KmCao*pow(d_initvalu_32,3)+pow(d_initvalu_32,3)*Cao+pow(Nao,3)*d_initvalu_36)*(1+ksat*exp((nu-1)*d_initvalu_39*FoRT));
  s2_sl = exp((nu-1)*d_initvalu_39*FoRT)*pow(Nao,3)*d_initvalu_37;
  s3_sl = (KmCai*pow(Nao,3)*(1+pow((d_initvalu_33/KmNai),3)) + pow(KmNao,3)*d_initvalu_37+pow(KmNai,3)*Cao*(1+d_initvalu_37/KmCai)+KmCao*pow(d_initvalu_33,3)+pow(d_initvalu_33,3)*Cao+pow(Nao,3)*d_initvalu_37)*(1+ksat*exp((nu-1)*d_initvalu_39*FoRT));
  I_ncx_junc = Fjunc*IbarNCX*pow(Q10NCX,Qpow)*Ka_junc*(s1_junc-s2_junc)/s3_junc;
  I_ncx_sl = Fsl*IbarNCX*pow(Q10NCX,Qpow)*Ka_sl*(s1_sl-s2_sl)/s3_sl;
  I_ncx = I_ncx_junc+I_ncx_sl;
  d_finavalu[offset_45]=2*I_ncx*Cmem/(Vmyo*2*Frdy)*1e3;

  // I_pca: Sarcolemmal Ca Pump Current
  I_pca_junc = Fjunc*pow(Q10SLCaP,Qpow)*IbarSLCaP*pow(d_initvalu_36,fp(1.6))/(pow(KmPCa,fp(1.6))+pow(d_initvalu_36,fp(1.6)));
  I_pca_sl = Fsl*pow(Q10SLCaP,Qpow)*IbarSLCaP*pow(d_initvalu_37,fp(1.6))/(pow(KmPCa,fp(1.6))+pow(d_initvalu_37,fp(1.6)));
  I_pca = I_pca_junc+I_pca_sl;
  d_finavalu[offset_44]=-I_pca*Cmem/(Vmyo*2*Frdy)*1e3;

  // I_cabk: Ca Background Current
  I_cabk_junc = Fjunc*GCaB*(d_initvalu_39-eca_junc);
  I_cabk_sl = Fsl*GCaB*(d_initvalu_39-eca_sl);
  I_cabk = I_cabk_junc+I_cabk_sl;
  d_finavalu[offset_46]=-I_cabk*Cmem/(Vmyo*2*Frdy)*1e3;

  // SR fluxes: Calcium Release, SR Ca pump, SR Ca leak                            
  MaxSR = 15; 
  MinSR = 1;
  kCaSR = MaxSR - (MaxSR-MinSR)/(1+pow(ec50SR/d_initvalu_31,fp(2.5)));
  koSRCa = koCa/kCaSR;
  kiSRCa = kiCa*kCaSR;
  RI = 1-d_initvalu_14-d_initvalu_15-d_initvalu_16;
  d_finavalu[offset_14] = (kim*RI-kiSRCa*d_initvalu_36*d_initvalu_14)-(koSRCa*pow(d_initvalu_36,2)*d_initvalu_14-kom*d_initvalu_15);      // R
  d_finavalu[offset_15] = (koSRCa*pow(d_initvalu_36,2)*d_initvalu_14-kom*d_initvalu_15)-(kiSRCa*d_initvalu_36*d_initvalu_15-kim*d_initvalu_16);      // O
  d_finavalu[offset_16] = (kiSRCa*d_initvalu_36*d_initvalu_15-kim*d_initvalu_16)-(kom*d_initvalu_16-koSRCa*pow(d_initvalu_36,2)*RI);      // I
  J_SRCarel = ks*d_initvalu_15*(d_initvalu_31-d_initvalu_36);                          // [mM/ms]
  J_serca = pow(Q10SRCaP,Qpow)*Vmax_SRCaP*(pow((d_initvalu_38/Kmf),hillSRCaP)-pow((d_initvalu_31/Kmr),hillSRCaP))
    /(1+pow((d_initvalu_38/Kmf),hillSRCaP)+pow((d_initvalu_31/Kmr),hillSRCaP));
  J_SRleak = 5.348e-6*(d_initvalu_31-d_initvalu_36);                          //   [mM/ms]

  // Sodium and Calcium Buffering                            
  d_finavalu[offset_17] = kon_na*d_initvalu_32*(Bmax_Naj-d_initvalu_17)-koff_na*d_initvalu_17;                // NaBj      [mM/ms]
  d_finavalu[offset_18] = kon_na*d_initvalu_33*(Bmax_Nasl-d_initvalu_18)-koff_na*d_initvalu_18;              // NaBsl     [mM/ms]

  // Cytosolic Ca Buffers
  d_finavalu[offset_19] = kon_tncl*d_initvalu_38*(Bmax_TnClow-d_initvalu_19)-koff_tncl*d_initvalu_19;            // TnCL      [mM/ms]
  d_finavalu[offset_20] = kon_tnchca*d_initvalu_38*(Bmax_TnChigh-d_initvalu_20-d_initvalu_21)-koff_tnchca*d_initvalu_20;      // TnCHc     [mM/ms]
  d_finavalu[offset_21] = kon_tnchmg*Mgi*(Bmax_TnChigh-d_initvalu_20-d_initvalu_21)-koff_tnchmg*d_initvalu_21;        // TnCHm     [mM/ms]
  d_finavalu[offset_22] = 0;                                    // CaM       [mM/ms]
  d_finavalu[offset_23] = kon_myoca*d_initvalu_38*(Bmax_myosin-d_initvalu_23-d_initvalu_24)-koff_myoca*d_initvalu_23;        // Myosin_ca [mM/ms]
  d_finavalu[offset_24] = kon_myomg*Mgi*(Bmax_myosin-d_initvalu_23-d_initvalu_24)-koff_myomg*d_initvalu_24;        // Myosin_mg [mM/ms]
  d_finavalu[offset_25] = kon_sr*d_initvalu_38*(Bmax_SR-d_initvalu_25)-koff_sr*d_initvalu_25;                // SRB       [mM/ms]
  J_CaB_cytosol = d_finavalu[offset_19] + d_finavalu[offset_20] + d_finavalu[offset_21] + d_finavalu[offset_22] + d_finavalu[offset_23] + d_finavalu[offset_24] + d_finavalu[offset_25];

  // Junctional and SL Ca Buffers
  d_finavalu[offset_26] = kon_sll*d_initvalu_36*(Bmax_SLlowj-d_initvalu_26)-koff_sll*d_initvalu_26;            // SLLj      [mM/ms]
  d_finavalu[offset_27] = kon_sll*d_initvalu_37*(Bmax_SLlowsl-d_initvalu_27)-koff_sll*d_initvalu_27;            // SLLsl     [mM/ms]
  d_finavalu[offset_28] = kon_slh*d_initvalu_36*(Bmax_SLhighj-d_initvalu_28)-koff_slh*d_initvalu_28;            // SLHj      [mM/ms]
  d_finavalu[offset_29] = kon_slh*d_initvalu_37*(Bmax_SLhighsl-d_initvalu_29)-koff_slh*d_initvalu_29;            // SLHsl     [mM/ms]
  J_CaB_junction = d_finavalu[offset_26]+d_finavalu[offset_28];
  J_CaB_sl = d_finavalu[offset_27]+d_finavalu[offset_29];

  // SR Ca Concentrations
  d_finavalu[offset_30] = kon_csqn*d_initvalu_31*(Bmax_Csqn-d_initvalu_30)-koff_csqn*d_initvalu_30;            // Csqn      [mM/ms]
  oneovervsr = 1/Vsr;
  d_finavalu[offset_31] = J_serca*Vmyo*oneovervsr-(J_SRleak*Vmyo*oneovervsr+J_SRCarel)-d_finavalu[offset_30];   // Ca_sr     [mM/ms] %Ratio 3 leak current

  // Sodium Concentrations
  I_Na_tot_junc = I_Na_junc+I_nabk_junc+3*I_ncx_junc+3*I_nak_junc+I_CaNa_junc;    // [uA/uF]
  I_Na_tot_sl = I_Na_sl+I_nabk_sl+3*I_ncx_sl+3*I_nak_sl+I_CaNa_sl;          // [uA/uF]
  d_finavalu[offset_32] = -I_Na_tot_junc*Cmem/(Vjunc*Frdy)+J_na_juncsl/Vjunc*(d_initvalu_33-d_initvalu_32)-d_finavalu[offset_17];
  oneovervsl = 1/Vsl;
  d_finavalu[offset_33] = -I_Na_tot_sl*Cmem*oneovervsl/Frdy+J_na_juncsl*oneovervsl*(d_initvalu_32-d_initvalu_33)+J_na_slmyo*oneovervsl*(d_initvalu_34-d_initvalu_33)-d_finavalu[offset_18];
  d_finavalu[offset_34] = J_na_slmyo/Vmyo*(d_initvalu_33-d_initvalu_34);                      // [mM/msec] 

  // Potassium Concentration
  I_K_tot = I_to+I_kr+I_ks+I_ki-2*I_nak+I_CaK+I_kp;                  // [uA/uF]
  d_finavalu[offset_35] = 0;                              // [mM/msec]

  // Calcium Concentrations
  I_Ca_tot_junc = I_Ca_junc+I_cabk_junc+I_pca_junc-2*I_ncx_junc;            // [uA/uF]
  I_Ca_tot_sl = I_Ca_sl+I_cabk_sl+I_pca_sl-2*I_ncx_sl;                // [uA/uF]
  d_finavalu[offset_36] = -I_Ca_tot_junc*Cmem/(Vjunc*2*Frdy)+J_ca_juncsl/Vjunc*(d_initvalu_37-d_initvalu_36)
    - J_CaB_junction+(J_SRCarel)*Vsr/Vjunc+J_SRleak*Vmyo/Vjunc;        // Ca_j
  d_finavalu[offset_37] = -I_Ca_tot_sl*Cmem/(Vsl*2*Frdy)+J_ca_juncsl/Vsl*(d_initvalu_36-d_initvalu_37)
    + J_ca_slmyo/Vsl*(d_initvalu_38-d_initvalu_37)-J_CaB_sl;                  // Ca_sl
  d_finavalu[offset_38] = -J_serca-J_CaB_cytosol +J_ca_slmyo/Vmyo*(d_initvalu_37-d_initvalu_38);
  // junc_sl=J_ca_juncsl/Vsl*(d_initvalu_36-d_initvalu_37);
  // sl_junc=J_ca_juncsl/Vjunc*(d_initvalu_37-d_initvalu_36);
  // sl_myo=J_ca_slmyo/Vsl*(d_initvalu_38-d_initvalu_37);
  // myo_sl=J_ca_slmyo/Vmyo*(d_initvalu_37-d_initvalu_38);

  // Simulation type                          
  state = 1;                                      
  switch(state){
    case 0:
      I_app = 0;
      break;
    case 1:                                      // pace w/ current injection at cycleLength 'cycleLength'
      if(fmod(timeinst,cycleLength) <= 5){
        I_app = 9.5;
      }
      else{
        I_app = 0.0;
      }
      break;
    case 2:     
      V_hold = -55;
      V_test = 0;
      if(timeinst>0.5 & timeinst<200.5){
        V_clamp = V_test;
      }
      else{
        V_clamp = V_hold;
      }
      R_clamp = 0.04;
      I_app = (V_clamp-d_initvalu_39)/R_clamp;
      break;
  } 

  // Membrane Potential                        
  I_Na_tot = I_Na_tot_junc + I_Na_tot_sl;                        // [uA/uF]
  I_Cl_tot = I_ClCa+I_Clbk;                              // [uA/uF]
  I_Ca_tot = I_Ca_tot_junc+I_Ca_tot_sl;
  I_tot = I_Na_tot+I_Cl_tot+I_Ca_tot+I_K_tot;
  d_finavalu[offset_39] = -(I_tot-I_app);

  // Set unused output values to 0 (MATLAB does it by default)
  d_finavalu[offset_41] = 0;
  d_finavalu[offset_42] = 0;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/11: kernel_fin.cu
// RELATIVE PATH: myocyte-cuda/kernel_fin.cu
////////////////////////////////////////////////////////////////////////////////

//=====================================================================
//  MAIN FUNCTION
//=====================================================================
void kernel_fin(  fp *initvalu,
    int initvalu_offset_ecc,
    int initvalu_offset_Dyad,
    int initvalu_offset_SL,
    int initvalu_offset_Cyt,
    fp *parameter,
    fp *finavalu,
    fp JCaDyad,
    fp JCaSL,
    fp JCaCyt){

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  // decoded input parameters
  fp BtotDyad;                                    //
  fp CaMKIItotDyad;                                  //

  // compute variables
  fp Vmyo;                                      // [L]
  fp Vdyad;                                      // [L]
  fp VSL;                                        // [L]
  // fp kDyadSL;                                      // [L/msec]
  fp kSLmyo;                                      // [L/msec]
  fp k0Boff;                                      // [s^-1] 
  fp k0Bon;                                      // [uM^-1 s^-1] kon = koff/Kd
  fp k2Boff;                                      // [s^-1] 
  fp k2Bon;                                      // [uM^-1 s^-1]
  // fp k4Boff;                                      // [s^-1]
  fp k4Bon;                                      // [uM^-1 s^-1]
  fp CaMtotDyad;
  fp Bdyad;                                      // [uM dyad]
  fp J_cam_dyadSL;                                  // [uM/msec dyad]
  fp J_ca2cam_dyadSL;                                  // [uM/msec dyad]
  fp J_ca4cam_dyadSL;                                  // [uM/msec dyad]
  fp J_cam_SLmyo;                                    // [umol/msec]
  fp J_ca2cam_SLmyo;                                  // [umol/msec]
  fp J_ca4cam_SLmyo;                                  // [umol/msec]

  //=====================================================================
  //  COMPUTATION
  //=====================================================================

  // decoded input parameters
  BtotDyad      = parameter[2];                            //
  CaMKIItotDyad = parameter[3];                            //

  // set variables
  Vmyo = 2.1454e-11;                                  // [L]
  Vdyad = 1.7790e-14;                                  // [L]
  VSL = 6.6013e-13;                                  // [L]
  // kDyadSL = 3.6363e-16;                                // [L/msec]
  kSLmyo = 8.587e-15;                                  // [L/msec]
  k0Boff = 0.0014;                                  // [s^-1] 
  k0Bon = k0Boff/0.2;                                  // [uM^-1 s^-1] kon = koff/Kd
  k2Boff = k0Boff/100;                                // [s^-1] 
  k2Bon = k0Bon;                                    // [uM^-1 s^-1]
  // k4Boff = k2Boff;                                  // [s^-1]
  k4Bon = k0Bon;                                    // [uM^-1 s^-1]

  // ADJUST ECC incorporate Ca buffering from CaM, convert JCaCyt from uM/msec to mM/msec
  finavalu[initvalu_offset_ecc+35] = finavalu[initvalu_offset_ecc+35] + 1e-3*JCaDyad;
  finavalu[initvalu_offset_ecc+36] = finavalu[initvalu_offset_ecc+36] + 1e-3*JCaSL;
  finavalu[initvalu_offset_ecc+37] = finavalu[initvalu_offset_ecc+37] + 1e-3*JCaCyt; 

  // incorporate CaM diffusion between compartments
  CaMtotDyad = initvalu[initvalu_offset_Dyad+0]
    + initvalu[initvalu_offset_Dyad+1]
    + initvalu[initvalu_offset_Dyad+2]
    + initvalu[initvalu_offset_Dyad+3]
    + initvalu[initvalu_offset_Dyad+4]
    + initvalu[initvalu_offset_Dyad+5]
    + CaMKIItotDyad * (  initvalu[initvalu_offset_Dyad+6]
        + initvalu[initvalu_offset_Dyad+7]
        + initvalu[initvalu_offset_Dyad+8]
        + initvalu[initvalu_offset_Dyad+9])
    + initvalu[initvalu_offset_Dyad+12]
    + initvalu[initvalu_offset_Dyad+13]
    + initvalu[initvalu_offset_Dyad+14];
  Bdyad = BtotDyad - CaMtotDyad;                                        // [uM dyad]
  J_cam_dyadSL = 1e-3 * (  k0Boff*initvalu[initvalu_offset_Dyad+0] - k0Bon*Bdyad*initvalu[initvalu_offset_SL+0]);      // [uM/msec dyad]
  J_ca2cam_dyadSL = 1e-3 * (  k2Boff*initvalu[initvalu_offset_Dyad+1] - k2Bon*Bdyad*initvalu[initvalu_offset_SL+1]);    // [uM/msec dyad]
  J_ca4cam_dyadSL = 1e-3 * (  k2Boff*initvalu[initvalu_offset_Dyad+2] - k4Bon*Bdyad*initvalu[initvalu_offset_SL+2]);    // [uM/msec dyad]

  J_cam_SLmyo = kSLmyo * (  initvalu[initvalu_offset_SL+0] - initvalu[initvalu_offset_Cyt+0]);                // [umol/msec]
  J_ca2cam_SLmyo = kSLmyo * (  initvalu[initvalu_offset_SL+1] - initvalu[initvalu_offset_Cyt+1]);              // [umol/msec]
  J_ca4cam_SLmyo = kSLmyo * (  initvalu[initvalu_offset_SL+2] - initvalu[initvalu_offset_Cyt+2]);              // [umol/msec]

  // ADJUST CAM Dyad 
  finavalu[initvalu_offset_Dyad+0] = finavalu[initvalu_offset_Dyad+0] - J_cam_dyadSL;
  finavalu[initvalu_offset_Dyad+1] = finavalu[initvalu_offset_Dyad+1] - J_ca2cam_dyadSL;
  finavalu[initvalu_offset_Dyad+2] = finavalu[initvalu_offset_Dyad+2] - J_ca4cam_dyadSL;

  // ADJUST CAM Sl
  finavalu[initvalu_offset_SL+0] = finavalu[initvalu_offset_SL+0] + J_cam_dyadSL*Vdyad/VSL - J_cam_SLmyo/VSL;
  finavalu[initvalu_offset_SL+1] = finavalu[initvalu_offset_SL+1] + J_ca2cam_dyadSL*Vdyad/VSL - J_ca2cam_SLmyo/VSL;
  finavalu[initvalu_offset_SL+2] = finavalu[initvalu_offset_SL+2] + J_ca4cam_dyadSL*Vdyad/VSL - J_ca4cam_SLmyo/VSL;

  // ADJUST CAM Cyt 
  finavalu[initvalu_offset_Cyt+0] = finavalu[initvalu_offset_Cyt+0] + J_cam_SLmyo/Vmyo;
  finavalu[initvalu_offset_Cyt+1] = finavalu[initvalu_offset_Cyt+1] + J_ca2cam_SLmyo/Vmyo;
  finavalu[initvalu_offset_Cyt+2] = finavalu[initvalu_offset_Cyt+2] + J_ca4cam_SLmyo/Vmyo;

}



////////////////////////////////////////////////////////////////////////////////
// FILE 8/11: main.cu
// RELATIVE PATH: myocyte-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// Lukasz G. Szafaryn 24 JAN 09

// Myocyte application models cardiac myocyte (heart muscle cell) and simulates its behavior according to the work by Saucerman and Bers [8]. The model integrates 
// cardiac myocyte electrical activity with the calcineurin pathway, which is a key aspect of the development of heart failure. The model spans large number of temporal 
// scales to reflect how changes in heart rate as observed during exercise or stress contribute to calcineurin pathway activation, which ultimately leads to the expression 
// of numerous genes that remodel the hearts structure. It can be used to identify potential therapeutic targets that may be useful for the treatment of heart failure. 
// Biochemical reactions, ion transport and electrical activity in the cell are modeled with 91 ordinary differential equations (ODEs) that are determined by more than 200 
// experimentally validated parameters. The model is simulated by solving this group of ODEs for a specified time interval. The process of ODE solving is based on the 
// causal relationship between values of ODEs at different time steps, thus it is mostly sequential. At every dynamically determined time step, the solver evaluates the 
// model consisting of a set of 91 ODEs and 480 supporting equations to determine behavior of the system at that particular time instance. If evaluation results are not 
// within the expected tolerance at a given time step (usually as a result of incorrect determination of the time step), another calculation attempt is made at a modified 
// (usually reduced) time step. Since the ODEs are stiff (exhibit fast rate of change within short time intervals), they need to be simulated at small time scales with an 
// adaptive step size solver. 

//  1) The original version of the current solver code was obtained from: Mathematics Source Library (http://mymathlib.webtrellis.net/index.html). The solver has been 
//      somewhat modified to tailor it to our needs. However, it can be reverted back to original form or modified to suit other simulations.
// 2) This solver and particular solving algorithm used with it (embedded_fehlberg_7_8) were adapted to work with a set of equations, not just one like in original version.
//  3) In order for solver to provide deterministic number of steps (needed for particular amount of memore previousely allocated for results), every next step is 
//      incremented by 1 time unit (h_init).
//  4) Function assumes that simulation starts at some point of time (whatever time the initial values are provided for) and runs for the number of miliseconds (xmax) 
//      specified by the uses as a parameter on command line.
// 5) The appropriate amount of memory is previousely allocated for that range (y).
//  6) This setup in 3) - 5) allows solver to adjust the step ony from current time instance to current time instance + 0.9. The next time instance is current time instance + 1;
//  7) The original solver cannot handle cases when equations return NAN and INF values due to discontinuities and /0. That is why equations provided by user need to 
//      make sure that no NAN and INF are returned.
// 8) Application reads initial data and parameters from text files: y.txt and params.txt respectively that need to be located in the same folder as source files. 
//     For simplicity and testing purposes only, when multiple number of simulation instances is specified, application still reads initial data from the same input files. That 
//     can be modified in this source code.

//    IMPLEMENTATION-SPECIFIC DESCRIPTION

// The original single-threaded code was written in MATLAB and used MATLAB ode45 ODE solver. In the process of accelerating this code, we arrived with the 
// intermediate versions that used single-threaded Sundials CVODE solver which evaluated model parallelized with CUDA at each time step. In order to convert entire 
// solver to CUDA code (to remove some of the operational overheads such as kernel launches and data transfer in CUDA) we used a simpler solver, from Mathematics 
// Source Library, and tailored it to our needs. The parallelism in the cardiac myocyte model is on a very fine-grained level, close to that of ILP, therefore it is very hard 
// to exploit as DLP or TLB in CUDA code. We were able to divide the model into 4 individual groups that run in parallel. However, even that is not enough work to 
// compensate for some of the CUDA thread launch and data transfer overheads which resulted in performance worse than that of single-threaded C code. Speedup in 
// this code could be achieved only if a customizable accelerator such as FPGA was used for evaluation of the model itself. We also approached the application from 
// another angle and allowed it to run several concurrent simulations, thus turning it into an embarrassingly parallel problem. This version of the code is also useful for 
// scientists who want to run the same simulation with different sets of input parameters. Speedup achieved with CUDA code is variable on the other hand. It depends on 
// the number of concurrent simulations and it saturates around 300 simulations with the speedup of about 10x.

// Speedup numbers reported in the description of this application were obtained on the machine with: Intel Quad Core CPU, 4GB of RAM, Nvidia GTX280 GPU.  

// 1) When running with parallelization inside each simulation instance (value of 3rd command line parameter equal to 0), performance is bad because:
// a) underutilization of GPU (only 1 out of 32 threads in each block)
// b) significant CPU-GPU memory copy overhead
// c) kernel launch overhead (kernel needs to be finished every time model is evaluated as it is the only way to synchronize threads in different blocks)
// 2) When running with parallelization across simulation instances, code gets continues speedup with the increasing number of simulation insances which saturates
//     around 240 instances on GTX280 (roughly corresponding to the number of multiprocessorsXprocessors in GTX280), with the speedup of around 10x compared
//     to serial C version of code. Limited performance is explained mainly by:
// a) significant CPU-GPU memory copy overhead
// b) increasingly uncoalesced memory accesses with the increasing number of workloads
// c) lack of cache compared to CPU, or no use of shared memory to compensate
// d) frequency of GPU shader being lower than that of CPU core
// 3) GPU version has an issue with memory allocation that has not been resolved yet. For certain simulation ranges memory allocation fails, or pointers incorrectly overlap 
//     causeing value trashing.

// The following are the command parameters to the application:
// 1) Simulation time interval which is the number of miliseconds to simulate. Needs to be integer > 0
// 2) Number of instances of simulation to run. Needs to be integer > 0.
// 3) Method of parallelization. Need to be 0 for parallelization inside each simulation instance, or 1 for parallelization across instances.
// Example:
// a.out 100 100 1

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <chrono>
#include "define.h"
#include "file.c"
#include "work.cu"

int main(int argc, char *argv []){

  int xmax;
  int workload = 1;

  if(argc!=2){
    printf("%s <simulation interval (default is 100)>\n", argv[0]);
    return 0;
  }

  else{

    xmax = atoi(argv[1]);
    if(xmax<0){
      printf("ERROR: %d is the incorrect end of simulation interval, use numbers > 0\n", xmax);
      return 0;
    }
  }

  work(xmax, workload);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 9/11: master.cu
// RELATIVE PATH: myocyte-cuda/master.cu
////////////////////////////////////////////////////////////////////////////////

//=====================================================================
//  MAIN FUNCTION
//=====================================================================

double master(fp timeinst,
    fp* initvalu,
    fp* parameter,
    fp* finavalu,
    fp* com,

    fp* d_initvalu,
    fp* d_finavalu,
    fp* d_params,
    fp* d_com)
{

  //=====================================================================
  //  VARIABLES
  //=====================================================================

  // counters
  int i;

  // offset pointers
  int initvalu_offset_ecc;
  int initvalu_offset_Dyad;
  int initvalu_offset_SL;
  int initvalu_offset_Cyt;

  dim3 threads;
  dim3 blocks;

  //=====================================================================
  //  execute ECC&CAM kernel - it runs ECC and CAMs in parallel
  //=====================================================================

  int d_initvalu_mem;
  d_initvalu_mem = EQUATIONS * sizeof(fp);
  int d_finavalu_mem;
  d_finavalu_mem = EQUATIONS * sizeof(fp);
  int d_params_mem;
  d_params_mem = PARAMETERS * sizeof(fp);
  int d_com_mem;
  d_com_mem = 3 * sizeof(fp);

#ifdef DEBUG
  for (int i = 0; i < EQUATIONS; i++)
    printf("initvalu %d %f\n", i, initvalu[i]);
  for (int i = 0; i < PARAMETERS; i++)
    printf("params %d %f\n", i, parameter[i]);
  printf("\n");
#endif

  cudaMemcpy(d_initvalu, initvalu, d_initvalu_mem, cudaMemcpyHostToDevice);
  cudaMemcpy(d_params, parameter, d_params_mem, cudaMemcpyHostToDevice);

  threads.x = NUMBER_THREADS;
  threads.y = 1;
  blocks.x = 2;
  blocks.y = 1;

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  kernel<<<blocks, threads>>>(
      timeinst,
      d_initvalu,
      d_finavalu,
      d_params,
      d_com);

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();

  cudaMemcpy(finavalu, d_finavalu, d_finavalu_mem, cudaMemcpyDeviceToHost);
  cudaMemcpy(com, d_com, d_com_mem, cudaMemcpyDeviceToHost);

#ifdef DEBUG
  for (int i = 0; i < EQUATIONS; i++)
    printf("finavalu %d %f\n", i, finavalu[i]);
  for (int i = 0; i < 3; i++)
    printf("%f ", com[i]);
  printf("\n");

#endif

  //=====================================================================
  //  FINAL KERNEL
  //=====================================================================

  initvalu_offset_ecc = 0;
  initvalu_offset_Dyad = 46;
  initvalu_offset_SL = 61;
  initvalu_offset_Cyt = 76;

  kernel_fin(
      initvalu,
      initvalu_offset_ecc,
      initvalu_offset_Dyad,
      initvalu_offset_SL,
      initvalu_offset_Cyt,
      parameter,
      finavalu,
      com[0],
      com[1],
      com[2]);

  //=====================================================================
  //  COMPENSATION FOR NANs and INFs
  //=====================================================================

  for(i=0; i<EQUATIONS; i++){
    if (isnan(finavalu[i])){ 
      finavalu[i] = 0.0001;                        // for NAN set rate of change to 0.0001
    }
    else if (isinf(finavalu[i])){ 
      finavalu[i] = 0.0001;                        // for INF set rate of change to 0.0001
    }
  }

  return time;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/11: solver.cu
// RELATIVE PATH: myocyte-cuda/solver.cu
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
// int solver( fp (*f)(fp, fp), fp y[],        //
//       fp x, fp h, fp xmax, fp *h_next, fp tolerance )  //
//                                                                            //
//  Description:                                                              //
//     This function solves the differential equation y'=f(x,y) with the      //
//     initial condition y(x) = y[0].  The value at xmax is returned in y[1]. //
//     The function returns 0 if successful or -1 if it fails.                //
//                                                                            //
//  Arguments:                                                                //
//     fp *f  Pointer to the function which returns the slope at (x,y) of //
//                integral curve of the differential equation y' = f(x,y)     //
//                which passes through the point (x0,y0) corresponding to the //
//                initial condition y(x0) = y0.                               //
//     fp y[] On input y[0] is the initial value of y at x, on output     //
//                y[1] is the solution at xmax.                               //
//     fp x   The initial value of x.                                     //
//     fp h   Initial step size.                                          //
//     fp xmax The endpoint of x.                                         //
//     fp *h_next   A pointer to the estimated step size for successive   //
//                      calls to solver.                       //
//     fp tolerance The tolerance of y(xmax), i.e. a solution is sought   //
//                so that the relative error < tolerance.                     //
//                                                                            //
//  Return Values:                                                            //
//     0   The solution of y' = f(x,y) from x to xmax is stored y[1] and      //
//         h_next has the value to the next size to try.                      //
//    -1   The solution of y' = f(x,y) from x to xmax failed.                 //
//    -2   Failed because either xmax < x or the step size h <= 0.            //
//    -3   Memory limit allocated for results was reached                                //
////////////////////////////////////////////////////////////////////////////////

////////////////////////////////////////////////////////////////////////////////
//  Summary of changes by Lukasz G. Szafaryn:

//  1) The original code was obtained from: Mathematics Source Library (http://mymathlib.webtrellis.net/index.html)
// 2) This solver and particular solving algorithm used with it (embedded_fehlberg_7_8) were adapted to work with a set of equations, not just one like in original version.

//  3) In order for solver to provide deterministic number of steps (needed for particular amount of memore previousely allocated for results), every next step is incremented by 1 time unit (h_init).
//  4) Function assumes that time interval starts at 0 (xmin) and ends at integer value (xmax) specified by the uses as a parameter on command line.
// 5) The appropriate amount of memory is previousely allocated for that range (y).

//  5) This setup in 3) - 5) allows solver to adjust the step ony from current time instance to current time instance + 0.9. The next time instance is current time instance + 1;

//  6) Solver also takes parameters (params) that it then passes to the equations.

//  7) The original solver cannot handle cases when equations return NAN and INF values due to discontinuities and /0. That is why equations provided by user need to make sure that no NAN and INF are returned.

//  Last update: 15 DEC 09
////////////////////////////////////////////////////////////////////////////////

//======================================================================================================================================================
//======================================================================================================================================================
//    INCLUDE
//======================================================================================================================================================
//======================================================================================================================================================

#include <math.h>

#define max(x,y) ( (x) < (y) ? (y) : (x) )
#define min(x,y) ( (x) < (y) ? (x) : (y) )

#define ATTEMPTS 12
#define MIN_SCALE_FACTOR 0.125
#define MAX_SCALE_FACTOR 4.0

int solver(
    fp** y,
    fp* x,
    int xmax,
    fp* params,
    fp* com,

    fp* d_initvalu,
    fp* d_finavalu,
    fp* d_params,
    fp* d_com) {

  //========================================================================================================================
  //  VARIABLES
  //========================================================================================================================

  // solver parameters
  fp err_exponent;
  int error;
  int outside;
  fp h;
  fp h_init;
  fp tolerance;
  int xmin;

  // memory
  fp scale_min;
  fp scale_fina;
  fp* err= (fp *) malloc(EQUATIONS* sizeof(fp));
  fp* scale= (fp *) malloc(EQUATIONS* sizeof(fp));
  fp* yy= (fp *) malloc(EQUATIONS* sizeof(fp));

  // counters
  int i, j, k;

  //========================================================================================================================
  //    INITIAL SETUP
  //========================================================================================================================

  // solver parameters
  err_exponent = 1.0 / 7.0;
  h_init = 1;
  h = h_init;
  xmin = 0;
  tolerance = 10 / (fp)(xmax-xmin);

  // save value for initial time instance
  x[0] = 0;

  //========================================================================================================================
  //    CHECKING
  //========================================================================================================================

  // Verify that the step size is positive and that the upper endpoint of integration is greater than the initial enpoint.               //
  if (xmax < xmin || h <= 0.0){
    return -2;
  }

  // If the upper endpoint of the independent variable agrees with the initial value of the independent variable.  Set the value of the dependent variable and return success. //
  if (xmax == xmin){
    return 0; 
  }

  // Insure that the step size h is not larger than the length of the integration interval.                                            //
  if (h > (xmax - xmin) ) { 
    h = (fp)xmax - (fp)xmin; 
  }

  //========================================================================================================================
  //    SOLVING
  //========================================================================================================================
  double ktime_total = 0.0;

  for(k=1; k<=xmax; k++) {                      // start after initial value

    x[k] = k-1;
    h = h_init;

    //==========================================================================================
    //    REINITIALIZE VARIABLES
    //==========================================================================================

    scale_fina = 1.0;

    //==========================================================================================
    //    MAKE ATTEMPTS TO MINIMIZE ERROR
    //==========================================================================================

    // make attempts to minimize error
    for (j = 0; j < ATTEMPTS; j++) {

      //============================================================
      //    REINITIALIZE VARIABLES
      //============================================================

      error = 0;
      outside = 0;
      scale_min = MAX_SCALE_FACTOR;

      //============================================================
      //    EVALUATE ALL EQUATIONS
      //============================================================

      ktime_total += embedded_fehlberg_7_8(
          x[k],
          h,
          y[k-1],
          y[k],
          err,
          params,
          com,

          d_initvalu,
          d_finavalu,
          d_params,
          d_com);

      //============================================================
      //    IF THERE WAS NO ERROR FOR ANY OF EQUATIONS, SET SCALE AND LEAVE THE LOOP
      //============================================================

      for(i=0; i<EQUATIONS; i++){
        if(err[i] > 0){
          error = 1;
        }
      }
      if (error != 1) {
        scale_fina = MAX_SCALE_FACTOR; 
        break;
      }

      //============================================================
      //    FIGURE OUT SCALE AS THE MINIMUM OF COMPONENT SCALES
      //============================================================

      for(i=0; i<EQUATIONS; i++){
        if(y[k-1][i] == 0.0){
          yy[i] = tolerance;
        }
        else{
          yy[i] = fabs(y[k-1][i]);
        }
        scale[i] = 0.8 * pow( tolerance * yy[i] / err[i] , err_exponent );
        if(scale[i]<scale_min){
          scale_min = scale[i];
        }
      }
      scale_fina = min( max(scale_min,MIN_SCALE_FACTOR), MAX_SCALE_FACTOR);

      //============================================================
      //    IF WITHIN TOLERANCE, FINISH ATTEMPTS...
      //============================================================

      for(i=0; i<EQUATIONS; i++){
        if ( err[i] > ( tolerance * yy[i] ) ){
          outside = 1;
        }
      }
      if (outside == 0){
        break;
      }

      //============================================================
      //    ...OTHERWISE, ADJUST STEP FOR NEXT ATTEMPT
      //============================================================

      // scale next step in a default way
      h = h * scale_fina;

      // limit step to 0.9, because when it gets close to 1, it no longer makes sense, as 1 is already the next time instance (added to original algorithm)
      if (h >= 0.9) {
        h = 0.9;
      }

      // if instance+step exceeds range limit, limit to that range
      if ( x[k] + h > (fp)xmax ){
        h = (fp)xmax - x[k];
      }

      // if getting closer to range limit, decrease step
      else if ( x[k] + h + 0.5 * h > (fp)xmax ){
        h = 0.5 * h;
      }

    }

    //==========================================================================================
    //    SAVE TIME INSTANCE THAT SOLVER ENDED UP USING
    //==========================================================================================

    x[k] = x[k] + h;

    //==========================================================================================
    //    IF MAXIMUM NUMBER OF ATTEMPTS REACHED AND CANNOT GIVE SOLUTION, EXIT PROGRAM WITH ERROR
    //==========================================================================================

    if ( j >= ATTEMPTS ) {
      return -1; 
    }

  }

  printf("Total kernel execution time %f (s)\n\n", ktime_total * 1e-9f);

  //========================================================================================================================
  //    FREE MEMORY
  //========================================================================================================================

  free(err);
  free(scale);
  free(yy);

  //========================================================================================================================
  //    FINAL RETURN
  //========================================================================================================================

  return 0;

  //    END OF SOLVER FUNCTION

} 



////////////////////////////////////////////////////////////////////////////////
// FILE 11/11: work.cu
// RELATIVE PATH: myocyte-cuda/work.cu
////////////////////////////////////////////////////////////////////////////////

#include <cuda.h>
#include "kernel_ecc.cu"
#include "kernel_cam.cu"
#include "kernel_fin.cu"
#include "kernel.cu"
#include "master.cu"
#include "embedded_fehlberg_7_8.cu"
#include "solver.cu"

int work(int xmax, int workload)
{

  //============================================================
  //		VARIABLE
  //============================================================

  //============================================================
  //		TIME
  //============================================================

  auto time0 = std::chrono::steady_clock::now();

  //===========================================================
  //		COUNTERS
  //===========================================================

  long long memory;
  int i,j;
  int status;

  //==========================================================
  //		DATA
  //==========================================================

  fp*** y;
  fp** x;
  fp** params;
  fp* com;

  auto time1 = std::chrono::steady_clock::now();

  //==========================================================
  // 	ALLOCATE MEMOR
  //==========================================================

  //==========================================================
  //		MEMORY CHECK
  //==========================================================

  memory = workload*(xmax+1)*EQUATIONS*4;
  if(memory>1000000000){
    printf("ERROR: trying to allocate more than 1.0GB of memory, decrease workload and span parameters or change memory parameter\n");
    return 0;
  }

  //=========================================================
  // 	ALLOCATE ARRAYS
  //=========================================================

  y = (fp ***) malloc(workload* sizeof(fp **));
  for(i=0; i<workload; i++){
    y[i] = (fp**)malloc((1+xmax)*sizeof(fp*));
    for(j=0; j<(1+xmax); j++){
      y[i][j]= (fp *) malloc(EQUATIONS* sizeof(fp));
    }
  }

  x = (fp **) malloc(workload * sizeof(fp *));
  for (i= 0; i<workload; i++){
    x[i]= (fp *)malloc((1+xmax) *sizeof(fp));
  }

  params = (fp **) malloc(workload * sizeof(fp *));
  for (i= 0; i<workload; i++){
    params[i]= (fp *)malloc(PARAMETERS * sizeof(fp));
  }

  com = (fp*)malloc(3 * sizeof(fp));

  //=========================================================
  // 	ALLOCATE CUDA ARRAYS
  //=========================================================

  int d_initvalu_mem;
  d_initvalu_mem = EQUATIONS * sizeof(fp);
  fp* d_initvalu;
  cudaMalloc((void **)&d_initvalu, d_initvalu_mem);

  int d_finavalu_mem;
  d_finavalu_mem = EQUATIONS * sizeof(fp);
  fp* d_finavalu;
  cudaMalloc((void **)&d_finavalu, d_finavalu_mem);

  int d_params_mem;
  d_params_mem = PARAMETERS * sizeof(fp);
  fp* d_params;
  cudaMalloc((void **)&d_params, d_params_mem);

  int d_com_mem;
  d_com_mem = 3 * sizeof(fp);
  fp* d_com;
  cudaMalloc((void **)&d_com, d_com_mem);

  auto time2 = std::chrono::steady_clock::now();

  //==========================================================
  // 	INITIAL VALUES
  //==========================================================

  // y
  for(i=0; i<workload; i++){
    read("../data/myocyte/y.txt", y[i][0], EQUATIONS, 1, 0);
  }

  // params
  for(i=0; i<workload; i++){
    read("../data/myocyte/params.txt", params[i], PARAMETERS, 1, 0);
  }

  auto time3 = std::chrono::steady_clock::now();

  //==========================================================
  //	EXECUTION
  //==========================================================

  for(i=0; i<workload; i++){

    status = solver(
        y[i],
        x[i],
        xmax,
        params[i],
        com,
        d_initvalu,
        d_finavalu,
        d_params,
        d_com);

    if(status !=0){
      printf("STATUS: %d\n", status);
    }
  }

  // print results to output.txt
  FILE * pFile;
  pFile = fopen ("output.txt","w");
  if (pFile==NULL)
  {
    fprintf (stderr, "ERROR: failed to open output.txt for writing.\n");
    return -1;
  }

  int k;
  for(i=0; i<workload; i++){
    fprintf(pFile, "WORKLOAD %d:\n", i);
    for(j=0; j<(xmax+1); j++){
      fprintf(pFile, "\tTIME %d:\n", j);
      for(k=0; k<EQUATIONS; k++){
        fprintf(pFile, "\t\ty[%d][%d][%d]=%10.7e\n", i, j, k, y[i][j][k]);
      }
    }
  }

  fclose (pFile);

  auto time4 = std::chrono::steady_clock::now();

  //========================================================
  //	DEALLOCATION
  //========================================================

  // y values
  for (i= 0; i< workload; i++){
    for (j= 0; j< (1+xmax); j++){
      free(y[i][j]);
    }
    free(y[i]);
  }
  free(y);

  // x values
  for (i= 0; i< workload; i++){
    free(x[i]);
  }
  free(x);

  // parameters
  for (i= 0; i< workload; i++){
    free(params[i]);
  }
  free(params);

  auto time5 = std::chrono::steady_clock::now();

  // com
  free(com);

  // GPU memory
  cudaFree(d_initvalu);
  cudaFree(d_finavalu);
  cudaFree(d_params);
  cudaFree(d_com);

  // DISPLAY TIMING

  auto etime1 = std::chrono::duration_cast<std::chrono::nanoseconds>(time1 - time0).count();
  auto etime2 = std::chrono::duration_cast<std::chrono::nanoseconds>(time2 - time1).count();
  auto etime3 = std::chrono::duration_cast<std::chrono::nanoseconds>(time3 - time2).count();
  auto etime4 = std::chrono::duration_cast<std::chrono::nanoseconds>(time4 - time3).count();
  auto etime5 = std::chrono::duration_cast<std::chrono::nanoseconds>(time5 - time4).count();
  auto etime6 = std::chrono::duration_cast<std::chrono::nanoseconds>(time5 - time0).count();

  printf("Time spent in different stages of the application:\n");
  printf("%.12f s, %.12f %% : SETUP VARIABLES\n", 
      etime1 * 1e-9, (float) (etime1) / (float) (etime6) * 100);
  printf("%.12f s, %.12f %% : ALLOCATE CPU MEMORY AND GPU MEMORY\n",
      etime2 * 1e-9, (float) (etime2) / (float) (etime6) * 100);
  printf("%.12f s, %.12f %% : READ DATA FROM FILES\n",
      etime3 * 1e-9, (float) (etime3) / (float) (etime6) * 100);
  printf("%.12f s, %.12f %% : RUN COMPUTATION\n",
      etime4 * 1e-9, (float) (etime4) / (float) (etime6) * 100);
  printf("%.12f s, %.12f %% : FREE MEMORY\n",
      etime5 * 1e-9, (float) (etime5) / (float) (etime6) * 100);
  printf("Total time:\n");
  printf("%.12f s\n", etime6 * 1e-9);

  return 0;
}


