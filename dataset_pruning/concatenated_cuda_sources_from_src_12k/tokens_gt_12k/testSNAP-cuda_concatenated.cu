================================================================================
PROGRAM: testSNAP-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: main.cu
// RELATIVE PATH: testSNAP-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

// ----------------------------------------------------------------------
// Copyright (2019) Sandia Corporation.
// Under the terms of Contract DE-AC04-94AL85000
// with Sandia Corporation, the U.S. Government
// retains certain rights in this software. This
// software is distributed under the Zero Clause
// BSD License
//
// TestSNAP - A prototype for the SNAP force kernel
// Version 0.0.2
// Main changes: Y array trick, memory compaction
//
// Original author: Aidan P. Thompson, athomps@sandia.gov
// http://www.cs.sandia.gov/~athomps, Sandia National Laboratories
//
// ----------------------------------------------------------------------
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <cuda.h>
#include "snap.h"
#include "utils.cu"

#if REFDATA_TWOJ == 14
#include "refdata_2J14_W.h"
#elif REFDATA_TWOJ == 8
#include "refdata_2J8_W.h"
#elif REFDATA_TWOJ == 4
#include "refdata_2J4_W.h"
#else
#include "refdata_2J2_W.h"
#endif


int nsteps = 1; // num of force evaluations

__global__ void reset_ulisttot(COMPLEX *ulisttot, const int ulisttot_size) 
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < ulisttot_size) ulisttot[i] = {0.0, 0.0};
}

__global__ void set_ulisttot(
    COMPLEX *__restrict__ ulisttot,
    const int*__restrict__ idxu_block, 
    const int num_atoms,
    const int twojmax,
    const double wself) 
{
  int natom = blockIdx.x * blockDim.x + threadIdx.x;
  if (natom < num_atoms) 
    for (int j = 0; j <= twojmax; j++) {
      int jju = idxu_block[j];
      for (int ma = 0; ma <= j; ma++) {
        ulisttot[INDEX_2D(natom, jju)] = { wself, 0.0 };
        jju += j + 2;
      }
    }
}

__global__ void update_ulisttot(
    const double*__restrict__ rij, 
    const double*__restrict__ rcutij,
    const double*__restrict__ wj, 
    const int*__restrict__ ulist_parity, 
    const int*__restrict__ idxu_block, 
    const double*__restrict__ rootpqarray, 
    COMPLEX *__restrict__ ulist, 
    COMPLEX *__restrict__ ulisttot, 
    const int num_atoms,
    const int num_nbor,
    const int switch_flag, 
    const int twojmax, 
    const int jdimpq)
{

  int natom = blockIdx.x * blockDim.x + threadIdx.x;
  int nbor = blockIdx.y * blockDim.y + threadIdx.y;

  if (natom < num_atoms && nbor < num_nbor) {
    double x = rij[ULIST_INDEX(natom, nbor, 0)];
    double y = rij[ULIST_INDEX(natom, nbor, 1)];
    double z = rij[ULIST_INDEX(natom, nbor, 2)];
    double rsq = x * x + y * y + z * z;
    double r = sqrt(rsq);

    double theta0 = (r - rmin0) * rfac0 * MY_PI / (rcutij[INDEX_2D(natom, nbor)] - rmin0);
    double z0 = r / tan(theta0);

    double rootpq;
    int jju, jjup;

    // compute Cayley-Klein parameters for unit quaternion

    double r0inv = 1.0 / sqrt(r * r + z0 * z0);
    double a_r = r0inv * z0;
    double a_i = -r0inv * z;
    double b_r = r0inv * y;
    double b_i = -r0inv * x;

    double sfac;

    sfac = compute_sfac(r, rcutij[INDEX_2D(natom, nbor)], switch_flag);
    sfac *= wj[INDEX_2D(natom, nbor)];

    // Recursion relations
    // VMK Section 4.8.2

    //   u[j,ma,mb] = Sqrt((j-ma)/(j-mb)) a* u[j-1,ma,mb]
    //               -Sqrt((ma)/(j-mb)) b* u[j-1,ma-1,mb]

    //   u[j,ma,mb] = Sqrt((j-ma)/(mb)) b u[j-1,ma,mb-1]
    //                Sqrt((ma)/(mb)) a u[j-1,ma-1,mb-1]

    // initialize first entry
    // initialize top row of each layer to zero
    ulist[ULIST_INDEX(natom, nbor, 0)].re = 1.0;
    ulist[ULIST_INDEX(natom, nbor, 0)].im = 0.0;

    // skip over right half of each uarray
    jju = 1;
    for (int j = 1; j <= twojmax; j++) {
      int deljju = j + 1;
      for (int mb = 0; 2 * mb <= j; mb++) {
        ulist[ULIST_INDEX(natom, nbor, jju)].re = 0.0;
        ulist[ULIST_INDEX(natom, nbor, jju)].im = 0.0;
        jju += deljju;
      }
      int ncolhalf = deljju / 2;
      jju += deljju * ncolhalf;
    }

    jju = 1;
    jjup = 0;
    for (int j = 1; j <= twojmax; j++) {
      int deljju = j + 1;
      int deljjup = j;
      int mb_max = (j + 1) / 2;
      int ma_max = j;
      int m_max = ma_max * mb_max;

      // fill in left side of matrix layer from previous layer
      for (int m_iter = 0; m_iter < m_max; ++m_iter) {
        int mb = m_iter / ma_max;
        int ma = m_iter % ma_max;
        double up_r = ulist[ULIST_INDEX(natom, nbor, jjup)].re;
        double up_i = ulist[ULIST_INDEX(natom, nbor, jjup)].im;

        rootpq = rootpqarray[ROOTPQ_INDEX(j - ma, j - mb)];
        ulist[ULIST_INDEX(natom, nbor, jju)].re += rootpq * (a_r * up_r + a_i * up_i);
        ulist[ULIST_INDEX(natom, nbor, jju)].im += rootpq * (a_r * up_i - a_i * up_r);

        rootpq = rootpqarray[ROOTPQ_INDEX(ma + 1, j - mb)];
        ulist[ULIST_INDEX(natom, nbor, jju+1)].re = -rootpq * (b_r * up_r + b_i * up_i);
        ulist[ULIST_INDEX(natom, nbor, jju+1)].im = -rootpq * (b_r * up_i - b_i * up_r);

        // assign middle column i.e. mb+1

        if (2 * (mb + 1) == j) {
          rootpq = rootpqarray[ROOTPQ_INDEX(j - ma, mb + 1)];
          ulist[ULIST_INDEX(natom, nbor, jju+deljju)].re += rootpq * (b_r * up_r - b_i * up_i);
          ulist[ULIST_INDEX(natom, nbor, jju+deljju)].im += rootpq * (b_r * up_i + b_i * up_r);

          rootpq = rootpqarray[ROOTPQ_INDEX(ma + 1, mb + 1)];
          ulist[ULIST_INDEX(natom, nbor, jju+deljju+1)].re = rootpq * (a_r * up_r - a_i * up_i);
          ulist[ULIST_INDEX(natom, nbor, jju+deljju+1)].im = rootpq * (a_r * up_i + a_i * up_r);
        }

        jju++;
        jjup++;

        if (ma == ma_max - 1)
          jju++;
      }

      // copy left side to right side with inversion symmetry VMK 4.4(2)
      // u[ma-j][mb-j] = (-1)^(ma-mb)*Conj([u[ma][mb])
      // dependence on idxu_block could be removed
      // renamed counters b/c can not modify jju, jjup
      int jjui = idxu_block[j];
      int jjuip = jjui + (j + 1) * (j + 1) - 1;
      for (int mb = 0; 2 * mb < j; mb++) {
        for (int ma = 0; ma <= j; ma++) {
          ulist[ULIST_INDEX(natom, nbor, jjuip)].re = ulist_parity[jjui] * ulist[ULIST_INDEX(natom, nbor, jjui)].re;
          ulist[ULIST_INDEX(natom, nbor, jjuip)].im = ulist_parity[jjui] * -ulist[ULIST_INDEX(natom, nbor, jjui)].im;
          jjui++;
          jjuip--;
        }
      }

      // skip middle and right half cols
      // b/c no longer using idxu_block
      if (j % 2 == 0)
        jju += deljju;
      int ncolhalf = deljju / 2;
      jju += deljju * ncolhalf;
      int ncolhalfp = deljjup / 2;
      jjup += deljjup * ncolhalfp;
    }

    sfac = compute_sfac(r, rcutij[INDEX_2D(natom, nbor)], switch_flag);
    sfac *= wj[INDEX_2D(natom, nbor)];

    for (int j = 0; j <= twojmax; j++) {
      int jju = idxu_block[j];
      for (int mb = 0; mb <= j; mb++)
        for (int ma = 0; ma <= j; ma++) {
          atomicAdd(&(ulisttot[INDEX_2D(natom, jju)].re), sfac * ulist[ULIST_INDEX(natom, nbor, jju)].re);
          atomicAdd(&(ulisttot[INDEX_2D(natom, jju)].im), sfac * ulist[ULIST_INDEX(natom, nbor, jju)].im);
          jju++;
        }
    }
  }
}

__global__ void reset_ylist(COMPLEX *ylist, const int ylist_size) 
{
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < ylist_size) ylist[i] = {0.0, 0.0};
}

__global__ void compute_yi (
    const int*__restrict__ idxz,
    const double*__restrict__ idxzbeta,
    const double*__restrict__ cglist,
    const int*__restrict__ idxcg_block,
    const int*__restrict__ idxu_block,
    const int*__restrict__ idxdu_block,
    const COMPLEX*__restrict__ ulisttot,
          COMPLEX*__restrict__ ylist,
    const int num_atoms,
    const int idxz_max,
    const int jdim) 
{
  int natom = blockIdx.x * blockDim.x + threadIdx.x;
  int jjz = blockIdx.y * blockDim.y + threadIdx.y;
  if (jjz < idxz_max && natom < num_atoms) {
    const int j1 = idxz[IDXZ_INDEX(jjz, 0)];
    const int j2 = idxz[IDXZ_INDEX(jjz, 1)];
    const int j = idxz[IDXZ_INDEX(jjz, 2)];
    const int ma1min = idxz[IDXZ_INDEX(jjz, 3)];
    const int ma2max = idxz[IDXZ_INDEX(jjz, 4)];
    const int na = idxz[IDXZ_INDEX(jjz, 5)];
    const int mb1min = idxz[IDXZ_INDEX(jjz, 6)];
    const int mb2max = idxz[IDXZ_INDEX(jjz, 7)];
    const int nb = idxz[IDXZ_INDEX(jjz, 8)];

    const double betaj = idxzbeta[jjz];

    const double* cgblock = cglist + idxcg_block[j1 + jdim*j2 + jdim*jdim*j];

    int mb = (2 * (mb1min + mb2max) - j1 - j2 + j) / 2;
    int ma = (2 * (ma1min + ma2max) - j1 - j2 + j) / 2;
    const int jjdu = idxdu_block[j] + (j + 1) * mb + ma;

    int jju1 = idxu_block[j1] + (j1 + 1) * mb1min;
    int jju2 = idxu_block[j2] + (j2 + 1) * mb2max;
    int icgb = mb1min * (j2 + 1) + mb2max;

    double ztmp_r = 0.0;
    double ztmp_i = 0.0;

    // loop over columns of u1 and corresponding
    // columns of u2 satisfying Clebsch-Gordan constraint
    //      2*mb-j = 2*mb1-j1 + 2*mb2-j2

    for (int ib = 0; ib < nb; ib++) {

      double suma1_r = 0.0;
      double suma1_i = 0.0;

      int ma1 = ma1min;
      int ma2 = ma2max;
      int icga = ma1min * (j2 + 1) + ma2max;

      // loop over elements of row u1[mb1] and corresponding elements
      // of row u2[mb2] satisfying Clebsch-Gordan constraint
      //      2*ma-j = 2*ma1-j1 + 2*ma2-j2

      for (int ia = 0; ia < na; ia++) {
        suma1_r += cgblock[icga] *
          (ulisttot[INDEX_2D(natom, jju1 + ma1)].re * ulisttot[INDEX_2D(natom, jju2 + ma2)].re -
           ulisttot[INDEX_2D(natom, jju1 + ma1)].im * ulisttot[INDEX_2D(natom, jju2 + ma2)].im);

        suma1_i += cgblock[icga] *
          (ulisttot[INDEX_2D(natom, jju1 + ma1)].re * ulisttot[INDEX_2D(natom, jju2 + ma2)].im +
           ulisttot[INDEX_2D(natom, jju1 + ma1)].im * ulisttot[INDEX_2D(natom, jju2 + ma2)].re);

        ma1++;
        ma2--;
        icga += j2;
      } // end loop over ia

      ztmp_r += cgblock[icgb] * suma1_r;
      ztmp_i += cgblock[icgb] * suma1_i;
      jju1 += j1 + 1;
      jju2 -= j2 + 1;
      icgb += j2;
    } // end loop over ib

    // apply z(j1,j2,j,ma,mb) to unique element of y(j)

    atomicAdd(&(ylist[INDEX_2D(natom, jjdu)].re), betaj * ztmp_r);
    atomicAdd(&(ylist[INDEX_2D(natom, jjdu)].im), betaj * ztmp_i);

  } // end jjz and natom loop
}

__global__ void compute_duidrj (
    const double *__restrict__ wj,
    const double *__restrict__ rij,
    const double *__restrict__ rcutij,
    const double*__restrict__ rootpqarray,
    const COMPLEX*__restrict__ ulist,
          COMPLEX*__restrict__ dulist,
    const int num_atoms,
    const int num_nbor,
    const int twojmax,
    const int idxdu_max,
    const int jdimpq,
    const int switch_flag)
{
  int natom = blockIdx.x * blockDim.x + threadIdx.x;
  int nbor = blockIdx.y * blockDim.y + threadIdx.y;
  if (natom < num_atoms && nbor < num_nbor) {
    double wj_in = wj[INDEX_2D(natom, nbor)];
    double rcut = rcutij[INDEX_2D(natom, nbor)];

    double x = rij[ULIST_INDEX(natom, nbor, 0)];
    double y = rij[ULIST_INDEX(natom, nbor, 1)];
    double z = rij[ULIST_INDEX(natom, nbor, 2)];
    double rsq = x * x + y * y + z * z;
    double r = sqrt(rsq);
    double rscale0 = rfac0 * MY_PI / (rcut - rmin0);
    double theta0 = (r - rmin0) * rscale0;
    double cs = cos(theta0);
    double sn = sin(theta0);
    double z0 = r * cs / sn;
    double dz0dr = z0 / r - (r * rscale0) * (rsq + z0 * z0) / rsq;

    compute_duarray(natom, nbor, num_atoms, num_nbor, 
        twojmax, idxdu_max, jdimpq, switch_flag,
        x, y, z, z0, r, dz0dr, wj_in, rcut,
        rootpqarray,
        ulist,
        dulist);
  }
}

__global__ void compute_deidrj(
    const int*__restrict__ idxdu_block,
    const COMPLEX*__restrict__ dulist,
    const COMPLEX*__restrict__ ylist,
    double*__restrict__ dedr,
    const int num_atoms,
    const int num_nbor,
    const int twojmax,
    const int idxdu_max)
{
  int natom = blockIdx.x * blockDim.x + threadIdx.x;
  int nbor = blockIdx.y * blockDim.y + threadIdx.y;
  if (natom < num_atoms && nbor < num_nbor) {
    for (int k = 0; k < 3; k++)
      dedr[ULIST_INDEX(natom, nbor, k)] = 0.0;

    for (int j = 0; j <= twojmax; j++) {
      int jjdu = idxdu_block[j];

      for (int mb = 0; 2 * mb < j; mb++)
        for (int ma = 0; ma <= j; ma++) {

          double jjjmambyarray_r = ylist[INDEX_2D(natom, jjdu)].re;
          double jjjmambyarray_i = ylist[INDEX_2D(natom, jjdu)].im;

          for (int k = 0; k < 3; k++)
            dedr[ULIST_INDEX(natom, nbor, k)] +=
              dulist[DULIST_INDEX(natom, nbor, jjdu, k)].re * jjjmambyarray_r +
              dulist[DULIST_INDEX(natom, nbor, jjdu, k)].im * jjjmambyarray_i;
          jjdu++;
        } // end loop over ma mb

      // For j even, handle middle column

      if (j % 2 == 0) {

        int mb = j / 2;
        for (int ma = 0; ma < mb; ma++) {
          double jjjmambyarray_r = ylist[INDEX_2D(natom, jjdu)].re;
          double jjjmambyarray_i = ylist[INDEX_2D(natom, jjdu)].im;

          for (int k = 0; k < 3; k++)
            dedr[ULIST_INDEX(natom, nbor, k)] +=
              dulist[DULIST_INDEX(natom, nbor, jjdu, k)].re * jjjmambyarray_r +
              dulist[DULIST_INDEX(natom, nbor, jjdu, k)].im * jjjmambyarray_i;
          jjdu++;
        }

        double jjjmambyarray_r = ylist[INDEX_2D(natom, jjdu)].re;
        double jjjmambyarray_i = ylist[INDEX_2D(natom, jjdu)].im;

        for (int k = 0; k < 3; k++)
          dedr[ULIST_INDEX(natom, nbor, k)] +=
            (dulist[DULIST_INDEX(natom, nbor, jjdu, k)].re * jjjmambyarray_r +
             dulist[DULIST_INDEX(natom, nbor, jjdu, k)].im * jjjmambyarray_i) *
            0.5;
        jjdu++;

      } // end if jeven

    } // end loop over j

    for (int k = 0; k < 3; k++)
      dedr[ULIST_INDEX(natom, nbor, k)] *= 2.0;
  }
}

int main(int argc, char* argv[])
{
  options(argc, argv);

  const int switch_flag = 1;     // SNAP parameter

  // record timings of individual routines
  double elapsed_ui = 0.0, 
         elapsed_yi = 0.0, 
         elapsed_duidrj = 0.0,
         elapsed_deidrj = 0.0;

  const int ninside = refdata.ninside;
  const int ncoeff = refdata.ncoeff;
  const int nlocal = refdata.nlocal;
  const int nghost = refdata.nghost;
  const int ntotal = nlocal + nghost;
  const int twojmax = refdata.twojmax;
  const double rcutfac = refdata.rcutfac;

  const double wself = 1.0;
  const int num_atoms = nlocal; 
  const int num_nbor = ninside; 

  //coeffi = memory->grow(coeffi, ncoeff + 1, "coeffi");
  double* coeffi = (double*) malloc (sizeof(double) * (ncoeff+1));

  for (int icoeff = 0; icoeff < ncoeff + 1; icoeff++)
    coeffi[icoeff] = refdata.coeff[icoeff];

  double* beta = coeffi + 1;

  // build index list
  const int jdim = twojmax + 1;

  // index list for cglist

  int *idxcg_block = (int*) malloc(sizeof(int) * jdim * jdim * jdim);

  int idxcg_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2) {
        idxcg_block[j1 + j2 *jdim + jdim*jdim*j] = idxcg_count;
        for (int m1 = 0; m1 <= j1; m1++)
          for (int m2 = 0; m2 <= j2; m2++)
            idxcg_count++;
      }
  const int idxcg_max = idxcg_count;

  // index list for uarray
  // need to include both halves
  // **** only place rightside is used is in compute_yi() ***

  int* idxu_block = (int*) malloc (sizeof(int) * jdim);
  int idxu_count = 0;

  for (int j = 0; j <= twojmax; j++) {
    idxu_block[j] = idxu_count;
    for (int mb = 0; mb <= j; mb++)
      for (int ma = 0; ma <= j; ma++)
        idxu_count++;
  }
  const int idxu_max = idxu_count;

  // parity list for uarray inversion symmetry
  // parity +1: u[ma-j][mb-j] = +Conj([u[ma][mb])
  // parity -1: u[ma-j][mb-j] = -Conj([u[ma][mb])

  // ulist_parity.resize(idxu_max);
  int* ulist_parity = (int*) malloc (sizeof(int) * idxu_max);
  idxu_count = 0;
  for (int j = 0; j <= twojmax; j++) {
    int mbpar = 1;
    for (int mb = 0; mb <= j; mb++) {
      int mapar = mbpar;
      for (int ma = 0; ma <= j; ma++) {
        ulist_parity[idxu_count] = mapar;
        mapar = -mapar;
        idxu_count++;
      }
      mbpar = -mbpar;
    }
  }

  // index list for duarray, yarray
  // only include left half
  // NOTE: idxdu indicates lefthalf only
  //       idxu indicates both halves

  int* idxdu_block = (int*) malloc (sizeof(int) * jdim);
  int idxdu_count = 0;

  for (int j = 0; j <= twojmax; j++) {
    idxdu_block[j] = idxdu_count;
    for (int mb = 0; 2 * mb <= j; mb++)
      for (int ma = 0; ma <= j; ma++)
        idxdu_count++;
  }
  const int idxdu_max = idxdu_count;

  // index list for beta and B

  int idxb_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2)
        if (j >= j1)
          idxb_count++;

  const int idxb_max = idxb_count;
  SNA_BINDICES* idxb = (SNA_BINDICES*) malloc (sizeof(SNA_BINDICES) * idxb_max);

  idxb_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2)
        if (j >= j1) {
          idxb[idxb_count].j1 = j1;
          idxb[idxb_count].j2 = j2;
          idxb[idxb_count].j = j;
          idxb_count++;
        }

  // reverse index list for beta and b

  int* idxb_block = (int*) malloc (sizeof(int) * jdim * jdim * jdim);
  idxb_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2) {
        if (j < j1)
          continue;
        idxb_block[j1*jdim*jdim+j2*jdim+j] = idxb_count;
        idxb_count++;
      }


  // index list for zlist

  int idxz_count = 0;

  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2)
        for (int mb = 0; 2 * mb <= j; mb++)
          for (int ma = 0; ma <= j; ma++)
            idxz_count++;

  const int idxz_max = idxz_count;
  //idxz.resize(idxz_max, 9);
  int* idxz = (int*) malloc (sizeof(int) * idxz_max * 9);

  //idxzbeta.resize(idxz_max);
  double* idxzbeta = (double*) malloc (sizeof(double) * idxz_max);

  //memory->create(idxz_block, jdim, jdim, jdim, "sna:idxz_block");
  int* idxz_block = (int*) malloc (sizeof(int) * jdim * jdim * jdim);

  idxz_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2) {
        idxz_block[j1*jdim*jdim+j2*jdim+j] = idxz_count;

        // find right beta[jjb] entries
        // multiply and divide by j+1 factors
        // account for multiplicity of 1, 2, or 3
        // this should not be computed here

        double betaj;
        if (j >= j1) {
          const int jjb = idxb_block[j1*jdim*jdim+j2*jdim+j];
          if (j1 == j) {
            if (j2 == j) {
              betaj = 3 * beta[jjb];
            }
            else {
              betaj = 2 * beta[jjb];
            }
          } else {
            betaj = beta[jjb];
          }
        } else if (j >= j2) {
          const int jjb = idxb_block[j*jdim*jdim+j2*jdim+j1];
          if (j2 == j) {
            betaj = 2 * beta[jjb] * (j1 + 1) / (j + 1.0);
          }
          else {
            betaj = beta[jjb] * (j1 + 1) / (j + 1.0);
          }
        } else {
          const int jjb = idxb_block[j2*jdim*jdim+j*jdim+j1];
          betaj = beta[jjb] * (j1 + 1) / (j + 1.0);
        }

        for (int mb = 0; 2 * mb <= j; mb++)
          for (int ma = 0; ma <= j; ma++) {

            idxz[IDXZ_INDEX(idxz_count, 0)] = j1;
            idxz[IDXZ_INDEX(idxz_count, 1)] = j2;
            idxz[IDXZ_INDEX(idxz_count, 2)] = j;

            int ma1min = MAX(0, (2 * ma - j - j2 + j1) / 2);
            idxz[IDXZ_INDEX(idxz_count, 3)] = ma1min;
            idxz[IDXZ_INDEX(idxz_count, 4)] = (2 * ma - j - (2 * ma1min - j1) + j2) / 2;
            idxz[IDXZ_INDEX(idxz_count, 5)] =
              MIN(j1, (2 * ma - j + j2 + j1) / 2) - ma1min + 1;

            int mb1min = MAX(0, (2 * mb - j - j2 + j1) / 2);
            idxz[IDXZ_INDEX(idxz_count, 6)] = mb1min;
            idxz[IDXZ_INDEX(idxz_count, 7)] = (2 * mb - j - (2 * mb1min - j1) + j2) / 2;
            idxz[IDXZ_INDEX(idxz_count, 8)] =
              MIN(j1, (2 * mb - j + j2 + j1) / 2) - mb1min + 1;

            idxzbeta[idxz_count] = betaj;

            idxz_count++;
          }
      }
  // omit beta0 from beta vector


  if (compute_ncoeff(twojmax) != ncoeff) {
    printf("ERROR: ncoeff from SNA does not match reference data\n");
    exit(1);
  }

  //snaptr->grow_rij(ninside);

  double *rij    = (double*) malloc(sizeof(double) * (num_atoms * num_nbor * 3));
  double *inside = (double*) malloc(sizeof(double) * (num_atoms * num_nbor));
  double *wj     = (double*) malloc(sizeof(double) * (num_atoms * num_nbor));
  double *rcutij = (double*) malloc(sizeof(double) * (num_atoms * num_nbor));

  const int jdimpq = twojmax + 2;
  double* rootpqarray = (double*) malloc(sizeof(double) * jdimpq * jdimpq);
  double* cglist = (double*) malloc (sizeof(double) * idxcg_max);
  double* dedr = (double*) malloc (sizeof(double) * num_atoms * num_nbor * 3); 

  COMPLEX* ulist = (COMPLEX*) malloc (sizeof(COMPLEX) * num_atoms * num_nbor * idxu_max); 
  COMPLEX* ylist = (COMPLEX*) malloc (sizeof(COMPLEX) * num_atoms * idxdu_max);
  COMPLEX* ulisttot = (COMPLEX*) malloc (sizeof(COMPLEX) * num_atoms * idxu_max);
  COMPLEX* dulist = (COMPLEX*) malloc (sizeof(COMPLEX) * num_atoms * num_nbor * 3 * idxdu_max);

  // init rootpqarray
  for (int p = 1; p <= twojmax; p++)
    for (int q = 1; q <= twojmax; q++)
      rootpqarray[ROOTPQ_INDEX(p, q)] = sqrt(static_cast<double>(p) / q);

  // init_clebsch_gordan()
  double sum, dcg, sfaccg;
  int m, aa2, bb2, cc2;
  int ifac;

  idxcg_count = 0;
  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2) {
        for (int m1 = 0; m1 <= j1; m1++) {
          aa2 = 2 * m1 - j1;

          for (int m2 = 0; m2 <= j2; m2++) {

            // -c <= cc <= c

            bb2 = 2 * m2 - j2;
            m = (aa2 + bb2 + j) / 2;

            if (m < 0 || m > j) {
              cglist[idxcg_count] = 0.0;
              idxcg_count++;
              continue;
            }

            sum = 0.0;

            for (int z = MAX(0, MAX(-(j - j2 + aa2) / 2, -(j - j1 - bb2) / 2));
                z <=
                MIN((j1 + j2 - j) / 2, MIN((j1 - aa2) / 2, (j2 + bb2) / 2));
                z++) {
              ifac = z % 2 ? -1 : 1;
              sum += ifac / (factorial(z) * factorial((j1 + j2 - j) / 2 - z) *
                  factorial((j1 - aa2) / 2 - z) *
                  factorial((j2 + bb2) / 2 - z) *
                  factorial((j - j2 + aa2) / 2 + z) *
                  factorial((j - j1 - bb2) / 2 + z));
            }

            cc2 = 2 * m - j;
            dcg = deltacg(j1, j2, j);
            sfaccg = sqrt(
                factorial((j1 + aa2) / 2) * factorial((j1 - aa2) / 2) *
                factorial((j2 + bb2) / 2) * factorial((j2 - bb2) / 2) *
                factorial((j + cc2) / 2) * factorial((j - cc2) / 2) * (j + 1));

            cglist[idxcg_count] = sum * dcg * sfaccg;
            idxcg_count++;
          }
        }
      }

  double* f = (double*) malloc (sizeof(double) * ntotal * 3);

  // initialize error tally
  double sumsqferr = 0.0;

  int* d_idxu_block;
  cudaMalloc((void**)&d_idxu_block, sizeof(int)*jdim);
  cudaMemcpy(d_idxu_block, idxu_block, sizeof(int)*jdim, cudaMemcpyHostToDevice);

  int* d_ulist_parity;
  cudaMalloc((void**)&d_ulist_parity, sizeof(int)*idxu_max);
  cudaMemcpy(d_ulist_parity, ulist_parity, sizeof(int)*idxu_max, cudaMemcpyHostToDevice);

  double* d_rootpqarray;
  cudaMalloc((void**)&d_rootpqarray, sizeof(double)*jdimpq*jdimpq);
  cudaMemcpy(d_rootpqarray, rootpqarray, sizeof(double)*jdimpq*jdimpq, cudaMemcpyHostToDevice); 

  int* d_idxz;
  cudaMalloc((void**)&d_idxz, sizeof(int)*idxz_max*9);
  cudaMemcpy(d_idxz, idxz, sizeof(int)*idxz_max*9, cudaMemcpyHostToDevice);

  double* d_idxzbeta;
  cudaMalloc((void**)&d_idxzbeta, sizeof(double)*idxz_max);
  cudaMemcpy(d_idxzbeta, idxzbeta, sizeof(double)*idxz_max, cudaMemcpyHostToDevice);

  int* d_idxcg_block;
  cudaMalloc((void**)&d_idxcg_block, sizeof(int)*jdim*jdim*jdim);
  cudaMemcpy(d_idxcg_block, idxcg_block, sizeof(int)*jdim*jdim*jdim, cudaMemcpyHostToDevice);

  int* d_idxdu_block;
  cudaMalloc((void**)&d_idxdu_block, sizeof(int)*jdim);
  cudaMemcpy(d_idxdu_block, idxdu_block, sizeof(int)*jdim, cudaMemcpyHostToDevice);

  double* d_cglist;
  cudaMalloc((void**)&d_cglist, sizeof(double)*idxcg_max);
  cudaMemcpy(d_cglist, cglist, sizeof(double)*idxcg_max, cudaMemcpyHostToDevice);

  COMPLEX* d_dulist;
  cudaMalloc((void**)&d_dulist, sizeof(COMPLEX)*num_atoms*num_nbor*3*idxdu_max);
  cudaMemcpy(d_dulist, dulist, sizeof(COMPLEX)*num_atoms*num_nbor*3*idxdu_max, cudaMemcpyHostToDevice);

  COMPLEX* d_ulist;
  cudaMalloc((void**)&d_ulist, sizeof(COMPLEX)*num_atoms*num_nbor*idxu_max);
  cudaMemcpy(d_ulist, ulist, sizeof(COMPLEX)*num_atoms*num_nbor*idxu_max, cudaMemcpyHostToDevice);

  double* d_dedr;
  cudaMalloc((void**)&d_dedr, sizeof(double)*num_atoms*num_nbor*3);
  cudaMemcpy(d_dedr, dedr, sizeof(double)*num_atoms*num_nbor*3, cudaMemcpyHostToDevice);

  COMPLEX* d_ulisttot;
  cudaMalloc((void**)&d_ulisttot, sizeof(COMPLEX)*num_atoms*idxu_max);

  COMPLEX* d_ylist;
  cudaMalloc((void**)&d_ylist, sizeof(COMPLEX)*num_atoms*idxdu_max);

  double *d_rij;
  cudaMalloc((void**)&d_rij, sizeof(double)*num_atoms*num_nbor*3);

  double *d_rcutij;
  cudaMalloc((void**)&d_rcutij, sizeof(double)*num_atoms*num_nbor);

  double *d_wj;
  cudaMalloc((void**)&d_wj, sizeof(double)*num_atoms*num_nbor);


  // loop over steps

  auto begin = myclock::now();

  for (int istep = 0; istep < nsteps; istep++) {

    time_point<system_clock> start, end;
    duration<double> elapsed;

    for (int j = 0; j < ntotal * 3; j++) {
      f[j] = 0.0;
    }

    int jt = 0, jjt = 0;
    for (int natom = 0; natom < num_atoms; natom++) {
      for (int nbor = 0; nbor < num_nbor; nbor++) {
        // n1 = num_atoms, n2 = num_nbor, n3 = 3
        rij[ULIST_INDEX(natom, nbor, 0)] = refdata.rij[jt++];
        rij[ULIST_INDEX(natom, nbor, 1)] = refdata.rij[jt++];
        rij[ULIST_INDEX(natom, nbor, 2)] = refdata.rij[jt++];
        inside[INDEX_2D(natom, nbor)] = refdata.jlist[jjt++];
        wj[INDEX_2D(natom, nbor)] = 1.0;
        rcutij[INDEX_2D(natom, nbor)] = rcutfac;
      }
    }

    cudaMemcpy(d_rij, rij, sizeof(double)*num_atoms*num_nbor*3, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rcutij, rcutij, sizeof(double)*num_atoms*num_nbor, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wj, wj, sizeof(double)*num_atoms*num_nbor, cudaMemcpyHostToDevice);

    // compute_ui
    start = system_clock::now();
    // compute_ui();
    // utot(j,ma,mb) = 0 for all j,ma,ma
    // utot(j,ma,ma) = 1 for all j,ma
    // for j in neighbors of i:
    //   compute r0 = (x,y,z,z0)
    //   utot(j,ma,mb) += u(r0;j,ma,mb) for all j,ma,mb

    dim3 grid_k1 ((num_atoms*idxu_max+255)/256);
    dim3 block_k1 (256);
    reset_ulisttot<<<grid_k1, block_k1>>>(d_ulisttot, num_atoms*idxu_max);


    dim3 grid_k2 ((num_atoms+255)/256);
    dim3 block_k2 (256);
    set_ulisttot<<<grid_k2, block_k2>>>(d_ulisttot, d_idxu_block, num_atoms, twojmax, wself);


    dim3 grid_k3 ((num_atoms+15)/16, (num_nbor+15)/16);
    dim3 block_k3 (16, 16);

    update_ulisttot<<<grid_k3, block_k3>>>(
        d_rij, 
        d_rcutij,
        d_wj,
        d_ulist_parity,
        d_idxu_block,
        d_rootpqarray,
        d_ulist,
        d_ulisttot,
        num_atoms,
        num_nbor,
        switch_flag,
        twojmax,
        jdimpq);

    cudaDeviceSynchronize();
    end = system_clock::now();
    elapsed = end - start;
    elapsed_ui += elapsed.count();

    start = system_clock::now();

    // Initialize ylist elements to zeros
    dim3 grid_k4 ((num_atoms*idxdu_max+255)/256);
    dim3 block_k4 (256);

    reset_ylist<<<grid_k4, block_k4>>>(d_ylist, num_atoms*idxdu_max);

    dim3 grid_k5 ((num_atoms+15)/16, (idxz_max+15)/16);
    dim3 block_k5 (16, 16);

    compute_yi<<<grid_k5, block_k5>>>(
        d_idxz,
        d_idxzbeta,
        d_cglist,
        d_idxcg_block,
        d_idxu_block,
        d_idxdu_block,
        d_ulisttot,
        d_ylist,
        num_atoms,
        idxz_max,
        jdim);

    cudaDeviceSynchronize();
    end = system_clock::now();
    elapsed = end - start;
    elapsed_yi += elapsed.count();

    // compute_duidrj
    start = system_clock::now();

    dim3 grid_k6 ((num_atoms+15)/16, (num_nbor+15)/16);
    dim3 block_k6 (16, 16);
    compute_duidrj<<<grid_k6, block_k6>>>(
        d_wj,
        d_rij,
        d_rcutij,
        d_rootpqarray,
        d_ulist,
        d_dulist,
        num_atoms,
        num_nbor,
        twojmax,
        idxdu_max,
        jdimpq,
        switch_flag);

    cudaDeviceSynchronize();
    end = system_clock::now();
    elapsed = end - start;
    elapsed_duidrj += elapsed.count();

    start = system_clock::now();

    // compute_deidrj();
    dim3 grid_k7 ((num_atoms+15)/16, (num_nbor+15)/16);
    dim3 block_k7 (16, 16);

    compute_deidrj<<<grid_k7, block_k7>>>( 
        d_idxdu_block,
        d_dulist,
        d_ylist,
        d_dedr,
        num_atoms,
        num_nbor,
        twojmax,
        idxdu_max);

    cudaDeviceSynchronize();
    end = system_clock::now();
    elapsed = end - start;
    elapsed_deidrj += elapsed.count();

    cudaMemcpy(dedr, d_dedr, sizeof(double)*num_atoms*num_nbor*3, cudaMemcpyDeviceToHost);

    // Compute forces and error
    //compute_forces(snaptr);
    for (int natom = 0; natom < num_atoms; natom++) {
      for (int nbor = 0; nbor < num_nbor; nbor++) {
        int j = inside[INDEX_2D(natom, nbor)];
        f[F_INDEX(natom, 0)] += dedr[ULIST_INDEX(natom, nbor, 0)];
        f[F_INDEX(natom, 1)] += dedr[ULIST_INDEX(natom, nbor, 1)];
        f[F_INDEX(natom, 2)] += dedr[ULIST_INDEX(natom, nbor, 2)];
        f[F_INDEX(j, 0)] -= dedr[ULIST_INDEX(natom, nbor, 0)];
        f[F_INDEX(j, 1)] -= dedr[ULIST_INDEX(natom, nbor, 1)];
        f[F_INDEX(j, 2)] -= dedr[ULIST_INDEX(natom, nbor, 2)];

      } // loop over neighbor forces
    }   // loop over atoms
    //    compute_error(snaptr);
    jt = 0;
    for (int j = 0; j < ntotal; j++) {
      double ferrx = f[F_INDEX(j, 0)] - refdata.fj[jt++];
      double ferry = f[F_INDEX(j, 1)] - refdata.fj[jt++];
      double ferrz = f[F_INDEX(j, 2)] - refdata.fj[jt++];
      sumsqferr += ferrx * ferrx + ferry * ferry + ferrz * ferrz;
    }
  }
  auto stop = myclock::now();
  myduration elapsed = stop - begin;
  double duration = elapsed.count(); 

  printf("-----------------------\n");
  printf("Summary of TestSNAP run\n");
  printf("-----------------------\n");
  printf("natoms = %d \n", nlocal);
  printf("nghostatoms = %d \n", nghost);
  printf("nsteps = %d \n", nsteps);
  printf("nneighs = %d \n", ninside);
  printf("twojmax = %d \n", twojmax);
  printf("duration = %g [sec]\n", duration);

  // step time includes host, device, and host-data transfer time
  double ktime = elapsed_ui + elapsed_yi + elapsed_duidrj + elapsed_deidrj;
  printf("step time = %g [msec/step]\n", 1000.0 * duration / nsteps);
  printf("\n Individual kernel timings for each step\n");
  printf("   compute_ui = %g [msec/step]\n", 1000.0 * elapsed_ui / nsteps);
  printf("   compute_yi = %g [msec/step]\n", 1000.0 * elapsed_yi / nsteps);
  printf("   compute_duidrj = %g [msec/step]\n", 1000.0 * elapsed_duidrj / nsteps);
  printf("   compute_deidrj = %g [msec/step]\n", 1000.0 * elapsed_deidrj / nsteps);
  printf("   Total kernel time = %g [msec/step]\n", 1000.0 * ktime / nsteps);
  printf("   Percentage of step time = %g%%\n\n", ktime / duration * 100.0);
  printf("grind time = %g [msec/atom-step]\n", 1000.0 * duration / (nlocal * nsteps));
  printf("RMS |Fj| deviation %g [eV/A]\n", sqrt(sumsqferr / (ntotal * nsteps)));

  cudaFree(d_idxu_block);
  cudaFree(d_ulist_parity);
  cudaFree(d_rootpqarray);
  cudaFree(d_idxz);
  cudaFree(d_idxzbeta);
  cudaFree(d_idxcg_block);
  cudaFree(d_idxdu_block);
  cudaFree(d_cglist);
  cudaFree(d_dulist);
  cudaFree(d_ulist);
  cudaFree(d_dedr);
  cudaFree(d_ulisttot);
  cudaFree(d_ylist);
  cudaFree(d_rij);
  cudaFree(d_rcutij);
  cudaFree(d_wj);

  free(coeffi);
  free(idxcg_block);
  free(idxu_block);
  free(ulist_parity);
  free(idxdu_block);
  free(idxb);
  free(idxb_block);
  free(idxz);
  free(idxzbeta);
  free(idxz_block);
  free(rij);
  free(inside);
  free(wj);
  free(rcutij);
  free(rootpqarray);
  free(cglist);
  free(dedr);
  free(ulist);
  free(ylist);
  free(ulisttot);
  free(dulist);
  free(f);

  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: snap.h
// RELATIVE PATH: testSNAP-cuda/snap.h
////////////////////////////////////////////////////////////////////////////////


#ifndef SNAP_H
#define SNAP_H

#include <chrono>

extern int nsteps;

using namespace std::chrono;
typedef high_resolution_clock myclock;
typedef duration<float> myduration;


// Complex type structure
typedef struct
{
  double re;
  double im;
} COMPLEX;

typedef struct 
{
  int j1; 
  int j2;
  int j;
} SNA_BINDICES;

double factorial(int);
double deltacg(int, int, int);
int compute_ncoeff(int twojmax);
void options(int argc, char* argv[]);
inline double elapsedTime(timeval start_time, timeval end_time);

__device__
double compute_sfac(double, double, int);
__device__
double compute_dsfac(double, double, int);
__device__
void compute_duarray(
    const int natom,
    const int nbor,
    const int num_atoms,
    const int num_nbor,
    const int twojmax,
    const int idxdu_max,
    const int jdimpq,
    const int switch_flag,
    const double x,
    const double y,
    const double z,
    const double z0,
    const double r,
    const double dz0dr,
    const double wj_in,
    const double rcut,
    const double* rootpqarray,
    const COMPLEX* ulist,
    COMPLEX* dulist);

#define MIN(A, B) ((A) < (B) ? (A) : (B))
#define MAX(A, B) ((A) > (B) ? (A) : (B))
#define MY_PI  3.14159265358979323846
#define nmaxfactorial 167
#define rfac0  0.99363
#define rmin0  0.0

#define  DULIST_INDEX(a, b, c, d) \
  ((a) + num_atoms * (b) + num_atoms * num_nbor * (c) + num_atoms * num_nbor * idxdu_max * (d))

#define  ULIST_INDEX(a, b, c) \
  ((a) + num_atoms * (b) + num_atoms * num_nbor * (c))

#define ROOTPQ_INDEX(a, b) ((a) + jdimpq * (b))

#define  INDEX_2D(a, b) ((a) + num_atoms * (b))

#define  F_INDEX(a, b) ((a) + ntotal * (b))

#define  IDXZ_INDEX(a, b) ((a) + idxz_max * (b))


#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: utils.cu
// RELATIVE PATH: testSNAP-cuda/utils.cu
////////////////////////////////////////////////////////////////////////////////

// ----------------------------------------------------------------------
// Copyright (2019) Sandia Corporation.
// Under the terms of Contract DE-AC04-94AL85000
// with Sandia Corporation, the U.S. Government
// retains certain rights in this software. This
// software is distributed under the Zero Clause
// BSD License
//
// TestSNAP - A prototype for the SNAP force kernel
// Version 0.0.2
// Main changes: Y array trick, memory compaction
//
// Original author: Aidan P. Thompson, athomps@sandia.gov
// http://www.cs.sandia.gov/~athomps, Sandia National Laboratories
//
// ----------------------------------------------------------------------

/* ----------------------------------------------------------------------

   this implementation is based on the method outlined
   in Bartok[1], using formulae from VMK[2].

   for the Clebsch-Gordan coefficients, we
   convert the VMK half-integral labels
   a, b, c, alpha, beta, gamma
   to array offsets j1, j2, j, m1, m2, m
   using the following relations:

   j1 = 2*a
   j2 = 2*b
   j =  2*c

   m1 = alpha+a      2*alpha = 2*m1 - j1
   m2 = beta+b    or 2*beta = 2*m2 - j2
   m =  gamma+c      2*gamma = 2*m - j

   in this way:

   -a <= alpha <= a
   -b <= beta <= b
   -c <= gamma <= c

   becomes:

   0 <= m1 <= j1
   0 <= m2 <= j2
   0 <= m <= j

   and the requirement that
   a+b+c be integral implies that
   j1+j2+j must be even.
   The requirement that:

   gamma = alpha+beta

   becomes:

   2*m - j = 2*m1 - j1 + 2*m2 - j2

   Similarly, for the Wigner U-functions U(J,m,m') we
   convert the half-integral labels J,m,m' to
   array offsets j,ma,mb:

   j = 2*J
   ma = J+m
   mb = J+m'

   so that:

   0 <= j <= 2*Jmax
   0 <= ma, mb <= j.

   For the bispectrum components B(J1,J2,J) we convert to:

   j1 = 2*J1
   j2 = 2*J2
   j = 2*J

   and the requirement:

   |J1-J2| <= J <= J1+J2, for j1+j2+j integral

   becomes:

   |j1-j2| <= j <= j1+j2, for j1+j2+j even integer

   or

   j = |j1-j2|, |j1-j2|+2,...,j1+j2-2,j1+j2

   [1] Albert Bartok-Partay, "Gaussian Approximation..."
   Doctoral Thesis, Cambrindge University, (2009)

   [2] D. A. Varshalovich, A. N. Moskalev, and V. K. Khersonskii,
   "Quantum Theory of Angular Momentum," World Scientific (1988)

------------------------------------------------------------------------- */



/* ----------------------------------------------------------------------
   factorial n table, size SNA::nmaxfactorial+1
------------------------------------------------------------------------- */

const double nfac_table[] = {
  1,
  1,
  2,
  6,
  24,
  120,
  720,
  5040,
  40320,
  362880,
  3628800,
  39916800,
  479001600,
  6227020800,
  87178291200,
  1307674368000,
  20922789888000,
  355687428096000,
  6.402373705728e+15,
  1.21645100408832e+17,
  2.43290200817664e+18,
  5.10909421717094e+19,
  1.12400072777761e+21,
  2.5852016738885e+22,
  6.20448401733239e+23,
  1.5511210043331e+25,
  4.03291461126606e+26,
  1.08888694504184e+28,
  3.04888344611714e+29,
  8.8417619937397e+30,
  2.65252859812191e+32,
  8.22283865417792e+33,
  2.63130836933694e+35,
  8.68331761881189e+36,
  2.95232799039604e+38,
  1.03331479663861e+40,
  3.71993326789901e+41,
  1.37637530912263e+43,
  5.23022617466601e+44,
  2.03978820811974e+46, // nmaxfactorial = 39
};

/* ----------------------------------------------------------------------
   the function delta given by VMK Eq. 8.2(1)
------------------------------------------------------------------------- */

double deltacg(int j1, int j2, int j)
{
  double sfaccg = factorial((j1 + j2 + j) / 2 + 1);
  return sqrt(factorial((j1 + j2 - j) / 2) * factorial((j1 - j2 + j) / 2) *
              factorial((-j1 + j2 + j) / 2) / sfaccg);
}

/* ----------------------------------------------------------------------
   assign Clebsch-Gordan coefficients using
   the quasi-binomial formula VMK 8.2.1(3)
------------------------------------------------------------------------- */


/* ----------------------------------------------------------------------
   pre-compute table of sqrt[p/m2], p, q = 1,twojmax
   the p = 0, q = 0 entries are allocated and skipped for convenience.
   a second table is computed with +/-1 parity factor
------------------------------------------------------------------------- */


/* ---------------------------------------------------------------------- */

int compute_ncoeff(int twojmax)
{
  int ncount;

  ncount = 0;

  for (int j1 = 0; j1 <= twojmax; j1++)
    for (int j2 = 0; j2 <= j1; j2++)
      for (int j = abs(j1 - j2); j <= MIN(twojmax, j1 + j2); j += 2)
        if (j >= j1)
          ncount++;

  return ncount;
}

/* ---------------------------------------------------------------------- */
__device__
double compute_sfac(double r, double rcut, const int switch_flag)
{
  if (switch_flag == 0)
    return 1.0;
  if (switch_flag == 1) {
    if (r <= rmin0)
      return 1.0;
    else if (r > rcut)
      return 0.0;
    else {
      double rcutfac = MY_PI / (rcut - rmin0);
      return 0.5 * (cos((r - rmin0) * rcutfac) + 1.0);
    }
  }
  return 0.0;
}

/* ---------------------------------------------------------------------- */
__device__
double compute_dsfac(double r, double rcut, const int switch_flag)
{
  if (switch_flag == 0)
    return 0.0;
  if (switch_flag == 1) {
    if (r <= rmin0)
      return 0.0;
    else if (r > rcut)
      return 0.0;
    else {
      double rcutfac = MY_PI / (rcut - rmin0);
      return -0.5 * sin((r - rmin0) * rcutfac) * rcutfac;
    }
  }
  return 0.0;
}

__device__
void compute_duarray(const int natom,
                     const int nbor,
                     const int num_atoms,
                     const int num_nbor,
                     const int twojmax,
                     const int idxdu_max,
                     const int jdimpq,
                     const int switch_flag,
                     const double x,
                     const double y,
                     const double z,
                     const double z0,
                     const double r,
                     const double dz0dr,
                     const double wj_in,
                     const double rcut,
                     const double* rootpqarray,
                     const COMPLEX* ulist,
                     COMPLEX* dulist)
{
  double r0inv;
  double a_r, a_i, b_r, b_i;
  double da_r[3], da_i[3], db_r[3], db_i[3];
  double dz0[3], dr0inv[3], dr0invdr;
  double rootpq;
  int jju, jjup, jjdu, jjdup;

  double rinv = 1.0 / r;
  double ux = x * rinv;
  double uy = y * rinv;
  double uz = z * rinv;

  r0inv = 1.0 / sqrt(r * r + z0 * z0);
  a_r = z0 * r0inv;
  a_i = -z * r0inv;
  b_r = y * r0inv;
  b_i = -x * r0inv;

  dr0invdr = -pow(r0inv, 3.0) * (r + z0 * dz0dr);

  dr0inv[0] = dr0invdr * ux;
  dr0inv[1] = dr0invdr * uy;
  dr0inv[2] = dr0invdr * uz;

  dz0[0] = dz0dr * ux;
  dz0[1] = dz0dr * uy;
  dz0[2] = dz0dr * uz;

  for (int k = 0; k < 3; k++) {
    da_r[k] = dz0[k] * r0inv + z0 * dr0inv[k];
    da_i[k] = -z * dr0inv[k];
  }

  da_i[2] += -r0inv;

  for (int k = 0; k < 3; k++) {
    db_r[k] = y * dr0inv[k];
    db_i[k] = -x * dr0inv[k];
  }

  db_i[0] += -r0inv;
  db_r[1] += r0inv;

  for (int k = 0; k < 3; ++k)
    dulist[DULIST_INDEX(natom, nbor, 0, k)] = { 0.0, 0.0 };

  jju = 1;
  jjdu = 1;
  for (int j = 1; j <= twojmax; j++) {
    int deljju = j + 1;
    for (int mb = 0; 2 * mb <= j; mb++) {

      for (int k = 0; k < 3; ++k)
        dulist[DULIST_INDEX(natom, nbor, jjdu, k)] = { 0.0, 0.0 };

      jju += deljju;
      jjdu += deljju;
    }
    int ncolhalf = deljju / 2;
    jju += deljju * ncolhalf;
  }

  jju = 1;
  jjdu = 1;
  jjup = 0;
  jjdup = 0;
  for (int j = 1; j <= twojmax; j++) {
    int deljju = j + 1;
    int deljjup = j;

    for (int mb = 0; 2 * mb < j; mb++) {

      for (int ma = 0; ma < j; ma++) {

        double up_r = ulist[ULIST_INDEX(natom, nbor, jjup)].re;
        double up_i = ulist[ULIST_INDEX(natom, nbor, jjup)].im;

        rootpq = rootpqarray[ROOTPQ_INDEX(j - ma, j - mb)];
        for (int k = 0; k < 3; k++) {
          dulist[DULIST_INDEX(natom, nbor, jjdu, k)].re +=
            rootpq * (da_r[k] * up_r + da_i[k] * up_i +
                      a_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re +
                      a_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im);
          dulist[DULIST_INDEX(natom, nbor, jjdu, k)].im +=
            rootpq * (da_r[k] * up_i - da_i[k] * up_r +
                      a_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im -
                      a_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re);
        }

        rootpq = rootpqarray[ROOTPQ_INDEX(ma + 1, j - mb)];
        for (int k = 0; k < 3; k++) {
          dulist[DULIST_INDEX(natom, nbor, jjdu + 1, k)].re =
            -rootpq * (db_r[k] * up_r + db_i[k] * up_i +
                       b_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re +
                       b_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im);
          dulist[DULIST_INDEX(natom, nbor, jjdu + 1, k)].im =
            -rootpq * (db_r[k] * up_i - db_i[k] * up_r +
                       b_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im -
                       b_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re);
        }

        // assign middle column i.e. mb+1

        if (2 * (mb + 1) == j) {
          rootpq = rootpqarray[ROOTPQ_INDEX(j - ma, mb + 1)];
          for (int k = 0; k < 3; k++) {
            dulist[DULIST_INDEX(natom, nbor, jjdu + deljju, k)].re +=
              rootpq * (db_r[k] * up_r - db_i[k] * up_i +
                        b_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re -
                        b_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im);
            dulist[DULIST_INDEX(natom, nbor, jjdu + deljju, k)].im +=
              rootpq * (db_r[k] * up_i + db_i[k] * up_r +
                        b_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im +
                        b_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re);
          }

          rootpq = rootpqarray[ROOTPQ_INDEX(ma + 1, mb + 1)];
          for (int k = 0; k < 3; k++) {
            dulist[DULIST_INDEX(natom, nbor, jjdu + 1 + deljju, k)].re =
              rootpq * (da_r[k] * up_r - da_i[k] * up_i +
                        a_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re -
                        a_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im);
            dulist[DULIST_INDEX(natom, nbor, jjdu + 1 + deljju, k)].im =
              rootpq * (da_r[k] * up_i + da_i[k] * up_r +
                        a_r * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].im +
                        a_i * dulist[DULIST_INDEX(natom, nbor, jjdup, k)].re);
          }
        }

        jju++;
        jjup++;
        jjdu++;
        jjdup++;
      }
      jju++;
      jjdu++;
    }
    if (j % 2 == 0) {
      jju += deljju;
      jjdu += deljju;
    }
    int ncolhalf = deljju / 2;
    jju += deljju * ncolhalf;
    int ncolhalfp = deljjup / 2;
    jjup += deljjup * ncolhalfp;
  }

  double sfac = compute_sfac(r, rcut, switch_flag);
  double dsfac = compute_dsfac(r, rcut, switch_flag);

  sfac *= wj_in;
  dsfac *= wj_in;
  jju = 0;
  jjdu = 0;
  for (int j = 0; j <= twojmax; j++) {
    int deljju = j + 1;
    for (int mb = 0; 2 * mb <= j; mb++)
      for (int ma = 0; ma <= j; ma++) {
        dulist[DULIST_INDEX(natom, nbor, jjdu, 0)].re =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].re * ux +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 0)].re;
        dulist[DULIST_INDEX(natom, nbor, jjdu, 0)].im =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].im * ux +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 0)].im;
        dulist[DULIST_INDEX(natom, nbor, jjdu, 1)].re =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].re * uy +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 1)].re;
        dulist[DULIST_INDEX(natom, nbor, jjdu, 1)].im =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].im * uy +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 1)].im;
        dulist[DULIST_INDEX(natom, nbor, jjdu, 2)].re =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].re * uz +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 2)].re;
        dulist[DULIST_INDEX(natom, nbor, jjdu, 2)].im =
          dsfac * ulist[ULIST_INDEX(natom, nbor, jju)].im * uz +
          sfac * dulist[DULIST_INDEX(natom, nbor, jjdu, 2)].im;
        jju++;
        jjdu++;
      }
    int ncolhalf = deljju / 2;
    jju += deljju * ncolhalf;
  }
}

/* ----------------------------------------------------------------------
  Elapsed Time
------------------------------------------------------------------------- */
inline double elapsedTime(timeval start_time, timeval end_time)
{
  return ((end_time.tv_sec - start_time.tv_sec) +
          1e-6 * (end_time.tv_usec - start_time.tv_usec));
}

void
options(int argc, char* argv[])
{

  for (int i = 1; i < argc; i++) {

    if ((strcmp(argv[i], "-h") == 0) || (strcmp(argv[i], "--help") == 0)) {
      printf("TestSNAP 1.0 (stand-alone SNAP force kernel)\n\n");
      printf("The following optional command-line switches override default "
             "values\n");
      printf("-ns, --nsteps <val>: set the number of force calls to val "
             "(default 1)\n");
      exit(0);
    } else if ((strcmp(argv[i], "-ns") == 0) ||
               (strcmp(argv[i], "--nsteps") == 0)) {
      nsteps = atoi(argv[++i]);
    } else {
      printf("ERROR: Unknown command line argument: %s\n", argv[i]);
      exit(1);
    }
  }
}



/* ----------------------------------------------------------------------
   factorial n, wrapper for precomputed table
------------------------------------------------------------------------- */

double factorial(int n)
{
  if (n < 0 || n > nmaxfactorial) {
    // printf("Invalid argument to factorial %d", n);
    exit(1);
  }

  return nfac_table[n];
}



