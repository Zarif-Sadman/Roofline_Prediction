================================================================================
PROGRAM: axhelm-cuda
SOURCE FILES: 6
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/6: axhelmKernel.cpp
// RELATIVE PATH: axhelm-cuda/axhelmKernel.cpp
////////////////////////////////////////////////////////////////////////////////


__global__ void axhelm(const int Nelements,
    const int offset,
    const dfloat * __restrict__ ggeo,
    const dfloat * __restrict__ D,
    const dfloat * __restrict__ lambda,
    const dfloat * __restrict__ q,
    dfloat * __restrict__ Aq) 
{
  __shared__ dfloat s_D[64];
  __shared__ dfloat s_q[64];
  __shared__ dfloat s_Gqr[64];
  __shared__ dfloat s_Gqs[64];

  dfloat r_qt, r_Gqt, r_Auk;
  dfloat r_q[8];
  dfloat r_Aq[8];
  dfloat r_G00, r_G01, r_G02, r_G11, r_G12, r_G22, r_GwJ;
  dfloat r_lam0, r_lam1;

  int e = blockIdx.x;
  int j = threadIdx.y;
  int i = threadIdx.x;
  s_D[j*8+i] = D[j*8+i];
  const int base = i + j * 8 + e * 512;
  for (int k = 0; k < 8; ++k) {
    r_q[k] = q[base + k * 8 * 8];
    r_Aq[k] = 0;
  }
#pragma unroll 8
  for (int k = 0; k < 8; ++k) {
    const int id = e * 512 + k * 8 * 8 + j * 8 + i;
    const int gbase = e * p_Nggeo * 512 + k * 8 * 8 + j * 8 + i;
    r_G00 = ggeo[gbase + p_G00ID * 512];
    r_G01 = ggeo[gbase + p_G01ID * 512];
    r_G02 = ggeo[gbase + p_G02ID * 512];
    r_G11 = ggeo[gbase + p_G11ID * 512];
    r_G12 = ggeo[gbase + p_G12ID * 512];
    r_G22 = ggeo[gbase + p_G22ID * 512];
    r_GwJ = ggeo[gbase + p_GWJID * 512];
    r_lam0 = lambda[id + 0 * offset];
    r_lam1 = lambda[id + 1 * offset];
    __syncthreads();
    s_q[j*8+i] = r_q[k];
    r_qt = 0;
#pragma unroll 8
    for (int m = 0; m < 8; ++m) {
      r_qt += s_D[k*8+m] * r_q[m];
    }
    __syncthreads();
    dfloat qr = 0;
    dfloat qs = 0;
#pragma unroll 8
    for (int m = 0; m < 8; ++m) {
      qr += s_D[i*8+m] * s_q[j*8+m];
      qs += s_D[j*8+m] * s_q[m*8+i];
    }
    s_Gqs[j*8+i] = r_lam0 * (r_G01 * qr + r_G11 * qs + r_G12 * r_qt);
    s_Gqr[j*8+i] = r_lam0 * (r_G00 * qr + r_G01 * qs + r_G02 * r_qt);
    r_Gqt = r_lam0 * (r_G02 * qr + r_G12 * qs + r_G22 * r_qt);
    r_Auk = r_GwJ * r_lam1 * r_q[k];
    __syncthreads();
#pragma unroll 8
    for (int m = 0; m < 8; ++m) {
      r_Auk += s_D[m*8+j] * s_Gqs[m*8+i];
      r_Aq[m] += s_D[k*8+m] * r_Gqt;
      r_Auk += s_D[m*8+i] * s_Gqr[j*8+m];
    }
    r_Aq[k] += r_Auk;
    __syncthreads();
  }
#pragma unroll 8
  for (int k = 0; k < 8; ++k) {
    const int id = e * 512 + k * 8 * 8 + j * 8 + i;
    Aq[id] = r_Aq[k];
  }
}

__global__ void axhelm_n3(const int Nelements,
    const int offset,
    const dfloat * __restrict__ ggeo,
    const dfloat * __restrict__ D,
    const dfloat * __restrict__ lambda,
    const dfloat * __restrict__ q,
    dfloat * __restrict__ Aq) 
{
  __shared__ dfloat s_D[64];
  __shared__ dfloat s_U[64];
  __shared__ dfloat s_V[64];
  __shared__ dfloat s_W[64];
  __shared__ dfloat s_GUr[64];
  __shared__ dfloat s_GUs[64];
  __shared__ dfloat s_GVr[64];
  __shared__ dfloat s_GVs[64];
  __shared__ dfloat s_GWr[64];
  __shared__ dfloat s_GWs[64];
  dfloat r_Ut, r_Vt, r_Wt;
  dfloat r_U[8], r_V[8], r_W[8];
  dfloat r_AU[8], r_AV[8], r_AW[8];
  dfloat r_G00, r_G01, r_G02, r_G11, r_G12, r_G22, r_GwJ;
  dfloat r_lam0, r_lam1;

  int e = blockIdx.x;
  int j = threadIdx.y;
  int i = threadIdx.x;
  s_D[j*8+i] = D[j*8+i];
  const int base = i + j * 8 + e * 512;
  for (int k = 0; k < 8; k++) {
    r_U[k] = q[base + k * 8 * 8 + 0 * offset];
    r_V[k] = q[base + k * 8 * 8 + 1 * offset];
    r_W[k] = q[base + k * 8 * 8 + 2 * offset];
    r_AU[k] = 0;
    r_AV[k] = 0;
    r_AW[k] = 0;
  }
#pragma unroll 8
  for (int k = 0; k < 8; ++k) {
    const int id = e * 512 + k * 8 * 8 + j * 8 + i;
    const int gbase = e * p_Nggeo * 512 + k * 8 * 8 + j * 8 + i;
    r_G00 = ggeo[gbase + p_G00ID * 512];
    r_G01 = ggeo[gbase + p_G01ID * 512];
    r_G02 = ggeo[gbase + p_G02ID * 512];
    r_G11 = ggeo[gbase + p_G11ID * 512];
    r_G12 = ggeo[gbase + p_G12ID * 512];
    r_G22 = ggeo[gbase + p_G22ID * 512];
    r_GwJ = ggeo[gbase + p_GWJID * 512];
    r_lam0 = lambda[id + 0 * offset];
    r_lam1 = lambda[id + 1 * offset];
    __syncthreads();
    s_U[j*8+i] = r_U[k];
    s_V[j*8+i] = r_V[k];
    s_W[j*8+i] = r_W[k];
    r_Ut = 0;
    r_Vt = 0;
    r_Wt = 0;
#pragma unroll 8
    for (int m = 0; m < 8; m++) {
      dfloat Dkm = s_D[k*8+m];
      r_Ut += Dkm * r_U[m];
      r_Vt += Dkm * r_V[m];
      r_Wt += Dkm * r_W[m];
    }
    __syncthreads();
    dfloat Ur = 0, Us = 0;
    dfloat Vr = 0, Vs = 0;
    dfloat Wr = 0, Ws = 0;
#pragma unroll 8
    for (int m = 0; m < 8; m++) {
      dfloat Dim = s_D[i*8+m];
      dfloat Djm = s_D[j*8+m];
      Ur += Dim * s_U[j*8+m];
      Us += Djm * s_U[m*8+i];
      Vr += Dim * s_V[j*8+m];
      Vs += Djm * s_V[m*8+i];
      Wr += Dim * s_W[j*8+m];
      Ws += Djm * s_W[m*8+i];
    }
    s_GUr[j*8+i] = r_lam0 * (r_G00 * Ur + r_G01 * Us + r_G02 * r_Ut);
    s_GVr[j*8+i] = r_lam0 * (r_G00 * Vr + r_G01 * Vs + r_G02 * r_Vt);
    s_GWr[j*8+i] = r_lam0 * (r_G00 * Wr + r_G01 * Ws + r_G02 * r_Wt);
    s_GUs[j*8+i] = r_lam0 * (r_G01 * Ur + r_G11 * Us + r_G12 * r_Ut);
    s_GVs[j*8+i] = r_lam0 * (r_G01 * Vr + r_G11 * Vs + r_G12 * r_Vt);
    s_GWs[j*8+i] = r_lam0 * (r_G01 * Wr + r_G11 * Ws + r_G12 * r_Wt);
    r_Ut = r_lam0 * (r_G02 * Ur + r_G12 * Us + r_G22 * r_Ut);
    r_Vt = r_lam0 * (r_G02 * Vr + r_G12 * Vs + r_G22 * r_Vt);
    r_Wt = r_lam0 * (r_G02 * Wr + r_G12 * Ws + r_G22 * r_Wt);
    r_AU[k] += r_GwJ * r_lam1 * r_U[k];
    r_AV[k] += r_GwJ * r_lam1 * r_V[k];
    r_AW[k] += r_GwJ * r_lam1 * r_W[k];
    __syncthreads();
    dfloat AUtmp = 0, AVtmp = 0, AWtmp = 0;
#pragma unroll 8
    for (int m = 0; m < 8; m++) {
      dfloat Dmi = s_D[m*8+i];
      dfloat Dmj = s_D[m*8+j];
      dfloat Dkm = s_D[k*8+m];
      AUtmp += Dmi * s_GUr[j*8+m];
      AUtmp += Dmj * s_GUs[m*8+i];
      AVtmp += Dmi * s_GVr[j*8+m];
      AVtmp += Dmj * s_GVs[m*8+i];
      AWtmp += Dmi * s_GWr[j*8+m];
      AWtmp += Dmj * s_GWs[m*8+i];
      r_AU[m] += Dkm * r_Ut;
      r_AV[m] += Dkm * r_Vt;
      r_AW[m] += Dkm * r_Wt;
    }
    r_AU[k] += AUtmp;
    r_AV[k] += AVtmp;
    r_AW[k] += AWtmp;
  }
#pragma unroll 8
  for (int k = 0; k < 8; k++) {
    const int id = e * 512 + k * 8 * 8 + j * 8 + i;
    Aq[id + 0 * offset] = r_AU[k];
    Aq[id + 1 * offset] = r_AV[k];
    Aq[id + 2 * offset] = r_AW[k];
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/6: axhelmReference.cpp
// RELATIVE PATH: axhelm-cuda/axhelmReference.cpp
////////////////////////////////////////////////////////////////////////////////

#define cubNq3 (cubNq*cubNq*cubNq)
#define Nq3 (Nq*Nq*Nq)

static int meshIJN(const int i, const int j, const int N){

  return i + j*N;

}

static int meshIJKN(const int i, const int j, const int k, const int N){

  return i + j*N + k*N*N;

}

/* comment the unused function
static int meshIJKLN(const int i, const int j, const int k, const int l, const int N){

  return i + j*N + k*N*N + l*N*N*N;

}
*/

static void axhelmElementReference(int cubNq,
     		            int element,
		            dfloat lambda,
		            const dfloat *  ggeo,
		            const dfloat *  cubD,
		            const dfloat * qIII,
		            dfloat *lapqIII){
  
  dfloat Gqr[cubNq][cubNq][cubNq];
  dfloat Gqs[cubNq][cubNq][cubNq];
  dfloat Gqt[cubNq][cubNq][cubNq];

  for(int k=0;k<cubNq;++k){
    for(int j=0;j<cubNq;++j){
      for(int i=0;i<cubNq;++i){
	
	dfloat qr = 0;
	dfloat qs = 0;
	dfloat qt = 0;
	
	for(int n=0;n<cubNq;++n){
	  int in = meshIJN(n,i,cubNq);
	  int jn = meshIJN(n,j,cubNq);
	  int kn = meshIJN(n,k,cubNq);
	  
	  int kjn = meshIJKN(n,j,k,cubNq);
	  int kni = meshIJKN(i,n,k,cubNq);
	  int nji = meshIJKN(i,j,n,cubNq);
	  
	  qr += cubD[in]*qIII[kjn];
	  qs += cubD[jn]*qIII[kni];
	  qt += cubD[kn]*qIII[nji];	  
	}

	const int gbase = element*p_Nggeo*cubNq3 + meshIJKN(i,j,k,cubNq);
	
	dfloat G00 = ggeo[gbase+p_G00ID*cubNq3];
	dfloat G01 = ggeo[gbase+p_G01ID*cubNq3];
	dfloat G02 = ggeo[gbase+p_G02ID*cubNq3];
	dfloat G11 = ggeo[gbase+p_G11ID*cubNq3];
	dfloat G12 = ggeo[gbase+p_G12ID*cubNq3];
	dfloat G22 = ggeo[gbase+p_G22ID*cubNq3];
	
	Gqr[k][j][i] = (G00*qr + G01*qs + G02*qt);
	Gqs[k][j][i] = (G01*qr + G11*qs + G12*qt);
	Gqt[k][j][i] = (G02*qr + G12*qs + G22*qt);
      }
    }
  }


  for(int k=0;k<cubNq;++k){
    for(int j=0;j<cubNq;++j){
      for(int i=0;i<cubNq;++i){
  
	int kji = meshIJKN(i,j,k,cubNq);
	
	const int gbase = element*p_Nggeo*cubNq3 + meshIJKN(i,j,k,cubNq);

	dfloat GWJ = ggeo[gbase+p_GWJID*cubNq3];
	dfloat lapq = lambda*GWJ*qIII[kji];
	
	for(int n=0;n<cubNq;++n){
	  int ni = meshIJN(i,n,cubNq);
	  int nj = meshIJN(j,n,cubNq);
	  int nk = meshIJN(k,n,cubNq);

	  lapq += cubD[ni]*Gqr[k][j][n];
	  lapq += cubD[nj]*Gqs[k][n][i];
	  lapq += cubD[nk]*Gqt[n][j][i];	  
	}
	
	lapqIII[kji] = lapq;
      }
    }
  }
}

void axhelmReference(int Nq,
		     const int numElements,
		     dfloat lambda,
		     const dfloat *  ggeo,
		     const dfloat *  D,
		     const dfloat *  solIn,
		     dfloat *  solOut){

  for(int e=0;e<numElements;++e)
    axhelmElementReference(Nq, e, lambda, ggeo, D, solIn+e*Nq3, solOut+e*Nq3);
  
}





////////////////////////////////////////////////////////////////////////////////
// FILE 3/6: main.cu
// RELATIVE PATH: axhelm-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <iostream>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <chrono>
#include <cuda.h>

#define POLYNOMIAL_DEGREE  7
#define p_Nggeo 7
#define p_G00ID 1
#define p_G01ID 2
#define p_G02ID 3
#define p_G11ID 4
#define p_G12ID 5
#define p_G22ID 6
#define p_GWJID 0

#include "meshBasis.hpp"

// cpu reference 
#include "axhelmReference.cpp"

// gpu kernel
#include "axhelmKernel.cpp"

//=========================================================================
// End of kernel
//=========================================================================

dfloat *drandAlloc(int Nelem){

  dfloat *v = (dfloat*) calloc(Nelem, sizeof(dfloat));

  for(int n=0;n<Nelem;++n){
    v[n] = drand48();
  }

  return v;
}

int main(int argc, char **argv){

  if (argc<4) {
    printf("Usage: ./axhelm Ndim numElements [nRepetitions]\n");
    return 1;
  }

  const int Ndim = atoi(argv[1]);
  const int Nelements = atoi(argv[2]);
  int Ntests = 1;
  if(argc>=4)
    Ntests = atoi(argv[3]);

  const int Nq = POLYNOMIAL_DEGREE + 1;
  const int Np = Nq*Nq*Nq;
  const int offset = Nelements*Np;


  // build element nodes and operators
  dfloat *rV, *wV, *DrV;
  meshJacobiGQ(0,0,POLYNOMIAL_DEGREE, &rV, &wV);
  meshDmatrix1D(POLYNOMIAL_DEGREE, Nq, rV, &DrV);

  std::cout << "word size: " << sizeof(dfloat) << " bytes\n";

  // populate device arrays
  dfloat *ggeo = drandAlloc(Np*Nelements*p_Nggeo);
  dfloat *q    = drandAlloc((Ndim*Np)*Nelements);
  dfloat *Aq   = drandAlloc((Ndim*Np)*Nelements);

  const dfloat lambda1 = 1.1;
  dfloat *lambda = (dfloat*) calloc(2*offset, sizeof(dfloat));
  for(int i=0; i<offset; i++) {
    lambda[i]        = 1.0;
    lambda[i+offset] = lambda1;
  }

  // compute the reference result
  for(int n=0;n<Ndim;++n){
    dfloat *x = q + n*offset;
    dfloat *Ax = Aq + n*offset; 
    axhelmReference(Nq, Nelements, lambda1, ggeo, DrV, x, Ax);
  }

  auto start = std::chrono::high_resolution_clock::now();

  dfloat *o_ggeo, *o_q, *o_Aq, *o_DrV, *o_lambda;
  cudaMalloc((void**) &o_ggeo, Np*Nelements*p_Nggeo*sizeof(dfloat));
  cudaMalloc((void**) &o_q   , Ndim*Np*Nelements*sizeof(dfloat));
  cudaMalloc((void**) &o_Aq  , Ndim*Np*Nelements*sizeof(dfloat));
  cudaMalloc((void**) &o_DrV , Nq*Nq*sizeof(dfloat));
  cudaMalloc((void**) &o_lambda , 2*offset*sizeof(dfloat));

  cudaMemcpy(o_ggeo, ggeo, Np*Nelements*p_Nggeo*sizeof(dfloat), cudaMemcpyHostToDevice);
  cudaMemcpy(o_q, q, (Ndim*Np)*Nelements*sizeof(dfloat), cudaMemcpyHostToDevice);
  cudaMemcpy(o_DrV, DrV, Nq*Nq*sizeof(dfloat), cudaMemcpyHostToDevice);
  cudaMemcpy(o_lambda, lambda, 2*offset*sizeof(dfloat), cudaMemcpyHostToDevice);

  for(int test=0;test<Ntests;++test) {
    if (Ndim > 1)
      axhelm_n3 <<< dim3(Nelements,1), dim3(8,8) >>> (
          Nelements, offset, o_ggeo, o_DrV, o_lambda, o_q, o_Aq);
    else
      axhelm <<< dim3(Nelements,1), dim3(8,8) >>> (
          Nelements, offset, o_ggeo, o_DrV, o_lambda, o_q, o_Aq);
  }

  // store the device results in the 'q' array
  cudaMemcpy(q, o_Aq, Ndim*Np*Nelements*sizeof(dfloat), cudaMemcpyDeviceToHost);

  cudaFree(o_ggeo);
  cudaFree(o_q);
  cudaFree(o_Aq);
  cudaFree(o_DrV);
  cudaFree(o_lambda);

  auto end = std::chrono::high_resolution_clock::now();
  const double elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count() / Ntests;

  // verify
  dfloat maxDiff = 0;
  for(int n=0;n<Ndim*Np*Nelements;++n){
    dfloat diff = fabs(q[n]-Aq[n]);
    maxDiff = (maxDiff<diff) ? diff:maxDiff;
  }
  std::cout << "Correctness check: maxError = " << maxDiff << "\n";
  free(ggeo);
  free(q);
  free(Aq);
  free(lambda);
  free(rV);
  free(wV);
  free(DrV);

  // print statistics
  const dfloat GDOFPerSecond = Ndim*POLYNOMIAL_DEGREE*POLYNOMIAL_DEGREE*POLYNOMIAL_DEGREE*Nelements/elapsed;
  const long long bytesMoved = (Ndim*2*Np+7*Np+2*Np)*sizeof(dfloat); // x, Mx, opa, lambda
  const double bw = bytesMoved*Nelements/elapsed;
  double flopCount = Ndim*Np*12*Nq;
  if(Ndim == 1) flopCount += 22*Np;
  if(Ndim == 3) flopCount += 69*Np;
  double gflops = flopCount*Nelements/elapsed;
  std::cout << " NRepetitions=" << Ntests
    << " Ndim=" << Ndim
    << " N=" << POLYNOMIAL_DEGREE
    << " Nelements=" << Nelements
    << " elapsed time=" << elapsed
    << " GDOF/s=" << GDOFPerSecond
    << " GB/s=" << bw
    << " GFLOPS/s=" << gflops
    << "\n";
  return 0;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 4/6: meshBasis.cpp
// RELATIVE PATH: axhelm-cuda/meshBasis.cpp
////////////////////////////////////////////////////////////////////////////////

/*

The MIT License (MIT)

Copyright (c) 2017 Tim Warburton, Noel Chalmers, Jesse Chan, Ali Karakus

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "meshBasis.hpp"

#define cubNq3 (cubNq*cubNq*cubNq)
#define Nq3 (Nq*Nq*Nq)

// ------------------------------------------------------------------------
// 1D GAUSS QUADRATURE
// ------------------------------------------------------------------------

dfloat mygamma(dfloat x){

  dfloat lgam = lgamma(x);
  dfloat gam  = signgam*exp(lgam);
  return gam;
}

int meshJacobiGQ(dfloat alpha, dfloat beta, int N, dfloat **x, dfloat **w){

  // function NGQ = JacobiGQ(alpha,beta,N, x, w)
  // Purpose: Compute the N'th order Gauss quadrature points, x, 
  //          and weights, w, associated with the Jacobi 
  //          polynomial, of type (alpha,beta) > -1 ( <> -0.5).

  *x = (dfloat*) calloc(N+1, sizeof(dfloat));
  *w = (dfloat*) calloc(N+1, sizeof(dfloat));
  
  if (N==0){
    x[0][0] = (alpha-beta)/(alpha+beta+2);
    w[0][0] = 2;
    return N+1;
  }

  // Form symmetric matrix from recurrence.
  dfloat *J = (dfloat*) calloc((N+1)*(N+1), sizeof(dfloat));
  dfloat *h1 = (dfloat*) calloc(N+1, sizeof(dfloat));
  
  for(int n=0;n<=N;++n){
    h1[n] = 2*n+alpha+beta;
  }

  // J = J + J';
  for(int n=0;n<=N;++n){
    // J = diag(-1/2*(alpha^2-beta^2)./(h1+2)./h1) + ...
    J[n*(N+1)+n]+= -0.5*(alpha*alpha-beta*beta)/((h1[n]+2)*h1[n])*2; // *2 for symm
    
    //    diag(2./(h1(1:N)+2).*sqrt((1:N).*((1:N)+alpha+beta).*((1:N)+alpha).*((1:N)+beta)./(h1(1:N)+1)./(h1(1:N)+3)),1);
    if(n<N){
      J[n*(N+1)+n+1]   += (2./(h1[n]+2.))*sqrt((n+1)*(n+1+alpha+beta)*(n+1+alpha)*(n+1+beta)/((h1[n]+1)*(h1[n]+3)));
      J[(n+1)*(N+1)+n] += (2./(h1[n]+2.))*sqrt((n+1)*(n+1+alpha+beta)*(n+1+alpha)*(n+1+beta)/((h1[n]+1)*(h1[n]+3)));
    }
  }

  dfloat eps = 1;
  while(1+eps>1){
    eps = eps/2.;
  }
  // printf("MACHINE PRECISION %e\n", eps);
  
  if (alpha+beta<10*eps) J[0] = 0;

  // Compute quadrature by eigenvalue solve

  //  [V,D] = eig(J); 
  dfloat *WR = (dfloat*) calloc(N+1, sizeof(dfloat));
  dfloat *WI = (dfloat*) calloc(N+1, sizeof(dfloat));
  dfloat *VR = (dfloat*) calloc((N+1)*(N+1), sizeof(dfloat));

  // x = diag(D);
  matrixEig(N+1, J, VR, *x, WI);

  
  //w = (V(1,:)').^2*2^(alpha+beta+1)/(alpha+beta+1)*gamma(alpha+1)*.gamma(beta+1)/gamma(alpha+beta+1);

  for(int n=0;n<=N;++n){
    w[0][n] = pow(VR[0*(N+1)+n],2)*(pow(2,alpha+beta+1)/(alpha+beta+1))*mygamma(alpha+1)*mygamma(beta+1)/mygamma(alpha+beta+1);
  }

  // sloppy sort

  for(int n=0;n<=N;++n){
    for(int m=n+1;m<=N;++m){
      if(x[0][n]>x[0][m]){
	dfloat tmpx = x[0][m];
	dfloat tmpw = w[0][m];
	x[0][m] = x[0][n];
	w[0][m] = w[0][n];
	x[0][n] = tmpx;
	w[0][n] = tmpw;
      }
    }
  }

#if 0
  for(int n=0;n<=N;++n){
    printf("zgl[%d] = % e, wgl[%d] = % e\n", n, x[0][n], n, w[0][n]);
  }
#endif

  free(WR);
  free(WI);
  free(VR);
  
  return N+1;
}

// ------------------------------------------------------------------------
// 1D GAUSS-LEGENDRE-LOBATTO QUADRATURE
// ------------------------------------------------------------------------


int meshJacobiGL(dfloat alpha, dfloat beta, int N, dfloat **x, dfloat **w){

  *x = (dfloat*) calloc(N+1, sizeof(dfloat));
  *w = (dfloat*) calloc(N+1, sizeof(dfloat));

  x[0][0] = -1.;
  x[0][N] =  1.;
  
  if(N>1){
    dfloat *wtmp, *xtmp;
    meshJacobiGQ(alpha+1,beta+1, N-2, &xtmp, &wtmp);
    
    for(int n=1;n<N;++n){
      x[0][n] = xtmp[n-1];
    }
    
    free(xtmp);
    free(wtmp);
  }

  dfloat *MM, *V, *Vr; // *Vs;

  meshVandermonde1D(N, N+1, x[0], &V, &Vr);
  meshMassMatrix(N+1, V, &MM);

  // use weights from mass lumping
  for(int n=0;n<=N;++n){
    dfloat res = 0;
    for(int m=0;m<=N;++m){
      res += MM[n*(N+1)+m];
    }
    w[0][n] = res;
  }
  
  return N+1;
}

// ------------------------------------------------------------------------
// 1D JACOBI POLYNOMIALS
// ------------------------------------------------------------------------


dfloat meshJacobiP(dfloat a, dfloat alpha, dfloat beta, int N){
  
  dfloat ax = a; 

  dfloat *P = (dfloat *) calloc((N+1), sizeof(dfloat));

  // Zero order
  dfloat gamma0 = pow(2,(alpha+beta+1))/(alpha+beta+1)*mygamma(1+alpha)*mygamma(1+beta)/mygamma(1+alpha+beta);
  dfloat p0     = 1.0/sqrt(gamma0);

  if (N==0){ free(P); return p0;}
  P[0] = p0; 

  // first order
  dfloat gamma1 = (alpha+1)*(beta+1)/(alpha+beta+3)*gamma0;
  dfloat p1     = ((alpha+beta+2)*ax/2 + (alpha-beta)/2)/sqrt(gamma1);
  if (N==1){free(P); return p1;} 

  P[1] = p1;

  /// Repeat value in recurrence.
  dfloat aold = 2/(2+alpha+beta)*sqrt((alpha+1.)*(beta+1.)/(alpha+beta+3.));
  /// Forward recurrence using the symmetry of the recurrence.
  for(int i=1;i<=N-1;++i){
    dfloat h1 = 2.*i+alpha+beta;
    dfloat anew = 2./(h1+2.)*sqrt( (i+1.)*(i+1.+alpha+beta)*(i+1+alpha)*(i+1+beta)/(h1+1)/(h1+3));
    dfloat bnew = -(alpha*alpha-beta*beta)/h1/(h1+2);
    P[i+1] = 1./anew*( -aold*P[i-1] + (ax-bnew)*P[i]);
    aold =anew;
  }
  
  dfloat pN = P[N]; 
  free(P);
  return pN;

}

dfloat meshGradJacobiP(dfloat a, dfloat alpha, dfloat beta, int N){

  dfloat PNr = 0;

  if(N>0)
    PNr = sqrt(N*(N+alpha+beta+1.))*meshJacobiP(a, alpha+1.0, beta+1.0, N-1);

  return PNr;
}


void meshOrthonormalBasis1D(dfloat a, int i, dfloat *P, dfloat *Pr){
  // 
  dfloat p1 = meshJacobiP(a,0,0,i);
  dfloat p1a = meshGradJacobiP(a,0,0,i);

  *P = p1;
  *Pr = p1a;
}

// ------------------------------------------------------------------------
// 2D POLYNOMIALS
// ------------------------------------------------------------------------


void meshOrthonormalBasisTri2D(dfloat a, dfloat b, int i, int j, dfloat *P, dfloat *Pr, dfloat *Ps){
  // 
  dfloat p1 = meshJacobiP(a,0,0,i);
  dfloat p2 = meshJacobiP(b,2*i+1,0,j);

  dfloat p1a = meshGradJacobiP(a,0,0,i);
  dfloat p2b = meshGradJacobiP(b,2*i+1,0,j);

  *P = sqrt(2.0)*p1*p2*pow(1.0-b,i);

  *Pr = p1a*p2;
  if(i>0)
    *Pr *= pow(0.5*(1.0-b),i-1);

  *Ps = p1a*p2*0.5*(1.0+a);
  if(i>0)
    *Ps *= pow(0.5*(1.0-b),i-1);

  dfloat tmp = p2b*pow(0.5*(1.0-b), i);
  if(i>0)
    tmp -= 0.5*i*p2*pow(0.5*(1.0-b), i-1);

  *Ps += p1*tmp;

  // normalize
  *Pr *= pow(2.0, i+0.5);
  *Ps *= pow(2.0, i+0.5);
  
}

void meshOrthonormalBasisQuad2D(dfloat a, dfloat b, int i, int j, dfloat *P, dfloat *Pr, dfloat *Ps){
  // 
  dfloat p1 = meshJacobiP(a,0,0,i);
  dfloat p2 = meshJacobiP(b,0,0,j);
  dfloat p1a = meshGradJacobiP(a,0,0,i);
  dfloat p2b = meshGradJacobiP(b,0,0,j);

  *P = p1*p2;
  *Pr = p1a*p2;
  *Ps = p1*p2b;
  
}

// ------------------------------------------------------------------------
// 3D POLYNOMIALS
// ------------------------------------------------------------------------

// TW: check normalization
void meshOrthonormalBasisTet3D(dfloat a, dfloat b, dfloat c, int i, int j, int k, dfloat *P, dfloat *Pr, dfloat *Ps, dfloat *Pt){
  // 
  dfloat p1 = meshJacobiP(a,0,0,i);
  dfloat p2 = meshJacobiP(b,2*i+1,0,j);
  dfloat p3 = meshJacobiP(c,2*(i+j)+2,0,k);

  dfloat p1a = meshGradJacobiP(a,0,0,i);
  dfloat p2b = meshGradJacobiP(b,2*i+1,0,j);
  dfloat p3c = meshGradJacobiP(c,2*(i+j)+2,0,k);

  *P = 2.*sqrt(2.0)*p1*p2*p3*pow(1.0-b,i)*pow(1.0-c,i+j);

  *Pr = p1a*p2*p3;
  if(i>0)
    *Pr *= pow(0.5*(1.0-b), i-1);
  if(i+j>0)
    *Pr *= pow(0.5*(1.0-c), i+j-1);

  *Ps = 0.5*(1.0+a)*(*Pr);
  dfloat tmp = p2b*pow(0.5*(1.0-b), i);
  if(i>0)
    tmp += -0.5*i*p2*pow(0.5*(1.0-b), i-1);
  if(i+j>0)
    tmp *= pow(0.5*(1.0-c), i+j-1);
  tmp *= p1*p3;
  *Ps += tmp;

  *Pt = 0.5*(1.0+a)*(*Pr) + 0.5*(1.0+b)*tmp;
  tmp = p3c*pow(0.5*(1-c), i+j);
  if(i+j>0)
    tmp -= 0.5*(i+j)*(p3*pow(0.5*(1.0-c), i+j-1));
  tmp *= p1*p2*pow(0.5*(1-b), i);
  *Pt += tmp;

  *Pr *= pow(2, 2*i+j+1.5);
  *Ps *= pow(2, 2*i+j+1.5);
  *Pt *= pow(2, 2*i+j+1.5);

}

void meshOrthonormalBasisHex3D(dfloat a, dfloat b, dfloat c, int i, int j, int k, dfloat *P, dfloat *Pr, dfloat *Ps, dfloat *Pt){
  // 
  dfloat p1 = meshJacobiP(a,0,0,i);
  dfloat p2 = meshJacobiP(b,0,0,j);
  dfloat p3 = meshJacobiP(c,0,0,k);
  dfloat p1a = meshGradJacobiP(a,0,0,i);
  dfloat p2b = meshGradJacobiP(b,0,0,j);
  dfloat p3c = meshGradJacobiP(c,0,0,k);

  *P = p1*p2*p3;
  *Pr = p1a*p2*p3;
  *Ps = p1*p2b*p3;
  *Pt = p1*p2*p3c;
  
}

// ------------------------------------------------------------------------
// 3D (UNSTRUCTURED) INTERPOLATION NODES
// ------------------------------------------------------------------------

#include "meshNodesTet3D.h"

int meshWarpBlendNodesTet3D(int N, dfloat **r, dfloat **s, dfloat **t){

  int Np = (N+1)*(N+2)*(N+3)/6;

  *r = (dfloat*) calloc(Np, sizeof(dfloat));
  *s = (dfloat*) calloc(Np, sizeof(dfloat));
  *t = (dfloat*) calloc(Np, sizeof(dfloat));

  for(int n=0;n<Np;++n){
    dfloat *rstn;

    switch(N){
    case 1: rstn = rst_N01[n]; break;
    case 2: rstn = rst_N02[n]; break;
    case 3: rstn = rst_N03[n]; break;
    case 4: rstn = rst_N04[n]; break;
    case 5: rstn = rst_N05[n]; break;
    case 6: rstn = rst_N06[n]; break;
    case 7: rstn = rst_N07[n]; break;
    case 8: rstn = rst_N08[n]; break;
    case 9: rstn = rst_N09[n]; break;
    case 10:rstn = rst_N10[n]; break;
    }

    r[0][n] = rstn[0];
    s[0][n] = rstn[1];
    t[0][n] = rstn[2];
  }
  return Np;
}


// ------------------------------------------------------------------------
// 1D VANDERMONDE MATRICES
// ------------------------------------------------------------------------

int meshVandermonde1D(int N, int Npoints, dfloat *r, dfloat **V, dfloat **Vr){

  int Np = (N+1);
  
  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  for(int n=0; n<Npoints; n++){

    int sk = 0;
    for(int i=0; i<=N; i++){
      int id = n*Np+sk;
      meshOrthonormalBasis1D(r[n], i, V[0]+id, Vr[0]+id);
      sk++;
    }
  }
  
  return Np;
}


// C0 basis
int meshContinuousVandermonde1D(int N, int Npoints, dfloat *r, dfloat **V, dfloat **Vr){

  int Np = (N+1);
  
  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  for(int n=0; n<Npoints; n++){

    int sk = 0;
    for(int i=0; i<=N; i++){
      int id = n*Np+sk;
      if(i==0){
	V[0][id] = 0.5*(1-r[n]);
	Vr[0][id] = -0.5;
      }
      else  if(i==1){
	V[0][id] = 0.5*(1+r[n]);
	Vr[0][id] = +0.5;
      }
      else{
	// 0.25*(1+r)*(1-r)*P^{0,0}_{i-2}(r)
	dfloat P =  meshJacobiP(r[n], 0, 0, i-2);
	dfloat Pr = meshGradJacobiP(r[n], 0, 0, i-2);
	V[0][id]  = 0.25*(1+r[n])*(1-r[n])*P;
	Vr[0][id] = 0.25*( (-2*r[n])*P + (1+r[n])*(1-r[n])*Pr);
      }
      
      sk++;
    }
  }
  
  return Np;
}

// ------------------------------------------------------------------------
// 2D VANDERMONDE MATRICES
// ------------------------------------------------------------------------

int meshVandermondeTri2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **V, dfloat **Vr, dfloat **Vs){

  int Np = (N+1)*(N+2)/2;
  
  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vs = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  for(int n=0; n<Npoints; n++){

    dfloat a, b;
    
    // First convert to ab coordinates
    if(fabs(s[n]-1.0)>1e-8)
      a = 2.0*(1.+r[n])/(1.0-s[n])-1.0;
    else
      a = -1.0; 
    
    b = s[n];
    
    int sk=0;
    for(int i=0; i<=N; i++){
      for(int j=0; j<=N-i; j++){
	int id = n*Np+sk;
	meshOrthonormalBasisTri2D(a, b, i, j, V[0]+id,Vr[0]+id, Vs[0]+id);
	sk++;
      }
    }
  }

  return Np;
}


int meshVandermondeQuad2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **V, dfloat **Vr, dfloat **Vs){

  int Np = (N+1)*(N+1);
  
  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vs = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  for(int n=0; n<Npoints; n++){

    int sk = 0;
    for(int i=0; i<=N; i++){
      for(int j=0; j<=N; j++){
	int id = n*Np+sk;
	meshOrthonormalBasisQuad2D(r[n], s[n], i, j, V[0]+id, Vr[0]+id, Vs[0]+id);
	sk++;
      }
    }
  }

  return Np;
}

// ------------------------------------------------------------------------
// 3D VANDERMONDE MATRICES
// ------------------------------------------------------------------------

int meshVandermondeTet3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t,
			  dfloat **V, dfloat **Vr, dfloat **Vs, dfloat **Vt){

  int Np = (N+1)*(N+2)*(N+3)/6; 

  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vs = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vt = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  
  for(int n=0; n<Npoints; n++){
    // First convert to abc coordinates
    dfloat a, b, c;
    
    if(fabs(s[n]+t[n])>1e-8)
      a = 2.0*(1.+r[n])/(-s[n]-t[n])-1.0;
    else
      a = -1.0; 

    if(fabs(t[n]-1)>1e-8)
      b = 2.0*(1+s[n])/(1.-t[n])-1.0;
    else
      b = -1.;
    
    c = t[n];

    int sk=0;
    for(int i=0; i<=N; i++){
      for(int j=0; j<=N-i; j++){
	for(int k=0; k<=N-i-j; k++){
	  int id = n*Np+sk;	
	  meshOrthonormalBasisTet3D(a, b, c, i, j, k, V[0]+id, Vr[0]+id, Vs[0]+id, Vt[0]+id);
	  sk++;
	}
      }
    }
  }

  return Np;
}

int meshVandermondeHex3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **V, dfloat **Vr, dfloat **Vs, dfloat **Vt){

  int Np = (N+1)*(N+1)*(N+1);
  
  *V  = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vs = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Vt = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  for(int n=0; n<Npoints; n++){

    int sk = 0;
    for(int i=0; i<=N; i++){
      for(int j=0; j<=N; j++){
	for(int k=0; k<=N; k++){
	  int id = n*Np+sk;
	  meshOrthonormalBasisHex3D(r[n], s[n], t[n], i, j, k, V[0]+id, Vr[0]+id, Vs[0]+id, Vt[0]+id);
	  sk++;
	}
      }
    }
  }

  return Np;
}


// ------------------------------------------------------------------------
// LINEAR ALGEBRA
// ------------------------------------------------------------------------


// C = A/B  = trans(trans(B)\trans(A))
// assume row major
void matrixRightSolve(int NrowsA, int NcolsA, dfloat *A, int NrowsB, int NcolsB, dfloat *B, dfloat *C){

  int info;

  int NrowsX = NcolsB;
  int NcolsX = NrowsB;
  
  int NrowsY = NcolsA;
  int NcolsY = NrowsA;
  
  int lwork = NrowsX*NcolsX;
  
  // compute inverse mass matrix
  double *tmpX = (double*) calloc(NrowsX*NcolsX, sizeof(double));
  double *tmpY = (double*) calloc(NrowsY*NcolsY, sizeof(double));

  int    *ipiv = (int*) calloc(NrowsX, sizeof(int));
  double *work = (double*) calloc(lwork, sizeof(double));

  for(int n=0;n<NrowsX*NcolsX;++n){
    tmpX[n] = B[n];
  }

  for(int n=0;n<NrowsY*NcolsY;++n){
    tmpY[n] =A[n];
  }
  
  dgesv_(&NrowsX, &NcolsY, tmpX, &NrowsX, ipiv, tmpY, &NrowsY, &info); // ?

  for(int n=0;n<NrowsY*NcolsY;++n){
    C[n] = tmpY[n];
  }

  if(info)
    printf("matrixRightSolve: dgesv reports info = %d when inverting matrix\n", info);

  free(work);
  free(ipiv);
  free(tmpX);
  free(tmpY);
}



// compute right eigenvectors
void matrixEig(int N, dfloat *A, dfloat *VR, dfloat *WR, dfloat *WI){

  char JOBVL = 'N';
  char JOBVR = 'V';
  int LDA = N;
  int LDVL = N;
  int LDVR = N;
  int LWORK = 8*N;

  double *tmpA  = (double*) calloc(N*N,sizeof(double));
  double *tmpWR = (double*) calloc(N,sizeof(double));
  double *tmpWI = (double*) calloc(N,sizeof(double));
  double *tmpVR = (double*) calloc(N*N,sizeof(double));
  double *tmpVL = NULL;
  double *WORK  = (double*) calloc(LWORK,sizeof(double));

  int info;

  for(int n=0;n<N;++n){
    for(int m=0;m<N;++m){
      tmpA[n+m*N] = A[n*N+m];
    }
  }
  
  dgeev_ (&JOBVL, &JOBVR, &N, tmpA, &LDA, tmpWR, tmpWI, tmpVL, &LDVL, tmpVR, &LDVR, WORK, &LWORK, &info);

  for(int n=0;n<N;++n){
    WR[n] = tmpWR[n];
    WI[n] = tmpWI[n];
    for(int m=0;m<N;++m){
      VR[n+m*N] = tmpVR[n*N+m];
    }
  }
  
}

// assumes column major
void matrixInverse(int N, dfloat *A){
  int lwork = N*N;
  int info;

  // compute inverse mass matrix
  double *tmpInvA = (double*) calloc(N*N, sizeof(double));

  int *ipiv = (int*) calloc(N, sizeof(int));
  double *work = (double*) calloc(lwork, sizeof(double));

  for(int n=0;n<N*N;++n){
    tmpInvA[n] = A[n];
  }

  dgetrf_ (&N, &N, tmpInvA, &N, ipiv, &info);
  dgetri_ (&N, tmpInvA, &N, ipiv, work, &lwork, &info);

  if(info)
    printf("inv: dgetrf/dgetri reports info = %d when inverting matrix\n", info);

  for(int n=0;n<N*N;++n)
    A[n] = tmpInvA[n];

  free(work);
  free(ipiv);
  free(tmpInvA);
}


void matrixPrint(FILE *fp, const char *mess, int Nrows, int Ncols, dfloat *A){
#if 1
  fprintf(fp, "%s=[\n", mess);
  for(int n=0;n<Nrows;++n){
    for(int m=0;m<Ncols;++m){
      fprintf(fp," % e ", A[n*Ncols+m]);
    }
    fprintf(fp,"\n");
  }
  fprintf(fp,"];\n");
#endif
}


void matrixCompare(FILE *fp, const char *mess, int Nrows, int Ncols, dfloat *A, dfloat *B){

  dfloat maxd = 0;
  for(int n=0;n<Nrows;++n){
    for(int m=0;m<Ncols;++m){
      dfloat newd = fabs(A[n*Ncols+m]-B[n*Ncols+m]);
      if(newd>maxd)
	maxd = newd;
    }
  }
  fprintf(fp,"%s=% e\n", mess, maxd);
}


void meshDmatrix1D(int N, int Npoints, dfloat *r, dfloat **Dr){

  dfloat *V, *Vr;
  int Np = meshVandermonde1D(N, Npoints, r, &V, &Vr);
  
  *Dr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  
  matrixRightSolve(Np, Np, Vr, Np, Np, V, Dr[0]);
  
  free(V);
  free(Vr);
}

// ------------------------------------------------------------------------
// 1D OPERATOR MATRICES
// ------------------------------------------------------------------------

void meshContinuousFilterMatrix1D(int N, int Nlow, dfloat *r, dfloat **F){
  
  dfloat *VC0, *VrC0;
  dfloat *L = (dfloat*) calloc((N+1)*(N+1), sizeof(dfloat));
  dfloat *LinvF = (dfloat*) calloc((N+1)*(N+1), sizeof(dfloat));
  
  int Np = meshContinuousVandermonde1D(N, N+1, r, &VC0, &VrC0);
  //  int Np = meshVandermonde1D(N, N+1, r, &VC0, &VrC0); use 
#if 0
  printf("CONTINUOUS VANDERMONDE MATRIX: [\n");
  for(int n=0;n<Np;++n){
    for(int m=0;m<Np;++m){
      printf("% e ", VC0[n*Np+m]);
    }
    printf("\n");
  }
  printf("\n");
#endif
  
  *F = (dfloat *) calloc(Np*Np, sizeof(dfloat));

  for(int n=0;n<=Nlow;++n){
    L[n*(N+1)+n] = 1;
  }
  
  matrixRightSolve(Np, Np, L, Np, Np, VC0, LinvF);

#if 0  
  for(int n=0;n<Np;++n){
    for(int m=0;m<Np;++m){
      dfloat res = 0;
      printf("% e ", LinvF[n*Np+m]);
    }
    printf("\n");
  }
  printf("\n");

  printf("FILTER MATRIX: [\n");
  for(int n=0;n<Np;++n){
    for(int m=0;m<Np;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += VC0[n*Np+i]*LinvF[i*Np+m];
      }
      F[0][n*Np+m] = res;
      printf("% e ", res);
    }
    printf("\n");
  }
  printf("\n");
#endif
  
  free(VC0);
  free(VrC0);
  free(L);
  free(LinvF);
}


// ------------------------------------------------------------------------
// 2D OPERATOR MATRICES
// ------------------------------------------------------------------------

void meshDmatricesTri2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **Dr, dfloat **Ds){
  
  dfloat *V, *Vr, *Vs;
  int Np = meshVandermondeTri2D(N, Npoints, r, s, &V, &Vr, &Vs);
  
  *Dr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Ds = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  
  matrixRightSolve(Np, Np, Vr, Np, Np, V, Dr[0]);
  matrixRightSolve(Np, Np, Vs, Np, Np, V, Ds[0]);

  free(V);
  free(Vr);
  free(Vs);
}

void meshDmatricesQuad2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **Dr, dfloat **Ds){

  dfloat *V, *Vr, *Vs;
  int Np = meshVandermondeQuad2D(N, Npoints, r, s, &V, &Vr, &Vs);

  *Dr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Ds = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  matrixRightSolve(Np, Np, Vr, Np, Np, V, Dr[0]);
  matrixRightSolve(Np, Np, Vs, Np, Np, V, Ds[0]);
  
  free(V);
  free(Vr);
  free(Vs);
}

// ------------------------------------------------------------------------
// 3D OPERATOR MATRICES
// ------------------------------------------------------------------------

void meshDmatricesTet3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **Dr, dfloat **Ds, dfloat **Dt){

  dfloat *V, *Vr, *Vs, *Vt;
  int Np = meshVandermondeTet3D(N, Npoints, r, s, t, &V, &Vr, &Vs, &Vt);

  *Dr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Ds = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Dt = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  matrixRightSolve(Np, Np, Vr, Np, Np, V, Dr[0]);
  matrixRightSolve(Np, Np, Vs, Np, Np, V, Ds[0]);
  matrixRightSolve(Np, Np, Vt, Np, Np, V, Dt[0]);

  free(V);
  free(Vr);
  free(Vs);
  free(Vt);
}


void meshDmatricesHex3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **Dr, dfloat **Ds, dfloat **Dt){

  dfloat *V, *Vr, *Vs, *Vt;
  int Np = meshVandermondeHex3D(N, Npoints, r, s, t, &V, &Vr, &Vs, &Vt);

  *Dr = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Ds = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));
  *Dt = (dfloat *) calloc(Npoints*Np, sizeof(dfloat));

  matrixRightSolve(Np, Np, Vr, Np, Np, V, Dr[0]);
  matrixRightSolve(Np, Np, Vs, Np, Np, V, Ds[0]);
  matrixRightSolve(Np, Np, Vt, Np, Np, V, Dt[0]);

  free(V);
  free(Vr);
  free(Vs);
  free(Vt);

}

// ------------------------------------------------------------------------
// 1D INTERPOLATION MATRICES
// ------------------------------------------------------------------------

// assumes NpointsIn = (N+1)
void meshInterpolationMatrix1D(int N,
			       int NpointsIn, dfloat *rIn, 
			       int NpointsOut, dfloat *rOut, 
			       dfloat **I){
  
  dfloat *VIn, *VrIn;
  dfloat *VOut, *VrOut;
  
  int NpIn  = meshVandermonde1D(N, NpointsIn,   rIn, &VIn,  &VrIn);
  int NpOut = meshVandermonde1D(N, NpointsOut, rOut, &VOut, &VrOut);
  
  *I = (dfloat *) calloc(NpointsIn*NpointsOut, sizeof(dfloat));
  
  matrixRightSolve(NpointsOut, NpOut, VOut, NpointsIn, NpIn, VIn, *I);

  free(VIn);  free(VrIn); 
  free(VOut); free(VrOut);
}

// ------------------------------------------------------------------------
// 2D INTERPOLATION MATRICES
// ------------------------------------------------------------------------

// assumes NpointsIn = (N+1)*(N+2)/2
void meshInterpolationMatrixTri2D(int N,
				  int NpointsIn, dfloat *rIn, dfloat *sIn,
				  int NpointsOut, dfloat *rOut, dfloat *sOut,
				  dfloat **I){

  dfloat *VIn, *VrIn, *VsIn;
  dfloat *VOut, *VrOut, *VsOut;
  
  int NpIn  = meshVandermondeTri2D(N, NpointsIn, rIn, sIn, &VIn, &VrIn, &VsIn);
  int NpOut = meshVandermondeTri2D(N, NpointsOut, rOut, sOut, &VOut, &VrOut, &VsOut);
  
  *I = (dfloat *) calloc(NpointsIn*NpointsOut, sizeof(dfloat));
  
  matrixRightSolve(NpointsOut, NpOut, VOut, NpointsIn, NpIn, VIn, *I);

  free(VIn);  free(VrIn);  free(VsIn);
  free(VOut); free(VrOut); free(VsOut);
}


// ------------------------------------------------------------------------
// 3D INTERPOLATION MATRICES
// ------------------------------------------------------------------------


// assumes NpointsIn = (N+1)*(N+2)*(N+3)/6
void meshInterpolationMatrixTet3D(int N,
				  int NpointsIn,  dfloat *rIn,  dfloat *sIn,  dfloat *tIn,
				  int NpointsOut, dfloat *rOut, dfloat *sOut, dfloat *tOut,
				  dfloat **I){

  dfloat *VIn,  *VrIn,  *VsIn,  *VtIn;
  dfloat *VOut, *VrOut, *VsOut, *VtOut;
  
  int NpIn  = meshVandermondeTet3D(N, NpointsIn,  rIn,  sIn,  tIn,  &VIn,  &VrIn,  &VsIn,  &VtIn);
  int NpOut = meshVandermondeTet3D(N, NpointsOut, rOut, sOut, tOut, &VOut, &VrOut, &VsOut, &VtOut);
  
  *I = (dfloat *) calloc(NpointsIn*NpointsOut, sizeof(dfloat));
  
  matrixRightSolve(NpointsOut, NpOut, VOut, NpointsIn, NpIn, VIn, *I);

  free(VIn);  free(VrIn);  free(VsIn);  free(VtIn);
  free(VOut); free(VrOut); free(VsOut); free(VtOut);
}



// masMatrix = inv(V')*inv(V) = inv(V*V')
void meshMassMatrix(int Np, dfloat *V, dfloat **MM){

  *MM = (dfloat *) calloc(Np*Np, sizeof(dfloat));
  
  for(int n=0;n<Np;++n){
    for(int m=0;m<Np;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[n*Np+i]*V[m*Np+i];
      }
      MM[0][n*Np + m] = res;
    }
  }
  
  matrixInverse(Np, MM[0]);
}


// ------------------------------------------------------------------------
// 2D LIFT MATRIX
// ------------------------------------------------------------------------


void meshLiftMatrixTri2D(int N, int Np, int *faceNodes, dfloat *r, dfloat *s, dfloat **LIFT){


  dfloat *V, *Vr, *Vs, *MMf, *Vf, *Vrf;
  int Nfp = N+1;
  int Nfaces = 3;

  dfloat *Emat = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));
  dfloat *faceR = (dfloat*) calloc(Nfp, sizeof(dfloat));

  meshVandermondeTri2D(N, Np, r, s, &V, &Vr, &Vs);
  
  for(int f=0;f<Nfaces;++f){

    for(int n=0;n<Nfp;++n){
      if(f==0) faceR[n] = r[faceNodes[n + 0*Nfp]];
      if(f==1) faceR[n] = r[faceNodes[n + 1*Nfp]];
      if(f==2) faceR[n] = s[faceNodes[n + 2*Nfp]];
    }

    // compute mass matrix for nodes on face
    meshVandermonde1D(N, Nfp, faceR, &Vf, &Vrf);
    meshMassMatrix(Nfp, Vf, &MMf);

    for(int n=0;n<Nfp;++n){
      for(int m=0;m<Nfp;++m){
	int id = faceNodes[n+f*Nfp];
	Emat[id*Nfaces*Nfp + m + f*Nfp] = MMf[n*Nfp+m];
      }
    }
    
    free(Vf);
    free(Vrf);
    free(MMf);
  }
  
  
  // inv(mass matrix)*\I_n (L_i,L_j)_{edge_n}
  *LIFT = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));
  dfloat *tmp = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));

  //  LIFT = V*(V'*Emat);

  for(int n=0;n<Np;++n){
    for(int m=0;m<Nfp*Nfaces;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[i*Np+n]*Emat[i*Nfaces*Nfp+m];
      }
      tmp[n*Nfaces*Nfp+m] = res;
    }
  }

  for(int n=0;n<Np;++n){
    for(int m=0;m<Nfp*Nfaces;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[n*Np+i]*tmp[i*Nfaces*Nfp+m];
      }
      LIFT[0][n*Nfaces*Nfp+m] = res;
    }
  }
  
  free(Emat);
  free(faceR);
  free(V);
  free(Vr);
  free(Vs);
}

// ------------------------------------------------------------------------
// 3D LIFT MATRIX
// ------------------------------------------------------------------------

void meshLiftMatrixTet3D(int N, int Np, int *faceNodes, dfloat *r, dfloat *s, dfloat *t, dfloat **LIFT){


  dfloat *V, *Vr, *Vs, *Vt, *MMf, *Vf, *Vrf, *Vsf;
  int Nfp = (N+1)*(N+2)/2;
  int Nfaces = 4;

  dfloat *Emat = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));
  dfloat *faceR = (dfloat*) calloc(Nfp, sizeof(dfloat));
  dfloat *faceS = (dfloat*) calloc(Nfp, sizeof(dfloat));

  meshVandermondeTet3D(N, Np, r, s, t, &V, &Vr, &Vs, &Vt);
  
  for(int f=0;f<Nfaces;++f){

    for(int n=0;n<Nfp;++n){
      if(f==0){ faceR[n] = r[faceNodes[n + 0*Nfp]]; faceS[n] = s[faceNodes[n + 0*Nfp]];}
      if(f==1){ faceR[n] = r[faceNodes[n + 1*Nfp]]; faceS[n] = t[faceNodes[n + 1*Nfp]];}
      if(f==2){ faceR[n] = s[faceNodes[n + 2*Nfp]]; faceS[n] = t[faceNodes[n + 2*Nfp]];}
      if(f==3){ faceR[n] = s[faceNodes[n + 3*Nfp]]; faceS[n] = t[faceNodes[n + 3*Nfp]];}
    }

    // compute mass matrix for nodes on face
    meshVandermondeTri2D(N, Nfp, faceR, faceS, &Vf, &Vrf, &Vsf);
    meshMassMatrix(Nfp, Vf, &MMf);

    for(int n=0;n<Nfp;++n){
      for(int m=0;m<Nfp;++m){
	int id = faceNodes[n+f*Nfp];
	Emat[id*Nfaces*Nfp + m + f*Nfp] = MMf[n*Nfp+m];
      }
    }
    
    free(Vf);
    free(Vrf);
    free(Vsf);
    free(MMf);
  }
  
  
  // inv(mass matrix)*\I_n (L_i,L_j)_{edge_n}
  *LIFT = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));
  dfloat *tmp = (dfloat*) calloc(Np*Nfaces*Nfp, sizeof(dfloat));

  //  LIFT = V*(V'*Emat);

  for(int n=0;n<Np;++n){
    for(int m=0;m<Nfp*Nfaces;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[i*Np+n]*Emat[i*Nfaces*Nfp+m];
      }
      tmp[n*Nfaces*Nfp+m] = res;
    }
  }

  for(int n=0;n<Np;++n){
    for(int m=0;m<Nfp*Nfaces;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[n*Np+i]*tmp[i*Nfaces*Nfp+m];
      }
      LIFT[0][n*Nfaces*Nfp+m] = res;
    }
  }
  
  free(Emat);
  free(faceR);
  free(faceS);
  free(V);
  free(Vr);
  free(Vs);
  free(Vt);
}

void meshCubatureWeakDmatrices1D(int N, int Np, dfloat *V,
				 int cubNp, dfloat *cubr, dfloat *cubw,
				 dfloat **cubDrT, dfloat **cubProject){

  dfloat *cubV, *cubVr;

  meshVandermonde1D(N, cubNp, cubr, &cubV, &cubVr);

  // cubDrT = V*transpose(cVr)*diag(cubw);
  // cubProject = V*cV'*diag(cubw); %% relies on (transpose(cV)*diag(cubw)*cV being the identity)

  for(int n=0;n<cubNp;++n){
    for(int m=0;m<Np;++m){
      // scale by cubw
      cubVr[n*Np+m] *= cubw[n];
      cubV[n*Np+m]  *= cubw[n];
    }
  }

  *cubDrT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubProject = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));

  for(int n=0;n<Np;++n){
    for(int m=0;m<cubNp;++m){
      dfloat resP = 0, resDrT = 0;

      for(int i=0;i<Np;++i){
	dfloat Vni = V[n*Np+i];
	resDrT += Vni*cubVr[m*Np+i];
	resP   += Vni*cubV[m*Np+i];
      }

      cubDrT[0][n*cubNp+m] = resDrT;
      cubProject[0][n*cubNp+m] = resP;
    }
  }
  
  free(cubV);
  free(cubVr);
}


void meshCubatureWeakDmatricesTri2D(int N, int Np, dfloat *V,
				    int cubNp, dfloat *cubr, dfloat *cubs, dfloat *cubw,
				    dfloat **cubDrT, dfloat **cubDsT, dfloat **cubProject){

  dfloat *cubV, *cubVr, *cubVs;

  meshVandermondeTri2D(N, cubNp, cubr, cubs, &cubV, &cubVr, &cubVs);

  // cubDrT = V*transpose(cVr)*diag(cubw);
  // cubDsT = V*transpose(cVs)*diag(cubw);
  // cubProject = V*cV'*diag(cubw); %% relies on (transpose(cV)*diag(cubw)*cV being the identity)

  for(int n=0;n<cubNp;++n){
    for(int m=0;m<Np;++m){
      // scale by cubw
      cubVr[n*Np+m] *= cubw[n];
      cubVs[n*Np+m] *= cubw[n];
      cubV[n*Np+m]  *= cubw[n];
    }
  }

  *cubDrT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubDsT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubProject = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));

  for(int n=0;n<Np;++n){
    for(int m=0;m<cubNp;++m){
      dfloat resP = 0, resDrT = 0, resDsT = 0;

      for(int i=0;i<Np;++i){
	dfloat Vni = V[n*Np+i];
	resDrT += Vni*cubVr[m*Np+i];
	resDsT += Vni*cubVs[m*Np+i];
	resP   += Vni*cubV[m*Np+i];
      }

      cubDrT[0][n*cubNp+m] = resDrT;
      cubDsT[0][n*cubNp+m] = resDsT;
      cubProject[0][n*cubNp+m] = resP;
    }
  }
  
  free(cubV);
  free(cubVr);
  free(cubVs);
  
}

void meshCubatureWeakDmatricesTet3D(int N, int Np, dfloat *V,
				    int cubNp, dfloat *cubr, dfloat *cubs, dfloat *cubt, dfloat *cubw,
				    dfloat **cubDrT, dfloat **cubDsT, dfloat **cubDtT, dfloat **cubProject){

  dfloat *cubV, *cubVr, *cubVs, *cubVt;

  meshVandermondeTet3D(N, cubNp, cubr, cubs, cubt, &cubV, &cubVr, &cubVs, &cubVt);

  // cubDrT = V*transpose(cVr)*diag(cubw);
  // cubDsT = V*transpose(cVs)*diag(cubw);
  // cubDtT = V*transpose(cVt)*diag(cubw);
  // cubProject = V*cV'*diag(cubw); %% relies on (transpose(cV)*diag(cubw)*cV being the identity)

  for(int n=0;n<cubNp;++n){
    for(int m=0;m<Np;++m){
      // scale by cubw
      cubVr[n*Np+m] *= cubw[n];
      cubVs[n*Np+m] *= cubw[n];
      cubVt[n*Np+m] *= cubw[n];
      cubV[n*Np+m]  *= cubw[n];
    }
  }

  *cubDrT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubDsT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubDtT = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));
  *cubProject = (dfloat*) calloc(cubNp*Np, sizeof(dfloat));

  for(int n=0;n<Np;++n){
    for(int m=0;m<cubNp;++m){
      dfloat resP = 0, resDrT = 0, resDsT = 0, resDtT = 0;

      for(int i=0;i<Np;++i){
	dfloat Vni = V[n*Np+i];
	resDrT += Vni*cubVr[m*Np+i];
	resDsT += Vni*cubVs[m*Np+i];
	resDtT += Vni*cubVt[m*Np+i];
	resP   += Vni*cubV[m*Np+i];
      }

      cubDrT[0][n*cubNp+m] = resDrT;
      cubDsT[0][n*cubNp+m] = resDsT;
      cubDtT[0][n*cubNp+m] = resDtT;
      cubProject[0][n*cubNp+m] = resP;
    }
  }
  
  free(cubV);
  free(cubVr);
  free(cubVs);
  free(cubVt);
  
}

int meshCubatureSurfaceMatricesTri2D(int N, int Np, dfloat *r, dfloat *s, dfloat *V, int *faceNodes,
				     int intNfp,  dfloat **intInterp, dfloat **intLIFT){

  int Nfaces = 3;
  int Nfp = N+1;

  dfloat *z, *w;

  //Surface cubature per face
  meshJacobiGQ(0,0,intNfp-1, &z, &w);

  dfloat *ir = (dfloat*) calloc(intNfp*Nfaces, sizeof(dfloat));
  dfloat *is = (dfloat*) calloc(intNfp*Nfaces, sizeof(dfloat));
  dfloat *iw = (dfloat*) calloc(intNfp*Nfaces, sizeof(dfloat));

  for(int n=0;n<intNfp;++n){
    ir[0*intNfp + n] =  z[n];
    ir[1*intNfp + n] = -z[n];
    ir[2*intNfp + n] = -1.0;

    is[0*intNfp + n] = -1.0;
    is[1*intNfp + n] =  z[n];
    is[2*intNfp + n] = -z[n];

    iw[0*intNfp + n] =  w[n];
    iw[1*intNfp + n] =  w[n];
    iw[2*intNfp + n] =  w[n];
  }

  dfloat *sInterp;
  meshInterpolationMatrixTri2D(N, Np, r, s, Nfaces*intNfp, ir, is, &sInterp);

  *intInterp = (dfloat*) calloc(intNfp*Nfaces*Nfp, sizeof(dfloat));
  for(int n=0;n<intNfp;++n){
    for(int m=0;m<Nfp;++m){
      intInterp[0][0*intNfp*Nfp + n*Nfp + m] = sInterp[(n+0*intNfp)*Np+faceNodes[0*Nfp+m]];
      intInterp[0][1*intNfp*Nfp + n*Nfp + m] = sInterp[(n+1*intNfp)*Np+faceNodes[1*Nfp+m]];
      intInterp[0][2*intNfp*Nfp + n*Nfp + m] = sInterp[(n+2*intNfp)*Np+faceNodes[2*Nfp+m]];
    }
  }

  // integration node lift matrix
  //iLIFT = V*V'*sInterp'*diag(iw(:));
  for(int n=0;n<Nfaces*intNfp;++n){
    for(int m=0;m<Np;++m){
	// scale by cubw
	sInterp[n*Np+m] *= iw[n];
    }
  }

  dfloat *tmp = (dfloat*) calloc(Np*Nfaces*intNfp, sizeof(dfloat));

  for(int n=0;n<Nfaces*intNfp;++n){
    for(int m=0;m<Np;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[i*Np+m]*sInterp[n*Np+i];
      }
      tmp[m*Nfaces*intNfp+n] = res;
    }
  }

  *intLIFT = (dfloat*) calloc(Nfaces*intNfp*Np, sizeof(dfloat));

  for(int n=0;n<Nfaces*intNfp;++n){
    for(int m=0;m<Np;++m){
      dfloat res = 0;
      for(int i=0;i<Np;++i){
	res += V[m*Np+i]*tmp[i*Nfaces*intNfp+n];
      }
      intLIFT[0][m*Nfaces*intNfp+n] = res;
    }
  }

  free(ir);  free(is);  free(iw);  free(sInterp); free(tmp);
  
  return Nfaces*intNfp;
}

void meshInterpolateHex3D(dfloat *I, dfloat *x, int N, dfloat *Ix, int M){

  dfloat *Ix1 = (dfloat*) calloc(N*N*M, sizeof(dfloat));
  dfloat *Ix2 = (dfloat*) calloc(N*M*M, sizeof(dfloat));

  for(int k=0;k<N;++k){
    for(int j=0;j<N;++j){
      for(int i=0;i<M;++i){
	dfloat tmp = 0;
	for(int n=0;n<N;++n){
	  tmp += I[i*N + n]*x[k*N*N+j*N+n];
	}
	Ix1[k*N*M+j*M+i] = tmp;
      }
    }
  }

  for(int k=0;k<N;++k){
    for(int j=0;j<M;++j){
      for(int i=0;i<M;++i){
	dfloat tmp = 0;
	for(int n=0;n<N;++n){
	  tmp += I[j*N + n]*Ix1[k*N*M+n*M+i];
	}
	Ix2[k*M*M+j*M+i] = tmp;
      }
    }
  }

  for(int k=0;k<M;++k){
    for(int j=0;j<M;++j){
      for(int i=0;i<M;++i){
	dfloat tmp = 0;
	for(int n=0;n<N;++n){
	  tmp += I[k*N + n]*Ix2[n*M*M+j*M+i];
	}
	Ix[k*M*M+j*M+i] = tmp;
      }
    }
  }

  free(Ix1);
  free(Ix2);
  
}

void meshInterpolateTet3D(dfloat *I, dfloat *x, int N, dfloat *Ix, int M){

  for(int m=0;m<M;++m){
    dfloat res = 0;
    for(int n=0;n<N;++n){
      res += I[m*N+n]*x[n];
    }
    Ix[m] = res;
  }
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/6: meshBasis.hpp
// RELATIVE PATH: axhelm-cuda/meshBasis.hpp
////////////////////////////////////////////////////////////////////////////////

#ifndef __MESH_BASIS
#define __MESH_BASIS

// extern "C" is required
extern "C"
{
void dgesv_ (int *NrowsA, int *NcolsA, double *A, int *LDA, int *ipiv,  double *B, int *LDB, int *info);
void dgeev_ (char *JOBVL, char *JOBVR, int *N, double *A, int *LDA, double *WR, double *WI, double *VL, int *LDVL, double *VR, int *LDVR, double *WORK, int *LWORK, int *INFO );
void dgetrf_(int* M, int *N, double* A, int* lda, int* IPIV, int* INFO);
void dgetri_(int* N, double* A, int* lda, int* IPIV, double* WORK, int* lwork, int* INFO);
}


void matrixInverse(int N, dfloat *A);
void matrixEig(int N, dfloat *A, dfloat *VR, dfloat *WR, dfloat *WI);

void readDfloatArray(FILE *fp, const char *label, dfloat **A, int *Nrows, int* Ncols);
void readIntArray(FILE *fp, const char *label, int **A, int *Nrows, int* Ncols);

void meshMassMatrix(int Np, dfloat *V, dfloat **MM);
int meshVandermonde1D(int N, int Npoints, dfloat *r, dfloat **V, dfloat **Vr);

dfloat mygamma(dfloat x);
int meshJacobiGQ(dfloat alpha, dfloat beta, int N, dfloat **x, dfloat **w);
int meshJacobiGL(dfloat alpha, dfloat beta, int N, dfloat **x, dfloat **w);

dfloat meshJacobiP(dfloat a, dfloat alpha, dfloat beta, int N);
dfloat meshGradJacobiP(dfloat a, dfloat alpha, dfloat beta, int N);

void meshOrthonormalBasis1D(dfloat a, int i, dfloat *P, dfloat *Pr);
void meshOrthonormalBasisTri2D(dfloat a, dfloat b, int i, int j, dfloat *P, dfloat *Pr, dfloat *Ps);
void meshOrthonormalBasisQuad2D(dfloat a, dfloat b, int i, int j, dfloat *P, dfloat *Pr, dfloat *Ps);
void meshOrthonormalBasisTet3D(dfloat a, dfloat b, dfloat c, int i, int j, int k, dfloat *P, dfloat *Pr, dfloat *Ps, dfloat *Pt);
void meshOrthonormalBasisHex3D(dfloat a, dfloat b, dfloat c, int i, int j, int k, dfloat *P, dfloat *Pr, dfloat *Ps, dfloat *Pt);

int meshVandermonde1D(int N, int Npoints, dfloat *r, dfloat **V, dfloat **Vr);
int meshVandermondeTri2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **V, dfloat **Vr, dfloat **Vs);
int meshVandermondeQuad2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **V, dfloat **Vr, dfloat **Vs);
int meshVandermondeTet3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t,
    dfloat **V, dfloat **Vr, dfloat **Vs, dfloat **Vt);
int meshVandermondeHex3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **V, dfloat **Vr, dfloat **Vs, dfloat **Vt);

void matrixRightSolve(int NrowsA, int NcolsA, dfloat *A, int NrowsB, int NcolsB, dfloat *B, dfloat *C);
void matrixEig(int N, dfloat *A, dfloat *VR, dfloat *WR, dfloat *WI);
void matrixPrint(FILE *fp, const char *mess, int Nrows, int Ncols, dfloat *A);
void matrixCompare(FILE *fp, const char *mess, int Nrows, int Ncols, dfloat *A, dfloat *B);

void meshDmatrix1D(int N, int Npoints, dfloat *r, dfloat **Dr);
void meshDmatricesTri2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **Dr, dfloat **Ds);
void meshDmatricesQuad2D(int N, int Npoints, dfloat *r, dfloat *s, dfloat **Dr, dfloat **Ds);
void meshDmatricesTet3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **Dr, dfloat **Ds, dfloat **Dt);
void meshDmatricesHex3D(int N, int Npoints, dfloat *r, dfloat *s, dfloat *t, dfloat **Dr, dfloat **Ds, dfloat **Dt);

void meshContinuousFilterMatrix1D(int N, int Nlow, dfloat *r, dfloat **F);

void meshInterpolationMatrix1D(int N,
    int NpointsIn, dfloat *rIn, 
    int NpointsOut, dfloat *rOut,
    dfloat **I);

void meshInterpolationMatrixTri2D(int N,
    int NpointsIn, dfloat *rIn, dfloat *sIn,
    int NpointsOut, dfloat *rOut, dfloat *sOut,
    dfloat **I);

void meshInterpolationMatrixTet3D(int N,
    int NpointsIn,  dfloat *rIn,  dfloat *sIn,  dfloat *tIn,
    int NpointsOut, dfloat *rOut, dfloat *sOut, dfloat *tOut,
    dfloat **I);

void meshMassMatrix(int Np, dfloat *V, dfloat **MM);

void meshLiftMatrixTri2D(int N, int Np, int *faceNodes, dfloat *r, dfloat *s, dfloat **LIFT);
void meshLiftMatrixTet3D(int N, int Np, int *faceNodes, dfloat *r, dfloat *s, dfloat *t, dfloat **LIFT);

void meshCubatureWeakDmatrices1D(int N, int Np, dfloat *V,
    int cubNp, dfloat *cubr, dfloat *cubw,
    dfloat **cubDrT, dfloat **cubProject);

void meshCubatureWeakDmatricesTri2D(int N, int Np, dfloat *V,
    int cubNp, dfloat *cubr, dfloat *cubs, dfloat *cubw,
    dfloat **cubDrT, dfloat **cubDsT, dfloat **cubProject);

void meshCubatureWeakDmatricesTet3D(int N, int Np, dfloat *V,
    int cubNp, dfloat *cubr, dfloat *cubs, dfloat *cubt, dfloat *cubw,
    dfloat **cubDrT, dfloat **cubDsT, dfloat **cubDtT, dfloat **cubProject);

int meshCubatureSurfaceMatricesTri2D(int N, int Np, dfloat *r, dfloat *s, dfloat *V, int *faceNodes,
    int intNfp,  dfloat **intInterp, dfloat **intLIFT);


void meshReferenceBK1(int Nq, int cubNq, const int numElements, const dfloat *ggeo, const dfloat *INToC, const dfloat *q,  dfloat * __restrict__ Aq);

void meshReferenceBK3(int Nq,
    int cubNq,
    const int numElements,
    dfloat lambda,
    const dfloat *  ggeo,
    const dfloat *  INToC,
    const dfloat *  cubD,
    const dfloat *  solIn,
    dfloat *  solOut);

void meshReferenceBK5(int Nq,
    int Nelements,
    dfloat lambda,
    const dfloat *  ggeo,
    const dfloat *  cubD,
    const dfloat * qIII,
    dfloat *lapqIII);
#endif



////////////////////////////////////////////////////////////////////////////////
// FILE 6/6: meshNodesTet3D.h
// RELATIVE PATH: axhelm-cuda/meshNodesTet3D.h
////////////////////////////////////////////////////////////////////////////////

dfloat rst_N01[4][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N02[10][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 0.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -0.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { 0.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, 0.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N03[20][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.447213595499958, -1.000000000000000, -1.000000000000000 }, 
  { 0.447213595499958, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.447213595499958, -1.000000000000000 }, 
  { -0.333333333333333, -0.333333333333333, -1.000000000000000 }, 
  { 0.447213595499958, -0.447213595499958, -1.000000000000000 }, 
  { -1.000000000000000, 0.447213595499958, -1.000000000000000 }, 
  { -0.447213595499958, 0.447213595499958, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.447213595499958 }, 
  { -0.333333333333333, -1.000000000000000, -0.333333333333333 }, 
  { 0.447213595499958, -1.000000000000000, -0.447213595499958 }, 
  { -1.000000000000000, -0.333333333333333, -0.333333333333333 }, 
  { -0.333333333333333, -0.333333333333333, -0.333333333333333 }, 
  { -1.000000000000000, 0.447213595499958, -0.447213595499958 }, 
  { -1.000000000000000, -1.000000000000000, 0.447213595499958 }, 
  { -0.447213595499958, -1.000000000000000, 0.447213595499958 }, 
  { -1.000000000000000, -0.447213595499958, 0.447213595499958 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N04[35][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.654653670707977, -1.000000000000000, -1.000000000000000 }, 
  { 0.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 0.654653670707977, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.654653670707977, -1.000000000000000 }, 
  { -0.551583572090994, -0.551583572090994, -1.000000000000000 }, 
  { 0.103167144181987, -0.551583572090994, -1.000000000000000 }, 
  { 0.654653670707977, -0.654653670707977, -1.000000000000000 }, 
  { -1.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -0.551583572090994, 0.103167144181987, -1.000000000000000 }, 
  { -0.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 0.654653670707977, -1.000000000000000 }, 
  { -0.654653670707977, 0.654653670707977, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.654653670707977 }, 
  { -0.551583572090994, -1.000000000000000, -0.551583572090994 }, 
  { 0.103167144181987, -1.000000000000000, -0.551583572090994 }, 
  { 0.654653670707977, -1.000000000000000, -0.654653670707977 }, 
  { -1.000000000000000, -0.551583572090993, -0.551583572090994 }, 
  { -0.500000000000000, -0.500000000000000, -0.500000000000000 }, 
  { 0.103167144181987, -0.551583572090993, -0.551583572090994 }, 
  { -1.000000000000000, 0.103167144181987, -0.551583572090994 }, 
  { -0.551583572090994, 0.103167144181987, -0.551583572090994 }, 
  { -1.000000000000000, 0.654653670707977, -0.654653670707977 }, 
  { -1.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -0.551583572090994, -1.000000000000000, 0.103167144181987 }, 
  { 0.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -0.551583572090993, 0.103167144181987 }, 
  { -0.551583572090994, -0.551583572090993, 0.103167144181987 }, 
  { -1.000000000000000, 0.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 0.654653670707977 }, 
  { -0.654653670707977, -1.000000000000000, 0.654653670707977 }, 
  { -1.000000000000000, -0.654653670707977, 0.654653670707977 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N05[56][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.765055323929465, -1.000000000000000, -1.000000000000000 }, 
  { -0.285231516480645, -1.000000000000000, -1.000000000000000 }, 
  { 0.285231516480645, -1.000000000000000, -1.000000000000000 }, 
  { 0.765055323929465, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.765055323929465, -1.000000000000000 }, 
  { -0.688543464649940, -0.688543464649940, -1.000000000000000 }, 
  { -0.165752193680209, -0.668495612639582, -1.000000000000000 }, 
  { 0.377086929299879, -0.688543464649940, -1.000000000000000 }, 
  { 0.765055323929465, -0.765055323929465, -1.000000000000000 }, 
  { -1.000000000000000, -0.285231516480645, -1.000000000000000 }, 
  { -0.668495612639582, -0.165752193680209, -1.000000000000000 }, 
  { -0.165752193680209, -0.165752193680209, -1.000000000000000 }, 
  { 0.285231516480645, -0.285231516480645, -1.000000000000000 }, 
  { -1.000000000000000, 0.285231516480645, -1.000000000000000 }, 
  { -0.688543464649939, 0.377086929299879, -1.000000000000000 }, 
  { -0.285231516480645, 0.285231516480645, -1.000000000000000 }, 
  { -1.000000000000000, 0.765055323929465, -1.000000000000000 }, 
  { -0.765055323929465, 0.765055323929465, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.765055323929465 }, 
  { -0.688543464649940, -1.000000000000000, -0.688543464649940 }, 
  { -0.165752193680209, -1.000000000000000, -0.668495612639582 }, 
  { 0.377086929299879, -1.000000000000000, -0.688543464649939 }, 
  { 0.765055323929465, -1.000000000000000, -0.765055323929465 }, 
  { -1.000000000000000, -0.688543464649940, -0.688543464649940 }, 
  { -0.622331815219382, -0.622331815219382, -0.622331815219382 }, 
  { -0.133004554341855, -0.622331815219382, -0.622331815219382 }, 
  { 0.377086929299879, -0.688543464649940, -0.688543464649940 }, 
  { -1.000000000000000, -0.165752193680209, -0.668495612639582 }, 
  { -0.622331815219382, -0.133004554341855, -0.622331815219382 }, 
  { -0.165752193680209, -0.165752193680209, -0.668495612639582 }, 
  { -1.000000000000000, 0.377086929299879, -0.688543464649939 }, 
  { -0.688543464649940, 0.377086929299879, -0.688543464649939 }, 
  { -1.000000000000000, 0.765055323929465, -0.765055323929465 }, 
  { -1.000000000000000, -1.000000000000000, -0.285231516480645 }, 
  { -0.668495612639583, -1.000000000000000, -0.165752193680209 }, 
  { -0.165752193680209, -1.000000000000000, -0.165752193680209 }, 
  { 0.285231516480645, -1.000000000000000, -0.285231516480645 }, 
  { -1.000000000000000, -0.668495612639582, -0.165752193680209 }, 
  { -0.622331815219382, -0.622331815219382, -0.133004554341855 }, 
  { -0.165752193680209, -0.668495612639582, -0.165752193680209 }, 
  { -1.000000000000000, -0.165752193680209, -0.165752193680209 }, 
  { -0.668495612639582, -0.165752193680209, -0.165752193680209 }, 
  { -1.000000000000000, 0.285231516480645, -0.285231516480645 }, 
  { -1.000000000000000, -1.000000000000000, 0.285231516480645 }, 
  { -0.688543464649940, -1.000000000000000, 0.377086929299879 }, 
  { -0.285231516480645, -1.000000000000000, 0.285231516480645 }, 
  { -1.000000000000000, -0.688543464649939, 0.377086929299879 }, 
  { -0.688543464649940, -0.688543464649939, 0.377086929299879 }, 
  { -1.000000000000000, -0.285231516480645, 0.285231516480645 }, 
  { -1.000000000000000, -1.000000000000000, 0.765055323929465 }, 
  { -0.765055323929465, -1.000000000000000, 0.765055323929465 }, 
  { -1.000000000000000, -0.765055323929465, 0.765055323929465 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N06[84][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.830223896278567, -1.000000000000000, -1.000000000000000 }, 
  { -0.468848793470714, -1.000000000000000, -1.000000000000000 }, 
  { 0.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 0.468848793470714, -1.000000000000000, -1.000000000000000 }, 
  { 0.830223896278567, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.830223896278567, -1.000000000000000 }, 
  { -0.773622922202285, -0.773622922202284, -1.000000000000000 }, 
  { -0.360567121835569, -0.758731085969035, -1.000000000000000 }, 
  { 0.119298207804603, -0.758731085969035, -1.000000000000000 }, 
  { 0.547245844404568, -0.773622922202284, -1.000000000000000 }, 
  { 0.830223896278567, -0.830223896278567, -1.000000000000000 }, 
  { -1.000000000000000, -0.468848793470714, -1.000000000000000 }, 
  { -0.758731085969035, -0.360567121835569, -1.000000000000000 }, 
  { -0.333333333333333, -0.333333333333333, -1.000000000000000 }, 
  { 0.119298207804604, -0.360567121835569, -1.000000000000000 }, 
  { 0.468848793470714, -0.468848793470714, -1.000000000000000 }, 
  { -1.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -0.758731085969035, 0.119298207804603, -1.000000000000000 }, 
  { -0.360567121835569, 0.119298207804603, -1.000000000000000 }, 
  { 0.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 0.468848793470714, -1.000000000000000 }, 
  { -0.773622922202284, 0.547245844404568, -1.000000000000000 }, 
  { -0.468848793470714, 0.468848793470714, -1.000000000000000 }, 
  { -1.000000000000000, 0.830223896278567, -1.000000000000000 }, 
  { -0.830223896278567, 0.830223896278567, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.830223896278567 }, 
  { -0.773622922202285, -1.000000000000000, -0.773622922202284 }, 
  { -0.360567121835569, -1.000000000000000, -0.758731085969035 }, 
  { 0.119298207804603, -1.000000000000000, -0.758731085969035 }, 
  { 0.547245844404568, -1.000000000000000, -0.773622922202284 }, 
  { 0.830223896278567, -1.000000000000000, -0.830223896278567 }, 
  { -1.000000000000000, -0.773622922202284, -0.773622922202284 }, 
  { -0.710802806967777, -0.710802806967776, -0.710802806967777 }, 
  { -0.305827490438019, -0.694172509561981, -0.694172509561981 }, 
  { 0.132408420903329, -0.710802806967776, -0.710802806967777 }, 
  { 0.547245844404568, -0.773622922202284, -0.773622922202284 }, 
  { -1.000000000000000, -0.360567121835569, -0.758731085969035 }, 
  { -0.694172509561981, -0.305827490438019, -0.694172509561981 }, 
  { -0.305827490438019, -0.305827490438019, -0.694172509561981 }, 
  { 0.119298207804604, -0.360567121835569, -0.758731085969035 }, 
  { -1.000000000000000, 0.119298207804603, -0.758731085969035 }, 
  { -0.710802806967776, 0.132408420903329, -0.710802806967777 }, 
  { -0.360567121835569, 0.119298207804603, -0.758731085969035 }, 
  { -1.000000000000000, 0.547245844404568, -0.773622922202284 }, 
  { -0.773622922202284, 0.547245844404568, -0.773622922202284 }, 
  { -1.000000000000000, 0.830223896278567, -0.830223896278567 }, 
  { -1.000000000000000, -1.000000000000000, -0.468848793470714 }, 
  { -0.758731085969035, -1.000000000000000, -0.360567121835569 }, 
  { -0.333333333333333, -1.000000000000000, -0.333333333333333 }, 
  { 0.119298207804604, -1.000000000000000, -0.360567121835569 }, 
  { 0.468848793470714, -1.000000000000000, -0.468848793470714 }, 
  { -1.000000000000000, -0.758731085969035, -0.360567121835569 }, 
  { -0.694172509561981, -0.694172509561981, -0.305827490438019 }, 
  { -0.305827490438019, -0.694172509561981, -0.305827490438019 }, 
  { 0.119298207804603, -0.758731085969035, -0.360567121835569 }, 
  { -1.000000000000000, -0.333333333333333, -0.333333333333333 }, 
  { -0.694172509561981, -0.305827490438019, -0.305827490438019 }, 
  { -0.333333333333333, -0.333333333333333, -0.333333333333333 }, 
  { -1.000000000000000, 0.119298207804604, -0.360567121835569 }, 
  { -0.758731085969035, 0.119298207804604, -0.360567121835569 }, 
  { -1.000000000000000, 0.468848793470714, -0.468848793470714 }, 
  { -1.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -0.758731085969035, -1.000000000000000, 0.119298207804604 }, 
  { -0.360567121835569, -1.000000000000000, 0.119298207804604 }, 
  { 0.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -0.758731085969035, 0.119298207804604 }, 
  { -0.710802806967777, -0.710802806967776, 0.132408420903329 }, 
  { -0.360567121835569, -0.758731085969035, 0.119298207804604 }, 
  { -1.000000000000000, -0.360567121835569, 0.119298207804604 }, 
  { -0.758731085969035, -0.360567121835569, 0.119298207804603 }, 
  { -1.000000000000000, 0.000000000000000, -0.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 0.468848793470714 }, 
  { -0.773622922202284, -1.000000000000000, 0.547245844404568 }, 
  { -0.468848793470714, -1.000000000000000, 0.468848793470714 }, 
  { -1.000000000000000, -0.773622922202284, 0.547245844404568 }, 
  { -0.773622922202284, -0.773622922202284, 0.547245844404568 }, 
  { -1.000000000000000, -0.468848793470714, 0.468848793470714 }, 
  { -1.000000000000000, -1.000000000000000, 0.830223896278567 }, 
  { -0.830223896278567, -1.000000000000000, 0.830223896278567 }, 
  { -1.000000000000000, -0.830223896278567, 0.830223896278567 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N07[120][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.871740148509607, -1.000000000000000, -1.000000000000000 }, 
  { -0.591700181433142, -1.000000000000000, -1.000000000000000 }, 
  { -0.209299217902479, -1.000000000000000, -1.000000000000000 }, 
  { 0.209299217902479, -1.000000000000000, -1.000000000000000 }, 
  { 0.591700181433142, -1.000000000000000, -1.000000000000000 }, 
  { 0.871740148509607, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.871740148509607, -1.000000000000000 }, 
  { -0.825283816702066, -0.825283816702066, -1.000000000000000 }, 
  { -0.502211370361116, -0.806699305454614, -1.000000000000000 }, 
  { -0.098958296334783, -0.802083407330433, -1.000000000000000 }, 
  { 0.308910675815730, -0.806699305454614, -1.000000000000000 }, 
  { 0.650567633404132, -0.825283816702066, -1.000000000000000 }, 
  { 0.871740148509606, -0.871740148509606, -1.000000000000000 }, 
  { -1.000000000000000, -0.591700181433142, -1.000000000000000 }, 
  { -0.806699305454614, -0.502211370361116, -1.000000000000000 }, 
  { -0.466671445131973, -0.466671445131973, -1.000000000000000 }, 
  { -0.066657109736054, -0.466671445131973, -1.000000000000000 }, 
  { 0.308910675815730, -0.502211370361116, -1.000000000000000 }, 
  { 0.591700181433142, -0.591700181433142, -1.000000000000000 }, 
  { -1.000000000000000, -0.209299217902479, -1.000000000000000 }, 
  { -0.802083407330434, -0.098958296334783, -1.000000000000000 }, 
  { -0.466671445131973, -0.066657109736054, -1.000000000000000 }, 
  { -0.098958296334783, -0.098958296334783, -1.000000000000000 }, 
  { 0.209299217902479, -0.209299217902479, -1.000000000000000 }, 
  { -1.000000000000000, 0.209299217902479, -1.000000000000000 }, 
  { -0.806699305454614, 0.308910675815730, -1.000000000000000 }, 
  { -0.502211370361116, 0.308910675815730, -1.000000000000000 }, 
  { -0.209299217902479, 0.209299217902479, -1.000000000000000 }, 
  { -1.000000000000000, 0.591700181433142, -1.000000000000000 }, 
  { -0.825283816702066, 0.650567633404131, -1.000000000000000 }, 
  { -0.591700181433142, 0.591700181433142, -1.000000000000000 }, 
  { -1.000000000000000, 0.871740148509606, -1.000000000000000 }, 
  { -0.871740148509607, 0.871740148509606, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.871740148509607 }, 
  { -0.825283816702066, -1.000000000000000, -0.825283816702066 }, 
  { -0.502211370361116, -1.000000000000000, -0.806699305454614 }, 
  { -0.098958296334784, -1.000000000000000, -0.802083407330433 }, 
  { 0.308910675815730, -1.000000000000000, -0.806699305454614 }, 
  { 0.650567633404132, -1.000000000000000, -0.825283816702066 }, 
  { 0.871740148509607, -1.000000000000000, -0.871740148509606 }, 
  { -1.000000000000000, -0.825283816702066, -0.825283816702066 }, 
  { -0.769697876091516, -0.769697876091516, -0.769697876091516 }, 
  { -0.444458691747615, -0.747954425801985, -0.747954425801985 }, 
  { -0.059632456648416, -0.747954425801985, -0.747954425801985 }, 
  { 0.309093628274547, -0.769697876091516, -0.769697876091516 }, 
  { 0.650567633404132, -0.825283816702066, -0.825283816702066 }, 
  { -1.000000000000000, -0.502211370361115, -0.806699305454614 }, 
  { -0.747954425801985, -0.444458691747615, -0.747954425801985 }, 
  { -0.422098014845660, -0.422098014845660, -0.733705955463021 }, 
  { -0.059632456648416, -0.444458691747615, -0.747954425801985 }, 
  { 0.308910675815730, -0.502211370361116, -0.806699305454615 }, 
  { -1.000000000000000, -0.098958296334783, -0.802083407330433 }, 
  { -0.747954425801985, -0.059632456648416, -0.747954425801985 }, 
  { -0.444458691747615, -0.059632456648416, -0.747954425801985 }, 
  { -0.098958296334783, -0.098958296334783, -0.802083407330433 }, 
  { -1.000000000000000, 0.308910675815730, -0.806699305454614 }, 
  { -0.769697876091516, 0.309093628274547, -0.769697876091516 }, 
  { -0.502211370361116, 0.308910675815730, -0.806699305454614 }, 
  { -1.000000000000000, 0.650567633404132, -0.825283816702066 }, 
  { -0.825283816702066, 0.650567633404132, -0.825283816702066 }, 
  { -1.000000000000000, 0.871740148509606, -0.871740148509606 }, 
  { -1.000000000000000, -1.000000000000000, -0.591700181433142 }, 
  { -0.806699305454614, -1.000000000000000, -0.502211370361116 }, 
  { -0.466671445131973, -1.000000000000000, -0.466671445131973 }, 
  { -0.066657109736054, -1.000000000000000, -0.466671445131973 }, 
  { 0.308910675815730, -1.000000000000000, -0.502211370361115 }, 
  { 0.591700181433142, -1.000000000000000, -0.591700181433142 }, 
  { -1.000000000000000, -0.806699305454614, -0.502211370361116 }, 
  { -0.747954425801985, -0.747954425801985, -0.444458691747614 }, 
  { -0.422098014845660, -0.733705955463021, -0.422098014845660 }, 
  { -0.059632456648416, -0.747954425801985, -0.444458691747614 }, 
  { 0.308910675815730, -0.806699305454614, -0.502211370361116 }, 
  { -1.000000000000000, -0.466671445131973, -0.466671445131973 }, 
  { -0.733705955463021, -0.422098014845660, -0.422098014845660 }, 
  { -0.422098014845660, -0.422098014845660, -0.422098014845660 }, 
  { -0.066657109736054, -0.466671445131973, -0.466671445131973 }, 
  { -1.000000000000000, -0.066657109736054, -0.466671445131973 }, 
  { -0.747954425801985, -0.059632456648416, -0.444458691747614 }, 
  { -0.466671445131973, -0.066657109736054, -0.466671445131973 }, 
  { -1.000000000000000, 0.308910675815730, -0.502211370361116 }, 
  { -0.806699305454615, 0.308910675815730, -0.502211370361116 }, 
  { -1.000000000000000, 0.591700181433142, -0.591700181433142 }, 
  { -1.000000000000000, -1.000000000000000, -0.209299217902479 }, 
  { -0.802083407330434, -1.000000000000000, -0.098958296334783 }, 
  { -0.466671445131973, -1.000000000000000, -0.066657109736054 }, 
  { -0.098958296334783, -1.000000000000000, -0.098958296334783 }, 
  { 0.209299217902479, -1.000000000000000, -0.209299217902479 }, 
  { -1.000000000000000, -0.802083407330433, -0.098958296334783 }, 
  { -0.747954425801985, -0.747954425801985, -0.059632456648416 }, 
  { -0.444458691747615, -0.747954425801985, -0.059632456648416 }, 
  { -0.098958296334783, -0.802083407330433, -0.098958296334783 }, 
  { -1.000000000000000, -0.466671445131973, -0.066657109736054 }, 
  { -0.747954425801985, -0.444458691747614, -0.059632456648416 }, 
  { -0.466671445131973, -0.466671445131973, -0.066657109736054 }, 
  { -1.000000000000000, -0.098958296334783, -0.098958296334783 }, 
  { -0.802083407330434, -0.098958296334783, -0.098958296334783 }, 
  { -1.000000000000000, 0.209299217902479, -0.209299217902479 }, 
  { -1.000000000000000, -1.000000000000000, 0.209299217902479 }, 
  { -0.806699305454615, -1.000000000000000, 0.308910675815730 }, 
  { -0.502211370361116, -1.000000000000000, 0.308910675815730 }, 
  { -0.209299217902479, -1.000000000000000, 0.209299217902479 }, 
  { -1.000000000000000, -0.806699305454614, 0.308910675815730 }, 
  { -0.769697876091516, -0.769697876091516, 0.309093628274547 }, 
  { -0.502211370361116, -0.806699305454614, 0.308910675815730 }, 
  { -1.000000000000000, -0.502211370361116, 0.308910675815730 }, 
  { -0.806699305454615, -0.502211370361116, 0.308910675815730 }, 
  { -1.000000000000000, -0.209299217902479, 0.209299217902479 }, 
  { -1.000000000000000, -1.000000000000000, 0.591700181433142 }, 
  { -0.825283816702066, -1.000000000000000, 0.650567633404132 }, 
  { -0.591700181433142, -1.000000000000000, 0.591700181433142 }, 
  { -1.000000000000000, -0.825283816702066, 0.650567633404132 }, 
  { -0.825283816702066, -0.825283816702066, 0.650567633404132 }, 
  { -1.000000000000000, -0.591700181433142, 0.591700181433143 }, 
  { -1.000000000000000, -1.000000000000000, 0.871740148509607 }, 
  { -0.871740148509607, -1.000000000000000, 0.871740148509606 }, 
  { -1.000000000000000, -0.871740148509606, 0.871740148509607 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N08[165][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.899757995411460, -1.000000000000000, -1.000000000000000 }, 
  { -0.677186279510738, -1.000000000000000, -1.000000000000000 }, 
  { -0.363117463826178, -1.000000000000000, -1.000000000000000 }, 
  { 0.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 0.363117463826178, -1.000000000000000, -1.000000000000000 }, 
  { 0.677186279510738, -1.000000000000000, -1.000000000000000 }, 
  { 0.899757995411460, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.899757995411460, -1.000000000000000 }, 
  { -0.861709494494173, -0.861709494494173, -1.000000000000000 }, 
  { -0.602621886086653, -0.843392748647345, -1.000000000000000 }, 
  { -0.265044207129911, -0.836392678593849, -1.000000000000000 }, 
  { 0.101436885723760, -0.836392678593849, -1.000000000000000 }, 
  { 0.446014634733998, -0.843392748647345, -1.000000000000000 }, 
  { 0.723418988988346, -0.861709494494173, -1.000000000000000 }, 
  { 0.899757995411460, -0.899757995411460, -1.000000000000000 }, 
  { -1.000000000000000, -0.677186279510738, -1.000000000000000 }, 
  { -0.843392748647346, -0.602621886086653, -1.000000000000000 }, 
  { -0.566293655878678, -0.566293655878678, -1.000000000000000 }, 
  { -0.222195622530102, -0.555608754939795, -1.000000000000000 }, 
  { 0.132587311757356, -0.566293655878678, -1.000000000000000 }, 
  { 0.446014634733998, -0.602621886086653, -1.000000000000000 }, 
  { 0.677186279510738, -0.677186279510738, -1.000000000000000 }, 
  { -1.000000000000000, -0.363117463826178, -1.000000000000000 }, 
  { -0.836392678593849, -0.265044207129911, -1.000000000000000 }, 
  { -0.555608754939795, -0.222195622530102, -1.000000000000000 }, 
  { -0.222195622530103, -0.222195622530102, -1.000000000000000 }, 
  { 0.101436885723760, -0.265044207129911, -1.000000000000000 }, 
  { 0.363117463826178, -0.363117463826178, -1.000000000000000 }, 
  { -1.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -0.836392678593849, 0.101436885723760, -1.000000000000000 }, 
  { -0.566293655878678, 0.132587311757356, -1.000000000000000 }, 
  { -0.265044207129911, 0.101436885723760, -1.000000000000000 }, 
  { -0.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 0.363117463826178, -1.000000000000000 }, 
  { -0.843392748647345, 0.446014634733998, -1.000000000000000 }, 
  { -0.602621886086653, 0.446014634733998, -1.000000000000000 }, 
  { -0.363117463826178, 0.363117463826178, -1.000000000000000 }, 
  { -1.000000000000000, 0.677186279510738, -1.000000000000000 }, 
  { -0.861709494494173, 0.723418988988346, -1.000000000000000 }, 
  { -0.677186279510738, 0.677186279510738, -1.000000000000000 }, 
  { -1.000000000000000, 0.899757995411460, -1.000000000000000 }, 
  { -0.899757995411460, 0.899757995411460, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.899757995411460 }, 
  { -0.861709494494173, -1.000000000000000, -0.861709494494173 }, 
  { -0.602621886086653, -1.000000000000000, -0.843392748647345 }, 
  { -0.265044207129911, -1.000000000000000, -0.836392678593849 }, 
  { 0.101436885723760, -1.000000000000000, -0.836392678593849 }, 
  { 0.446014634733998, -1.000000000000000, -0.843392748647345 }, 
  { 0.723418988988346, -1.000000000000000, -0.861709494494173 }, 
  { 0.899757995411460, -1.000000000000000, -0.899757995411460 }, 
  { -1.000000000000000, -0.861709494494173, -0.861709494494173 }, 
  { -0.812644144069609, -0.812644144069609, -0.812644144069609 }, 
  { -0.548579842575420, -0.789781651803931, -0.789781651803930 }, 
  { -0.216193164886725, -0.783806835113275, -0.783806835113275 }, 
  { 0.128143146183281, -0.789781651803931, -0.789781651803930 }, 
  { 0.437932432208828, -0.812644144069609, -0.812644144069609 }, 
  { 0.723418988988346, -0.861709494494173, -0.861709494494173 }, 
  { -1.000000000000000, -0.602621886086653, -0.843392748647345 }, 
  { -0.789781651803930, -0.548579842575420, -0.789781651803930 }, 
  { -0.516576159488910, -0.516576159488909, -0.771411550227146 }, 
  { -0.195436130795035, -0.516576159488909, -0.771411550227146 }, 
  { 0.128143146183281, -0.548579842575420, -0.789781651803930 }, 
  { 0.446014634733998, -0.602621886086653, -0.843392748647345 }, 
  { -1.000000000000000, -0.265044207129911, -0.836392678593849 }, 
  { -0.783806835113275, -0.216193164886725, -0.783806835113275 }, 
  { -0.516576159488909, -0.195436130795035, -0.771411550227146 }, 
  { -0.216193164886725, -0.216193164886725, -0.783806835113275 }, 
  { 0.101436885723760, -0.265044207129911, -0.836392678593849 }, 
  { -1.000000000000000, 0.101436885723760, -0.836392678593849 }, 
  { -0.789781651803930, 0.128143146183281, -0.789781651803930 }, 
  { -0.548579842575420, 0.128143146183281, -0.789781651803930 }, 
  { -0.265044207129911, 0.101436885723760, -0.836392678593849 }, 
  { -1.000000000000000, 0.446014634733998, -0.843392748647345 }, 
  { -0.812644144069609, 0.437932432208828, -0.812644144069609 }, 
  { -0.602621886086653, 0.446014634733998, -0.843392748647345 }, 
  { -1.000000000000000, 0.723418988988346, -0.861709494494173 }, 
  { -0.861709494494173, 0.723418988988346, -0.861709494494173 }, 
  { -1.000000000000000, 0.899757995411460, -0.899757995411460 }, 
  { -1.000000000000000, -1.000000000000000, -0.677186279510738 }, 
  { -0.843392748647346, -1.000000000000000, -0.602621886086653 }, 
  { -0.566293655878678, -1.000000000000000, -0.566293655878678 }, 
  { -0.222195622530102, -1.000000000000000, -0.555608754939795 }, 
  { 0.132587311757356, -1.000000000000000, -0.566293655878678 }, 
  { 0.446014634733998, -1.000000000000000, -0.602621886086653 }, 
  { 0.677186279510738, -1.000000000000000, -0.677186279510738 }, 
  { -1.000000000000000, -0.843392748647345, -0.602621886086653 }, 
  { -0.789781651803930, -0.789781651803931, -0.548579842575420 }, 
  { -0.516576159488910, -0.771411550227146, -0.516576159488909 }, 
  { -0.195436130795035, -0.771411550227146, -0.516576159488909 }, 
  { 0.128143146183281, -0.789781651803930, -0.548579842575420 }, 
  { 0.446014634733998, -0.843392748647345, -0.602621886086653 }, 
  { -1.000000000000000, -0.566293655878678, -0.566293655878678 }, 
  { -0.771411550227146, -0.516576159488909, -0.516576159488909 }, 
  { -0.500000000000000, -0.500000000000000, -0.500000000000000 }, 
  { -0.195436130795035, -0.516576159488909, -0.516576159488909 }, 
  { 0.132587311757356, -0.566293655878678, -0.566293655878678 }, 
  { -1.000000000000000, -0.222195622530102, -0.555608754939795 }, 
  { -0.771411550227146, -0.195436130795035, -0.516576159488909 }, 
  { -0.516576159488909, -0.195436130795035, -0.516576159488909 }, 
  { -0.222195622530103, -0.222195622530102, -0.555608754939795 }, 
  { -1.000000000000000, 0.132587311757356, -0.566293655878678 }, 
  { -0.789781651803930, 0.128143146183281, -0.548579842575420 }, 
  { -0.566293655878678, 0.132587311757356, -0.566293655878678 }, 
  { -1.000000000000000, 0.446014634733998, -0.602621886086653 }, 
  { -0.843392748647345, 0.446014634733998, -0.602621886086653 }, 
  { -1.000000000000000, 0.677186279510738, -0.677186279510738 }, 
  { -1.000000000000000, -1.000000000000000, -0.363117463826178 }, 
  { -0.836392678593849, -1.000000000000000, -0.265044207129911 }, 
  { -0.555608754939795, -1.000000000000000, -0.222195622530102 }, 
  { -0.222195622530103, -1.000000000000000, -0.222195622530102 }, 
  { 0.101436885723760, -1.000000000000000, -0.265044207129911 }, 
  { 0.363117463826178, -1.000000000000000, -0.363117463826178 }, 
  { -1.000000000000000, -0.836392678593849, -0.265044207129911 }, 
  { -0.783806835113275, -0.783806835113275, -0.216193164886725 }, 
  { -0.516576159488909, -0.771411550227146, -0.195436130795035 }, 
  { -0.216193164886725, -0.783806835113275, -0.216193164886725 }, 
  { 0.101436885723760, -0.836392678593849, -0.265044207129911 }, 
  { -1.000000000000000, -0.555608754939795, -0.222195622530102 }, 
  { -0.771411550227146, -0.516576159488909, -0.195436130795035 }, 
  { -0.516576159488909, -0.516576159488909, -0.195436130795035 }, 
  { -0.222195622530103, -0.555608754939795, -0.222195622530102 }, 
  { -1.000000000000000, -0.222195622530102, -0.222195622530102 }, 
  { -0.783806835113275, -0.216193164886725, -0.216193164886725 }, 
  { -0.555608754939795, -0.222195622530102, -0.222195622530102 }, 
  { -1.000000000000000, 0.101436885723760, -0.265044207129911 }, 
  { -0.836392678593849, 0.101436885723760, -0.265044207129911 }, 
  { -1.000000000000000, 0.363117463826178, -0.363117463826178 }, 
  { -1.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -0.836392678593849, -1.000000000000000, 0.101436885723760 }, 
  { -0.566293655878678, -1.000000000000000, 0.132587311757356 }, 
  { -0.265044207129911, -1.000000000000000, 0.101436885723760 }, 
  { 0.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -0.836392678593849, 0.101436885723760 }, 
  { -0.789781651803930, -0.789781651803930, 0.128143146183281 }, 
  { -0.548579842575420, -0.789781651803930, 0.128143146183281 }, 
  { -0.265044207129911, -0.836392678593849, 0.101436885723760 }, 
  { -1.000000000000000, -0.566293655878678, 0.132587311757356 }, 
  { -0.789781651803931, -0.548579842575420, 0.128143146183281 }, 
  { -0.566293655878678, -0.566293655878678, 0.132587311757356 }, 
  { -1.000000000000000, -0.265044207129910, 0.101436885723760 }, 
  { -0.836392678593849, -0.265044207129910, 0.101436885723760 }, 
  { -1.000000000000000, 0.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 0.363117463826178 }, 
  { -0.843392748647345, -1.000000000000000, 0.446014634733999 }, 
  { -0.602621886086653, -1.000000000000000, 0.446014634733999 }, 
  { -0.363117463826178, -1.000000000000000, 0.363117463826178 }, 
  { -1.000000000000000, -0.843392748647345, 0.446014634733999 }, 
  { -0.812644144069609, -0.812644144069609, 0.437932432208828 }, 
  { -0.602621886086653, -0.843392748647345, 0.446014634733999 }, 
  { -1.000000000000000, -0.602621886086653, 0.446014634733999 }, 
  { -0.843392748647346, -0.602621886086653, 0.446014634733999 }, 
  { -1.000000000000000, -0.363117463826178, 0.363117463826178 }, 
  { -1.000000000000000, -1.000000000000000, 0.677186279510738 }, 
  { -0.861709494494173, -1.000000000000000, 0.723418988988346 }, 
  { -0.677186279510738, -1.000000000000000, 0.677186279510738 }, 
  { -1.000000000000000, -0.861709494494173, 0.723418988988346 }, 
  { -0.861709494494173, -0.861709494494173, 0.723418988988346 }, 
  { -1.000000000000000, -0.677186279510738, 0.677186279510738 }, 
  { -1.000000000000000, -1.000000000000000, 0.899757995411460 }, 
  { -0.899757995411460, -1.000000000000000, 0.899757995411460 }, 
  { -1.000000000000000, -0.899757995411460, 0.899757995411460 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N09[220][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.919533908166459, -1.000000000000000, -1.000000000000000 }, 
  { -0.738773865105505, -1.000000000000000, -1.000000000000000 }, 
  { -0.477924949810445, -1.000000000000000, -1.000000000000000 }, 
  { -0.165278957666387, -1.000000000000000, -1.000000000000000 }, 
  { 0.165278957666387, -1.000000000000000, -1.000000000000000 }, 
  { 0.477924949810444, -1.000000000000000, -1.000000000000000 }, 
  { 0.738773865105505, -1.000000000000000, -1.000000000000000 }, 
  { 0.919533908166459, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.919533908166459, -1.000000000000000 }, 
  { -0.887821287666183, -0.887821287666182, -1.000000000000000 }, 
  { -0.676262561659657, -0.870178295305141, -1.000000000000000 }, 
  { -0.392677923311438, -0.861634259105177, -1.000000000000000 }, 
  { -0.070434757253211, -0.859130485493578, -1.000000000000000 }, 
  { 0.254312182416615, -0.861634259105177, -1.000000000000000 }, 
  { 0.546440856964798, -0.870178295305142, -1.000000000000000 }, 
  { 0.775642575332364, -0.887821287666182, -1.000000000000000 }, 
  { 0.919533908166459, -0.919533908166459, -1.000000000000000 }, 
  { -1.000000000000000, -0.738773865105505, -1.000000000000000 }, 
  { -0.870178295305142, -0.676262561659657, -1.000000000000000 }, 
  { -0.641224783582206, -0.641224783582206, -1.000000000000000 }, 
  { -0.347422918114106, -0.625730970595440, -1.000000000000000 }, 
  { -0.026846111290454, -0.625730970595440, -1.000000000000000 }, 
  { 0.282449567164412, -0.641224783582206, -1.000000000000000 }, 
  { 0.546440856964798, -0.676262561659656, -1.000000000000000 }, 
  { 0.738773865105505, -0.738773865105505, -1.000000000000000 }, 
  { -1.000000000000000, -0.477924949810444, -1.000000000000000 }, 
  { -0.861634259105177, -0.392677923311438, -1.000000000000000 }, 
  { -0.625730970595440, -0.347422918114106, -1.000000000000000 }, 
  { -0.333333333333333, -0.333333333333333, -1.000000000000000 }, 
  { -0.026846111290454, -0.347422918114106, -1.000000000000000 }, 
  { 0.254312182416615, -0.392677923311438, -1.000000000000000 }, 
  { 0.477924949810444, -0.477924949810444, -1.000000000000000 }, 
  { -1.000000000000000, -0.165278957666387, -1.000000000000000 }, 
  { -0.859130485493578, -0.070434757253211, -1.000000000000000 }, 
  { -0.625730970595440, -0.026846111290454, -1.000000000000000 }, 
  { -0.347422918114106, -0.026846111290454, -1.000000000000000 }, 
  { -0.070434757253211, -0.070434757253211, -1.000000000000000 }, 
  { 0.165278957666387, -0.165278957666387, -1.000000000000000 }, 
  { -1.000000000000000, 0.165278957666387, -1.000000000000000 }, 
  { -0.861634259105177, 0.254312182416615, -1.000000000000000 }, 
  { -0.641224783582206, 0.282449567164412, -1.000000000000000 }, 
  { -0.392677923311438, 0.254312182416615, -1.000000000000000 }, 
  { -0.165278957666387, 0.165278957666387, -1.000000000000000 }, 
  { -1.000000000000000, 0.477924949810444, -1.000000000000000 }, 
  { -0.870178295305141, 0.546440856964798, -1.000000000000000 }, 
  { -0.676262561659657, 0.546440856964798, -1.000000000000000 }, 
  { -0.477924949810445, 0.477924949810444, -1.000000000000000 }, 
  { -1.000000000000000, 0.738773865105504, -1.000000000000000 }, 
  { -0.887821287666182, 0.775642575332364, -1.000000000000000 }, 
  { -0.738773865105505, 0.738773865105504, -1.000000000000000 }, 
  { -1.000000000000000, 0.919533908166459, -1.000000000000000 }, 
  { -0.919533908166459, 0.919533908166458, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.919533908166459 }, 
  { -0.887821287666183, -1.000000000000000, -0.887821287666182 }, 
  { -0.676262561659657, -1.000000000000000, -0.870178295305141 }, 
  { -0.392677923311438, -1.000000000000000, -0.861634259105177 }, 
  { -0.070434757253211, -1.000000000000000, -0.859130485493578 }, 
  { 0.254312182416615, -1.000000000000000, -0.861634259105177 }, 
  { 0.546440856964798, -1.000000000000000, -0.870178295305141 }, 
  { 0.775642575332364, -1.000000000000000, -0.887821287666182 }, 
  { 0.919533908166459, -1.000000000000000, -0.919533908166459 }, 
  { -1.000000000000000, -0.887821287666182, -0.887821287666182 }, 
  { -0.844365714647196, -0.844365714647196, -0.844365714647196 }, 
  { -0.627936465478926, -0.821688020740451, -0.821688020740451 }, 
  { -0.343525082374760, -0.813187190111470, -0.813187190111470 }, 
  { -0.030100537402301, -0.813187190111470, -0.813187190111470 }, 
  { 0.271312506959828, -0.821688020740451, -0.821688020740451 }, 
  { 0.533097143941589, -0.844365714647196, -0.844365714647196 }, 
  { 0.775642575332364, -0.887821287666182, -0.887821287666182 }, 
  { -1.000000000000000, -0.676262561659657, -0.870178295305141 }, 
  { -0.821688020740451, -0.627936465478926, -0.821688020740451 }, 
  { -0.592085314292486, -0.592085314292486, -0.802388181132131 }, 
  { -0.310674503826221, -0.581486807229951, -0.797164185117606 }, 
  { -0.013441190282898, -0.592085314292486, -0.802388181132131 }, 
  { 0.271312506959828, -0.627936465478926, -0.821688020740451 }, 
  { 0.546440856964798, -0.676262561659657, -0.870178295305141 }, 
  { -1.000000000000000, -0.392677923311438, -0.861634259105177 }, 
  { -0.813187190111470, -0.343525082374760, -0.813187190111470 }, 
  { -0.581486807229951, -0.310674503826222, -0.797164185117606 }, 
  { -0.310674503826221, -0.310674503826222, -0.797164185117606 }, 
  { -0.030100537402300, -0.343525082374760, -0.813187190111470 }, 
  { 0.254312182416615, -0.392677923311438, -0.861634259105177 }, 
  { -1.000000000000000, -0.070434757253211, -0.859130485493578 }, 
  { -0.813187190111470, -0.030100537402300, -0.813187190111470 }, 
  { -0.592085314292486, -0.013441190282898, -0.802388181132131 }, 
  { -0.343525082374760, -0.030100537402300, -0.813187190111470 }, 
  { -0.070434757253211, -0.070434757253211, -0.859130485493578 }, 
  { -1.000000000000000, 0.254312182416615, -0.861634259105177 }, 
  { -0.821688020740451, 0.271312506959828, -0.821688020740451 }, 
  { -0.627936465478926, 0.271312506959828, -0.821688020740451 }, 
  { -0.392677923311438, 0.254312182416615, -0.861634259105177 }, 
  { -1.000000000000000, 0.546440856964798, -0.870178295305141 }, 
  { -0.844365714647196, 0.533097143941588, -0.844365714647196 }, 
  { -0.676262561659657, 0.546440856964798, -0.870178295305142 }, 
  { -1.000000000000000, 0.775642575332364, -0.887821287666182 }, 
  { -0.887821287666182, 0.775642575332364, -0.887821287666182 }, 
  { -1.000000000000000, 0.919533908166459, -0.919533908166459 }, 
  { -1.000000000000000, -1.000000000000000, -0.738773865105505 }, 
  { -0.870178295305142, -1.000000000000000, -0.676262561659657 }, 
  { -0.641224783582206, -1.000000000000000, -0.641224783582206 }, 
  { -0.347422918114106, -1.000000000000000, -0.625730970595440 }, 
  { -0.026846111290454, -1.000000000000000, -0.625730970595440 }, 
  { 0.282449567164412, -1.000000000000000, -0.641224783582206 }, 
  { 0.546440856964798, -1.000000000000000, -0.676262561659657 }, 
  { 0.738773865105505, -1.000000000000000, -0.738773865105505 }, 
  { -1.000000000000000, -0.870178295305142, -0.676262561659657 }, 
  { -0.821688020740451, -0.821688020740451, -0.627936465478926 }, 
  { -0.592085314292486, -0.802388181132131, -0.592085314292486 }, 
  { -0.310674503826221, -0.797164185117606, -0.581486807229951 }, 
  { -0.013441190282898, -0.802388181132131, -0.592085314292486 }, 
  { 0.271312506959828, -0.821688020740451, -0.627936465478926 }, 
  { 0.546440856964798, -0.870178295305142, -0.676262561659657 }, 
  { -1.000000000000000, -0.641224783582206, -0.641224783582206 }, 
  { -0.802388181132131, -0.592085314292485, -0.592085314292486 }, 
  { -0.567877523008694, -0.567877523008694, -0.567877523008694 }, 
  { -0.296367430973918, -0.567877523008694, -0.567877523008694 }, 
  { -0.013441190282898, -0.592085314292485, -0.592085314292486 }, 
  { 0.282449567164412, -0.641224783582206, -0.641224783582206 }, 
  { -1.000000000000000, -0.347422918114106, -0.625730970595440 }, 
  { -0.797164185117606, -0.310674503826222, -0.581486807229951 }, 
  { -0.567877523008694, -0.296367430973918, -0.567877523008694 }, 
  { -0.310674503826221, -0.310674503826222, -0.581486807229951 }, 
  { -0.026846111290454, -0.347422918114106, -0.625730970595440 }, 
  { -1.000000000000000, -0.026846111290454, -0.625730970595440 }, 
  { -0.802388181132131, -0.013441190282897, -0.592085314292486 }, 
  { -0.592085314292486, -0.013441190282897, -0.592085314292486 }, 
  { -0.347422918114106, -0.026846111290454, -0.625730970595440 }, 
  { -1.000000000000000, 0.282449567164412, -0.641224783582206 }, 
  { -0.821688020740451, 0.271312506959828, -0.627936465478926 }, 
  { -0.641224783582206, 0.282449567164412, -0.641224783582206 }, 
  { -1.000000000000000, 0.546440856964798, -0.676262561659657 }, 
  { -0.870178295305141, 0.546440856964798, -0.676262561659657 }, 
  { -1.000000000000000, 0.738773865105505, -0.738773865105505 }, 
  { -1.000000000000000, -1.000000000000000, -0.477924949810445 }, 
  { -0.861634259105177, -1.000000000000000, -0.392677923311438 }, 
  { -0.625730970595440, -1.000000000000000, -0.347422918114106 }, 
  { -0.333333333333333, -1.000000000000000, -0.333333333333333 }, 
  { -0.026846111290454, -1.000000000000000, -0.347422918114106 }, 
  { 0.254312182416615, -1.000000000000000, -0.392677923311438 }, 
  { 0.477924949810444, -1.000000000000000, -0.477924949810445 }, 
  { -1.000000000000000, -0.861634259105177, -0.392677923311438 }, 
  { -0.813187190111470, -0.813187190111470, -0.343525082374760 }, 
  { -0.581486807229951, -0.797164185117606, -0.310674503826222 }, 
  { -0.310674503826222, -0.797164185117605, -0.310674503826222 }, 
  { -0.030100537402301, -0.813187190111470, -0.343525082374760 }, 
  { 0.254312182416615, -0.861634259105177, -0.392677923311438 }, 
  { -1.000000000000000, -0.625730970595440, -0.347422918114106 }, 
  { -0.797164185117606, -0.581486807229951, -0.310674503826222 }, 
  { -0.567877523008694, -0.567877523008694, -0.296367430973918 }, 
  { -0.310674503826221, -0.581486807229951, -0.310674503826222 }, 
  { -0.026846111290454, -0.625730970595440, -0.347422918114106 }, 
  { -1.000000000000000, -0.333333333333333, -0.333333333333333 }, 
  { -0.797164185117606, -0.310674503826221, -0.310674503826221 }, 
  { -0.581486807229951, -0.310674503826221, -0.310674503826222 }, 
  { -0.333333333333333, -0.333333333333333, -0.333333333333333 }, 
  { -1.000000000000000, -0.026846111290454, -0.347422918114106 }, 
  { -0.813187190111470, -0.030100537402300, -0.343525082374760 }, 
  { -0.625730970595440, -0.026846111290454, -0.347422918114106 }, 
  { -1.000000000000000, 0.254312182416615, -0.392677923311438 }, 
  { -0.861634259105177, 0.254312182416615, -0.392677923311438 }, 
  { -1.000000000000000, 0.477924949810444, -0.477924949810444 }, 
  { -1.000000000000000, -1.000000000000000, -0.165278957666387 }, 
  { -0.859130485493578, -1.000000000000000, -0.070434757253211 }, 
  { -0.625730970595440, -1.000000000000000, -0.026846111290454 }, 
  { -0.347422918114106, -1.000000000000000, -0.026846111290454 }, 
  { -0.070434757253211, -1.000000000000000, -0.070434757253211 }, 
  { 0.165278957666387, -1.000000000000000, -0.165278957666387 }, 
  { -1.000000000000000, -0.859130485493578, -0.070434757253211 }, 
  { -0.813187190111470, -0.813187190111470, -0.030100537402300 }, 
  { -0.592085314292486, -0.802388181132131, -0.013441190282898 }, 
  { -0.343525082374760, -0.813187190111470, -0.030100537402300 }, 
  { -0.070434757253211, -0.859130485493578, -0.070434757253211 }, 
  { -1.000000000000000, -0.625730970595440, -0.026846111290454 }, 
  { -0.802388181132131, -0.592085314292486, -0.013441190282898 }, 
  { -0.592085314292486, -0.592085314292486, -0.013441190282897 }, 
  { -0.347422918114106, -0.625730970595440, -0.026846111290454 }, 
  { -1.000000000000000, -0.347422918114106, -0.026846111290454 }, 
  { -0.813187190111470, -0.343525082374760, -0.030100537402300 }, 
  { -0.625730970595440, -0.347422918114106, -0.026846111290454 }, 
  { -1.000000000000000, -0.070434757253211, -0.070434757253211 }, 
  { -0.859130485493578, -0.070434757253211, -0.070434757253211 }, 
  { -1.000000000000000, 0.165278957666387, -0.165278957666387 }, 
  { -1.000000000000000, -1.000000000000000, 0.165278957666387 }, 
  { -0.861634259105177, -1.000000000000000, 0.254312182416615 }, 
  { -0.641224783582206, -1.000000000000000, 0.282449567164412 }, 
  { -0.392677923311438, -1.000000000000000, 0.254312182416615 }, 
  { -0.165278957666387, -1.000000000000000, 0.165278957666387 }, 
  { -1.000000000000000, -0.861634259105177, 0.254312182416615 }, 
  { -0.821688020740451, -0.821688020740451, 0.271312506959828 }, 
  { -0.627936465478926, -0.821688020740451, 0.271312506959828 }, 
  { -0.392677923311438, -0.861634259105177, 0.254312182416615 }, 
  { -1.000000000000000, -0.641224783582206, 0.282449567164412 }, 
  { -0.821688020740451, -0.627936465478926, 0.271312506959828 }, 
  { -0.641224783582206, -0.641224783582206, 0.282449567164412 }, 
  { -1.000000000000000, -0.392677923311438, 0.254312182416615 }, 
  { -0.861634259105177, -0.392677923311438, 0.254312182416615 }, 
  { -1.000000000000000, -0.165278957666387, 0.165278957666387 }, 
  { -1.000000000000000, -1.000000000000000, 0.477924949810444 }, 
  { -0.870178295305141, -1.000000000000000, 0.546440856964798 }, 
  { -0.676262561659657, -1.000000000000000, 0.546440856964798 }, 
  { -0.477924949810444, -1.000000000000000, 0.477924949810444 }, 
  { -1.000000000000000, -0.870178295305141, 0.546440856964798 }, 
  { -0.844365714647196, -0.844365714647196, 0.533097143941589 }, 
  { -0.676262561659657, -0.870178295305141, 0.546440856964798 }, 
  { -1.000000000000000, -0.676262561659656, 0.546440856964798 }, 
  { -0.870178295305142, -0.676262561659657, 0.546440856964798 }, 
  { -1.000000000000000, -0.477924949810445, 0.477924949810445 }, 
  { -1.000000000000000, -1.000000000000000, 0.738773865105505 }, 
  { -0.887821287666182, -1.000000000000000, 0.775642575332364 }, 
  { -0.738773865105505, -1.000000000000000, 0.738773865105505 }, 
  { -1.000000000000000, -0.887821287666182, 0.775642575332364 }, 
  { -0.887821287666183, -0.887821287666182, 0.775642575332364 }, 
  { -1.000000000000000, -0.738773865105505, 0.738773865105505 }, 
  { -1.000000000000000, -1.000000000000000, 0.919533908166459 }, 
  { -0.919533908166459, -1.000000000000000, 0.919533908166459 }, 
  { -1.000000000000000, -0.919533908166458, 0.919533908166459 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 dfloat rst_N10[286][3] = {
  { -1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -0.934001430408059, -1.000000000000000, -1.000000000000000 }, 
  { -0.784483473663145, -1.000000000000000, -1.000000000000000 }, 
  { -0.565235326996205, -1.000000000000000, -1.000000000000000 }, 
  { -0.295758135586939, -1.000000000000000, -1.000000000000000 }, 
  { -0.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { 0.295758135586939, -1.000000000000000, -1.000000000000000 }, 
  { 0.565235326996205, -1.000000000000000, -1.000000000000000 }, 
  { 0.784483473663144, -1.000000000000000, -1.000000000000000 }, 
  { 0.934001430408059, -1.000000000000000, -1.000000000000000 }, 
  { 1.000000000000000, -1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -0.934001430408059, -1.000000000000000 }, 
  { -0.907299526977354, -0.907299526977354, -1.000000000000000 }, 
  { -0.731522304911441, -0.891013383510233, -1.000000000000000 }, 
  { -0.491199206577290, -0.881969563778065, -1.000000000000000 }, 
  { -0.209506682294866, -0.877998478508359, -1.000000000000000 }, 
  { 0.087505160803225, -0.877998478508359, -1.000000000000000 }, 
  { 0.373168770355355, -0.881969563778065, -1.000000000000000 }, 
  { 0.622535688421674, -0.891013383510233, -1.000000000000000 }, 
  { 0.814599053954708, -0.907299526977354, -1.000000000000000 }, 
  { 0.934001430408059, -0.934001430408059, -1.000000000000000 }, 
  { -1.000000000000000, -0.784483473663144, -1.000000000000000 }, 
  { -0.891013383510233, -0.731522304911441, -1.000000000000000 }, 
  { -0.699002845473842, -0.699002845473842, -1.000000000000000 }, 
  { -0.447097906700221, -0.681652045748640, -1.000000000000000 }, 
  { -0.161883827332098, -0.676232345335805, -1.000000000000000 }, 
  { 0.128749952448861, -0.681652045748640, -1.000000000000000 }, 
  { 0.398005690947684, -0.699002845473842, -1.000000000000000 }, 
  { 0.622535688421674, -0.731522304911441, -1.000000000000000 }, 
  { 0.784483473663144, -0.784483473663144, -1.000000000000000 }, 
  { -1.000000000000000, -0.565235326996205, -1.000000000000000 }, 
  { -0.881969563778066, -0.491199206577290, -1.000000000000000 }, 
  { -0.681652045748640, -0.447097906700221, -1.000000000000000 }, 
  { -0.426647377629040, -0.426647377629040, -1.000000000000000 }, 
  { -0.146705244741919, -0.426647377629040, -1.000000000000000 }, 
  { 0.128749952448861, -0.447097906700221, -1.000000000000000 }, 
  { 0.373168770355355, -0.491199206577290, -1.000000000000000 }, 
  { 0.565235326996205, -0.565235326996205, -1.000000000000000 }, 
  { -1.000000000000000, -0.295758135586939, -1.000000000000000 }, 
  { -0.877998478508359, -0.209506682294866, -1.000000000000000 }, 
  { -0.676232345335805, -0.161883827332097, -1.000000000000000 }, 
  { -0.426647377629040, -0.146705244741919, -1.000000000000000 }, 
  { -0.161883827332097, -0.161883827332098, -1.000000000000000 }, 
  { 0.087505160803225, -0.209506682294867, -1.000000000000000 }, 
  { 0.295758135586939, -0.295758135586939, -1.000000000000000 }, 
  { -1.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -0.877998478508359, 0.087505160803225, -1.000000000000000 }, 
  { -0.681652045748640, 0.128749952448861, -1.000000000000000 }, 
  { -0.447097906700221, 0.128749952448861, -1.000000000000000 }, 
  { -0.209506682294866, 0.087505160803225, -1.000000000000000 }, 
  { 0.000000000000000, -0.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, 0.295758135586939, -1.000000000000000 }, 
  { -0.881969563778065, 0.373168770355355, -1.000000000000000 }, 
  { -0.699002845473842, 0.398005690947684, -1.000000000000000 }, 
  { -0.491199206577290, 0.373168770355355, -1.000000000000000 }, 
  { -0.295758135586939, 0.295758135586939, -1.000000000000000 }, 
  { -1.000000000000000, 0.565235326996205, -1.000000000000000 }, 
  { -0.891013383510233, 0.622535688421674, -1.000000000000000 }, 
  { -0.731522304911441, 0.622535688421674, -1.000000000000000 }, 
  { -0.565235326996205, 0.565235326996205, -1.000000000000000 }, 
  { -1.000000000000000, 0.784483473663144, -1.000000000000000 }, 
  { -0.907299526977354, 0.814599053954708, -1.000000000000000 }, 
  { -0.784483473663144, 0.784483473663144, -1.000000000000000 }, 
  { -1.000000000000000, 0.934001430408059, -1.000000000000000 }, 
  { -0.934001430408059, 0.934001430408059, -1.000000000000000 }, 
  { -1.000000000000000, 1.000000000000000, -1.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, -0.934001430408059 }, 
  { -0.907299526977354, -1.000000000000000, -0.907299526977354 }, 
  { -0.731522304911441, -1.000000000000000, -0.891013383510233 }, 
  { -0.491199206577290, -1.000000000000000, -0.881969563778065 }, 
  { -0.209506682294866, -1.000000000000000, -0.877998478508359 }, 
  { 0.087505160803225, -1.000000000000000, -0.877998478508359 }, 
  { 0.373168770355356, -1.000000000000000, -0.881969563778066 }, 
  { 0.622535688421674, -1.000000000000000, -0.891013383510233 }, 
  { 0.814599053954708, -1.000000000000000, -0.907299526977354 }, 
  { 0.934001430408059, -1.000000000000000, -0.934001430408059 }, 
  { -1.000000000000000, -0.907299526977354, -0.907299526977354 }, 
  { -0.868595485686135, -0.868595485686135, -0.868595485686135 }, 
  { -0.689212999556606, -0.846800809129199, -0.846800809129199 }, 
  { -0.445887373056188, -0.837285815091257, -0.837285815091257 }, 
  { -0.165434864540763, -0.834565135459237, -0.834565135459237 }, 
  { 0.120459003238702, -0.837285815091257, -0.837285815091257 }, 
  { 0.382814617815004, -0.846800809129199, -0.846800809129199 }, 
  { 0.605786457058404, -0.868595485686135, -0.868595485686135 }, 
  { 0.814599053954708, -0.907299526977354, -0.907299526977354 }, 
  { -1.000000000000000, -0.731522304911441, -0.891013383510233 }, 
  { -0.846800809129199, -0.689212999556606, -0.846800809129199 }, 
  { -0.652449251353764, -0.652449251353764, -0.827687155316547 }, 
  { -0.406893023110945, -0.636687910726591, -0.820312130754950 }, 
  { -0.136106935407514, -0.636687910726591, -0.820312130754950 }, 
  { 0.132585658024074, -0.652449251353764, -0.827687155316547 }, 
  { 0.382814617815003, -0.689212999556606, -0.846800809129199 }, 
  { 0.622535688421674, -0.731522304911441, -0.891013383510233 }, 
  { -1.000000000000000, -0.491199206577290, -0.881969563778065 }, 
  { -0.837285815091257, -0.445887373056188, -0.837285815091257 }, 
  { -0.636687910726591, -0.406893023110945, -0.820312130754950 }, 
  { -0.394763810533657, -0.394763810533657, -0.815708568399028 }, 
  { -0.136106935407514, -0.406893023110945, -0.820312130754950 }, 
  { 0.120459003238702, -0.445887373056188, -0.837285815091257 }, 
  { 0.373168770355355, -0.491199206577290, -0.881969563778065 }, 
  { -1.000000000000000, -0.209506682294866, -0.877998478508359 }, 
  { -0.834565135459237, -0.165434864540763, -0.834565135459237 }, 
  { -0.636687910726591, -0.136106935407514, -0.820312130754950 }, 
  { -0.406893023110945, -0.136106935407514, -0.820312130754950 }, 
  { -0.165434864540763, -0.165434864540763, -0.834565135459237 }, 
  { 0.087505160803225, -0.209506682294866, -0.877998478508359 }, 
  { -1.000000000000000, 0.087505160803225, -0.877998478508359 }, 
  { -0.837285815091257, 0.120459003238702, -0.837285815091257 }, 
  { -0.652449251353764, 0.132585658024074, -0.827687155316547 }, 
  { -0.445887373056188, 0.120459003238702, -0.837285815091257 }, 
  { -0.209506682294866, 0.087505160803225, -0.877998478508359 }, 
  { -1.000000000000000, 0.373168770355356, -0.881969563778066 }, 
  { -0.846800809129199, 0.382814617815004, -0.846800809129199 }, 
  { -0.689212999556606, 0.382814617815004, -0.846800809129199 }, 
  { -0.491199206577290, 0.373168770355356, -0.881969563778066 }, 
  { -1.000000000000000, 0.622535688421674, -0.891013383510233 }, 
  { -0.868595485686135, 0.605786457058404, -0.868595485686135 }, 
  { -0.731522304911441, 0.622535688421674, -0.891013383510233 }, 
  { -1.000000000000000, 0.814599053954708, -0.907299526977354 }, 
  { -0.907299526977354, 0.814599053954708, -0.907299526977354 }, 
  { -1.000000000000000, 0.934001430408059, -0.934001430408059 }, 
  { -1.000000000000000, -1.000000000000000, -0.784483473663144 }, 
  { -0.891013383510233, -1.000000000000000, -0.731522304911441 }, 
  { -0.699002845473842, -1.000000000000000, -0.699002845473842 }, 
  { -0.447097906700221, -1.000000000000000, -0.681652045748640 }, 
  { -0.161883827332098, -1.000000000000000, -0.676232345335805 }, 
  { 0.128749952448861, -1.000000000000000, -0.681652045748640 }, 
  { 0.398005690947684, -1.000000000000000, -0.699002845473842 }, 
  { 0.622535688421674, -1.000000000000000, -0.731522304911441 }, 
  { 0.784483473663144, -1.000000000000000, -0.784483473663144 }, 
  { -1.000000000000000, -0.891013383510233, -0.731522304911441 }, 
  { -0.846800809129199, -0.846800809129199, -0.689212999556606 }, 
  { -0.652449251353764, -0.827687155316547, -0.652449251353764 }, 
  { -0.406893023110945, -0.820312130754950, -0.636687910726591 }, 
  { -0.136106935407514, -0.820312130754950, -0.636687910726591 }, 
  { 0.132585658024074, -0.827687155316547, -0.652449251353764 }, 
  { 0.382814617815003, -0.846800809129199, -0.689212999556606 }, 
  { 0.622535688421674, -0.891013383510233, -0.731522304911441 }, 
  { -1.000000000000000, -0.699002845473842, -0.699002845473842 }, 
  { -0.827687155316547, -0.652449251353764, -0.652449251353764 }, 
  { -0.624954997714968, -0.624954997714968, -0.624954997714968 }, 
  { -0.383439907653026, -0.616560092346974, -0.616560092346974 }, 
  { -0.125135006855096, -0.624954997714968, -0.624954997714968 }, 
  { 0.132585658024074, -0.652449251353764, -0.652449251353764 }, 
  { 0.398005690947684, -0.699002845473842, -0.699002845473842 }, 
  { -1.000000000000000, -0.447097906700221, -0.681652045748640 }, 
  { -0.820312130754950, -0.406893023110945, -0.636687910726591 }, 
  { -0.616560092346974, -0.383439907653026, -0.616560092346974 }, 
  { -0.383439907653026, -0.383439907653026, -0.616560092346974 }, 
  { -0.136106935407514, -0.406893023110945, -0.636687910726591 }, 
  { 0.128749952448861, -0.447097906700221, -0.681652045748640 }, 
  { -1.000000000000000, -0.161883827332098, -0.676232345335805 }, 
  { -0.820312130754950, -0.136106935407514, -0.636687910726591 }, 
  { -0.624954997714968, -0.125135006855096, -0.624954997714968 }, 
  { -0.406893023110945, -0.136106935407514, -0.636687910726591 }, 
  { -0.161883827332097, -0.161883827332098, -0.676232345335805 }, 
  { -1.000000000000000, 0.128749952448861, -0.681652045748640 }, 
  { -0.827687155316547, 0.132585658024074, -0.652449251353764 }, 
  { -0.652449251353764, 0.132585658024074, -0.652449251353764 }, 
  { -0.447097906700221, 0.128749952448861, -0.681652045748640 }, 
  { -1.000000000000000, 0.398005690947684, -0.699002845473842 }, 
  { -0.846800809129199, 0.382814617815003, -0.689212999556606 }, 
  { -0.699002845473842, 0.398005690947684, -0.699002845473842 }, 
  { -1.000000000000000, 0.622535688421674, -0.731522304911441 }, 
  { -0.891013383510233, 0.622535688421674, -0.731522304911441 }, 
  { -1.000000000000000, 0.784483473663144, -0.784483473663145 }, 
  { -1.000000000000000, -1.000000000000000, -0.565235326996205 }, 
  { -0.881969563778066, -1.000000000000000, -0.491199206577290 }, 
  { -0.681652045748640, -1.000000000000000, -0.447097906700221 }, 
  { -0.426647377629040, -1.000000000000000, -0.426647377629040 }, 
  { -0.146705244741919, -1.000000000000000, -0.426647377629040 }, 
  { 0.128749952448861, -1.000000000000000, -0.447097906700221 }, 
  { 0.373168770355355, -1.000000000000000, -0.491199206577290 }, 
  { 0.565235326996205, -1.000000000000000, -0.565235326996205 }, 
  { -1.000000000000000, -0.881969563778065, -0.491199206577290 }, 
  { -0.837285815091257, -0.837285815091257, -0.445887373056188 }, 
  { -0.636687910726591, -0.820312130754950, -0.406893023110945 }, 
  { -0.394763810533657, -0.815708568399028, -0.394763810533657 }, 
  { -0.136106935407514, -0.820312130754950, -0.406893023110945 }, 
  { 0.120459003238702, -0.837285815091257, -0.445887373056188 }, 
  { 0.373168770355355, -0.881969563778065, -0.491199206577290 }, 
  { -1.000000000000000, -0.681652045748640, -0.447097906700221 }, 
  { -0.820312130754950, -0.636687910726591, -0.406893023110945 }, 
  { -0.616560092346974, -0.616560092346974, -0.383439907653026 }, 
  { -0.383439907653026, -0.616560092346974, -0.383439907653026 }, 
  { -0.136106935407514, -0.636687910726591, -0.406893023110945 }, 
  { 0.128749952448861, -0.681652045748640, -0.447097906700221 }, 
  { -1.000000000000000, -0.426647377629040, -0.426647377629040 }, 
  { -0.815708568399028, -0.394763810533657, -0.394763810533657 }, 
  { -0.616560092346974, -0.383439907653026, -0.383439907653026 }, 
  { -0.394763810533657, -0.394763810533657, -0.394763810533657 }, 
  { -0.146705244741920, -0.426647377629040, -0.426647377629040 }, 
  { -1.000000000000000, -0.146705244741919, -0.426647377629040 }, 
  { -0.820312130754950, -0.136106935407514, -0.406893023110945 }, 
  { -0.636687910726591, -0.136106935407514, -0.406893023110945 }, 
  { -0.426647377629040, -0.146705244741919, -0.426647377629040 }, 
  { -1.000000000000000, 0.128749952448861, -0.447097906700221 }, 
  { -0.837285815091257, 0.120459003238702, -0.445887373056188 }, 
  { -0.681652045748640, 0.128749952448861, -0.447097906700221 }, 
  { -1.000000000000000, 0.373168770355355, -0.491199206577290 }, 
  { -0.881969563778065, 0.373168770355355, -0.491199206577290 }, 
  { -1.000000000000000, 0.565235326996205, -0.565235326996205 }, 
  { -1.000000000000000, -1.000000000000000, -0.295758135586939 }, 
  { -0.877998478508359, -1.000000000000000, -0.209506682294866 }, 
  { -0.676232345335805, -1.000000000000000, -0.161883827332097 }, 
  { -0.426647377629040, -1.000000000000000, -0.146705244741919 }, 
  { -0.161883827332097, -1.000000000000000, -0.161883827332098 }, 
  { 0.087505160803225, -1.000000000000000, -0.209506682294866 }, 
  { 0.295758135586939, -1.000000000000000, -0.295758135586939 }, 
  { -1.000000000000000, -0.877998478508359, -0.209506682294866 }, 
  { -0.834565135459237, -0.834565135459237, -0.165434864540762 }, 
  { -0.636687910726591, -0.820312130754950, -0.136106935407514 }, 
  { -0.406893023110945, -0.820312130754950, -0.136106935407514 }, 
  { -0.165434864540763, -0.834565135459237, -0.165434864540763 }, 
  { 0.087505160803225, -0.877998478508359, -0.209506682294866 }, 
  { -1.000000000000000, -0.676232345335805, -0.161883827332097 }, 
  { -0.820312130754950, -0.636687910726591, -0.136106935407514 }, 
  { -0.624954997714968, -0.624954997714968, -0.125135006855096 }, 
  { -0.406893023110945, -0.636687910726591, -0.136106935407514 }, 
  { -0.161883827332098, -0.676232345335805, -0.161883827332097 }, 
  { -1.000000000000000, -0.426647377629040, -0.146705244741919 }, 
  { -0.820312130754950, -0.406893023110945, -0.136106935407514 }, 
  { -0.636687910726591, -0.406893023110945, -0.136106935407514 }, 
  { -0.426647377629040, -0.426647377629040, -0.146705244741919 }, 
  { -1.000000000000000, -0.161883827332097, -0.161883827332098 }, 
  { -0.834565135459237, -0.165434864540762, -0.165434864540763 }, 
  { -0.676232345335805, -0.161883827332097, -0.161883827332098 }, 
  { -1.000000000000000, 0.087505160803225, -0.209506682294866 }, 
  { -0.877998478508359, 0.087505160803225, -0.209506682294866 }, 
  { -1.000000000000000, 0.295758135586939, -0.295758135586939 }, 
  { -1.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -0.877998478508359, -1.000000000000000, 0.087505160803225 }, 
  { -0.681652045748640, -1.000000000000000, 0.128749952448861 }, 
  { -0.447097906700221, -1.000000000000000, 0.128749952448861 }, 
  { -0.209506682294866, -1.000000000000000, 0.087505160803225 }, 
  { -0.000000000000000, -1.000000000000000, 0.000000000000000 }, 
  { -1.000000000000000, -0.877998478508359, 0.087505160803225 }, 
  { -0.837285815091257, -0.837285815091257, 0.120459003238702 }, 
  { -0.652449251353764, -0.827687155316547, 0.132585658024074 }, 
  { -0.445887373056188, -0.837285815091257, 0.120459003238702 }, 
  { -0.209506682294867, -0.877998478508359, 0.087505160803225 }, 
  { -1.000000000000000, -0.681652045748640, 0.128749952448861 }, 
  { -0.827687155316547, -0.652449251353764, 0.132585658024074 }, 
  { -0.652449251353764, -0.652449251353764, 0.132585658024074 }, 
  { -0.447097906700221, -0.681652045748640, 0.128749952448861 }, 
  { -1.000000000000000, -0.447097906700221, 0.128749952448861 }, 
  { -0.837285815091257, -0.445887373056188, 0.120459003238702 }, 
  { -0.681652045748640, -0.447097906700221, 0.128749952448861 }, 
  { -1.000000000000000, -0.209506682294866, 0.087505160803225 }, 
  { -0.877998478508359, -0.209506682294866, 0.087505160803225 }, 
  { -1.000000000000000, 0.000000000000000, -0.000000000000000 }, 
  { -1.000000000000000, -1.000000000000000, 0.295758135586939 }, 
  { -0.881969563778065, -1.000000000000000, 0.373168770355355 }, 
  { -0.699002845473842, -1.000000000000000, 0.398005690947684 }, 
  { -0.491199206577290, -1.000000000000000, 0.373168770355356 }, 
  { -0.295758135586939, -1.000000000000000, 0.295758135586939 }, 
  { -1.000000000000000, -0.881969563778065, 0.373168770355355 }, 
  { -0.846800809129199, -0.846800809129199, 0.382814617815004 }, 
  { -0.689212999556606, -0.846800809129199, 0.382814617815004 }, 
  { -0.491199206577290, -0.881969563778065, 0.373168770355355 }, 
  { -1.000000000000000, -0.699002845473842, 0.398005690947684 }, 
  { -0.846800809129199, -0.689212999556606, 0.382814617815004 }, 
  { -0.699002845473842, -0.699002845473842, 0.398005690947684 }, 
  { -1.000000000000000, -0.491199206577290, 0.373168770355356 }, 
  { -0.881969563778065, -0.491199206577290, 0.373168770355356 }, 
  { -1.000000000000000, -0.295758135586939, 0.295758135586939 }, 
  { -1.000000000000000, -1.000000000000000, 0.565235326996205 }, 
  { -0.891013383510233, -1.000000000000000, 0.622535688421674 }, 
  { -0.731522304911441, -1.000000000000000, 0.622535688421674 }, 
  { -0.565235326996205, -1.000000000000000, 0.565235326996205 }, 
  { -1.000000000000000, -0.891013383510233, 0.622535688421674 }, 
  { -0.868595485686135, -0.868595485686135, 0.605786457058404 }, 
  { -0.731522304911441, -0.891013383510233, 0.622535688421674 }, 
  { -1.000000000000000, -0.731522304911441, 0.622535688421674 }, 
  { -0.891013383510233, -0.731522304911441, 0.622535688421674 }, 
  { -1.000000000000000, -0.565235326996205, 0.565235326996205 }, 
  { -1.000000000000000, -1.000000000000000, 0.784483473663145 }, 
  { -0.907299526977354, -1.000000000000000, 0.814599053954708 }, 
  { -0.784483473663145, -1.000000000000000, 0.784483473663145 }, 
  { -1.000000000000000, -0.907299526977354, 0.814599053954708 }, 
  { -0.907299526977354, -0.907299526977354, 0.814599053954708 }, 
  { -1.000000000000000, -0.784483473663144, 0.784483473663145 }, 
  { -1.000000000000000, -1.000000000000000, 0.934001430408059 }, 
  { -0.934001430408059, -1.000000000000000, 0.934001430408059 }, 
  { -1.000000000000000, -0.934001430408059, 0.934001430408059 }, 
  { -1.000000000000000, -1.000000000000000, 1.000000000000000 }
};

 

