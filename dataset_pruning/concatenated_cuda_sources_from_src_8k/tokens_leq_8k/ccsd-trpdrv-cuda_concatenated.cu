================================================================================
PROGRAM: ccsd-trpdrv-cuda
SOURCE FILES: 3
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/3: ccsd_tengy.cu
// RELATIVE PATH: ccsd-trpdrv-cuda/ccsd_tengy.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <cuda.h>

#define BLOCK_SIZE 16

__global__ 
void ccsd_kernel(const double * __restrict__ f1n,    const double * __restrict__ f1t,
                 const double * __restrict__ f2n,    const double * __restrict__ f2t,
                 const double * __restrict__ f3n,    const double * __restrict__ f3t,
                 const double * __restrict__ f4n,    const double * __restrict__ f4t,
                 const double * __restrict__ dintc1, const double * __restrict__ dintx1, const double * __restrict__ t1v1,
                 const double * __restrict__ dintc2, const double * __restrict__ dintx2, const double * __restrict__ t1v2,
                 const double * __restrict__ eorb,   const double eaijk,
                 double * __restrict__ emp4i, double * __restrict__ emp5i,
                 double * __restrict__ emp4k, double * __restrict__ emp5k,
                 const int ncor, const int nocc, const int nvir)
{
  const int b = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = blockIdx.y * blockDim.y + threadIdx.y;

  if (b < nvir && c < nvir) {

    const double denom = -1.0 / (eorb[ncor+nocc+b] + eorb[ncor+nocc+c] + eaijk);

    // nvir < 10000 so this should never overflow
    const int bc = b+c*nvir;
    const int cb = c+b*nvir;

    const double f1nbc = f1n[bc];
    const double f1tbc = f1t[bc];
    const double f1ncb = f1n[cb];
    const double f1tcb = f1t[cb];

    const double f2nbc = f2n[bc];
    const double f2tbc = f2t[bc];
    const double f2ncb = f2n[cb];
    const double f2tcb = f2t[cb];

    const double f3nbc = f3n[bc];
    const double f3tbc = f3t[bc];
    const double f3ncb = f3n[cb];
    const double f3tcb = f3t[cb];

    const double f4nbc = f4n[bc];
    const double f4tbc = f4t[bc];
    const double f4ncb = f4n[cb];
    const double f4tcb = f4t[cb];

    atomicAdd(emp4i , denom * (f1tbc+f1ncb+f2tcb+f3nbc+f4ncb) * (f1tbc-f2tbc*2-f3tbc*2+f4tbc)
                      - denom * (f1nbc+f1tcb+f2ncb+f3ncb) * (f1tbc*2-f2tbc-f3tbc+f4tbc*2)
                      + denom * 3 * (f1nbc*(f1nbc+f3ncb+f4tcb*2) +f2nbc*f2tcb+f3nbc*f4tbc));

    atomicAdd(emp4k , denom * (f1nbc+f1tcb+f2ncb+f3tbc+f4tcb) * (f1nbc-f2nbc*2-f3nbc*2+f4nbc)
                      - denom * (f1tbc+f1ncb+f2tcb+f3tcb) * (f1nbc*2-f2nbc-f3nbc+f4nbc*2)
                      + denom * 3 * (f1tbc*(f1tbc+f3tcb+f4ncb*2) +f2tbc*f2ncb+f3tbc*f4nbc));

    const double t1v1b = t1v1[b];
    const double t1v2b = t1v2[b];

    const double dintx1c = dintx1[c];
    const double dintx2c = dintx2[c];
    const double dintc1c = dintc1[c];
    const double dintc2c = dintc2[c];

    atomicAdd(emp5i, denom * t1v1b * dintx1c * (f1tbc+f2nbc+f4ncb-(f3tbc+f4nbc+f2ncb+f1nbc+f2tbc+f3ncb)*2
                     +(f3nbc+f4tbc+f1ncb)*4)
                     + denom * t1v1b * dintc1c * (f1nbc+f4nbc+f1tcb -(f2nbc+f3nbc+f2tcb)*2));
    atomicAdd(emp5k, denom * t1v2b * dintx2c * (f1nbc+f2tbc+f4tcb -(f3nbc+f4tbc+f2tcb +f1tbc+f2nbc+f3tcb)*2
                     +(f3tbc+f4nbc+f1tcb)*4)
                     + denom * t1v2b * dintc2c * (f1tbc+f4tbc+f1ncb -(f2tbc+f3tbc+f2ncb)*2));
  }
}

void ccsd_tengy_gpu(const double * __restrict__ f1n,    const double * __restrict__ f1t,
                    const double * __restrict__ f2n,    const double * __restrict__ f2t,
                    const double * __restrict__ f3n,    const double * __restrict__ f3t,
                    const double * __restrict__ f4n,    const double * __restrict__ f4t,
                    const double * __restrict__ dintc1, const double * __restrict__ dintx1, const double * __restrict__ t1v1,
                    const double * __restrict__ dintc2, const double * __restrict__ dintx2, const double * __restrict__ t1v2,
                    const double * __restrict__ eorb,   const double eaijk,
                    double * __restrict__ emp4i_, double * __restrict__ emp5i_,
                    double * __restrict__ emp4k_, double * __restrict__ emp5k_,
                    const int ncor, const int nocc, const int nvir)
{
  double emp5i = 0.0, emp4i = 0.0, emp5k = 0.0, emp4k = 0.0;

  double *d_f1n, *d_f2n, *d_f3n, *d_f4n;
  double *d_f1t, *d_f2t, *d_f3t, *d_f4t;
  double *d_dintc1, *d_dintc2, *d_dintx1, *d_dintx2;
  double *d_t1v1, *d_t1v2, *d_eorb;
  double *d_emp5i, *d_emp4i, *d_emp5k, *d_emp4k;
  cudaMalloc((void**)&d_f1n, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f2n, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f3n, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f4n, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f1t, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f2t, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f3t, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_f4t, nvir*nvir*sizeof(double));
  cudaMalloc((void**)&d_dintc1, nvir*sizeof(double));
  cudaMalloc((void**)&d_dintc2, nvir*sizeof(double));
  cudaMalloc((void**)&d_dintx1, nvir*sizeof(double));
  cudaMalloc((void**)&d_dintx2, nvir*sizeof(double));
  cudaMalloc((void**)&d_t1v1, nvir*sizeof(double));
  cudaMalloc((void**)&d_t1v2, nvir*sizeof(double));
  cudaMalloc((void**)&d_eorb, (ncor+nocc+nvir)*sizeof(double));
  cudaMalloc((void**)&d_emp5i, sizeof(double));
  cudaMalloc((void**)&d_emp4i, sizeof(double));
  cudaMalloc((void**)&d_emp5k, sizeof(double));
  cudaMalloc((void**)&d_emp4k, sizeof(double));

  cudaMemcpy(d_f1n, f1n, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f2n, f2n, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f3n, f3n, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f4n, f4n, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f1t, f1t, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f2t, f2t, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f3t, f3t, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_f4t, f4t, nvir*nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_dintc1, dintc1, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_dintc2, dintc2, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_dintx1, dintx1, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_dintx2, dintx2, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_t1v1, t1v1, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_t1v2, t1v2, nvir*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_eorb, eorb, (ncor+nocc+nvir)*sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_emp5i, &emp5i, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_emp4i, &emp4i, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_emp5k, &emp5k, sizeof(double), cudaMemcpyHostToDevice);
  cudaMemcpy(d_emp4k, &emp4k, sizeof(double), cudaMemcpyHostToDevice);


  ccsd_kernel<<< dim3( (nvir+BLOCK_SIZE-1) / BLOCK_SIZE, (nvir+BLOCK_SIZE-1) / BLOCK_SIZE ), 
                 dim3( BLOCK_SIZE, BLOCK_SIZE ) >>> (
        d_f1n,
        d_f1t,
        d_f2n,
        d_f2t,
        d_f3n,
        d_f3t,
        d_f4n,
        d_f4t,
        d_dintc1,
        d_dintx1,
        d_t1v1,
        d_dintc2,
        d_dintx2,
        d_t1v2,
        d_eorb, 
        eaijk,
        d_emp4i, 
        d_emp5i, 
        d_emp4k,
        d_emp5k, 
        ncor, nocc, nvir);

#ifdef DEBUG
  // make the host block until the device is finished
  cudaDeviceSynchronize();

  // check for error
  cudaError_t error = cudaGetLastError();
  if(error != cudaSuccess)
  {
    printf("CUDA error: %s\n", cudaGetErrorString(error));
  }
#endif

  cudaMemcpy(&emp5i, d_emp5i, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&emp4i, d_emp4i, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&emp5k, d_emp5k, sizeof(double), cudaMemcpyDeviceToHost);
  cudaMemcpy(&emp4k, d_emp4k, sizeof(double), cudaMemcpyDeviceToHost);

  cudaFree(d_f1n);
  cudaFree(d_f2n);
  cudaFree(d_f3n);
  cudaFree(d_f4n);
  cudaFree(d_f1t);
  cudaFree(d_f2t);
  cudaFree(d_f3t);
  cudaFree(d_f4t);
  cudaFree(d_dintc1);
  cudaFree(d_dintc2);
  cudaFree(d_dintx1);
  cudaFree(d_dintx2);
  cudaFree(d_t1v1);
  cudaFree(d_t1v2);
  cudaFree(d_eorb);
  cudaFree(d_emp5i);
  cudaFree(d_emp4i);
  cudaFree(d_emp5k);
  cudaFree(d_emp4k);

  *emp4i_ = emp4i;
  *emp4k_ = emp4k;
  *emp5i_ = emp5i;
  *emp5k_ = emp5k;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/3: ccsd_trpdrv.cu
// RELATIVE PATH: ccsd-trpdrv-cuda/ccsd_trpdrv.cu
////////////////////////////////////////////////////////////////////////////////

void ccsd_tengy_gpu(const double * __restrict__ f1n,    const double * __restrict__ f1t,
                    const double * __restrict__ f2n,    const double * __restrict__ f2t,
                    const double * __restrict__ f3n,    const double * __restrict__ f3t,
                    const double * __restrict__ f4n,    const double * __restrict__ f4t,
                    const double * __restrict__ dintc1, const double * __restrict__ dintx1, const double * __restrict__ t1v1,
                    const double * __restrict__ dintc2, const double * __restrict__ dintx2, const double * __restrict__ t1v2,
                    const double * __restrict__ eorb,   const double eaijk,
                    double * __restrict__ emp4i, double * __restrict__ emp5i,
                    double * __restrict__ emp4k, double * __restrict__ emp5k,
                    const int ncor, const int nocc, const int nvir);

void ccsd_trpdrv(double * __restrict__ f1n, double * __restrict__ f1t,
                 double * __restrict__ f2n, double * __restrict__ f2t,
                 double * __restrict__ f3n, double * __restrict__ f3t,
                 double * __restrict__ f4n, double * __restrict__ f4t,
                 double * __restrict__ eorb,
                 int    * __restrict__ ncor_, int * __restrict__ nocc_, int * __restrict__ nvir_,
                 double * __restrict__ emp4_, double * __restrict__ emp5_,
                 int    * __restrict__ a_, int * __restrict__ i_, int * __restrict__ j_, int * __restrict__ k_, int * __restrict__ klo_,
                 double * __restrict__ tij, double * __restrict__ tkj, double * __restrict__ tia, double * __restrict__ tka,
                 double * __restrict__ xia, double * __restrict__ xka, double * __restrict__ jia, double * __restrict__ jka,
                 double * __restrict__ kia, double * __restrict__ kka, double * __restrict__ jij, double * __restrict__ jkj,
                 double * __restrict__ kij, double * __restrict__ kkj,
                 double * __restrict__ dintc1, double * __restrict__ dintx1, double * __restrict__ t1v1,
                 double * __restrict__ dintc2, double * __restrict__ dintx2, double * __restrict__ t1v2)
{
    double emp4 = *emp4_;
    double emp5 = *emp5_;

    double emp4i = 0.0;
    double emp5i = 0.0;
    double emp4k = 0.0;
    double emp5k = 0.0;

    const int ncor = *ncor_;
    const int nocc = *nocc_;
    const int nvir = *nvir_;

    /* convert from Fortran to C offset convention... */
    const int k   = *k_ - 1;
    //const int klo = *klo_ - 1;
    const int a   = *a_ - 1;
    const int i   = *i_ - 1;
    const int j   = *j_ - 1;

    const double eaijk = eorb[a] - (eorb[ncor+i] + eorb[ncor+j] + eorb[ncor+k]);

    ccsd_tengy_gpu(f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t,
                   dintc1, dintx1, t1v1, dintc2, dintx2, t1v2,
                   eorb, eaijk, &emp4i, &emp5i, &emp4k, &emp5k,
                   ncor, nocc, nvir);

    emp4 += emp4i;
    emp5 += emp5i;

    if (*i_ != *k_) {
        emp4 += emp4k;
        emp5 += emp5k;
    }

    *emp4_ = emp4;
    *emp5_ = emp5;

    return;
}



////////////////////////////////////////////////////////////////////////////////
// FILE 3/3: main.cu
// RELATIVE PATH: ccsd-trpdrv-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <time.h>

/* Do not allow the test to allocate more than MAX_MEM gigabytes. */
#ifndef MAX_MEM
#define MAX_MEM 4
#endif

#define MIN(x,y) (x<y ? x : y)
#define MAX(x,y) (x>y ? x : y)

void ccsd_trpdrv(
    double * __restrict__ f1n, double * __restrict__ f1t,
    double * __restrict__ f2n, double * __restrict__ f2t,
    double * __restrict__ f3n, double * __restrict__ f3t,
    double * __restrict__ f4n, double * __restrict__ f4t,
    double * __restrict__ eorb,
    int    * __restrict__ ncor_, int * __restrict__ nocc_, int * __restrict__ nvir_,
    double * __restrict__ emp4_, double * __restrict__ emp5_,
    int    * __restrict__ a_, int * __restrict__ i_, int * __restrict__ j_, int * __restrict__ k_, int * __restrict__ klo_,
    double * __restrict__ tij, double * __restrict__ tkj, double * __restrict__ tia, double * __restrict__ tka,
    double * __restrict__ xia, double * __restrict__ xka, double * __restrict__ jia, double * __restrict__ jka,
    double * __restrict__ kia, double * __restrict__ kka, double * __restrict__ jij, double * __restrict__ jkj,
    double * __restrict__ kij, double * __restrict__ kkj,
    double * __restrict__ dintc1, double * __restrict__ dintx1, double * __restrict__ t1v1,
    double * __restrict__ dintc2, double * __restrict__ dintx2, double * __restrict__ t1v2);

double * make_array(int n)
{
  double * a = (double*) malloc(n*sizeof(double));
  for (int i=0; i<n; i++) {
    a[i] = drand48();
  }
  return a;
}

int main(int argc, char* argv[])
{
  int ncor, nocc, nvir;
  int maxiter = 100;
  int nkpass = 1;

  if (argc<3) {
    printf("Usage: ./test_cbody nocc nvir [maxiter] [nkpass]\n");
    return argc;
  } else {
    ncor = 0;
    nocc = atoi(argv[1]);
    nvir = atoi(argv[2]);
    if (argc>3) {
      maxiter = atoi(argv[3]);
      /* if negative, treat as "infinite" */
      if (maxiter<0) maxiter = 1<<30;
    }
    if (argc>4) {
      nkpass = atoi(argv[4]);
    }
  }

  if (nocc<1 || nvir<1) {
    printf("Arguments must be non-negative!\n");
    return 1;
  }

  printf("Test driver for cbody with nocc=%d, nvir=%d, maxiter=%d, nkpass=%d\n", nocc, nvir, maxiter, nkpass);

  const int nbf = ncor + nocc + nvir;
  const int lnvv = nvir * nvir;
  const int lnov = nocc * nvir;
  const int kchunk = (nocc - 1)/nkpass + 1;

  const double memory = (nbf+8.0*lnvv+
      lnvv+kchunk*lnvv+lnov*nocc+kchunk*lnov+lnov*nocc+kchunk*lnov+lnvv+
      kchunk*lnvv+lnvv+kchunk*lnvv+lnov*nocc+kchunk*lnov+lnov*nocc+
      kchunk*lnov+lnov+nvir*kchunk+nvir*nocc+
      6.0*lnvv)*sizeof(double);
  printf("This test requires %f GB of memory.\n", 1.0e-9*memory);

  if (1.0e-9*memory > MAX_MEM) {
    printf("You need to increase MAX_MEM (%d)\n", MAX_MEM);
    printf("or set nkpass (%d) to a larger number.\n", nkpass);
    return MAX_MEM;
  }

  srand48(2);
  double * eorb = make_array(nbf);
  double * f1n = make_array(lnvv);
  double * f2n = make_array(lnvv);
  double * f3n = make_array(lnvv);
  double * f4n = make_array(lnvv);
  double * f1t = make_array(lnvv);
  double * f2t = make_array(lnvv);
  double * f3t = make_array(lnvv);
  double * f4t = make_array(lnvv);
  double * Tij = make_array(lnvv);
  double * Tkj = make_array(kchunk*lnvv);
  double * Tia = make_array(lnov*nocc);
  double * Tka = make_array(kchunk*lnov);
  double * Xia = make_array(lnov*nocc);
  double * Xka = make_array(kchunk*lnov);
  double * Jia = make_array(lnvv);
  double * Jka = make_array(kchunk*lnvv);
  double * Kia = make_array(lnvv);
  double * Kka = make_array(kchunk*lnvv);
  double * Jij = make_array(lnov*nocc);
  double * Jkj = make_array(kchunk*lnov);
  double * Kij = make_array(lnov*nocc);
  double * Kkj = make_array(kchunk*lnov);
  double * Dja = make_array(lnov);
  double * Djka = make_array(nvir*kchunk);
  double * Djia = make_array(nvir*nocc);
  double * dintc1 = make_array(lnvv);
  double * dintc2 = make_array(lnvv);
  double * dintx1 = make_array(lnvv);
  double * dintx2 = make_array(lnvv);
  double * t1v1 = make_array(lnvv);
  double * t1v2 = make_array(lnvv);

  int ntimers = MIN(maxiter,nocc*nocc*nocc*nocc);
  double * timers = (double*) calloc(ntimers,sizeof(double));

  double emp4=0.0, emp5=0.0;

  int iter = 0;

  for (int klo=1; klo<=nocc; klo+=kchunk) {
    const int khi = MIN(nocc, klo+kchunk-1);
    int a=1;
    for (int j=1; j<=nocc; j++) {
      for (int i=1; i<=nocc; i++) {
        for (int k=klo; k<=MIN(khi,i); k++) {
          clock_t t0 = clock();
          ccsd_trpdrv(f1n, f1t, f2n, f2t, f3n, f3t, f4n, f4t, eorb,
              &ncor, &nocc, &nvir, &emp4, &emp5, &a, &i, &j, &k, &klo,
              Tij, Tkj, Tia, Tka, Xia, Xka, Jia, Jka, Kia, Kka, Jij, Jkj, Kij, Kkj,
              dintc1, dintx1, t1v1, dintc2, dintx2, t1v2);
          timers[iter] = (double)(clock()-t0) / CLOCKS_PER_SEC;

          iter++;
          if (iter==maxiter) {
            printf("Stopping after %d iterations...\n", iter);
            goto maxed_out;
          }

          /* prevent NAN for large maxiter... */
          if (emp4 >  1000.0) emp4 -= 1000.0;
          if (emp4 < -1000.0) emp4 += 1000.0;
          if (emp5 >  1000.0) emp5 -= 1000.0;
          if (emp5 < -1000.0) emp5 += 1000.0;
        }
      }
    }
  }

maxed_out:
  double tsum =  0.0;
  double tmax = -1.0e10;
  double tmin =  1.0e10;
  for (int i=0; i<iter; i++) {
    tsum += timers[i];
    tmax  = MAX(tmax,timers[i]);
    tmin  = MIN(tmin,timers[i]);
  }
  double tavg = tsum / iter;
  printf("TIMING: min=%lf, max=%lf, avg=%lf\n", tmin, tmax, tavg);

  double dgemm_flops = ((8.0*nvir)*nvir)*(nvir+nocc);
  double dgemm_mops  = 8.0*(4.0*nvir*nvir + 2.0*nvir*nocc);

  /* The inner loop of tengy touches 86 f[1234][nt] elements and 8 other arrays...
   * We will just assume flops=mops even though flops>mops */
  double tengy_ops = ((1.0*nvir)*nvir)*(86+8);

  printf("OPS: dgemm_flops=%10.3e dgemm_mops=%10.3e tengy_ops=%10.3e\n",
         dgemm_flops, dgemm_mops, tengy_ops);

  printf("PERF: GF/s=%10.3e GB/s=%10.3e\n",
         1.0e-9*(dgemm_flops+tengy_ops)/tavg, 8.0e-9*(dgemm_mops+tengy_ops)/tavg);

  printf("These are meaningless but should not vary for a particular input:\n");
  printf("emp4=%f emp5=%f\n", emp4, emp5);
  printf("Finished\n");

  free(eorb);
  free(f1n );
  free(f2n );
  free(f3n );
  free(f4n );
  free(f1t );
  free(f2t );
  free(f3t );
  free(f4t );
  free(Tij );
  free(Tkj );
  free(Tia );
  free(Tka );
  free(Xia );
  free(Xka );
  free(Jia );
  free(Jka );
  free(Kia );
  free(Kka );
  free(Jij );
  free(Jkj );
  free(Kij );
  free(Kkj );
  free(Dja );
  free(Djka);
  free(Djia);
  free(dintc1);
  free(dintc2);
  free(dintx1);
  free(dintx2);
  free(t1v1  );
  free(t1v2  );

  return 0;
}


