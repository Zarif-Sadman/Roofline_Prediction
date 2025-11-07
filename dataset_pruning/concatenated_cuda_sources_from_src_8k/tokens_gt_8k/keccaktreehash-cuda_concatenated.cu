================================================================================
PROGRAM: keccaktreehash-cuda
SOURCE FILES: 11
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/11: KeccakF.cu
// RELATIVE PATH: keccaktreehash-cuda/KeccakF.cu
////////////////////////////////////////////////////////////////////////////////

/*
   GPU Implementation of Keccak by Guillaume Sevestre, 2010

   This code is hereby put in the public domain.
   It is given as is, without any guarantee.
 */

#include <stdio.h>
#include <stdlib.h>

#include "KeccakF.h"
#include "KeccakTree.h"

// 22 rounds constants
// Study constant memory best placement with Cuda (textures ?)

const tKeccakLane KeccakF_RoundConstantsCPU[22] =
{
  (tKeccakLane)0x00000001 ,
  (tKeccakLane)0x00008082 ,
  (tKeccakLane)0x0000808a ,
  (tKeccakLane)0x80008000 ,
  (tKeccakLane)0x0000808b ,
  (tKeccakLane)0x80000001 ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008009 ,
  (tKeccakLane)0x0000008a ,
  (tKeccakLane)0x00000088 ,
  (tKeccakLane)0x80008009 ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x8000808b ,
  (tKeccakLane)0x0000008b ,
  (tKeccakLane)0x00008089 ,
  (tKeccakLane)0x00008003 ,
  (tKeccakLane)0x00008002 ,
  (tKeccakLane)0x00000080 ,
  (tKeccakLane)0x0000800a ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008080
};

//INFO It could be more optimized to use unsigned char on an 8-bit CPU
const unsigned int KeccakF_RotationConstants[25] =
{
  // 1,  3,  6, 10, 15, 21, 28, 36, 45, 55,  2, 14, 27, 41, 56,  8, 25, 43, 62, 18, 39, 61, 20, 44
  1,  3,  6, 10, 15, 21, 28, 4, 13, 23,  2, 14, 27, 9, 24,  8, 25, 11, 30, 18,  7,  29 , 20, 12
};

//INFO It could be more optimized to use unsigned char on an 8-bit CPU
const unsigned int KeccakF_PiLane[25] =
{
  10,  7, 11, 17, 18,  3,  5, 16,  8, 21, 24,  4, 15, 23, 19, 13, 12,  2, 20, 14, 22,  9,  6,  1
};

//INFO It could be more optimized to use unsigned char on an 8-bit CPU
const unsigned int KeccakF_Mod5[10] =
{
  0, 1, 2, 3, 4, 0, 1, 2, 3, 4
};

void KeccakF( tKeccakLane * state)
{
  unsigned int x,y,round; //try to avoid to many registers
  tKeccakLane BC[5];
  tKeccakLane temp;

  for ( round = 0; round < cKeccakNumberOfRounds; ++round )
  {
    // Theta
    for ( x = 0; x < 5; ++x )  // derouler
    {
      BC[x] = state[x] ^ state[5 + x] ^ state[10 + x] ^ state[15 + x] ^ state[20 + x];
    }
    for ( x = 0; x < 5; ++x ) // derouler
    {
      temp = BC[KeccakF_Mod5[x+4]] ^ ROL32(BC[KeccakF_Mod5[x+1]], 1); //expliciter
      for ( y = 0; y < 25; y += 5 ) // derouler
      {
        state[y + x] ^= temp;
      }
    }

    // Rho Pi
    temp = state[1];
    for ( x = 0; x < 24; ++x )  //expliciter + rotation modulo 32
    {
      BC[0] = state[KeccakF_PiLane[x]];
      state[KeccakF_PiLane[x]] = ROL32( temp, KeccakF_RotationConstants[x] );
      temp = BC[0];
    }

    //  Chi
    for ( y = 0; y < 25; y += 5 )
    {
      BC[0] = state[y + 0];
      BC[1] = state[y + 1];
      BC[2] = state[y + 2];
      BC[3] = state[y + 3];
      BC[4] = state[y + 4];
      for ( x = 0; x < 5; ++x )
      {
        state[y + x] = BC[x] ^((~BC[KeccakF_Mod5[x+1]]) & BC[KeccakF_Mod5[x+2]]);
      }
    }

    //  Iota
    state[0] ^= KeccakF_RoundConstantsCPU[round];
  }
}

void KeccakF_CPU( tKeccakLane * state )
{
  unsigned int round; //try to avoid to many registers
  tKeccakLane BC[5];
  tKeccakLane temp;

  for ( round = 0; round < cKeccakNumberOfRounds; ++round )
  {
    {
      // Theta
      BC[0] = state[0] ^ state[5] ^ state[10] ^ state[15] ^ state[20];
      BC[1] = state[1] ^ state[6] ^ state[11] ^ state[16] ^ state[21];
      BC[2] = state[2] ^ state[7] ^ state[12] ^ state[17] ^ state[22];
      BC[3] = state[3] ^ state[8] ^ state[13] ^ state[18] ^ state[23];
      BC[4] = state[4] ^ state[9] ^ state[14] ^ state[19] ^ state[24];

      temp = BC[4] ^ ROL32(BC[1], 1);//x=0
      state[0] ^= temp;
      state[5] ^= temp;
      state[10] ^= temp;
      state[15] ^= temp;
      state[20] ^= temp;
      temp = BC[0] ^ ROL32(BC[2], 1);//x=1
      state[1] ^= temp;
      state[6] ^= temp;
      state[11] ^= temp;
      state[16] ^= temp;
      state[21] ^= temp;
      temp = BC[1] ^ ROL32(BC[3], 1);//x=2
      state[2] ^= temp;
      state[7] ^= temp;
      state[12] ^= temp;
      state[17] ^= temp;
      state[22] ^= temp;
      temp = BC[2] ^ ROL32(BC[4], 1);//x=0
      state[3] ^= temp;
      state[8] ^= temp;
      state[13] ^= temp;
      state[18] ^= temp;
      state[23] ^= temp;
      temp = BC[3] ^ ROL32(BC[0], 1);//x=0
      state[4] ^= temp;
      state[9] ^= temp;
      state[14] ^= temp;
      state[19] ^= temp;
      state[24] ^= temp;
    }//end Theta

    {
      // Rho Pi
      temp = state[1];
      BC[0] = state[10];
      state[10] = ROL32( temp, 1);
      temp = BC[0];//x=0
      BC[0] =  state[7];
      state[7] = ROL32( temp, 3);
      temp = BC[0];
      BC[0] = state[11];
      state[11] = ROL32( temp, 6);
      temp = BC[0];
      BC[0] = state[17];
      state[17] = ROL32( temp,10);
      temp = BC[0];
      BC[0] = state[18];
      state[18] = ROL32( temp,15);
      temp = BC[0];
      BC[0] =  state[3];
      state[3] = ROL32( temp,21);
      temp = BC[0];//x=5
      BC[0] =  state[5];
      state[5] = ROL32( temp,28);
      temp = BC[0];
      BC[0] = state[16];
      state[16] = ROL32( temp, 4);
      temp = BC[0];
      BC[0] =  state[8];
      state[8] = ROL32( temp,13);
      temp = BC[0];
      BC[0] = state[21];
      state[21] = ROL32( temp,23);
      temp = BC[0];
      BC[0] = state[24];
      state[24] = ROL32( temp, 2);
      temp = BC[0];//x=10
      BC[0] =  state[4];
      state[4] = ROL32( temp,14);
      temp = BC[0];
      BC[0] = state[15];
      state[15] = ROL32( temp,27);
      temp = BC[0];
      BC[0] = state[23];
      state[23] = ROL32( temp, 9);
      temp = BC[0];
      BC[0] = state[19];
      state[19] = ROL32( temp,24);
      temp = BC[0];
      BC[0] = state[13];
      state[13] = ROL32( temp, 8);
      temp = BC[0];//x=15
      BC[0] = state[12];
      state[12] = ROL32( temp,25);
      temp = BC[0];
      BC[0] =  state[2];
      state[2] = ROL32( temp,11);
      temp = BC[0];
      BC[0] = state[20];
      state[20] = ROL32( temp,30);
      temp = BC[0];
      BC[0] = state[14];
      state[14] = ROL32( temp,18);
      temp = BC[0];
      BC[0] = state[22];
      state[22] = ROL32( temp, 7);
      temp = BC[0];//x=20
      BC[0] =  state[9];
      state[9] = ROL32( temp,29);
      temp = BC[0];
      BC[0] =  state[6];
      state[6] = ROL32( temp,20);
      temp = BC[0];
      BC[0] =  state[1];
      state[1] = ROL32( temp,12);
      temp = BC[0];//x=23
    }//end Rho Pi

    {
      //  Chi
      BC[0] = state[0];
      BC[1] = state[1];
      BC[2] = state[2];
      BC[3] = state[3];
      BC[4] = state[4];
      state[0] = BC[0] ^((~BC[1]) & BC[2]);
      state[1] = BC[1] ^((~BC[2]) & BC[3]);
      state[2] = BC[2] ^((~BC[3]) & BC[4]);
      state[3] = BC[3] ^((~BC[4]) & BC[0]);
      state[4] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[5];
      BC[1] = state[6];
      BC[2] = state[7];
      BC[3] = state[8];
      BC[4] = state[9];
      state[5] = BC[0] ^((~BC[1]) & BC[2]);
      state[6] = BC[1] ^((~BC[2]) & BC[3]);
      state[7] = BC[2] ^((~BC[3]) & BC[4]);
      state[8] = BC[3] ^((~BC[4]) & BC[0]);
      state[9] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[10];
      BC[1] = state[11];
      BC[2] = state[12];
      BC[3] = state[13];
      BC[4] = state[14];
      state[10] = BC[0] ^((~BC[1]) & BC[2]);
      state[11] = BC[1] ^((~BC[2]) & BC[3]);
      state[12] = BC[2] ^((~BC[3]) & BC[4]);
      state[13] = BC[3] ^((~BC[4]) & BC[0]);
      state[14] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[15];
      BC[1] = state[16];
      BC[2] = state[17];
      BC[3] = state[18];
      BC[4] = state[19];
      state[15] = BC[0] ^((~BC[1]) & BC[2]);
      state[16] = BC[1] ^((~BC[2]) & BC[3]);
      state[17] = BC[2] ^((~BC[3]) & BC[4]);
      state[18] = BC[3] ^((~BC[4]) & BC[0]);
      state[19] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[20];
      BC[1] = state[21];
      BC[2] = state[22];
      BC[3] = state[23];
      BC[4] = state[24];
      state[20] = BC[0] ^((~BC[1]) & BC[2]);
      state[21] = BC[1] ^((~BC[2]) & BC[3]);
      state[22] = BC[2] ^((~BC[3]) & BC[4]);
      state[23] = BC[3] ^((~BC[4]) & BC[0]);
      state[24] = BC[4] ^((~BC[0]) & BC[1]);
    }//end Chi

    //  Iota
    state[0] ^= KeccakF_RoundConstantsCPU[round];
  }
}

// Absorb blocks in top of tree keccak hash function
// inBuffer supposed to have block_number * output_block_size of data
void Keccak_top(tKeccakLane * Kstate, tKeccakLane *inBuffer , int block_number)
{
  int ind_word,k;

  for (k=0;k<block_number;k++)
  {
    for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
    {
      Kstate[ind_word] ^= inBuffer[ind_word + k * OUTPUT_BLOCK_SIZE_B/4];
    }
    KeccakF_CPU(Kstate);
  }
}

//**************************
//Functions on Keccak state (seroize, print, compare)
//**************************

void zeroize(tKeccakLane * Kstate)
{
  int ind_word;
  for(ind_word=0; ind_word<25; ind_word++) {Kstate[ind_word]=0; }
}

void print_KS(tKeccakLane * Kstate)
{
  unsigned int x,y ;

  for (x=0;x<5;x++)
  {
    for (y=0; y<5; y ++)
    {
      printf(" KS[%1u][%1u] %08x ",x,y,Kstate[x+ 5*y]);

    }
    printf("\n");
  }
  printf("\n");
}

// print first 256 bits : output of Keccak hash
void print_KS_256(tKeccakLane * Kstate)
{
  unsigned int x ;

  printf("\n");
  for (x=0;x<8;x++)
  {
    printf("%08x ",Kstate[x]);
  }
  printf("\n");
}

// Test equality of Keccak States
int isEqual_KS(tKeccakLane * Ks1, tKeccakLane * Ks2)
{
  unsigned int x,y ;
  int res=0;

  for (x=0;x<5;x++)
  {
    for (y=0; y<5; y ++)
    {
      res= (Ks1[x+ 5*y] == Ks2[x+ 5*y]);   
      if (res == 0)
        return (0);
    }
  }  
  return (1);
}



////////////////////////////////////////////////////////////////////////////////
// FILE 2/11: KeccakF.h
// RELATIVE PATH: keccaktreehash-cuda/KeccakF.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef KECCAKF_H_INCLUDED
#define KECCAKF_H_INCLUDED


#include "KeccakTypes.h"

#define cKeccakNumberOfRounds   22 //22

#define ROL32(a, offset) ( ( (a) << (offset) ) ^ ( (a) >>(32-offset) ) )

//implementation of Keccak function on CPU
void KeccakF( tKeccakLane * state );

//implementation of Keccak function on CPU, unrolled
void KeccakF_CPU( tKeccakLane * state );

//set the state to zero
void zeroize( tKeccakLane * state );

//Keccak final node hashing results of previous nodes in sequential mode
// inBuffer supposed to have block_number * output_block_size of data
void Keccak_top(tKeccakLane * Kstate, tKeccakLane *inBuffer , int block_number);

//test equility of 2 keccak states
int isEqual_KS(tKeccakLane * Ks1, tKeccakLane * Ks2);

//print functions
void print_KS(tKeccakLane * state);
void print_KS_256(tKeccakLane * state);

#endif // KECCAKF_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 3/11: KeccakTree.h
// RELATIVE PATH: keccaktreehash-cuda/KeccakTree.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef KECCAKTREE_H_INCLUDED
#define KECCAKTREE_H_INCLUDED

#define NB_THREADS 64  // 96   // 192 // Numbers of threads PER BLOCK MUST BE a multiple of NB_SNCD_STAGE_NODES 
									//MUST BE > 8 for streamcipher mode 

#define NB_THREADS_BLOCKS 64 //  64 //   32 

#define NB_STREAMS 2 //  4  // 2 MUST DIVIDE NB_THREADS_BLOCKS

#define INPUT_BLOCK_SIZE_B 32   // 256 bits in : 32 Bytes MUST BE multiple of 4 
#define OUTPUT_BLOCK_SIZE_B 32  // 256 bits out of each keccak hash MUST BE multiple of 4 
#define NB_INPUT_BLOCK 1024   // 128  // 64   number of input block of 256 bits

// 2 stage Treehash
#define NB_SCND_STAGE_THREADS 16 // MUST DIVIDE NB_THREADS  
#define NB_INPUT_BLOCK_SNCD_STAGE  2*NB_THREADS/NB_SCND_STAGE_THREADS //

//StreamCipher
#define SC_NB_OUTPUT_BLOCK 64 // number of output blocks in stream cipher mode

#endif // KECCAKTREE_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 4/11: KeccakTreeCPU.cu
// RELATIVE PATH: keccaktreehash-cuda/KeccakTreeCPU.cu
////////////////////////////////////////////////////////////////////////////////

/*
   GPU Implementation of Keccak by Guillaume Sevestre, 2010

   This code is hereby put in the public domain.
   It is given as is, without any guarantee.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "KeccakTreeCPU.h"
#include "KeccakF.h"

void KeccakTreeCPU(tKeccakLane * inBuffer, tKeccakLane * outBuffer)
{
  int thrIdx,blkIdx;
  int k,ind_word;

  for(blkIdx=0;blkIdx<NB_THREADS_BLOCKS;blkIdx++) //loop on threads blocks
  {
    for (thrIdx=0; thrIdx< NB_THREADS;thrIdx++)//loop on threads inside a threadblock
    {
      tKeccakLane  Kstate[25];            
      memset(Kstate, 0, 25 * sizeof(tKeccakLane));

      for (k=0;k<NB_INPUT_BLOCK;k++)
      {
        //xor input into state
        for (ind_word=0; ind_word<INPUT_BLOCK_SIZE_B/4; ind_word++)
        {

          Kstate[ind_word] ^= 
            inBuffer[thrIdx 
            + ind_word  * NB_THREADS 
            + k      * NB_THREADS * INPUT_BLOCK_SIZE_B/4
            + blkIdx  * NB_THREADS * INPUT_BLOCK_SIZE_B/4 * NB_INPUT_BLOCK ];
        }
        //apply Keccak permutation
        KeccakF_CPU(Kstate);
      }

      //output hash in out buffer
      for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
      {
        //printf("Kstate[%02u] = %08x",ind_word,Kstate[ind_word] );  
        outBuffer[thrIdx 
          + ind_word *NB_THREADS
          + blkIdx   *NB_THREADS * OUTPUT_BLOCK_SIZE_B/4 ]= Kstate[ind_word];
      }
    }//end loop threads
  }//end loop on threadsblocks
}

// Implement a second stage on treehashing
// Use output of 2x OUTPUT_BLOCK_SIZE_B size to respect conditions for soundness of Treehashing

void KeccakTreeCPU_2stg(tKeccakLane * inBuffer, tKeccakLane * outBuffer)
{
  int thrIdx,blkIdx;
  int k,ind_word;

  for(blkIdx=0;blkIdx<NB_THREADS_BLOCKS;blkIdx++) //loop on threads blocks
  {
    //Shared Buffer to store first stage hash output
    //shared memory will be used on GPU
    tKeccakLane * SharedBuffer=NULL;

    //alloc and init to 0
    SharedBuffer = (tKeccakLane *)malloc( 2 * OUTPUT_BLOCK_SIZE_B * NB_THREADS );
    memset(SharedBuffer,0, 2* OUTPUT_BLOCK_SIZE_B * NB_THREADS);

    //printf("SharedBuffer malloc blkIdx : %d \n\n",blkIdx);

    for (thrIdx=0; thrIdx< NB_THREADS;thrIdx++)//loop on threads inside a threadblock
    {
      tKeccakLane  Kstate[25];          
      memset(Kstate, 0, 25 * sizeof(tKeccakLane));

      for (k=0;k<NB_INPUT_BLOCK;k++)
      {
        //xor input into state
        for (ind_word=0; ind_word<INPUT_BLOCK_SIZE_B/4; ind_word++)
        {  
          Kstate[ind_word] ^= 
            inBuffer[thrIdx 
            + ind_word  * NB_THREADS 
            + k      * NB_THREADS * INPUT_BLOCK_SIZE_B/4
            + blkIdx  * NB_THREADS * INPUT_BLOCK_SIZE_B/4 * NB_INPUT_BLOCK ];

        }
        //apply Keccak permutation
        KeccakF_CPU(Kstate);
      }

      //output hash in Shared buffer
      for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
      {        
        //printf("Kstate[%02u] = %08x",ind_word,Kstate[ind_word] );  
        SharedBuffer[thrIdx 
          + ind_word *NB_THREADS ]= Kstate[ind_word];
      }

      //need to squeeze to produce more hash output 
      KeccakF_CPU(Kstate);

      for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
      {
        //printf("Kstate[%02u] = %08x",ind_word,Kstate[ind_word] );  
        SharedBuffer[thrIdx 
          + ind_word *NB_THREADS
          + NB_THREADS * OUTPUT_BLOCK_SIZE_B/4 ]= Kstate[ind_word];
      }
    }//end first loop on threads

    //***************************
    //second stage of treehash
    //***************************

    for (thrIdx=0; thrIdx< NB_SCND_STAGE_THREADS;thrIdx++)// 2nd loop on threads inside a threadblock
    {
      tKeccakLane  Kstate[25];          
      memset(Kstate, 0, 25 * sizeof(tKeccakLane));

      //number of input block per thread is now NB_INPUT_BLOCK_SNCD_STAGE = 2* NB_THREADS/ NB_SNCD_STAGE_THREADS
      //
      for (k=0;k<NB_INPUT_BLOCK_SNCD_STAGE;k++)
      {
        //xor input into state
        for (ind_word=0; ind_word<INPUT_BLOCK_SIZE_B/4; ind_word++)
        {  
          Kstate[ind_word] ^= 
            SharedBuffer[thrIdx 
            + ind_word  * NB_SCND_STAGE_THREADS 
            + k      * NB_SCND_STAGE_THREADS * INPUT_BLOCK_SIZE_B/4 ];
        }

        //apply Keccak permutation
        KeccakF_CPU(Kstate);
      }

      //output hash in output buffer
      for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
      {        
        //printf("Kstate[%02u] = %08x",ind_word,Kstate[ind_word] );  
        outBuffer[thrIdx 
          + ind_word * NB_SCND_STAGE_THREADS 
          + blkIdx   * NB_SCND_STAGE_THREADS * 2*OUTPUT_BLOCK_SIZE_B/4 ]= Kstate[ind_word];
      }

      //need to squeeze to produce more hash output 
      KeccakF_CPU(Kstate);

      for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
      {
        //printf("Kstate[%02u] = %08x",ind_word,Kstate[ind_word] );  
        outBuffer[thrIdx 
          + ind_word *NB_SCND_STAGE_THREADS 
          + NB_SCND_STAGE_THREADS * OUTPUT_BLOCK_SIZE_B/4 
          + blkIdx   * NB_SCND_STAGE_THREADS * 2* OUTPUT_BLOCK_SIZE_B/4 ]= Kstate[ind_word];
      }
    }//end second loop on threads

    //free shared buffer
    free(SharedBuffer);

  }//end loop on threadsblocks
}



////////////////////////////////////////////////////////////////////////////////
// FILE 5/11: KeccakTreeCPU.h
// RELATIVE PATH: keccaktreehash-cuda/KeccakTreeCPU.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef KECCAKTREECPU_H_INCLUDED
#define KECCAKTREECPU_H_INCLUDED

#include "KeccakTree.h"
#include "KeccakTypes.h"

//Implement Tree hash mode 1 on CPU
//data to be hashed is present in inBuffer
//output result is in outBuffer
void KeccakTreeCPU(tKeccakLane * inBuffer, tKeccakLane * outBuffer);


#endif // KECCAKTREECPU_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 6/11: KeccakTreeGPU.cu
// RELATIVE PATH: keccaktreehash-cuda/KeccakTreeGPU.cu
////////////////////////////////////////////////////////////////////////////////

/*
   GPU Implementation of Keccak by Guillaume Sevestre, 2010

   This code is hereby put in the public domain.
   It is given as is, without any guarantee.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>

#include "KeccakTree.h"
#include "KeccakF.h"

__host__ void checkCUDAError(const char *msg)
{
  cudaError_t err = cudaGetLastError();
  if( cudaSuccess != err) 
  {
    fprintf(stderr, "Cuda error: %s: %s.\n", msg, 
        cudaGetErrorString( err) );
    exit(EXIT_FAILURE);
  }                         
}

/*GPU constants
  __constant__ tKeccakLane KeccakF_RoundConstants[22] =
  {
  (tKeccakLane)0x00000001 ,
  (tKeccakLane)0x00008082 ,
  (tKeccakLane)0x0000808a ,
  (tKeccakLane)0x80008000 ,
  (tKeccakLane)0x0000808b ,
  (tKeccakLane)0x80000001 ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008009 ,
  (tKeccakLane)0x0000008a ,
  (tKeccakLane)0x00000088 ,
  (tKeccakLane)0x80008009 ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x8000808b ,
  (tKeccakLane)0x0000008b ,
  (tKeccakLane)0x00008089 ,
  (tKeccakLane)0x00008003 ,
  (tKeccakLane)0x00008002 ,
  (tKeccakLane)0x00000080 ,
  (tKeccakLane)0x0000800a ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008080
  };
 */

//host constants
tKeccakLane KeccakF_RoundConstants_h[22] =
{
  (tKeccakLane)0x00000001 ,
  (tKeccakLane)0x00008082 ,
  (tKeccakLane)0x0000808a ,
  (tKeccakLane)0x80008000 ,
  (tKeccakLane)0x0000808b ,
  (tKeccakLane)0x80000001 ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008009 ,
  (tKeccakLane)0x0000008a ,
  (tKeccakLane)0x00000088 ,
  (tKeccakLane)0x80008009 ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x8000808b ,
  (tKeccakLane)0x0000008b ,
  (tKeccakLane)0x00008089 ,
  (tKeccakLane)0x00008003 ,
  (tKeccakLane)0x00008002 ,
  (tKeccakLane)0x00000080 ,
  (tKeccakLane)0x0000800a ,
  (tKeccakLane)0x8000000a ,
  (tKeccakLane)0x80008081 ,
  (tKeccakLane)0x00008080
};

// Device (GPU) Keccak-f function implementation
// unrolled
__device__ void KeccakFunr( tKeccakLane * state, const tKeccakLane *KeccakF_RoundConstants )
{
  unsigned int round; //try to avoid to many registers
  tKeccakLane BC[5];
  tKeccakLane temp;

  for ( round = 0; round < cKeccakNumberOfRounds; ++round )
  {
    {
      // Theta
      BC[0] = state[0] ^ state[5] ^ state[10] ^ state[15] ^ state[20];
      BC[1] = state[1] ^ state[6] ^ state[11] ^ state[16] ^ state[21];
      BC[2] = state[2] ^ state[7] ^ state[12] ^ state[17] ^ state[22];
      BC[3] = state[3] ^ state[8] ^ state[13] ^ state[18] ^ state[23];
      BC[4] = state[4] ^ state[9] ^ state[14] ^ state[19] ^ state[24];

      temp = BC[4] ^ ROL32(BC[1], 1);//x=0
      state[0] ^= temp;
      state[5] ^= temp;
      state[10] ^= temp;
      state[15] ^= temp;
      state[20] ^= temp;
      temp = BC[0] ^ ROL32(BC[2], 1);//x=1
      state[1] ^= temp;
      state[6] ^= temp;
      state[11] ^= temp;
      state[16] ^= temp;
      state[21] ^= temp;
      temp = BC[1] ^ ROL32(BC[3], 1);//x=2
      state[2] ^= temp;
      state[7] ^= temp;
      state[12] ^= temp;
      state[17] ^= temp;
      state[22] ^= temp;
      temp = BC[2] ^ ROL32(BC[4], 1);//x=3
      state[3] ^= temp;
      state[8] ^= temp;
      state[13] ^= temp;
      state[18] ^= temp;
      state[23] ^= temp;
      temp = BC[3] ^ ROL32(BC[0], 1);//x=4
      state[4] ^= temp;
      state[9] ^= temp;
      state[14] ^= temp;
      state[19] ^= temp;
      state[24] ^= temp;
    }//end Theta

    {
      // Rho Pi
      temp = state[1];
      BC[0] = state[10];
      state[10] = ROL32( temp, 1);
      temp = BC[0];//x=0
      BC[0] =  state[7];
      state[7] = ROL32( temp, 3);
      temp = BC[0];
      BC[0] = state[11];
      state[11] = ROL32( temp, 6);
      temp = BC[0];
      BC[0] = state[17];
      state[17] = ROL32( temp,10);
      temp = BC[0];
      BC[0] = state[18];
      state[18] = ROL32( temp,15);
      temp = BC[0];
      BC[0] =  state[3];
      state[3] = ROL32( temp,21);
      temp = BC[0];//x=5
      BC[0] =  state[5];
      state[5] = ROL32( temp,28);
      temp = BC[0];
      BC[0] = state[16];
      state[16] = ROL32( temp, 4);
      temp = BC[0];
      BC[0] =  state[8];
      state[8] = ROL32( temp,13);
      temp = BC[0];
      BC[0] = state[21];
      state[21] = ROL32( temp,23);
      temp = BC[0];
      BC[0] = state[24];
      state[24] = ROL32( temp, 2);
      temp = BC[0];//x=10
      BC[0] =  state[4];
      state[4] = ROL32( temp,14);
      temp = BC[0];
      BC[0] = state[15];
      state[15] = ROL32( temp,27);
      temp = BC[0];
      BC[0] = state[23];
      state[23] = ROL32( temp, 9);
      temp = BC[0];
      BC[0] = state[19];
      state[19] = ROL32( temp,24);
      temp = BC[0];
      BC[0] = state[13];
      state[13] = ROL32( temp, 8);
      temp = BC[0];//x=15
      BC[0] = state[12];
      state[12] = ROL32( temp,25);
      temp = BC[0];
      BC[0] =  state[2];
      state[2] = ROL32( temp,11);
      temp = BC[0];
      BC[0] = state[20];
      state[20] = ROL32( temp,30);
      temp = BC[0];
      BC[0] = state[14];
      state[14] = ROL32( temp,18);
      temp = BC[0];
      BC[0] = state[22];
      state[22] = ROL32( temp, 7);
      temp = BC[0];//x=20
      BC[0] =  state[9];
      state[9] = ROL32( temp,29);
      temp = BC[0];
      BC[0] =  state[6];
      state[6] = ROL32( temp,20);
      temp = BC[0];
      BC[0] =  state[1];
      state[1] = ROL32( temp,12);
      temp = BC[0];//x=23
    }//end Rho Pi

    {
      //  Chi
      BC[0] = state[0];
      BC[1] = state[1];
      BC[2] = state[2];
      BC[3] = state[3];
      BC[4] = state[4];
      state[0] = BC[0] ^((~BC[1]) & BC[2]);
      state[1] = BC[1] ^((~BC[2]) & BC[3]);
      state[2] = BC[2] ^((~BC[3]) & BC[4]);
      state[3] = BC[3] ^((~BC[4]) & BC[0]);
      state[4] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[5];
      BC[1] = state[6];
      BC[2] = state[7];
      BC[3] = state[8];
      BC[4] = state[9];
      state[5] = BC[0] ^((~BC[1]) & BC[2]);
      state[6] = BC[1] ^((~BC[2]) & BC[3]);
      state[7] = BC[2] ^((~BC[3]) & BC[4]);
      state[8] = BC[3] ^((~BC[4]) & BC[0]);
      state[9] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[10];
      BC[1] = state[11];
      BC[2] = state[12];
      BC[3] = state[13];
      BC[4] = state[14];
      state[10] = BC[0] ^((~BC[1]) & BC[2]);
      state[11] = BC[1] ^((~BC[2]) & BC[3]);
      state[12] = BC[2] ^((~BC[3]) & BC[4]);
      state[13] = BC[3] ^((~BC[4]) & BC[0]);
      state[14] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[15];
      BC[1] = state[16];
      BC[2] = state[17];
      BC[3] = state[18];
      BC[4] = state[19];
      state[15] = BC[0] ^((~BC[1]) & BC[2]);
      state[16] = BC[1] ^((~BC[2]) & BC[3]);
      state[17] = BC[2] ^((~BC[3]) & BC[4]);
      state[18] = BC[3] ^((~BC[4]) & BC[0]);
      state[19] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[20];
      BC[1] = state[21];
      BC[2] = state[22];
      BC[3] = state[23];
      BC[4] = state[24];
      state[20] = BC[0] ^((~BC[1]) & BC[2]);
      state[21] = BC[1] ^((~BC[2]) & BC[3]);
      state[22] = BC[2] ^((~BC[3]) & BC[4]);
      state[23] = BC[3] ^((~BC[4]) & BC[0]);
      state[24] = BC[4] ^((~BC[0]) & BC[1]);
    }//end Chi

    //  Iota
    state[0] ^= KeccakF_RoundConstants[round];
  }

}
//end unrolled

//Host Keccak-f function (pb with using the same constants between host and device) 
//unrolled
__host__ void KeccakFunr_h( tKeccakLane * state )
{
  unsigned int round; //try to avoid to many registers
  tKeccakLane BC[5];
  tKeccakLane temp;

  for ( round = 0; round < cKeccakNumberOfRounds; ++round )
  {
    {
      // Theta
      BC[0] = state[0] ^ state[5] ^ state[10] ^ state[15] ^ state[20];
      BC[1] = state[1] ^ state[6] ^ state[11] ^ state[16] ^ state[21];
      BC[2] = state[2] ^ state[7] ^ state[12] ^ state[17] ^ state[22];
      BC[3] = state[3] ^ state[8] ^ state[13] ^ state[18] ^ state[23];
      BC[4] = state[4] ^ state[9] ^ state[14] ^ state[19] ^ state[24];

      temp = BC[4] ^ ROL32(BC[1], 1);//x=0
      state[0] ^= temp;
      state[5] ^= temp;
      state[10] ^= temp;
      state[15] ^= temp;
      state[20] ^= temp;
      temp = BC[0] ^ ROL32(BC[2], 1);//x=1
      state[1] ^= temp;
      state[6] ^= temp;
      state[11] ^= temp;
      state[16] ^= temp;
      state[21] ^= temp;
      temp = BC[1] ^ ROL32(BC[3], 1);//x=2
      state[2] ^= temp;
      state[7] ^= temp;
      state[12] ^= temp;
      state[17] ^= temp;
      state[22] ^= temp;
      temp = BC[2] ^ ROL32(BC[4], 1);//x=3
      state[3] ^= temp;
      state[8] ^= temp;
      state[13] ^= temp;
      state[18] ^= temp;
      state[23] ^= temp;
      temp = BC[3] ^ ROL32(BC[0], 1);//x=4
      state[4] ^= temp;
      state[9] ^= temp;
      state[14] ^= temp;
      state[19] ^= temp;
      state[24] ^= temp;
    }//end Theta

    {
      // Rho Pi
      temp = state[1];
      BC[0] = state[10];
      state[10] = ROL32( temp, 1);
      temp = BC[0];//x=0
      BC[0] =  state[7];
      state[7] = ROL32( temp, 3);
      temp = BC[0];
      BC[0] = state[11];
      state[11] = ROL32( temp, 6);
      temp = BC[0];
      BC[0] = state[17];
      state[17] = ROL32( temp,10);
      temp = BC[0];
      BC[0] = state[18];
      state[18] = ROL32( temp,15);
      temp = BC[0];
      BC[0] =  state[3];
      state[3] = ROL32( temp,21);
      temp = BC[0];//x=5
      BC[0] =  state[5];
      state[5] = ROL32( temp,28);
      temp = BC[0];
      BC[0] = state[16];
      state[16] = ROL32( temp, 4);
      temp = BC[0];
      BC[0] =  state[8];
      state[8] = ROL32( temp,13);
      temp = BC[0];
      BC[0] = state[21];
      state[21] = ROL32( temp,23);
      temp = BC[0];
      BC[0] = state[24];
      state[24] = ROL32( temp, 2);
      temp = BC[0];//x=10
      BC[0] =  state[4];
      state[4] = ROL32( temp,14);
      temp = BC[0];
      BC[0] = state[15];
      state[15] = ROL32( temp,27);
      temp = BC[0];
      BC[0] = state[23];
      state[23] = ROL32( temp, 9);
      temp = BC[0];
      BC[0] = state[19];
      state[19] = ROL32( temp,24);
      temp = BC[0];
      BC[0] = state[13];
      state[13] = ROL32( temp, 8);
      temp = BC[0];//x=15
      BC[0] = state[12];
      state[12] = ROL32( temp,25);
      temp = BC[0];
      BC[0] =  state[2];
      state[2] = ROL32( temp,11);
      temp = BC[0];
      BC[0] = state[20];
      state[20] = ROL32( temp,30);
      temp = BC[0];
      BC[0] = state[14];
      state[14] = ROL32( temp,18);
      temp = BC[0];
      BC[0] = state[22];
      state[22] = ROL32( temp, 7);
      temp = BC[0];//x=20
      BC[0] =  state[9];
      state[9] = ROL32( temp,29);
      temp = BC[0];
      BC[0] =  state[6];
      state[6] = ROL32( temp,20);
      temp = BC[0];
      BC[0] =  state[1];
      state[1] = ROL32( temp,12);
      temp = BC[0];//x=23
    }//end Rho Pi

    {
      //  Chi
      BC[0] = state[0];
      BC[1] = state[1];
      BC[2] = state[2];
      BC[3] = state[3];
      BC[4] = state[4];
      state[0] = BC[0] ^((~BC[1]) & BC[2]);
      state[1] = BC[1] ^((~BC[2]) & BC[3]);
      state[2] = BC[2] ^((~BC[3]) & BC[4]);
      state[3] = BC[3] ^((~BC[4]) & BC[0]);
      state[4] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[5];
      BC[1] = state[6];
      BC[2] = state[7];
      BC[3] = state[8];
      BC[4] = state[9];
      state[5] = BC[0] ^((~BC[1]) & BC[2]);
      state[6] = BC[1] ^((~BC[2]) & BC[3]);
      state[7] = BC[2] ^((~BC[3]) & BC[4]);
      state[8] = BC[3] ^((~BC[4]) & BC[0]);
      state[9] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[10];
      BC[1] = state[11];
      BC[2] = state[12];
      BC[3] = state[13];
      BC[4] = state[14];
      state[10] = BC[0] ^((~BC[1]) & BC[2]);
      state[11] = BC[1] ^((~BC[2]) & BC[3]);
      state[12] = BC[2] ^((~BC[3]) & BC[4]);
      state[13] = BC[3] ^((~BC[4]) & BC[0]);
      state[14] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[15];
      BC[1] = state[16];
      BC[2] = state[17];
      BC[3] = state[18];
      BC[4] = state[19];
      state[15] = BC[0] ^((~BC[1]) & BC[2]);
      state[16] = BC[1] ^((~BC[2]) & BC[3]);
      state[17] = BC[2] ^((~BC[3]) & BC[4]);
      state[18] = BC[3] ^((~BC[4]) & BC[0]);
      state[19] = BC[4] ^((~BC[0]) & BC[1]);
      BC[0] = state[20];
      BC[1] = state[21];
      BC[2] = state[22];
      BC[3] = state[23];
      BC[4] = state[24];
      state[20] = BC[0] ^((~BC[1]) & BC[2]);
      state[21] = BC[1] ^((~BC[2]) & BC[3]);
      state[22] = BC[2] ^((~BC[3]) & BC[4]);
      state[23] = BC[3] ^((~BC[4]) & BC[0]);
      state[24] = BC[4] ^((~BC[0]) & BC[1]);
    }//end Chi

    //  Iota
    state[0] ^= KeccakF_RoundConstants_h[round];
  }

}
//end unrolled

//Keccak final node hashing results of previous nodes in sequential mode
__host__ void Keccak_top_GPU(tKeccakLane * Kstate, tKeccakLane *inBuffer , int block_number)
{
  int ind_word,k;

  for (k=0;k<block_number;k++)
  {

    for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
    {
      Kstate[ind_word] ^= inBuffer[ind_word + k * OUTPUT_BLOCK_SIZE_B/4];
    }
    KeccakFunr_h(Kstate);
  }
}

//************************************************************************
//kernel implementaing hash function, hashing NB_INPUT_BLOCK (of 256 bits)
//
__global__ void ker_Keccak(const tKeccakLane *__restrict__ d_inBuffer,
                                 tKeccakLane *__restrict__ d_outBuffer,
                           const tKeccakLane *__restrict__ KeccakF_RoundConstants)
{

  int ind_word,k;
  tKeccakLane Kstate[25];

  //zeroize the state
  for(ind_word=0; ind_word<25; ind_word++) {Kstate[ind_word]=0; } 

  for (k=0;k<NB_INPUT_BLOCK;k++)
  {
    //xor input into state
    for (ind_word=0; ind_word<(INPUT_BLOCK_SIZE_B/4 ); ind_word++)
    {

      Kstate[ind_word] ^= 
        d_inBuffer[threadIdx.x 
        + ind_word    * NB_THREADS 
        + k        * NB_THREADS * INPUT_BLOCK_SIZE_B/4
        + blockIdx.x  * NB_THREADS * INPUT_BLOCK_SIZE_B/4 * NB_INPUT_BLOCK ];
    }
    //apply GPU Keccak permutation
    KeccakFunr(Kstate, KeccakF_RoundConstants);
  }

  //output hash in buffer
  for (ind_word=0; ind_word<OUTPUT_BLOCK_SIZE_B/4; ind_word++)
  {
    d_outBuffer[threadIdx.x 
      + ind_word *NB_THREADS
      + blockIdx.x   *NB_THREADS * OUTPUT_BLOCK_SIZE_B/4 ]= Kstate[ind_word];
  }
}

//********************************************************************************

//************************
//First Tree mode
//data to be hashed is in h_inBuffer
//output chaining values hashes are copied to h_outBuffer
//************************
__host__  void KeccakTreeGPU(tKeccakLane * h_inBuffer, tKeccakLane * d_inBuffer,
    tKeccakLane * h_outBuffer, tKeccakLane * d_outBuffer, tKeccakLane * d_KeccakF_RoundConstants )
{

  //copy host to device 
  cudaMemcpy(d_inBuffer,h_inBuffer, INPUT_BLOCK_SIZE_B * NB_THREADS * NB_INPUT_BLOCK*NB_THREADS_BLOCKS, cudaMemcpyHostToDevice);    
  checkCUDAError(" Memcpy htd");

  //exec kernels       
  ker_Keccak <<< dim3(NB_THREADS_BLOCKS), dim3(NB_THREADS) >>> (d_inBuffer, d_outBuffer, d_KeccakF_RoundConstants);
  checkCUDAError(" ker_keccak");

  //copy back device to host  
  cudaMemcpy(h_outBuffer,d_outBuffer, OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS ,cudaMemcpyDeviceToHost);
  checkCUDAError(" Memcpy dth");
}



////////////////////////////////////////////////////////////////////////////////
// FILE 7/11: KeccakTreeGPU.h
// RELATIVE PATH: keccaktreehash-cuda/KeccakTreeGPU.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef KECCAKTREEGPU_H_INCLUDED
#define KECCAKTREEGPU_H_INCLUDED

#include "KeccakTree.h"
#include "KeccakTypes.h"

//************************
//First Tree mode
//data to be hashed is in h_inBuffer
//output chaining values hashes are copied to h_outBuffer
//************************

void KeccakTreeGPU(tKeccakLane * h_inBuffer, tKeccakLane * d_inBuffer, 
                   tKeccakLane * h_outBuffer, tKeccakLane * d_outBuffer, 
                   tKeccakLane * d_KeccakF_RoundConstants);


//error function
void  checkCUDAError(const char *msg);

#endif // KECCAKTREEGPU_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 8/11: KeccakTypes.h
// RELATIVE PATH: keccaktreehash-cuda/KeccakTypes.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/
#ifndef KECCAKTYPES_H_INCLUDED
#define KECCAKTYPES_H_INCLUDED

typedef unsigned int  UINT32 ;

typedef unsigned int tKeccakLane ;


#endif // KECCAKTYPES_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 9/11: Test.cu
// RELATIVE PATH: keccaktreehash-cuda/Test.cu
////////////////////////////////////////////////////////////////////////////////

/*
   GPU Implementation of Keccak by Guillaume Sevestre, 2010

   This code is hereby put in the public domain.
   It is given as is, without any guarantee.

 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <cuda.h>

#include "KeccakF.h"
#include "KeccakTreeCPU.h"
#include "KeccakTreeGPU.h"

// choose 8 for fast execution 
#define IMAX 8 // 1600 //2400 // 1600 for high speed mesures // iteration for speed mesure loops

//debug print function
void print_out(tKeccakLane * h_outBuffer,int nb_threads)
{
  printf("%08x ",h_outBuffer[0]);printf("%08x ",h_outBuffer[1]);
  printf("%08x ",h_outBuffer[nb_threads]);printf("%08x ",h_outBuffer[nb_threads +1]);
  printf("\n\n");
}

void TestCPU(int reduc)
{
  time_t t1,t2;
  double speed1;
  int i;

  tKeccakLane *h_inBuffer;// Host in buffer for data to be hashed
  tKeccakLane *h_outBuffer;// Host out buffer 

  tKeccakLane Kstate[25]; //Keccak State for top node
  memset(Kstate, 0, 25 * sizeof(tKeccakLane));

  //init host inBuffer 
  h_inBuffer=(tKeccakLane *) malloc( INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK );
  memset(h_inBuffer, 0, INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK);

  //init host outBuffer  
  h_outBuffer=(tKeccakLane *) malloc( OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS );
  memset(h_outBuffer, 0, OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS );

  //***************************
  //init h_inBuffer with values
  for(i=0;i<INPUT_BLOCK_SIZE_B/4 * NB_INPUT_BLOCK * NB_THREADS*NB_THREADS_BLOCKS;i++) h_inBuffer[i]=i;

  //CPU computation *******************************
  printf("CPU speed test started \n");  

  t1=time(NULL);

  for(i=0;i<(IMAX/reduc);i++)
  {
    KeccakTreeCPU(h_inBuffer,h_outBuffer);

    //print_out(h_outBuffer,NB_THREADS);
    Keccak_top(Kstate,h_outBuffer,NB_THREADS*NB_THREADS_BLOCKS);
  }

  t2=time(NULL);

  print_KS_256(Kstate);

  speed1= (INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK *(IMAX/(reduc*1000.)))  / ((t2-t1) + 0.01);
  printf("CPU speed : %.2f kB/s \n\n",speed1);

  //free all buffer host and device
  free(h_inBuffer);
  free(h_outBuffer);   
}

void TestGPU()
{
  time_t t1,t2;
  double speed1;
  unsigned int i;

  const tKeccakLane KeccakF_RoundConstants[22] =
  {
    (tKeccakLane)0x00000001 ,
    (tKeccakLane)0x00008082 ,
    (tKeccakLane)0x0000808a ,
    (tKeccakLane)0x80008000 ,
    (tKeccakLane)0x0000808b ,
    (tKeccakLane)0x80000001 ,
    (tKeccakLane)0x80008081 ,
    (tKeccakLane)0x00008009 ,
    (tKeccakLane)0x0000008a ,
    (tKeccakLane)0x00000088 ,
    (tKeccakLane)0x80008009 ,
    (tKeccakLane)0x8000000a ,
    (tKeccakLane)0x8000808b ,
    (tKeccakLane)0x0000008b ,
    (tKeccakLane)0x00008089 ,
    (tKeccakLane)0x00008003 ,
    (tKeccakLane)0x00008002 ,
    (tKeccakLane)0x00000080 ,
    (tKeccakLane)0x0000800a ,
    (tKeccakLane)0x8000000a ,
    (tKeccakLane)0x80008081 ,
    (tKeccakLane)0x00008080
  };

  tKeccakLane *h_inBuffer;// Host in buffer for data to be hashed
  tKeccakLane *h_outBuffer;// Host out buffer 

  tKeccakLane *d_inBuffer; // device in buffer
  tKeccakLane *d_outBuffer;// device out buffer 
  tKeccakLane* d_KeccakF_RoundConstants;

  tKeccakLane Kstate[25]; //Keccak State for top node
  memset(Kstate, 0, 25 * sizeof(tKeccakLane));

  //init host inBuffer 
  h_inBuffer=(tKeccakLane *) malloc( INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK );
  memset(h_inBuffer, 0, INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK);

  //init host outBuffer  
  h_outBuffer=(tKeccakLane *) malloc( OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS );
  memset(h_outBuffer, 0, OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS );

  //init device inBuffer
  cudaMalloc((void **)&d_inBuffer, INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK );
  checkCUDAError(" cudaMalloc d_inBuffer");
  cudaMemset(d_inBuffer,0,INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK);
  checkCUDAError(" cudaMemset d_inBuffer");

  //init device outBuffer
  cudaMalloc((void **)&d_outBuffer, OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS );
  checkCUDAError(" cudaMalloc d_outBuffer");
  cudaMemset(d_outBuffer,0, OUTPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS);
  checkCUDAError(" cudaMemset d_outBuffer");

  //***************************
  //init h_inBuffer with values
  for(i=0;i<INPUT_BLOCK_SIZE_B/4 * NB_INPUT_BLOCK * NB_THREADS*NB_THREADS_BLOCKS;i++) h_inBuffer[i]=i;

  cudaMalloc((void **)&d_KeccakF_RoundConstants, sizeof(KeccakF_RoundConstants));
  cudaMemcpy(d_KeccakF_RoundConstants,KeccakF_RoundConstants, sizeof(KeccakF_RoundConstants), cudaMemcpyHostToDevice);    
  checkCUDAError(" Memcpy KeccakF_RoundConstants");

  //GPU computation *******************************
  printf("GPU speed test started\n");

  t1=time(NULL);

  for(i=0;i<IMAX;i++)
  {
    KeccakTreeGPU(h_inBuffer,d_inBuffer,h_outBuffer,d_outBuffer,d_KeccakF_RoundConstants);
    //print_out(h_outBuffer,NB_THREADS*NB_THREADS_BLOCKS);

    Keccak_top(Kstate,h_outBuffer,NB_THREADS*NB_THREADS_BLOCKS);
    //print_KS_256(Kstate);
  }

  t2=time(NULL);

  print_KS_256(Kstate);

  speed1= (INPUT_BLOCK_SIZE_B * NB_THREADS*NB_THREADS_BLOCKS * NB_INPUT_BLOCK *(IMAX/1000.))  / ((t2-t1) + 0.01);
  printf("GPU speed : %.2f kB/s \n\n",speed1);

  //free all buffer host and device
  free(h_inBuffer);
  free(h_outBuffer);   

  cudaFree(d_inBuffer);
  cudaFree(d_outBuffer);
}

void Print_Param(void)
{
  printf("\n");
  printf("Numbers of Threads PER BLOCK            NB_THREADS           %u \n", NB_THREADS);
  printf("Numbers of Threads Blocks               NB_THREADS_BLOCKS    %u \n", NB_THREADS_BLOCKS);
  printf("\n");
  printf("Input block size of Keccak (in Byte)    INPUT_BLOCK_SIZE_B   %u \n", INPUT_BLOCK_SIZE_B);
  printf("Output block size of Keccak (in Byte)   OUTPUT_BLOCK_SIZE_B  %u \n", OUTPUT_BLOCK_SIZE_B);
  printf("\n");
  printf("NB of input blocks in by Threads        NB_INPUT_BLOCK       %u \n", NB_INPUT_BLOCK );
  printf("\n");
}



////////////////////////////////////////////////////////////////////////////////
// FILE 10/11: Test.h
// RELATIVE PATH: keccaktreehash-cuda/Test.h
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#ifndef TEST_H_INCLUDED
#define TEST_H_INCLUDED

//********************
// Basic treehash mode
//********************

//test Tree hash mode 1 in CPU only
//integer in argument is to lower the workload for CPU only test (slower than GPU tests)
void TestCPU(int);

//Test Tree hash mode 1 with GPU and CPU
void TestGPU(void);

//Test Tree hash mode 1 , GPU and CPU, CPU computation overlapped with GPU computation
void TestGPU_OverlapCPU(void);

void TestGPU_Split(void);

//Test Tree hash mode 1 , GPU and CPU, GPU computation is overlapped with memory transfers (Host to device) 
void TestGPU_Stream(void);

//Test Tree hash mode 1 , GPU and CPU, GPU computation is overlapped with memory transfers , and with CPU computation
void TestGPU_Stream_OverlapCPU(void);

//use of mapped memory : untested, unsupported by authors hardware
void TestGPU_MappedMemory(void);

//*************
//2 stages hash
//*************
void TestCPU_2stg(int);

void TestGPU_2stg(void);

void TestGPU_2stg_Stream_OverlapCPU(void);

//***************************
//Keccak in StreamCipher mode
//***************************
void TestGPU_SCipher(void);

// Other function

//Empirically Test if all words in input data are taken into the hash function
void Test_Completness(void);

//print GPU device info
void Device_Info(void);

//print Tree hash mode params set in KeccakTree.h
void Print_Param(void);

#endif // TEST_H_INCLUDED



////////////////////////////////////////////////////////////////////////////////
// FILE 11/11: main.cu
// RELATIVE PATH: keccaktreehash-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

/*
GPU Implementation of Keccak by Guillaume Sevestre, 2010

This code is hereby put in the public domain.
It is given as is, without any guarantee.
*/

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <time.h>

#include "KeccakTreeCPU.h"
#include "KeccakTreeGPU.h"
#include "Test.h"


int main()
{
   Print_Param();
   TestCPU(1);
   TestGPU();
   return 0;
}


