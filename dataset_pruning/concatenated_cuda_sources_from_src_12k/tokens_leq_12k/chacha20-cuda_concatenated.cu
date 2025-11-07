================================================================================
PROGRAM: chacha20-cuda
SOURCE FILES: 2
================================================================================


////////////////////////////////////////////////////////////////////////////////
// FILE 1/2: chacha20.h
// RELATIVE PATH: chacha20-cuda/chacha20.h
////////////////////////////////////////////////////////////////////////////////

#pragma once

//#include <assert.h>
#include <stddef.h>
#include <stdint.h>

struct Chacha20Block {
  // This is basically a random number generator seeded with key and nonce.
  // Generates 64 random bytes every time count is incremented.

  uint32_t state[16];

  __device__
  static uint32_t rotl32(uint32_t x, int n) {
      return (x << n) | (x >> (32 - n));
  }

  __device__
  static uint32_t pack4(const uint8_t *a) {
      return
          uint32_t(a[0] << 0*8) |
          uint32_t(a[1] << 1*8) |
          uint32_t(a[2] << 2*8) |
          uint32_t(a[3] << 3*8);
  }

  __device__
  static void unpack4(uint32_t src, uint8_t *dst) {
      dst[0] = (src >> 0*8) & 0xff;
      dst[1] = (src >> 1*8) & 0xff;
      dst[2] = (src >> 2*8) & 0xff;
      dst[3] = (src >> 3*8) & 0xff;
  }

  __device__
  Chacha20Block(const uint8_t key[32], const uint8_t nonce[8]) {
      const uint8_t *magic_constant = (uint8_t*)"expand 32-byte k";
      state[ 0] = pack4(magic_constant + 0*4);
      state[ 1] = pack4(magic_constant + 1*4);
      state[ 2] = pack4(magic_constant + 2*4);
      state[ 3] = pack4(magic_constant + 3*4);
      state[ 4] = pack4(key + 0*4);
      state[ 5] = pack4(key + 1*4);
      state[ 6] = pack4(key + 2*4);
      state[ 7] = pack4(key + 3*4);
      state[ 8] = pack4(key + 4*4);
      state[ 9] = pack4(key + 5*4);
      state[10] = pack4(key + 6*4);
      state[11] = pack4(key + 7*4);
      // 64 bit counter initialized to zero by default.
      state[12] = 0;
      state[13] = 0;
      state[14] = pack4(nonce + 0*4);
      state[15] = pack4(nonce + 1*4);
  }

  __device__
  void set_counter(uint64_t counter) {
      // Want to process many blocks in parallel?
      // No problem! Just set the counter to the block you want to process.
      state[12] = uint32_t(counter);
      state[13] = counter >> 32;
  }

  __device__
  void next(uint32_t result[16]) {
    // This is where the crazy voodoo magic happens.
    // Mix the bytes a lot and hope that nobody finds out how to undo it.
    for (int i = 0; i < 16; i++) result[i] = state[i];

    #define CHACHA20_QUARTERROUND(x, a, b, c, d) \
    x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 16); \
    x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 12); \
    x[a] += x[b]; x[d] = rotl32(x[d] ^ x[a], 8); \
    x[c] += x[d]; x[b] = rotl32(x[b] ^ x[c], 7);

    for (int i = 0; i < 10; i++) {
        CHACHA20_QUARTERROUND(result, 0, 4, 8, 12)
        CHACHA20_QUARTERROUND(result, 1, 5, 9, 13)
        CHACHA20_QUARTERROUND(result, 2, 6, 10, 14)
        CHACHA20_QUARTERROUND(result, 3, 7, 11, 15)
        CHACHA20_QUARTERROUND(result, 0, 5, 10, 15)
        CHACHA20_QUARTERROUND(result, 1, 6, 11, 12)
        CHACHA20_QUARTERROUND(result, 2, 7, 8, 13)
        CHACHA20_QUARTERROUND(result, 3, 4, 9, 14)
    }

    for (int i = 0; i < 16; i++) result[i] += state[i];

    uint32_t *counter = state + 12;
    // increment counter
    counter[0]++;
    if (0 == counter[0]) {
      // wrap around occured, increment higher 32 bits of counter
      counter[1]++;
      // Limited to 2^64 blocks of 64 bytes each.
      // If you want to process more than 1180591620717411303424 bytes
      // you have other problems.
      // We could keep counting with counter[2] and counter[3] (nonce),
      // but then we risk reusing the nonce which is very bad.
      //assert(0 != counter[1]);
    }
  }
    
  __device__
  void next(uint8_t result8[64]) {
    uint32_t temp32[16];
    
    next(temp32);
    
    for (size_t i = 0; i < 16; i++) unpack4(temp32[i], result8 + i*4);
  }
};

struct Chacha20 {
  // XORs plaintext/encrypted bytes with whatever Chacha20Block generates.
  // Encryption and decryption are the same operation.
  // Chacha20Blocks can be skipped, so this can be done in parallel.
  // If keys are reused, messages can be decrypted.
  // Known encrypted text with known position can be tampered with.
  // See https://en.wikipedia.org/wiki/Stream_cipher_attack

  Chacha20Block block;
  uint8_t keystream8[64];
  size_t position;

  __device__
  Chacha20(const uint8_t key[32], const uint8_t nonce[8], uint64_t counter = 0):
    block(key, nonce), position(64) {
      block.set_counter(counter);
  }

  __device__
  void crypt(uint8_t *bytes, size_t n_bytes) {
    for (size_t i = 0; i < n_bytes; i++) {
      if (position >= 64) {
         block.next(keystream8);
         position = 0;
       }
       bytes[i] ^= keystream8[position];
       position++;
    }
  }
};



////////////////////////////////////////////////////////////////////////////////
// FILE 2/2: main.cu
// RELATIVE PATH: chacha20-cuda/main.cu
////////////////////////////////////////////////////////////////////////////////

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <chrono>
#include <cuda.h>
#include "chacha20.h"

__device__
void hex_to_raw(const char* src, const int n /*src size*/, uint8_t* dst, const uint8_t* char_to_uint){
  for (int i = threadIdx.x; i < n/2; i = i + blockDim.x) {
    uint8_t hi = char_to_uint[src[i*2 + 0]];
    uint8_t lo = char_to_uint[src[i*2 + 1]];
    dst[i] = (hi << 4) | lo;
  }
}

__global__
void test_keystreams (
    const char *__restrict__ text_key,
    const char *__restrict__ text_nonce,
    const char *__restrict__ text_keystream,
    const uint8_t *__restrict__ char_to_uint,
    uint8_t *__restrict__ raw_key,
    uint8_t *__restrict__ raw_nonce,
    uint8_t *__restrict__ raw_keystream,
    uint8_t *__restrict__ result,
    const int text_key_size,
    const int text_nonce_size,
    const int text_keystream_size)

{
  hex_to_raw(text_key, text_key_size, raw_key, char_to_uint);
  hex_to_raw(text_nonce, text_nonce_size, raw_nonce, char_to_uint);
  hex_to_raw(text_keystream, text_keystream_size, raw_keystream, char_to_uint);
   
  if (threadIdx.x == 0) {
    Chacha20 chacha(raw_key, raw_nonce);
    chacha.crypt(result, text_keystream_size / 2);
  }
}

int main(int argc, char* argv[])
{
  if (argc != 2) {
    printf("Usage: %s <repeat>\n", argv[0]);
    return 1;
  }
  const int repeat = atoi(argv[1]);

  // Initialize lookup table
  uint8_t char_to_uint[256];
  for (int i = 0; i < 10; i++) char_to_uint[i + '0'] = i;
  for (int i = 0; i < 26; i++) char_to_uint[i + 'a'] = i + 10;
  for (int i = 0; i < 26; i++) char_to_uint[i + 'A'] = i + 10;

  // Sample
  const char *h_key = "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f";
  const char *h_nonce = "0001020304050607";
  const char *h_keystream = "f798a189f195e66982105ffb640bb7757f579da31602fc93ec01ac56f85ac3c134a4547b733b46413042c9440049176905d3be59ea1c53f15916155c2be8241a38008b9a26bc35941e2444177c8ade6689de95264986d95889fb60e84629c9bd9a5acb1cc118be563eb9b3a4a472f82e09a7e778492b562ef7130e88dfe031c79db9d4f7c7a899151b9a475032b63fc385245fe054e3dd5a97a5f576fe064025d3ce042c566ab2c507b138db853e3d6959660996546cc9c4a6eafdc777c040d70eaf46f76dad3979e5c5360c3317166a1c894c94a371876a94df7628fe4eaaf2ccb27d5aaae0ad7ad0f9d4b6ad3b54098746d4524d38407a6deb3ab78fab78c9";

  const int key_len = strlen(h_key);
  const int nonce_len = strlen(h_nonce);
  const int keystream_len = strlen(h_keystream);
  const int result_len = keystream_len / 2;

  uint8_t *result = (uint8_t*) malloc (result_len);
  uint8_t *raw_keystream = (uint8_t*) malloc (result_len);

  char *d_key;
  uint8_t *d_raw_key;
  char *d_nonce;
  uint8_t *d_raw_nonce;
  char *d_keystream;
  uint8_t *d_raw_keystream;
  uint8_t *d_result;
  uint8_t *d_char_to_uint;

  cudaMalloc((void**)&d_char_to_uint, 256);
  cudaMemcpy(d_char_to_uint, char_to_uint, 256, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_key, key_len); 
  cudaMemcpy(d_key, h_key, key_len, cudaMemcpyHostToDevice);
  cudaMalloc((void**)&d_raw_key, key_len/2); 

  cudaMalloc((void**)&d_nonce, nonce_len); 
  cudaMemcpy(d_nonce, h_nonce, nonce_len, cudaMemcpyHostToDevice);
  cudaMalloc((void**)&d_raw_nonce, nonce_len/2); 

  cudaMalloc((void**)&d_keystream, keystream_len); 
  cudaMemcpy(d_keystream, h_keystream, keystream_len, cudaMemcpyHostToDevice);

  cudaMalloc((void**)&d_raw_keystream, result_len); 
  cudaMalloc((void**)&d_result, result_len); 

  cudaDeviceSynchronize();
  auto start = std::chrono::steady_clock::now();

  for (int i = 0; i < repeat; i++) {
    cudaMemset(d_result, 0, result_len);

    test_keystreams<<<1, 256>>>(
        d_key, d_nonce, d_keystream, d_char_to_uint, 
        d_raw_key, d_raw_nonce, d_raw_keystream, d_result,
        key_len, nonce_len, keystream_len);
  }

  cudaDeviceSynchronize();
  auto end = std::chrono::steady_clock::now();
  auto time = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
  printf("Average execution time of kernels: %f (us)\n", (time * 1e-3f) / repeat);

  cudaMemcpy(result, d_result, result_len, cudaMemcpyDeviceToHost);
  cudaMemcpy(raw_keystream, d_raw_keystream, result_len, cudaMemcpyDeviceToHost);

  int error = memcmp(result, raw_keystream, result_len);
  printf("%s\n", error ? "FAIL" : "PASS");

  free(result);
  free(raw_keystream);
  cudaFree(d_key);
  cudaFree(d_raw_key);
  cudaFree(d_nonce);
  cudaFree(d_raw_nonce);
  cudaFree(d_keystream);
  cudaFree(d_raw_keystream);
  cudaFree(d_result);
  cudaFree(d_char_to_uint);

  return 0;
}


